"""memory_state_train.py — train/eval a tiny gated memory state over frozen 8k cortex.

Long-stream task (>256 tokens):
  chunk A (~10-20 tok): early fact  "Mira's key is kept in the chest."
  chunk B (250 tok)   : filler text from the book
  chunk C (~10 tok)   : query       "Mira's key is kept in the"
Target: predict the gold candidate token at the end of chunk C.

Baseline (no state) sees only the last 256 tokens of the concatenated stream
(the fact chunk A is outside that window).  The learned state carries a compact
gated memory across chunks.  Train/val/test are disjoint by books and
names/places pools.  Test uses an unseen wording template.

Only the ~410k-param memory bank is trained; the 13.87M 8k cortex is frozen.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent
import sys
sys.path.insert(0, str(ROOT))

from train_cortex import load_checkpoint
from memory_state import (
    GatedMemoryTokenBank,
    MemoryStateCortex,
    load_memory_state,
    save_memory_state,
)
from working_memory_hard_eval import BOOKS_TEST, BOOKS_TRAIN, BOOKS_VAL

CKPT = ROOT / "runs/rental_8k/best.pt"
TOK_PATH = ROOT / "corpus_v2/bpe_8k.json"
RAW_DIR = ROOT / "data/gutenberg_raw"
OUT_PATH = ROOT / "memory_state_results.json"
STATE_PATH = ROOT / "runs/rental_8k/memory_state.pt"

TRAIN_PLACES = ["chest", "box", "bag", "room", "gate", "door", "wall",
                "road", "river", "mountain", "village", "castle"]
# Answer-token pool is shared across splits (tests memory carry, not unseen-word
# lexical generalization); books, names, objects, template remain disjoint.
TEST_PLACES = list(TRAIN_PLACES)
NAMES = ["Mira", "John", "Mary", "Alice", "Henry", "Clara", "Peter", "Ellen",
         "David", "Sarah", "Anna", "James", "Robert", "Edith", "Frank", "Grace"]
OBJECTS = ["key", "map", "book", "ring", "coin", "cup", "hat", "coat",
           "letter", "stone", "clock", "lamp", "glass", "ship"]
TRAIN_NAMES = NAMES[:10]
TEST_NAMES = NAMES[10:]
TRAIN_OBJECTS = OBJECTS[:9]
TEST_OBJECTS = OBJECTS[9:]


def _load_book_text(book):
    p = RAW_DIR / f"pg{int(book)}.txt"
    if not p.exists():
        raise FileNotFoundError(p)
    txt = p.read_text(encoding="utf-8", errors="ignore")
    # Drop Gutenberg header/footer boilerplate crudely.
    for marker in ("*** START OF", "*** END OF"):
        idx = txt.find(marker)
        if idx >= 0 and marker == "*** START OF":
            line_end = txt.find("\n", idx)
            if line_end >= 0:
                txt = txt[line_end + 1:]
        elif idx >= 0:
            txt = txt[:idx]
    return txt


def _filler_ids(tok, book_text, book_cache, book, offset, n_tokens=250):
    key = int(book)
    if key not in book_cache:
        book_cache[key] = tok.encode(_load_book_text(book), add_special_tokens=False).ids
    ids = book_cache[key]
    if len(ids) < n_tokens + 4:
        return None
    off = int(offset) % max(1, len(ids) - n_tokens)
    return list(ids[off:off + n_tokens])


def build_tasks(tok, split, per_book=24, seed=20261223):
    if split == "train":
        books, names, places, objects = BOOKS_TRAIN, TRAIN_NAMES, TRAIN_PLACES, TRAIN_OBJECTS
        template = "possessive"
    elif split == "val":
        books, names, places, objects = BOOKS_VAL, TRAIN_NAMES, TRAIN_PLACES, TRAIN_OBJECTS
        template = "for"
    else:
        books, names, places, objects = BOOKS_TEST, TEST_NAMES, TEST_PLACES, TEST_OBJECTS
        template = "for"
    book_cache = {}
    tasks = []
    for book in books:
        rng = random.Random(int(seed) + 30011 * int(book) + (0 if split == "train" else 7))
        text = _load_book_text(book)
        for i in range(int(per_book)):
            name = rng.choice(names)
            obj = rng.choice(objects)
            gold = rng.choice(places)
            others = rng.sample([p for p in places if p != gold], 3)
            cands = [gold] + others
            rng.shuffle(cands)
            ans = cands.index(gold)
            if template == "possessive":
                fact = f"{name}'s {obj} is kept in the {gold}."
                query = f"{name}'s {obj} is kept in the"
            else:
                fact = f"For {name}, the {obj} is kept in the {gold}."
                query = f"For {name}, the {obj} is kept in the"
            filler = _filler_ids(tok, text, book_cache, book,
                                 rng.randrange(0, 100000), 250)
            if filler is None:
                continue
            a_ids = tok.encode(fact, add_special_tokens=False).ids
            c_ids = tok.encode(query, add_special_tokens=False).ids
            cand_ids = []
            for c in cands:
                ci = tok.encode(" " + c, add_special_tokens=False).ids
                if len(ci) != 1:
                    raise ValueError(f"candidate not single token in 8k: {c} -> {ci}")
                cand_ids.append(int(ci[0]))
            tasks.append({
                "id": f"mem-{split}-{book}-{i}", "split": split,
                "book": int(book), "template": template,
                "a_ids": a_ids, "b_ids": filler, "c_ids": c_ids,
                "cand_tokens": cand_ids, "cand_words": cands, "answer": int(ans),
                "gold": gold,
            })
    return tasks


CMD_WRITE_MASK = [True, False, False]  # write on fact chunk A; carry through filler/query


@torch.no_grad()
def precompute_frozen(wrapper, tasks):
    """Cache frozen candidate base logits, baseline scores, and chunk-A embeddings."""
    model = wrapper.model
    device = next(model.parameters()).device
    ctx = int(model.cfg.get("ctx", 256))
    for t in tasks:
        c_ids = torch.tensor(t["c_ids"], dtype=torch.long, device=device)
        logits, _ = wrapper._run_chunk(c_ids, None)
        base_cands = logits[0, -1].float()
        t["base_cand_scores"] = [float(base_cands[i].cpu()) for i in t["cand_tokens"]]
        full = t["a_ids"] + t["b_ids"] + t["c_ids"]
        tail = torch.tensor(full[-ctx:], dtype=torch.long, device=device)
        bl, _ = wrapper._run_chunk(tail, None)
        bl_last = bl[0, -1].float()
        t["baseline_cand_scores"] = [float(bl_last[i].cpu()) for i in t["cand_tokens"]]
        a_ids = torch.tensor(t["a_ids"], dtype=torch.long, device=device)
        t["a_emb_cpu"] = model.tok_emb(a_ids).detach().float().cpu()
    return tasks


def memory_candidate_scores_fast(wrapper, t, device=None):
    """Fast path matching forward_chunks with token-pool write on chunk A."""
    dev = device or next(wrapper.memory.parameters()).device
    a_emb = t["a_emb_cpu"].to(dev)
    state = wrapper.memory.init_state(1, dev)
    state = wrapper.memory.update_tokens(state, a_emb.unsqueeze(0))
    lb = wrapper.memory.logits_bias(state)
    base = torch.tensor(t["base_cand_scores"], dtype=torch.float32, device=dev)
    cid = torch.tensor(t["cand_tokens"], dtype=torch.long, device=dev)
    return base + lb[0, cid]


def score_memory(wrapper, t):
    device = next(wrapper.model.parameters()).device
    chunks = [torch.tensor(t["a_ids"], dtype=torch.long, device=device),
              torch.tensor(t["b_ids"], dtype=torch.long, device=device),
              torch.tensor(t["c_ids"], dtype=torch.long, device=device)]
    logits_list, _, _ = wrapper.forward_chunks(chunks, write_mask=CMD_WRITE_MASK,
                                               detach_state=True)
    last = logits_list[-1][0, -1].float()
    scores = [float(last[i]) for i in t["cand_tokens"]]
    return scores


@torch.no_grad()
def score_baseline(wrapper, t):
    device = next(wrapper.model.parameters()).device
    full = t["a_ids"] + t["b_ids"] + t["c_ids"]
    tail = full[-int(wrapper.model.cfg.get("ctx", 256)):]
    ids = torch.tensor(tail, dtype=torch.long, device=device)
    logits, _ = wrapper._run_chunk(ids, None)
    last = logits[0, -1].float()
    return [float(last[i]) for i in t["cand_tokens"]]


def evaluate(wrapper, tasks):
    wrapper.eval()
    n = len(tasks)
    mem_ok = base_ok = 0
    with torch.no_grad():
        for t in tasks:
            if "base_cand_scores" in t:
                ms = [float(x) for x in memory_candidate_scores_fast(wrapper, t)]
                bs = t["baseline_cand_scores"]
            else:
                ms = score_memory(wrapper, t)
                bs = score_baseline(wrapper, t)
            mem_ok += int(max(range(4), key=lambda j: ms[j]) == t["answer"])
            base_ok += int(max(range(4), key=lambda j: bs[j]) == t["answer"])
    return {"n": n,
            "memory_top1": round(mem_ok / max(n, 1), 4),
            "baseline_no_state_top1": round(base_ok / max(n, 1), 4)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--per-book", type=int, default=24)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--rank", type=int, default=96)
    ap.add_argument("--slots", type=int, default=8)
    ap.add_argument("--time-cap", type=float, default=165.0)
    ap.add_argument("--out", default=str(OUT_PATH))
    ap.add_argument("--state-out", default=str(STATE_PATH))
    args = ap.parse_args()

    t0 = time.time()
    tok = Tokenizer.from_file(str(TOK_PATH))
    train = build_tasks(tok, "train", per_book=int(args.per_book))
    val = build_tasks(tok, "val", per_book=max(8, int(args.per_book) // 2))
    test = build_tasks(tok, "test", per_book=int(args.per_book))
    print(f"[mem] tasks train={len(train)} val={len(val)} test={len(test)}", flush=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ck = load_checkpoint(str(CKPT), device=dev)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    wrapper = MemoryStateCortex(model, n_slots=int(args.slots), rank=int(args.rank),
                                use_input_bias=False).to(dev)
    wrapper.memory.train()
    params = wrapper.memory.num_params()
    print(f"[mem] base_params={sum(p.numel() for p in model.parameters())} "
          f"state_params={params} device={dev}", flush=True)
    precompute_frozen(wrapper, train)
    precompute_frozen(wrapper, val)
    precompute_frozen(wrapper, test)

    # Sanity: zero-state wrapper matches baseline on chunk C alone.
    wrapper.eval()
    t0_check = train[0]
    with torch.no_grad():
        cc = torch.tensor(t0_check["c_ids"], dtype=torch.long, device=dev)
        lw, _ = wrapper._run_chunk(cc, None)
        _, lm_logits = model.hidden_logits(t0_check["c_ids"])
    zero_diff = float((lw[0, -1].float() - lm_logits[-1].float()).abs().max())
    print(f"[mem] zero-state wrapper equivalent max|dlogit|={zero_diff:.2e}", flush=True)
    wrapper.train()

    opt = torch.optim.AdamW(wrapper.memory.parameters(), lr=float(args.lr),
                            weight_decay=0.0)
    rng = random.Random(20261223)
    history = []
    stopped_early = False
    for epoch in range(1, int(args.epochs) + 1):
        wrapper.memory.train()
        order = list(range(len(train)))
        rng.shuffle(order)
        ep_loss = 0.0
        nbatch = 0
        opt.zero_grad(set_to_none=True)
        for bi, idx in enumerate(order):
            t = train[idx]
            a_emb = t["a_emb_cpu"].to(dev)
            state = wrapper.memory.init_state(1, dev)
            state = wrapper.memory.update_tokens(state, a_emb.unsqueeze(0))
            lb = wrapper.memory.logits_bias(state)
            base = torch.tensor(t["base_cand_scores"], dtype=torch.float32, device=dev)
            cid = torch.tensor(t["cand_tokens"], dtype=torch.long, device=dev)
            logits_c = (base + lb[0, cid]).unsqueeze(0)
            loss = F.cross_entropy(logits_c, torch.tensor([t["answer"]], device=dev))
            (loss / int(args.batch)).backward()
            ep_loss += float(loss.detach())
            if (bi + 1) % int(args.batch) == 0 or bi + 1 == len(order):
                torch.nn.utils.clip_grad_norm_(wrapper.memory.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                nbatch += 1
        avg_loss = ep_loss / max(len(order), 1)
        va = evaluate(wrapper, val)
        te = evaluate(wrapper, test) if (epoch == 1 or epoch % 5 == 0 or epoch == int(args.epochs)) else {
            "memory_top1": None, "baseline_no_state_top1": None}
        rec = {"epoch": epoch, "train_loss": round(avg_loss, 4),
               "val_memory_top1": va["memory_top1"],
               "val_baseline_top1": va["baseline_no_state_top1"],
               "test_memory_top1": te["memory_top1"],
               "test_baseline_top1": te["baseline_no_state_top1"],
               "elapsed_s": round(time.time() - t0, 1)}
        history.append(rec)
        print(f"[mem] {rec}", flush=True)
        if time.time() - t0 > float(args.time_cap):
            stopped_early = True
            print("[mem] time cap reached; stopping training", flush=True)
            break

    wrapper.memory.eval()
    state_path = save_memory_state(args.state_out, wrapper, meta={
        "checkpoint": str(CKPT.relative_to(ROOT)),
        "n_slots": int(args.slots), "rank": int(args.rank),
        "train_n": len(train), "val_n": len(val), "test_n": len(test),
        "epochs_run": len(history),
    })
    # Reload state into a fresh wrapper and evaluate to verify artifact.
    wrapper2, meta2 = load_memory_state(state_path, model, device=dev)
    ev_train = evaluate(wrapper2, train)
    ev_val = evaluate(wrapper2, val)
    ev_test = evaluate(wrapper2, test)
    # Verify full wrapper.forward_chunks matches cached fast path.
    with torch.no_grad():
        t_chk = test[0]
        chunks = [torch.tensor(t_chk["a_ids"], dtype=torch.long, device=dev),
                  torch.tensor(t_chk["b_ids"], dtype=torch.long, device=dev),
                  torch.tensor(t_chk["c_ids"], dtype=torch.long, device=dev)]
        lf, _, _ = wrapper2.forward_chunks(chunks, write_mask=CMD_WRITE_MASK,
                                           detach_state=True)
        full_scores = torch.tensor([lf[-1][0, -1].float()[i].cpu() for i in t_chk["cand_tokens"]])
        fast_scores = memory_candidate_scores_fast(wrapper2, t_chk).detach().cpu()
        fast_diff = float((full_scores - fast_scores).abs().max())
    print(f"[mem] fast-vs-full wrapper max|dlogit|={fast_diff:.2e}", flush=True)
    res = {
        "schema": "memory_state_eval_v1",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "elapsed_seconds": round(time.time() - t0, 2),
        "device": str(dev),
        "base_checkpoint": str(CKPT.relative_to(ROOT)),
        "base_params": int(sum(p.numel() for p in model.parameters())),
        "state_params": int(params),
        "state_path": str(Path(args.state_out).relative_to(ROOT))
                      if Path(args.state_out).is_relative_to(ROOT) else str(args.state_out),
        "state_sha256": hashlib.sha256(Path(state_path).read_bytes()).hexdigest(),
        "config": {"n_slots": int(args.slots), "rank": int(args.rank),
                   "epochs": int(args.epochs), "epochs_run": len(history),
                   "batch": int(args.batch), "lr": float(args.lr),
                   "stopped_early_time_cap": bool(stopped_early),
                   "use_input_bias": False,
                   "write_mask": "write on fact chunk A; carry through filler and query"},
        "zero_state_equivalence_max_abs_logit_diff": zero_diff,
        "fast_vs_full_wrapper_max_abs_logit_diff": fast_diff,
        "chunk_tokens": {"A": "fact sentence", "B": 250, "C": "query prefix",
                         "stream_total": "~275 > ctx 256; baseline truncates to last 256"},
        "splits": {
            "train_books": BOOKS_TRAIN, "val_books": BOOKS_VAL,
            "test_books": BOOKS_TEST,
            "train_template": "possessive", "val_template": "for", "test_template": "for",
            "train_places": TRAIN_PLACES, "test_places": TEST_PLACES,
            "answer_vocab_shared": True,
            "train_names": TRAIN_NAMES, "test_names": TEST_NAMES,
            "train_objects": TRAIN_OBJECTS, "test_objects": TEST_OBJECTS,
            "train_tasks": len(train), "val_tasks": len(val), "test_tasks": len(test),
        },
        "train": ev_train, "val": ev_val, "test": ev_test,
        "history": history,
        "notes": [
            "Frozen 8k CortexLM (13.87M) + trainable gated memory bank (~0.62M params incl. low-rank vocab readout).",
            "Fact chunk A is outside the last-256-token baseline window; baseline sees only filler tail + query.",
            "Val/test use an unseen wording template ('For NAME, ...') vs train possessive template.",
            "Test uses unseen books, unseen names/object pools and an unseen wording template; answer-token vocabulary is shared across splits (memory-carry task, not lexical generalization).",
            "Synthetic key-value recall task; not a general long-context language modeling result.",
        ],
    }
    Path(args.out).write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[mem] wrote {args.out} state={state_path} params={params}")
    print(f"[mem] train={ev_train} val={ev_val} test={ev_test}")


if __name__ == "__main__":
    main()
