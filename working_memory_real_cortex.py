"""working_memory_real_cortex.py — test learned memory state on the real 16k cortex.

Part A: train a <1M-param gated memory bank on the frozen 16k CortexLMv2
(33.69M) for a >256-token synthetic carry task using the 16k tokenizer and real
Gutenberg filler; evaluate on unseen books/names/objects/template (shared
answer-token pool, since the low-rank readout needs trained rows).

Part B: held-out NATURAL-TEXT early-fact test on the real 16k cortex:
  - early sentence A is a real book sentence containing exactly one place word
    from the shared answer pool;
  - filler chunk B (~250 real book tokens) puts A outside the last-256 window;
  - query C: "The place mentioned in the earlier passage was";
  - methods compared on actual 16k LM:
      lm_truncated   : last 256 tokens of A+B+C (cannot see A)
      lm_note        : early sentence + query in one prompt (external note)
      memory_state   : chunks [A, B, C] through frozen 16k + learned state
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent
import sys
sys.path.insert(0, str(ROOT))

from train_cortex import load_checkpoint
from memory_state import MemoryStateCortex, load_memory_state, save_memory_state
from working_memory_hard_eval import BOOKS_TEST, BOOKS_TRAIN, BOOKS_VAL
from working_memory_lm_eval import lm_candidate_scores

CKPT = ROOT / "runs/abl_16k_fullkv_gelu_full/best.pt"
TOK_PATH = ROOT / "corpus_v2/bpe_16k.json"
RAW_DIR = ROOT / "data/gutenberg_raw"
OUT_PATH = ROOT / "working_memory_real_cortex_results.json"
STATE_PATH = ROOT / "runs/metal_16k/memory_state_16k.pt"

PLACE_POOL = ["chest", "box", "bag", "room", "gate", "door", "wall", "road",
              "river", "mountain", "village", "castle", "bridge", "garden",
              "market", "island", "house", "church", "school", "table",
              "chair", "window"]
NAMES = ["Mira", "John", "Mary", "Alice", "Henry", "Clara", "Peter", "Ellen",
         "David", "Sarah", "Anna", "James", "Robert", "Edith", "Frank", "Grace"]
OBJECTS = ["key", "map", "book", "ring", "coin", "cup", "hat", "coat",
           "letter", "stone", "clock", "lamp", "glass", "ship"]
TRAIN_NAMES, TEST_NAMES = NAMES[:10], NAMES[10:]
TRAIN_OBJECTS, TEST_OBJECTS = OBJECTS[:9], OBJECTS[9:]


def load_book_text(book):
    p = RAW_DIR / f"pg{int(book)}.txt"
    txt = p.read_text(encoding="utf-8", errors="ignore")
    for marker in ("*** START OF", "*** END OF THE PROJECT GUTENBERG"):
        idx = txt.find(marker)
        if idx >= 0:
            if marker.startswith("*** START"):
                le = txt.find("\n", idx)
                if le >= 0:
                    txt = txt[le + 1:]
            else:
                txt = txt[:idx]
    return txt


def single_token_words(tok, words):
    out = []
    for w in words:
        ids = tok.encode(" " + w, add_special_tokens=False).ids
        if len(ids) == 1 and ids[0] not in [0]:
            out.append(w)
    return out


def build_carry_tasks(tok, places, split, per_book=24, seed=20261223):
    if split == "train":
        books, names, objs, template = BOOKS_TRAIN, TRAIN_NAMES, TRAIN_OBJECTS, "possessive"
    elif split == "val":
        books, names, objs, template = BOOKS_VAL, TRAIN_NAMES, TRAIN_OBJECTS, "for"
    else:
        books, names, objs, template = BOOKS_TEST, TEST_NAMES, TEST_OBJECTS, "for"
    cache = {}
    tasks = []
    for book in books:
        text = load_book_text(book)
        rng = random.Random(int(seed) + 40009 * int(book) + (0 if split == "train" else 3))
        if book not in cache:
            cache[book] = tok.encode(text, add_special_tokens=False).ids
        ids_book = cache[book]
        for i in range(int(per_book)):
            name, obj = rng.choice(names), rng.choice(objs)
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
            off = rng.randrange(0, max(1, len(ids_book) - 260))
            filler = list(ids_book[off:off + 250])
            a_ids = tok.encode(fact, add_special_tokens=False).ids
            c_ids = tok.encode(query, add_special_tokens=False).ids
            cand_ids = [int(tok.encode(" " + c, add_special_tokens=False).ids[0]) for c in cands]
            tasks.append({"id": f"carry-{split}-{book}-{i}", "split": split,
                          "book": int(book), "a_ids": a_ids, "b_ids": filler,
                          "c_ids": c_ids, "cand_tokens": cand_ids,
                          "cand_words": cands, "answer": ans, "gold": gold})
    return tasks


@torch.no_grad()
def precompute(wrapper, tasks):
    model = wrapper.model
    dev = next(model.parameters()).device
    ctx = int(model.cfg.get("ctx", 256))
    for t in tasks:
        c_ids = torch.tensor(t["c_ids"], dtype=torch.long, device=dev)
        lg, _ = wrapper._run_chunk(c_ids, None)
        base = lg[0, -1].float()
        t["base_cand_scores"] = [float(base[i].cpu()) for i in t["cand_tokens"]]
        full = t["a_ids"] + t["b_ids"] + t["c_ids"]
        tail = torch.tensor(full[-ctx:], dtype=torch.long, device=dev)
        bl, _ = wrapper._run_chunk(tail, None)
        bl_last = bl[0, -1].float()
        t["baseline_cand_scores"] = [float(bl_last[i].cpu()) for i in t["cand_tokens"]]
        a_ids = torch.tensor(t["a_ids"], dtype=torch.long, device=dev)
        t["a_emb_cpu"] = model.tok_emb(a_ids).detach().float().cpu()
    return tasks


def state_cand_scores_fast(wrapper, t, dev):
    a_emb = t["a_emb_cpu"].to(dev)
    st = wrapper.memory.init_state(1, dev)
    st = wrapper.memory.update_tokens(st, a_emb.unsqueeze(0))
    lb = wrapper.memory.logits_bias(st)
    base = torch.tensor(t["base_cand_scores"], dtype=torch.float32, device=dev)
    cid = torch.tensor(t["cand_tokens"], dtype=torch.long, device=dev)
    return base + lb[0, cid]


@torch.no_grad()
def eval_carry(wrapper, tasks):
    wrapper.eval()
    dev = next(wrapper.memory.parameters()).device
    ok_m = ok_b = 0
    for t in tasks:
        ms = state_cand_scores_fast(wrapper, t, dev)
        bs = t["baseline_cand_scores"]
        ok_m += int(int(ms.argmax()) == int(t["answer"]))
        ok_b += int(max(range(4), key=lambda j: bs[j]) == int(t["answer"]))
    n = max(len(tasks), 1)
    return {"n": len(tasks), "memory_top1": round(ok_m / n, 4),
            "baseline_no_state_top1": round(ok_b / n, 4)}


def build_natural_tasks(tok, places, books, per_book=10, seed=20261223):
    """Heldout natural-text early-fact tasks: real sentence A has one target place."""
    place_set = {p.lower() for p in places}
    tasks = []
    for book in books:
        text = load_book_text(book)
        sents = re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", text))
        rng = random.Random(int(seed) + 50021 * int(book))
        # candidate real sentences with exactly one pool word
        cand_sents = []
        for s in sents:
            if not (40 <= len(s) <= 240):
                continue
            words = re.findall(r"[A-Za-z]+", s.lower())
            hits = [w for w in words if w in place_set]
            if len(hits) == 1 and len(words) <= 32:
                cand_sents.append((s, hits[0]))
        rng.shuffle(cand_sents)
        ids_book = tok.encode(text, add_special_tokens=False).ids
        if len(ids_book) < 600:
            continue
        made = 0
        for s, gold in cand_sents:
            if made >= int(per_book):
                break
            a_ids = tok.encode(s, add_special_tokens=False).ids
            if len(a_ids) < 4 or len(a_ids) > 60:
                continue
            query = "The place mentioned in the earlier passage was"
            c_ids = tok.encode(query, add_special_tokens=False).ids
            others = rng.sample([p for p in places if p != gold], 3)
            cands = [gold] + others
            rng.shuffle(cands)
            ans = cands.index(gold)
            cand_ids = [int(tok.encode(" " + c, add_special_tokens=False).ids[0]) for c in cands]
            cand_id_set = set(cand_ids)
            # Choose real filler that does not contain any candidate token in the
            # last-256 window (so truncated baseline cannot leak the answer from B).
            filler = None
            for _ in range(50):
                off = rng.randrange(0, len(ids_book) - 260)
                cand_f = list(ids_book[off:off + 250])
                if not (set(cand_f) & cand_id_set):
                    filler = cand_f
                    break
            if filler is None:
                continue
            tasks.append({
                "id": f"natural-{book}-{made}", "book": int(book),
                "sentence": s, "gold": gold, "candidates": cands,
                "answer": int(ans), "cand_tokens": cand_ids,
                "a_ids": a_ids, "b_ids": filler, "c_ids": c_ids,
                "query": query,
            })
            made += 1
    return tasks


@torch.no_grad()
def eval_natural(wrapper, tok, tasks, dev):
    wrapper.eval()
    rows = {"lm_truncated": [], "lm_note": [], "memory_state": []}
    ctx = int(wrapper.model.cfg.get("ctx", 256))
    for t in tasks:
        cands = t["candidates"]
        # 1) truncated last-256 full stream (cannot see early sentence A)
        full = t["a_ids"] + t["b_ids"] + t["c_ids"]
        tail = torch.tensor(full[-ctx:], dtype=torch.long, device=dev)
        lg, _ = wrapper._run_chunk(tail, None)
        last = lg[0, -1].float()
        sc_tr = [float(last[i]) for i in t["cand_tokens"]]
        # 2) external note prompt with early sentence
        prompt = f"Earlier passage: {t['sentence']}\n{t['query']}"
        sc_note, _ = lm_candidate_scores(wrapper.model, tok, prompt, cands, dev)
        # 3) learned memory state over chunks A, B, C
        chunks = [torch.tensor(t["a_ids"], dtype=torch.long, device=dev),
                  torch.tensor(t["b_ids"], dtype=torch.long, device=dev),
                  torch.tensor(t["c_ids"], dtype=torch.long, device=dev)]
        logits_list, _, _ = wrapper.forward_chunks(
            chunks, write_mask=[True, False, False], detach_state=True)
        last_s = logits_list[-1][0, -1].float()
        sc_mem = [float(last_s[i]) for i in t["cand_tokens"]]
        ans = int(t["answer"])
        for name, sc in (("lm_truncated", sc_tr), ("lm_note", sc_note),
                         ("memory_state", sc_mem)):
            pred = int(max(range(4), key=lambda j: sc[j]))
            rows[name].append({"id": t["id"], "book": t["book"],
                               "correct": int(pred == ans)})
    out = {}
    for name, rs in rows.items():
        n = len(rs)
        by_book = {}
        for b in sorted({r["book"] for r in rs}):
            rb = [r for r in rs if r["book"] == b]
            by_book[str(b)] = {"n": len(rb),
                               "top1": round(sum(x["correct"] for x in rb) / max(len(rb), 1), 4)}
        out[name] = {"n": n,
                     "top1": round(sum(x["correct"] for x in rs) / max(n, 1), 4),
                     "by_book": by_book}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--per-book", type=int, default=24)
    ap.add_argument("--natural-per-book", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--slots", type=int, default=4)
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--head-rank", type=int, default=16)
    ap.add_argument("--time-cap", type=float, default=165.0)
    ap.add_argument("--out", default=str(OUT_PATH))
    ap.add_argument("--state-out", default=str(STATE_PATH))
    args = ap.parse_args()
    t0 = time.time()
    tok = Tokenizer.from_file(str(TOK_PATH))
    places = single_token_words(tok, PLACE_POOL)
    print(f"[real] 16k single-token places={len(places)}: {places}", flush=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ck = load_checkpoint(str(CKPT), device=dev)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    print(f"[real] base={sum(p.numel() for p in model.parameters())} "
          f"arch={ck['config'].get('arch')} d={ck['config']['d_model']} device={dev}", flush=True)

    carry_train = build_carry_tasks(tok, places, "train", int(args.per_book))
    carry_val = build_carry_tasks(tok, places, "val", max(8, int(args.per_book) // 2))
    carry_test = build_carry_tasks(tok, places, "test", int(args.per_book))
    natural = build_natural_tasks(tok, places, BOOKS_TEST, int(args.natural_per_book))
    print(f"[real] carry train={len(carry_train)} val={len(carry_val)} test={len(carry_test)} "
          f"natural={len(natural)}", flush=True)

    wrapper = MemoryStateCortex(model, n_slots=int(args.slots), rank=int(args.rank),
                                head_rank=int(args.head_rank), use_input_bias=False).to(dev)
    params = wrapper.memory.num_params()
    print(f"[real] state_params={params}", flush=True)
    precompute(wrapper, carry_train)
    precompute(wrapper, carry_val)
    precompute(wrapper, carry_test)

    def stack_carry_batch(tasks):
        maxT = max(t["a_emb_cpu"].shape[0] for t in tasks)
        B = len(tasks)
        d = int(wrapper.memory.d_model)
        A = torch.zeros(B, maxT, d, device=dev)
        M = torch.zeros(B, maxT, dtype=torch.bool, device=dev)
        base = torch.zeros(B, 4, device=dev)
        cand = torch.zeros(B, 4, dtype=torch.long, device=dev)
        ansv = torch.zeros(B, dtype=torch.long, device=dev)
        for i, t in enumerate(tasks):
            ae = t["a_emb_cpu"].to(dev)
            L = ae.shape[0]
            A[i, :L] = ae
            M[i, :L] = True
            base[i] = torch.tensor(t["base_cand_scores"], dtype=torch.float32, device=dev)
            cand[i] = torch.tensor(t["cand_tokens"], dtype=torch.long, device=dev)
            ansv[i] = int(t["answer"])
        return A, M, base, cand, ansv

    A_tr, M_tr, base_tr, cand_tr, ans_tr = stack_carry_batch(carry_train)
    N = len(carry_train)
    opt = torch.optim.AdamW(wrapper.memory.parameters(), lr=float(args.lr))
    history = []
    stopped = False
    for epoch in range(1, int(args.epochs) + 1):
        wrapper.memory.train()
        opt.zero_grad(set_to_none=True)
        st = wrapper.memory.init_state(N, dev)
        st = wrapper.memory.update_tokens(st, A_tr, mask=M_tr)
        lb = wrapper.memory.logits_bias(st)
        cl = base_tr + lb.gather(1, cand_tr)
        loss = F.cross_entropy(cl, ans_tr)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(wrapper.memory.parameters(), 1.0)
        opt.step()
        if epoch == 1 or epoch % 10 == 0 or epoch == int(args.epochs):
            va = eval_carry(wrapper, carry_val)
            te = eval_carry(wrapper, carry_test)
            rec = {"epoch": epoch, "train_loss": round(float(loss.detach()), 4),
                   "val_memory": va["memory_top1"], "val_base": va["baseline_no_state_top1"],
                   "test_memory": te["memory_top1"], "test_base": te["baseline_no_state_top1"],
                   "elapsed": round(time.time() - t0, 1)}
            history.append(rec)
            print(f"[real] {rec}", flush=True)
        if time.time() - t0 > float(args.time_cap):
            stopped = True
            print("[real] time cap hit", flush=True)
            break
    wrapper.memory.eval()
    state_path = save_memory_state(args.state_out, wrapper, meta={
        "cortex": str(CKPT.relative_to(ROOT)), "params": params,
        "slots": int(args.slots), "rank": int(args.rank),
        "head_rank": int(args.head_rank), "epochs_run": len(history),
    })
    w2, meta = load_memory_state(state_path, model, device=dev)
    carry_eval = {"train": eval_carry(w2, carry_train),
                  "val": eval_carry(w2, carry_val),
                  "test": eval_carry(w2, carry_test)}
    # fast-vs-full wrapper check on one carry test task
    with torch.no_grad():
        tc = carry_test[0]
        chunks = [torch.tensor(tc["a_ids"], dtype=torch.long, device=dev),
                  torch.tensor(tc["b_ids"], dtype=torch.long, device=dev),
                  torch.tensor(tc["c_ids"], dtype=torch.long, device=dev)]
        lf, _, _ = w2.forward_chunks(chunks, write_mask=[True, False, False],
                                     detach_state=True)
        fs = torch.tensor([lf[-1][0, -1].float()[i].cpu() for i in tc["cand_tokens"]])
        fst = state_cand_scores_fast(w2, tc, dev).detach().cpu()
        fast_diff = float((fs - fst).abs().max())
    natural_eval = eval_natural(w2, tok, natural, dev)
    res = {
        "schema": "working_memory_real_cortex_v1",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "elapsed_seconds": round(time.time() - t0, 2),
        "device": str(dev),
        "cortex_checkpoint": str(CKPT.relative_to(ROOT)),
        "cortex_params": int(sum(p.numel() for p in model.parameters())),
        "state_params": int(params),
        "state_path": str(Path(args.state_out).relative_to(ROOT)),
        "state_sha256": hashlib.sha256(Path(state_path).read_bytes()).hexdigest(),
        "config": {"n_slots": int(args.slots), "rank": int(args.rank),
                   "head_rank": int(args.head_rank), "epochs": int(args.epochs),
                   "epochs_run": len(history), "lr": float(args.lr),
                   "stopped_early_time_cap": bool(stopped)},
        "carry_eval": carry_eval,
        "carry_fast_vs_full_max_abs_logit_diff": fast_diff,
        "natural_eval": natural_eval,
        "natural_n": len(natural),
        "natural_places": places,
        "natural_examples": [
            {"book": t["book"], "sentence": t["sentence"], "gold": t["gold"],
             "candidates": t["candidates"]} for t in natural[:5]
        ],
        "history": history,
        "notes": [
            "Real 16k CortexLMv2 (33.69M) frozen; only gated memory bank + low-rank readout trained.",
            "Part A: synthetic >256 key-value carry with real Gutenberg filler; unseen books/names/objects/template; answer-token pool shared across splits.",
            "Part B: held-out natural-text early-fact tasks from 6 unseen books; early real sentence A contains one shared-pool place word, 250-token real filler puts A outside last-256, query asks for the earlier place.",
            "lm_truncated sees last 256 tokens of full stream (no A); lm_note sees early sentence + query; memory_state sees chunks [A,B,C] with learned state.",
            "Answer-token vocabulary is shared/trained (low-rank vocab readout cannot generalize to unseen output tokens); generic query template; not a general semantic/QA claim.",
        ],
    }
    Path(args.out).write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[real] wrote {args.out} state={state_path} params={params} elapsed={res['elapsed_seconds']}s", flush=True)
    print(f"[real] carry test={carry_eval['test']} fastdiff={fast_diff}", flush=True)
    for name, m in natural_eval.items():
        print(f"[real] natural {name:13s} top1={m['top1']:.4f} by_book={m['by_book']}", flush=True)


if __name__ == "__main__":
    main()
