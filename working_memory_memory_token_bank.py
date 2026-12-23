"""working_memory_memory_token_bank.py — true memory-token bank on real 16k cortex.

Writes K=8 memory vectors from chunk A and prepends them as embeddings to the
query chunk so the frozen 16k CortexLMv2's self-attention reads them directly
(no low-rank vocab readout).  Evaluated on:
  - synthetic >256 early-fact carry tasks (held-out books/names/objects/template)
  - held-out natural-text early-fact tasks (real early sentence + real 250-token
    filler; query asks for the earlier place)

Baselines on the actual 16k LM:
  carry: query-only / prior no-state truncated baseline
  natural: last-256 truncated; external-note prompt; prior learned-state readout
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent
import sys
sys.path.insert(0, str(ROOT))

from train_cortex import load_checkpoint
from memory_tokens import (
    MemoryTokenBank,
    load_memory_token_bank,
    query_decision_logits,
    save_memory_token_bank,
)
from working_memory_real_cortex import (
    BOOKS_TEST,
    BOOKS_TRAIN,
    BOOKS_VAL,
    CKPT,
    PLACE_POOL,
    TOK_PATH,
    build_carry_tasks,
    build_natural_tasks,
    single_token_words,
)
from working_memory_lm_eval import lm_candidate_scores

OUT_PATH = ROOT / "working_memory_memory_token_16k_results.json"
BANK_PATH = ROOT / "runs/metal_16k/memory_token_bank_16k.pt"
REAL_PRIOR_PATH = ROOT / "working_memory_real_cortex_results.json"


def make_batch(tasks, dev, tok_emb=None, with_a_emb=True):
    B = len(tasks)
    maxA = max(len(t["a_ids"]) for t in tasks)
    maxC = max(len(t["c_ids"]) for t in tasks)
    A = torch.zeros(B, maxA, 0)
    M = torch.zeros(B, maxA, dtype=torch.bool, device=dev)
    C = torch.zeros(B, maxC, dtype=torch.long, device=dev)
    lens = torch.zeros(B, dtype=torch.long, device=dev)
    cands = torch.zeros(B, 4, dtype=torch.long, device=dev)
    ans = torch.zeros(B, dtype=torch.long, device=dev)
    for i, t in enumerate(tasks):
        if with_a_emb and tok_emb is not None:
            ae = tok_emb(torch.tensor(t["a_ids"], dtype=torch.long, device=dev)).detach()
            A[i, :ae.shape[0]] = ae
            M[i, :ae.shape[0]] = True
        c = t["c_ids"]
        C[i, :len(c)] = torch.tensor(c, dtype=torch.long, device=dev)
        lens[i] = len(c)
        cands[i] = torch.tensor(t["cand_tokens"], dtype=torch.long, device=dev)
        ans[i] = int(t["answer"])
    A = A.to(dev).to(next(tok_emb.parameters()).dtype) if with_a_emb and tok_emb is not None else None
    return A, M, C, lens, cands, ans


def pad_a_embs(tasks, tok_emb, dev):
    B = len(tasks)
    maxA = max(len(t["a_ids"]) for t in tasks)
    d = tok_emb.embedding_dim
    A = torch.zeros(B, maxA, d, device=dev)
    M = torch.zeros(B, maxA, dtype=torch.bool, device=dev)
    C = torch.zeros(B, max(len(t["c_ids"]) for t in tasks), dtype=torch.long, device=dev)
    lens = torch.zeros(B, dtype=torch.long, device=dev)
    cands = torch.zeros(B, 4, dtype=torch.long, device=dev)
    ans = torch.zeros(B, dtype=torch.long, device=dev)
    for i, t in enumerate(tasks):
        ae = tok_emb(torch.tensor(t["a_ids"], dtype=torch.long, device=dev)).detach()
        A[i, :ae.shape[0]] = ae
        M[i, :ae.shape[0]] = True
        c = t["c_ids"]
        C[i, :len(c)] = torch.tensor(c, dtype=torch.long, device=dev)
        lens[i] = len(c)
        cands[i] = torch.tensor(t["cand_tokens"], dtype=torch.long, device=dev)
        ans[i] = int(t["answer"])
    return A, M, C, lens, cands, ans


@torch.no_grad()
def eval_carry_bank(bank, model, tasks, dev, batch_size=32):
    bank.eval()
    tok_emb = model.tok_emb
    ok = 0
    for i in range(0, len(tasks), batch_size):
        ts = tasks[i:i + batch_size]
        A, M, C, lens, cands, ans = pad_a_embs(ts, tok_emb, dev)
        mem = bank.write(A, mask=M)
        dec = query_decision_logits(model, C, lens.tolist(), mem)
        cl = dec.gather(1, cands)
        ok += int((cl.argmax(1) == ans).sum())
    return round(ok / max(len(tasks), 1), 4)


@torch.no_grad()
def baseline_query_only(model, tasks, dev):
    ok = 0
    for t in tasks:
        c = t["c_ids"]
        h, logits = model.hidden_logits(c)
        last = logits[-1]
        sc = [float(last[i]) for i in t["cand_tokens"]]
        ok += int(int(max(range(4), key=lambda j: sc[j])) == int(t["answer"]))
    return round(ok / max(len(tasks), 1), 4)


@torch.no_grad()
def eval_natural_bank(bank, model, tok, tasks, dev, batch_size=16):
    bank.eval()
    tok_emb = model.tok_emb
    rows = {"lm_truncated": [], "lm_note": [], "memory_tokens": []}
    ctx = int(model.cfg.get("ctx", 256))
    # LM baselines
    for t in tasks:
        full = t["a_ids"] + t["b_ids"] + t["c_ids"]
        tail = torch.tensor(full[-ctx:], dtype=torch.long, device=dev)
        _, logits = model.hidden_logits(tail.tolist())
        last = logits[-1]
        sc_tr = [float(last[i]) for i in t["cand_tokens"]]
        prompt = f"Earlier passage: {t['sentence']}\n{t['query']}"
        sc_note, _ = lm_candidate_scores(model, tok, prompt, t["candidates"], dev)
        ans = int(t["answer"])
        rows["lm_truncated"].append(int(max(range(4), key=lambda j: sc_tr[j])) == ans)
        rows["lm_note"].append(int(max(range(4), key=lambda j: sc_note[j])) == ans)
    # memory tokens
    for i in range(0, len(tasks), batch_size):
        ts = tasks[i:i + batch_size]
        A, M, C, lens, cands, ans = pad_a_embs(ts, tok_emb, dev)
        mem = bank.write(A, mask=M)
        dec = query_decision_logits(model, C, lens.tolist(), mem)
        cl = dec.gather(1, cands)
        pred = cl.argmax(1)
        rows["memory_tokens"].extend([int((pred[k] == ans[k])) for k in range(len(ts))])
    out = {}
    for name, rs in rows.items():
        by_book = {}
        for b in sorted({t["book"] for t in tasks}):
            rb = [r for r, t in zip(rs, tasks) if t["book"] == b]
            by_book[str(b)] = {"n": len(rb),
                               "top1": round(sum(rb) / max(len(rb), 1), 4)}
        out[name] = {"n": len(rs), "top1": round(sum(rs) / max(len(rs), 1), 4),
                     "by_book": by_book}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--per-book", type=int, default=28)
    ap.add_argument("--natural-per-book", type=int, default=10)
    ap.add_argument("--natural-train-per-book", type=int, default=0)
    ap.add_argument("--n-tokens", type=int, default=8)
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=0.005)
    ap.add_argument("--time-cap", type=float, default=150.0)
    ap.add_argument("--out", default=str(OUT_PATH))
    ap.add_argument("--bank-out", default=str(BANK_PATH))
    args = ap.parse_args()
    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(20261223)
    random.seed(20261223)
    tok = Tokenizer.from_file(str(TOK_PATH))
    places = single_token_words(tok, PLACE_POOL)
    model, ck = load_checkpoint(str(CKPT), device=dev)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    bank = MemoryTokenBank(int(ck["config"]["d_model"]), n_tokens=int(args.n_tokens),
                           rank=int(args.rank)).to(dev)
    print(f"[mtb] 16k base={sum(p.numel() for p in model.parameters())} "
          f"bank_params={bank.num_params()} K={args.n_tokens}", flush=True)

    carry_train = build_carry_tasks(tok, places, "train", int(args.per_book))
    carry_val = build_carry_tasks(tok, places, "val", max(8, int(args.per_book) // 2))
    carry_test = build_carry_tasks(tok, places, "test", int(args.per_book))
    natural_train = []
    if int(args.natural_train_per_book) > 0:
        natural_train = build_natural_tasks(tok, places, BOOKS_TRAIN,
                                            int(args.natural_train_per_book))
    natural = build_natural_tasks(tok, places, BOOKS_TEST, int(args.natural_per_book))
    train_tasks = list(carry_train) + list(natural_train)
    print(f"[mtb] carry train={len(carry_train)} natural_train={len(natural_train)} "
          f"val={len(carry_val)} carry_test={len(carry_test)} natural_test={len(natural)}",
          flush=True)

    # Precompute padded A embeddings and query batches for training.
    batches = []
    rng = random.Random(20261223)
    for i in range(0, len(train_tasks), int(args.batch)):
        batches.append(pad_a_embs(train_tasks[i:i + int(args.batch)], model.tok_emb, dev))

    opt = torch.optim.AdamW(bank.parameters(), lr=float(args.lr))
    history = []
    stopped = False
    for epoch in range(1, int(args.epochs) + 1):
        bank.train()
        ep_loss = 0.0
        nsteps = 0
        order = list(range(len(batches)))
        rng.shuffle(order)
        for bi in order:
            A, M, C, lens, cands, ans = batches[bi]
            opt.zero_grad(set_to_none=True)
            mem = bank.write(A, mask=M)
            dec = query_decision_logits(model, C, lens.tolist(), mem)
            cl = dec.gather(1, cands)
            loss = F.cross_entropy(cl, ans)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(bank.parameters(), 1.0)
            opt.step()
            ep_loss += float(loss.detach())
            nsteps += 1
        if epoch == 1 or epoch % 10 == 0 or epoch == int(args.epochs):
            va = eval_carry_bank(bank, model, carry_val, dev)
            te = eval_carry_bank(bank, model, carry_test, dev)
            rec = {"epoch": epoch, "train_loss": round(ep_loss / max(nsteps, 1), 4),
                   "val_top1": va, "test_top1": te,
                   "elapsed": round(time.time() - t0, 1)}
            history.append(rec)
            print(f"[mtb] {rec}", flush=True)
        if time.time() - t0 > float(args.time_cap):
            stopped = True
            print("[mtb] time cap hit", flush=True)
            break

    bank_path = save_memory_token_bank(args.bank_out, bank, meta={
        "cortex": str(CKPT.relative_to(ROOT)), "params": int(bank.num_params()),
        "n_tokens": int(args.n_tokens), "rank": int(args.rank),
        "epochs_run": len(history),
    })
    bank2, meta = load_memory_token_bank(bank_path, device=dev)
    base_query = baseline_query_only(model, carry_test, dev)
    carry_eval = {"train": eval_carry_bank(bank2, model, carry_train, dev),
                  "val": eval_carry_bank(bank2, model, carry_val, dev),
                  "test": eval_carry_bank(bank2, model, carry_test, dev),
                  "baseline_query_only_test": base_query}
    natural_eval = eval_natural_bank(bank2, model, tok, natural, dev)
    prior = None
    if REAL_PRIOR_PATH.exists():
        try:
            p = json.loads(REAL_PRIOR_PATH.read_text())
            prior = {"state_params": p.get("state_params"),
                     "carry_eval": p.get("carry_eval"),
                     "natural_eval": {k: v.get("top1") for k, v in (p.get("natural_eval") or {}).items()}}
        except Exception:
            prior = None
    res = {
        "schema": "working_memory_memory_token_bank_16k_v1",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "elapsed_seconds": round(time.time() - t0, 2),
        "device": str(dev),
        "cortex_checkpoint": str(CKPT.relative_to(ROOT)),
        "cortex_params": int(sum(p.numel() for p in model.parameters())),
        "bank_params": int(bank2.num_params()),
        "bank_path": (str(Path(args.bank_out).relative_to(ROOT))
                      if Path(args.bank_out).is_absolute()
                      and Path(args.bank_out).is_relative_to(ROOT)
                      else str(args.bank_out)),
        "bank_sha256": hashlib.sha256(Path(bank_path).read_bytes()).hexdigest(),
        "config": {"n_tokens": int(args.n_tokens), "rank": int(args.rank),
                   "epochs": int(args.epochs), "epochs_run": len(history),
                   "batch": int(args.batch), "lr": float(args.lr),
                   "carry_train_per_book": int(args.per_book),
                   "natural_train_per_book": int(args.natural_train_per_book),
                   "natural_train_n": len(natural_train),
                   "stopped_early_time_cap": bool(stopped)},
        "carry_eval": carry_eval,
        "natural_eval": natural_eval,
        "natural_n": len(natural),
        "prior_state_readout": prior,
        "history": history,
        "notes": [
            "True memory-token bank: K=8 learned vectors written from chunk A are prepended as embeddings to query chunk C so frozen 16k self-attention reads them.",
            "No vocabulary readout head; frozen 16k tied output head produces candidate logits.",
            "Chunk B filler is not run through the bank path; it exists so last-256 truncated baseline cannot see A (stream >256).",
            "Carry and natural tasks share the trained answer-place vocabulary across splits; natural filler is filtered to remove candidate tokens.",
            "Compare against prior low-rank-state readout result in prior_state_readout and natural baselines.",
        ],
    }
    Path(args.out).write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[mtb] wrote {args.out} bank={bank_path} params={res['bank_params']} "
          f"elapsed={res['elapsed_seconds']}s", flush=True)
    print(f"[mtb] carry={carry_eval}", flush=True)
    for k, v in natural_eval.items():
        print(f"[mtb] natural {k:13s} top1={v['top1']:.4f} by_book={v['by_book']}", flush=True)


if __name__ == "__main__":
    main()
