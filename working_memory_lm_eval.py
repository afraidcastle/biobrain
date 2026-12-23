"""working_memory_lm_eval.py — LM-level working-memory readout benchmark.

Evaluates the actual base 16k cortex (no LoRA, no weight updates) on the hard
readout test suite (unseen books/vocab/templates, lures, paraphrases, multiword
candidates).  Compares:
  - lm_no_note : candidate mean logprob from query prompt without evidence
  - lm_note    : candidate mean logprob from Memory-note + query prompt
  - pointer    : learned copy/pointer head (feature readout)
  - hybrid     : z-scored combination of LM note scores and pointer scores,
                 alpha tuned on the hard val split (alpha=1 => pointer only)

This is multiple-choice readout with supplied evidence (not open-ended
generation), and no weights change, so retention is unchanged by construction.
"""
from __future__ import annotations

import argparse
import json
import math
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
from working_memory import make_memory_prompt
from copy_pointer_head import (
    combine_candidate_scores,
    load_pointer_head,
    predict_with_head,
)

CKPT = ROOT / "runs/abl_16k_fullkv_gelu_full/best.pt"
TOK_PATH = ROOT / "corpus_v2/bpe_16k.json"
TASKS_PATH = ROOT / "working_memory_hard_tasks.jsonl"
HEAD_PATH = ROOT / "runs/metal_16k/copy_pointer_head.pt"
OUT_PATH = ROOT / "working_memory_lm_results.json"


def load_split(split):
    rows = []
    for line in Path(TASKS_PATH).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        t = json.loads(line)
        if t.get("split") == split:
            rows.append(t)
    return rows


@torch.inference_mode()
def lm_candidate_scores(model, tok, prompt, candidates, dev, bf16=True):
    """Mean log-probability of each candidate phrase after ``prompt``."""
    pids = tok.encode(prompt, add_special_tokens=False).ids
    if not pids:
        pids = [0]
    with torch.inference_mode():
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16,
                            enabled=bool(bf16 and dev.type == "cuda")):
            _, logits = model.hidden_logits(pids)
        last_lp = F.log_softmax(logits[-1].float(), dim=-1).cpu()
    scores = []
    for cand in candidates:
        cids = tok.encode(" " + cand, add_special_tokens=False).ids
        if not cids:
            scores.append(-20.0)
            continue
        lps = [float(last_lp[int(cids[0])])]
        cur = list(pids)
        for j, tid in enumerate(cids):
            if j == 0:
                cur.append(int(tid))
                continue
            with torch.inference_mode():
                with torch.autocast(device_type=dev.type, dtype=torch.bfloat16,
                                    enabled=bool(bf16 and dev.type == "cuda")):
                    _, lg = model.hidden_logits(cur)
                lp = F.log_softmax(lg[-1].float(), dim=-1).cpu()
            lps.append(float(lp[int(tid)]))
            cur.append(int(tid))
        scores.append(sum(lps) / len(lps))
    return [float(s) for s in scores], len(pids)


def summarize(rows):
    n = len(rows)
    out = {"n": n, "top1": round(sum(r["correct"] for r in rows) / max(n, 1), 4)}
    out["by_kind"] = {}
    for k in sorted({r["kind"] for r in rows}):
        rs = [r for r in rows if r["kind"] == k]
        out["by_kind"][k] = {"n": len(rs),
                             "top1": round(sum(r["correct"] for r in rs) / max(len(rs), 1), 4)}
    return out


def evaluate_split(model, tok, head, mean, std, tasks, dev, alpha=1.0):
    rows = {"lm_no_note": [], "lm_note": [], "pointer": [], "hybrid": []}
    t0 = time.time()
    for i, t in enumerate(tasks):
        note_prompt = make_memory_prompt(t["note"], t["query"], "D")
        no_prompt = make_memory_prompt("", t["query"], "D")
        lm_note, _ = lm_candidate_scores(model, tok, note_prompt, t["candidates"], dev)
        lm_no, _ = lm_candidate_scores(model, tok, no_prompt, t["candidates"], dev)
        pidx, pscores, _ = predict_with_head(
            head, mean, std, t["query"], t["note"], t["candidates"])
        hyb = combine_candidate_scores(pscores, lm_scores=lm_note, alpha=alpha)
        ans = int(t["answer"])
        for name, scores in (("lm_no_note", lm_no), ("lm_note", lm_note),
                             ("pointer", pscores), ("hybrid", hyb)):
            pred = int(max(range(len(scores)), key=lambda j: scores[j]))
            rows[name].append({"id": t["id"], "kind": t["kind"],
                               "correct": int(pred == ans)})
        if (i + 1) % 25 == 0 or i + 1 == len(tasks):
            print(f"[lm] scored {i+1}/{len(tasks)} elapsed={time.time()-t0:.1f}s", flush=True)
    return {k: summarize(v) for k, v in rows.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(OUT_PATH))
    ap.add_argument("--max-tasks", type=int, default=0)
    ap.add_argument("--no-kv", action="store_true")  # unused placeholder
    args = ap.parse_args()
    t0 = time.time()
    tok = Tokenizer.from_file(str(TOK_PATH))
    val = load_split("val")
    test = load_split("test")
    if args.max_tasks:
        val = val[:int(args.max_tasks)]
        test = test[:int(args.max_tasks)]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ck = load_checkpoint(str(CKPT), device=dev)
    for k in ("optimizer", "eval", "config"):
        ck.pop(k, None)
    model.eval()
    head, mean, std, hmeta = load_pointer_head(HEAD_PATH)
    print(f"[lm] val={len(val)} test={len(test)} device={dev}", flush=True)

    # Tune hybrid alpha on val (pointer=1, LM=0).
    alphas = [0.0, 0.25, 0.5, 0.75, 1.0]
    val_grid = {}
    for a in alphas:
        ev = evaluate_split(model, tok, head, mean, std, val, dev, alpha=a)
        val_grid[str(a)] = {m: ev[m]["top1"] for m in ev}
        print(f"[lm] val alpha={a} " + " ".join(f"{m}={ev[m]['top1']:.4f}" for m in ev),
              flush=True)
    best_alpha = max(alphas, key=lambda a: (
        val_grid[str(a)]["hybrid"],
        val_grid[str(a)]["pointer"],
        a))
    print(f"[lm] best alpha (val) = {best_alpha}", flush=True)
    test_eval = evaluate_split(model, tok, head, mean, std, test, dev, alpha=best_alpha)

    res = {
        "schema": "working_memory_lm_eval_v1",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "elapsed_seconds": round(time.time() - t0, 2),
        "device": str(dev),
        "checkpoint": str(CKPT.relative_to(ROOT)),
        "checkpoint_sha256": __import__("hashlib").sha256(CKPT.read_bytes()).hexdigest(),
        "pointer_head": str(HEAD_PATH.relative_to(ROOT)),
        "pointer_head_sha256": __import__("hashlib").sha256(HEAD_PATH.read_bytes()).hexdigest(),
        "split_counts": {"val": len(val), "test": len(test)},
        "hybrid_alpha_grid_val": val_grid,
        "best_alpha": float(best_alpha),
        "test": test_eval,
        "notes": [
            "Hard readout tasks (supplied evidence; unseen books/vocab/templates; lures/paraphrase/phrases).",
            "Candidate mean log-probability scoring of the base 16k cortex; not open-ended generation.",
            "No model weights were trained or changed in this evaluation; retention is unchanged by construction.",
            "Hybrid alpha was tuned on val only; test uses the selected alpha.",
        ],
    }
    Path(args.out).write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[lm] wrote {args.out} elapsed={res['elapsed_seconds']}s")
    for name in ("lm_no_note", "lm_note", "pointer", "hybrid"):
        m = test_eval[name]
        print(f"  {name:12s} top1={m['top1']:.4f} kinds={json.dumps({k:v['top1'] for k,v in m['by_kind'].items()})}")


if __name__ == "__main__":
    main()
