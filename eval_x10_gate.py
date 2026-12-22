"""eval_x10_gate.py — pre-registered x10 gate-v2 calibration (length-conditioned).

Pools (configs/x10_eval_splits.json, frozen before calibration):
  * positives: 20 unique sentence prefixes per store doc (40 docs = 800), from
    the stored 7,968-token prefix (stream bin or read-only token cache).
  * negatives: 4 calibration val books x 150 unique normalized sentence
    prefixes = 600, hash-split 75/75 per book -> 300 calib / 300 holdout.
  * independent FPR: 9 untouched eval-val books x --independent-per-book
    prompts (default 40 = 360), never used for threshold selection.
  * fixed-64 stress: 40 stored-prefix positives + 40 unseen-book negatives,
    all prompts encoding to exactly 64 tokens.
  * policy: prompt-length-conditioned thresholds (bins <8, 8-16, 16-32,
    32-64, 64+); each bin uses the tie-safe negative quantile at the selected
    budget on calib negatives in that bin (nextafter, full precision); bins
    with no calib negatives fall back to the global threshold.  Active gates
    and chat wiring are not modified.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from cortex_v2 import OwnCortex, OwnBrain, _atomic_write_json
from live import EpisodicMemory, store_content_sha256
from scale_memory_x10 import load_token_cache, TOKENS_PER_BOOK
from gate_v2 import (negative_quantile_threshold, select_budget, make_gate_artifact,
                     LEN_BINS, length_bin)
from provenance import file_sha256, store_block, build_provenance

SPLITS = ROOT / "configs/x10_eval_splits.json"
STORE = ROOT / "cortex_v2/episodic_memory_16k_x10_compressed.pt"
OUT = ROOT / "cortex_v2/memory_gate_16k_x10_compressed_v2.json"
WORD_RE = re.compile(r"[A-Za-z][A-Za-z'-]*")
# Pre-registered conservative per-length-bin false-use budgets (bin policy):
# short prompts have a higher base fire rate, so they use a stricter budget.
BIN_BUDGETS = {"<8": 0.15, "8-16": 0.20, "16-32": 0.25, "32-64": 0.25, "64+": 0.25}


def _norm(s):
    return re.sub(r"\s+", " ", s).strip().lower()


def sentence_prefixes(text, n, seed, max_words=32):
    sents = [re.sub(r"\s+", " ", s).strip()
             for s in re.split(r"(?<=[.!?])\s+", text.replace("\n", " "))]
    sents = [s for s in sents if 6 <= len(WORD_RE.findall(s)) <= max_words
             and len(s) <= 260
             and not any(x in s.lower() for x in ("project gutenberg", "contents", "chapter "))]
    rng = random.Random(int(seed))
    rng.shuffle(sents)
    out, seen = [], set()
    for s in sents:
        ms = [m for m in WORD_RE.finditer(s) if m.start() > 8]
        if not ms:
            continue
        p = s[:ms[rng.randrange(len(ms))].start()].strip()
        k = _norm(p)
        if len(WORD_RE.findall(p)) < 4 or k in seen:
            continue
        seen.add(k)
        out.append(p)
        if len(out) >= int(n):
            break
    return out


def _doc_text(info):
    bid = str(info.get("id") or "").replace("pg", "")
    p = ROOT / "corpus_v2/stream" / f"pg{bid}.txt"
    if p.exists():
        return p.read_text(encoding="utf-8", errors="ignore")
    rp = ROOT / "data/gutenberg_raw" / f"pg{bid}.txt"
    if rp.exists():
        from corpus_v2 import clean_book
        t, _ti, _ma = clean_book(rp.read_text(encoding="utf-8", errors="ignore"))
        return t
    return str(info.get("text") or "")


def _stored_text(info, tok, vocab):
    bid = str(info.get("id") or "").replace("pg", "")
    p = ROOT / "corpus_v2/v2_16k/stream" / f"pg{bid}.bin"
    if p.exists():
        arr = np.memmap(p, dtype=np.uint16, mode="r")
        return tok.decode([int(x) for x in np.array(arr[:min(TOKENS_PER_BOOK, len(arr))])])
    cache = ROOT / "corpus_v2/memory_x10_tokens" / f"pg{bid}.npy"
    arr = load_token_cache(cache, vocab_size=vocab, migrate=False)
    if arr is not None:
        return tok.decode([int(x) for x in arr[:TOKENS_PER_BOOK]])
    return _doc_text(info)[:30000]


def _auc(pos, neg):
    pos = np.asarray(pos, dtype=float); neg = np.asarray(neg, dtype=float)
    if pos.size == 0 or neg.size == 0:
        return None
    allv = np.concatenate([pos, neg]); order = np.argsort(allv, kind="mergesort")
    ranks = np.empty(len(allv), dtype=float); ranks[order] = np.arange(1, len(allv) + 1)
    vals, inv, counts = np.unique(allv, return_inverse=True, return_counts=True)
    for i, c in enumerate(counts):
        if c > 1:
            ranks[inv == i] = ranks[inv == i].mean()
    rp = ranks[:pos.size].sum()
    return float((rp - pos.size * (pos.size + 1) / 2.0) / (pos.size * neg.size))


def _rates(scores, lens, threshold_fn):
    pred = np.asarray([float(s) >= float(threshold_fn(l)) for s, l in zip(scores, lens)], dtype=bool)
    return float(pred.mean()) if pred.size else 0.0, pred


def _bin_rates(scores, lens, threshold_fn):
    out = {}
    for name in LEN_BINS:
        vals = [(s, l) for s, l in zip(scores, lens) if length_bin(l) == name]
        if vals:
            rate, _ = _rates([s for s, _ in vals], [l for _, l in vals], threshold_fn)
            out[name] = {"n": len(vals), "rate": round(rate, 4)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feature", default="margin38")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--max-pos-per-doc", type=int, default=20)
    ap.add_argument("--max-neg-per-book", type=int, default=150)
    ap.add_argument("--independent-per-book", type=int, default=40)
    ap.add_argument("--stress64-per-class", type=int, default=40)
    ap.add_argument("--seed", type=int, default=20261225)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    t0 = time.time()
    cfg = json.loads(SPLITS.read_text(encoding="utf-8"))
    mem = EpisodicMemory.load(STORE, "cpu")
    digest = store_content_sha256(mem)
    if cfg["store"].get("content_sha256") and cfg["store"]["content_sha256"] != digest:
        raise RuntimeError(f"split store digest mismatch: {cfg['store']['content_sha256']} != {digest}")
    docs = dict(mem.meta.get("docs") or {})
    if len(docs) != 40:
        raise RuntimeError(f"expected 40 store docs, got {len(docs)}")
    meta = json.loads((ROOT / "corpus_v2/meta.json").read_text(encoding="utf-8"))
    val_ids = set(int(x) for x in meta.get("val_ids", []))
    store_bids = set(str(info.get("id")) for info in docs.values())
    unseen = set(str(x) for x in cfg["unseen_eval_books"])
    cal = set(str(x) for x in cfg["gate_cal_neg_books"])
    assert not (store_bids & unseen), "store/unseen overlap"
    assert not (store_bids & cal), "store/cal overlap"
    assert unseen <= {str(x) for x in val_ids} and cal <= {str(x) for x in val_ids}
    assert not (store_bids & {str(x) for x in val_ids}), "store/val overlap"
    print(f"[gate_v2] assertions ok; digest={digest[:12]} docs=40", flush=True)

    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(ROOT / "corpus_v2/bpe_16k.json"))
    cortex = OwnCortex(ROOT / "runs/abl_16k_fullkv_gelu_full/best.pt", device=args.device)
    brain = OwnBrain(cortex, memory_path=None, gate_threshold=None, gate_feature=args.feature)
    mem.keys = mem.keys.to(cortex.device); mem.vals = mem.vals.to(cortex.device)
    mem.surprises = mem.surprises.to(cortex.device); mem.doc_ids = mem.doc_ids.to(cortex.device)
    mem.device = cortex.device
    brain.memory = mem

    pos_by_book = {}
    for did in sorted(docs, key=lambda x: int(x)):
        info = docs[did]
        bid = str(info.get("id"))
        prompts = sentence_prefixes(_stored_text(info, tok, int(cortex.V)),
                                    args.max_pos_per_doc, args.seed + int(did))
        if len(prompts) < args.max_pos_per_doc:
            raise RuntimeError(f"positive doc {did} yielded only {len(prompts)} prompts")
        pos_by_book[bid] = prompts
    neg_cal_by_book, neg_hold_by_book = {}, {}
    from corpus_v2 import clean_book
    for bid in cfg["gate_cal_neg_books"]:
        raw = ROOT / "data/gutenberg_raw" / f"pg{bid}.txt"
        txt, _ti, _ma = clean_book(raw.read_text(encoding="utf-8", errors="ignore"))
        prompts = sentence_prefixes(txt, args.max_neg_per_book, args.seed + 1000 + int(bid))
        if len(prompts) < args.max_neg_per_book:
            raise RuntimeError(f"negative book {bid} yielded only {len(prompts)} prompts")
        keyed = sorted(((hashlib.sha256(_norm(p).encode()).hexdigest(), p) for p in prompts), key=lambda x: x[0])
        half = args.max_neg_per_book // 2
        neg_cal_by_book[bid] = [p for _, p in keyed[:half]]
        neg_hold_by_book[bid] = [p for _, p in keyed[half:half * 2]]
    ind_by_book = {}
    for bid in cfg["unseen_eval_books"]:
        raw = ROOT / "data/gutenberg_raw" / f"pg{bid}.txt"
        txt, _ti, _ma = clean_book(raw.read_text(encoding="utf-8", errors="ignore"))
        prompts = sentence_prefixes(txt, args.independent_per_book, args.seed + 5000 + int(bid))
        if len(prompts) < args.independent_per_book:
            raise RuntimeError(f"independent book {bid} yielded only {len(prompts)} prompts")
        ind_by_book[bid] = prompts
    print(f"[gate_v2] pools pos={sum(len(v) for v in pos_by_book.values())} "
          f"neg_cal={sum(len(v) for v in neg_cal_by_book.values())} "
          f"neg_hold={sum(len(v) for v in neg_hold_by_book.values())} "
          f"ind={sum(len(v) for v in ind_by_book.values())}", flush=True)

    @torch.inference_mode()
    def score_prompt(text):
        ids = cortex.encode(text)[:64] or [0]
        h, _ = cortex.hidden_logits(ids)
        return float(brain.memory_gate_value(h, max_positions=64, feature=args.feature)), len(ids)

    def score_pool(by_book):
        out = {}
        for b, ps in by_book.items():
            vals = [score_prompt(p) for p in ps]
            out[b] = {"scores": [v[0] for v in vals], "lens": [v[1] for v in vals], "prompts": ps}
        return out

    pos_scored = score_pool(pos_by_book)
    neg_cal_scored = score_pool(neg_cal_by_book)
    neg_hold_scored = score_pool(neg_hold_by_book)
    ind_scored = score_pool(ind_by_book)
    # fixed-64 stress prompts: stored prefixes and unseen texts all >=64 tokens
    stress_pos = []
    for did in sorted(docs, key=lambda x: int(x))[:args.stress64_per_class]:
        txt = _stored_text(docs[did], tok, int(cortex.V))
        ids = cortex.encode(txt)
        if len(ids) >= 64:
            stress_pos.append(txt)
    stress_neg = []
    for bid in cfg["unseen_eval_books"]:
        raw = ROOT / "data/gutenberg_raw" / f"pg{bid}.txt"
        txt, _ti, _ma = clean_book(raw.read_text(encoding="utf-8", errors="ignore"))
        for off in (1500, 4500, 8000, 12000, 16000, 22000):
            chunk = re.sub(r"\s+", " ", txt[off:off + 600]).strip()
            if len(chunk) >= 80 and len(cortex.encode(chunk)) >= 64:
                stress_neg.append(chunk)
            if len(stress_neg) >= args.stress64_per_class:
                break
        if len(stress_neg) >= args.stress64_per_class:
            break
    stress_pos = stress_pos[:args.stress64_per_class]

    def flat(scored):
        return ([s for v in scored.values() for s in v["scores"]],
                [l for v in scored.values() for l in v["lens"]])

    pos_scores, pos_lens = flat(pos_scored)
    neg_cal_scores, neg_cal_lens = flat(neg_cal_scored)
    neg_hold_scores, neg_hold_lens = flat(neg_hold_scored)
    ind_scores, ind_lens = flat(ind_scored)

    sel = select_budget(
        neg_cal_scores, pos_scores,
        budgets=tuple(cfg.get("calibration", {}).get("budget_selection_order", (0.25, 0.30, 0.40, 0.15, 0.10))),
        min_tpr=0.62, min_book_floor=0.10, max_book_fpr=0.45,
        pos_by_book={b: v["scores"] for b, v in pos_scored.items()},
        neg_by_book={b: v["scores"] for b, v in neg_cal_scored.items()})
    selected = sel["selected"]
    print(f"[gate_v2] selected={None if selected is None else selected['budget']} "
          f"elapsed={time.time()-t0:.1f}s", flush=True)
    candidates = []
    for row in sel["candidates"]:
        c = dict(row); c.pop("per_doc", None); candidates.append(c)

    out = {
        "report": "x10_gate_v2_calibration_length_conditioned",
        "feature": args.feature,
        "budget_selection": {"rule": "fixed order on calib only; length-conditioned thresholds at selected budget",
                             "candidates": candidates, "selected": selected},
        "pos": {"n": len(pos_scores), "per_book": {b: len(v["scores"]) for b, v in pos_scored.items()},
                "lens": pos_lens, "book_ids": sorted(pos_scored)},
        "neg_calib": {"n": len(neg_cal_scores), "per_book": {b: len(v["scores"]) for b, v in neg_cal_scored.items()}},
        "neg_holdout": {"n": len(neg_hold_scores), "per_book": {b: len(v["scores"]) for b, v in neg_hold_scored.items()}},
        "pools": {
            "pos_digest": hashlib.sha256(json.dumps(pos_by_book, sort_keys=True).encode()).hexdigest(),
            "neg_calib_digest": hashlib.sha256(json.dumps(neg_cal_by_book, sort_keys=True).encode()).hexdigest(),
            "neg_holdout_digest": hashlib.sha256(json.dumps(neg_hold_by_book, sort_keys=True).encode()).hexdigest(),
            "independent_digest": hashlib.sha256(json.dumps(ind_by_book, sort_keys=True).encode()).hexdigest(),
        },
        "elapsed_s": round(time.time() - t0, 1),
    }
    out["provenance"] = build_provenance(
        store=store_block(mem, STORE),
        gate={"path": args.out, "schema": "gate_v2", "feature": args.feature},
        tasks=None, splits={"path": str(SPLITS.relative_to(ROOT)), "sha256": file_sha256(SPLITS)},
        cortex={"checkpoint": str(cortex.checkpoint_path),
                "checkpoint_sha256": file_sha256(cortex.checkpoint_path),
                "lora_path": getattr(cortex, "lora_path", None),
                "lora_sha256": file_sha256(getattr(cortex, "lora_path", "") or ""),
                "lora_loaded": bool(getattr(cortex, "lora_loaded", False)),
                "tokenizer_sha256": file_sha256(cortex.tok_path)},
        pools={"n_pos": len(pos_scores), "n_neg_calib": len(neg_cal_scores),
               "n_neg_holdout": len(neg_hold_scores)},
        metrics={}, command="python3.13 eval_x10_gate.py " + " ".join(sys.argv[1:]))

    if selected is not None:
        budget = float(selected["budget"])
        global_thr = float(selected["threshold"])
        # Per-length-bin thresholds from calib negatives only.
        thresholds_by_len = {}
        for b in LEN_BINS:
            vals = [s for s, l in zip(neg_cal_scores, neg_cal_lens) if length_bin(l) == b]
            if len(vals) >= 4:
                q = negative_quantile_threshold(vals, BIN_BUDGETS[b])
                thresholds_by_len[b] = {
                    "threshold": float(q["threshold"]),
                    "n": len(vals), "m": int(q["m"]),
                    "budget": float(BIN_BUDGETS[b]),
                    "achieved_val_use_calib": float(q["achieved_val_use_calib"]),
                    "tie_count_at_threshold": int(q["tie_count_at_threshold"]),
                    "degenerate": bool(q["degenerate"]),
                    "source": "bin_quantile",
                }
            else:
                thresholds_by_len[b] = {
                    "threshold": global_thr, "n": len(vals), "m": 0,
                    "achieved_val_use_calib": 0.0, "tie_count_at_threshold": 0,
                    "degenerate": False, "source": "global_fallback",
                }
        for b in LEN_BINS:
            thresholds_by_len.setdefault(b, {"threshold": global_thr, "n": 0, "m": 0,
                                             "achieved_val_use_calib": 0.0,
                                             "tie_count_at_threshold": 0,
                                             "degenerate": False, "source": "global_fallback"})

        def thr_for_len(l):
            return float(thresholds_by_len[length_bin(l)]["threshold"])

        hold_fpr, _ = _rates(neg_hold_scores, neg_hold_lens, thr_for_len)
        calib_use, _ = _rates(neg_cal_scores, neg_cal_lens, thr_for_len)
        pos_rate, _ = _rates(pos_scores, pos_lens, thr_for_len)
        pos_floor = min(_rates(v["scores"], v["lens"], thr_for_len)[0] for v in pos_scored.values())
        ind_fpr, _ = _rates(ind_scores, ind_lens, thr_for_len)
        ind_book = {b: round(_rates(v["scores"], v["lens"], thr_for_len)[0], 4)
                    for b, v in ind_scored.items()}
        ind_bins = _bin_rates(ind_scores, ind_lens, thr_for_len)
        fpr_bins = _bin_rates(neg_hold_scores, neg_hold_lens, thr_for_len)
        tpr_bins = _bin_rates(pos_scores, pos_lens, thr_for_len)
        per_book_pos = {b: {"n": len(v["scores"]),
                            "tpr": round(_rates(v["scores"], v["lens"], thr_for_len)[0], 4)}
                        for b, v in pos_scored.items()}
        per_book_neg = {b: {"n": len(v["scores"]),
                            "fpr": round(_rates(v["scores"], v["lens"], thr_for_len)[0], 4)}
                        for b, v in neg_hold_scored.items()}
        stress_pos_scored = [score_prompt(p) for p in stress_pos]
        stress_neg_scored = [score_prompt(p) for p in stress_neg]
        sp_scores = [v[0] for v in stress_pos_scored]
        sp_lens = [v[1] for v in stress_pos_scored]
        sn_scores = [v[0] for v in stress_neg_scored]
        sn_lens = [v[1] for v in stress_neg_scored]
        stress_tpr = _rates(sp_scores, sp_lens, thr_for_len)[0] if sp_scores else None
        stress_fpr = _rates(sn_scores, sn_lens, thr_for_len)[0] if sn_scores else None
        stress = {"n_pos": len(sp_scores), "n_neg": len(sn_scores),
                  "tpr": None if stress_tpr is None else round(stress_tpr, 4),
                  "fpr": None if stress_fpr is None else round(stress_fpr, 4),
                  "token_len": {"min": min(sp_lens + sn_lens) if (sp_lens + sn_lens) else None,
                                "max": max(sp_lens + sn_lens) if (sp_lens + sn_lens) else None},
                  "threshold_65": round(thr_for_len(64), 6)}
        auc = _auc(pos_scores, neg_cal_scores + neg_hold_scores)
        max_bin_fpr = max((v["rate"] for v in fpr_bins.values()), default=0.0)
        criteria = {
            "holdout_fpr_point_le_0.28": bool(hold_fpr <= 0.28),
            "holdout_all_bins_le_budget_plus_0.10": bool(max_bin_fpr <= budget + 0.10),
            "independent_overall_fpr_le_0.30": bool(ind_fpr <= 0.30),
            "independent_lt8_fpr_le_0.35": bool(ind_bins.get("<8", {}).get("rate", 0.0) <= 0.35),
            "independent_per_book_fpr_max_le_0.50": bool(max(ind_book.values(), default=0.0) <= 0.50),
            "tpr_at_budget_ge_0.62": bool(pos_rate >= 0.62),
            "pos_book_floor_ge_0.10": bool(pos_floor >= 0.10),
            "auc_ge_0.72": bool(auc is not None and auc >= 0.72),
            "fixed64_n_ge_40_each": bool(len(sp_scores) >= 40 and len(sn_scores) >= 40),
            "fixed64_fpr_le_budget_plus_0.05": bool(stress_fpr is not None and stress_fpr <= budget + 0.05),
        }
        accepted = all(criteria.values())
        status = "validated" if accepted else "provisional"
        print(f"[gate_v2] len-cond hold_fpr={hold_fpr:.4f} ind_fpr={ind_fpr:.4f} "
              f"ind_<8={ind_bins.get('<8', {}).get('rate')} tpr={pos_rate:.4f} "
              f"stress_fpr={stress_fpr} accepted={accepted} elapsed={time.time()-t0:.1f}s", flush=True)
        art = make_gate_artifact(
            feature=args.feature, threshold=global_thr, comparison=">=",
            budget=budget, n_calib=len(neg_cal_scores), n_holdout=len(neg_hold_scores),
            m=int(selected["m"]), achieved_val_use_calib=float(calib_use),
            achieved_val_use_holdout=float(hold_fpr), tie_count_at_threshold=int(selected["tie_count_at_threshold"]),
            tpr_at_budget=float(pos_rate), store_content_sha256=digest, key_mode=mem.key_mode,
            sdr_k=int(mem.sdr_k), dim=int(mem.dim), vocab=int(cortex.V), n_rows=len(mem), n_docs=len(docs),
            cortex={"checkpoint": str(cortex.checkpoint_path), "lora_path": getattr(cortex, "lora_path", None),
                    "lora_loaded": bool(getattr(cortex, "lora_loaded", False))},
            pools=out["pools"], fpr_by_len_bin=fpr_bins, tpr_by_len_bin=tpr_bins,
            per_book={"pos": per_book_pos, "neg_holdout": per_book_neg},
            degenerate=bool(selected["degenerate"]), budget_status=status,
            threshold_dtype=selected.get("threshold_dtype", "float64"),
            window_policy="freeze_prompt_last_min64",
            threshold_display=round(global_thr, 6), thresholds_by_len=thresholds_by_len,
            threshold_policy="length_conditioned", bin_budgets=BIN_BUDGETS,
            auc=auc, pos_prompts_per_doc=args.max_pos_per_doc,
            neg_books=cfg["gate_cal_neg_books"], budget_selection_rule="calib-only fixed order",
            exact_policy="exact_thresh_default_off_in_eval",
            independent_fpr={"n": len(ind_scores), "overall_fpr": round(ind_fpr, 4),
                             "per_book": ind_book, "fpr_by_len_bin": ind_bins,
                             "books": list(cfg["unseen_eval_books"])},
            fixed64_stress=stress,
            acceptance={"criteria": criteria, "accepted": bool(accepted),
                        "budget_status": status},
            provenance=out["provenance"] if "provenance" in out else build_provenance(
                store=store_block(mem, STORE),
                gate={"path": args.out, "schema": "gate_v2", "feature": args.feature},
                tasks=None, splits={"path": str(SPLITS.relative_to(ROOT)), "sha256": file_sha256(SPLITS)},
                cortex={"checkpoint": str(cortex.checkpoint_path),
                        "checkpoint_sha256": file_sha256(cortex.checkpoint_path),
                        "lora_path": getattr(cortex, "lora_path", None),
                        "lora_sha256": file_sha256(getattr(cortex, "lora_path", "") or ""),
                        "lora_loaded": bool(getattr(cortex, "lora_loaded", False)),
                        "tokenizer_sha256": file_sha256(cortex.tok_path)},
                pools={"n_pos": len(pos_scores), "n_neg_calib": len(neg_cal_scores),
                       "n_neg_holdout": len(neg_hold_scores), "n_independent": len(ind_scores)},
                metrics={"auc": auc, "holdout_fpr": hold_fpr, "independent_fpr": ind_fpr,
                         "tpr": pos_rate},
                command="python3.13 eval_x10_gate.py " + " ".join(sys.argv[1:])))
        out["artifact"] = art
        out["gate_file"] = args.out
        _atomic_write_json(art, Path(args.out), allow_protected_write=True)
    else:
        out["artifact"] = None
        print("[gate_v2] no budget qualified; no gate artifact written", flush=True)
    report_path = Path(args.out).with_suffix(".report.json")
    _atomic_write_json(out, report_path, allow_protected_write=True)
    print(f"[gate_v2] wrote report {report_path} (+ artifact={selected is not None}) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
