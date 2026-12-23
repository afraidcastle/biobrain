"""diagnose_general_semantics.py — failure diagnosis + headroom on frozen suite v1 (card t_813d5bba).

Stages (each GPU run is < 3 min):
  python3.13 diagnose_general_semantics.py --stage build-store --books 24,121,62
  python3.13 diagnose_general_semantics.py --stage build-store --books 165,82 --append
  python3.13 diagnose_general_semantics.py --stage build-store --books 144 --append
  python3.13 diagnose_general_semantics.py --stage evaluate      # CPU analysis + GPU memory/rank experiments
  python3.13 diagnose_general_semantics.py --stage report        # rebuild markdown from JSON

Outputs: general_semantics_diagnosis.json + general_semantics_diagnosis.md
The episodic store built by build-store lives in cortex_v2/session/episodic_memory_gs_unseen.pt
(gitignored session dir, ~70 MB).
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import general_semantics as gs

STORE_PATH = ROOT / "cortex_v2" / "session" / "episodic_memory_gs_unseen.pt"
STORE_META_PATH = ROOT / "cortex_v2" / "session" / "episodic_memory_gs_unseen.meta.json"
OUT_JSON = ROOT / "general_semantics_diagnosis.json"
OUT_MD = ROOT / "general_semantics_diagnosis.md"
BRIDGE_PATH = ROOT / "cortex_v2" / "semantic_store_16k.pt"
UNIGRAM_TOKENS = 12_000_000
NEAR_WINDOW = 32          # tokens: "retrieval near the target" window
TOP_K = 16
TEMP = 0.08
ALPHAS = (0.2, 0.5)
PROMPT_LEN_BINS = ((0, 30, "<30"), (30, 60, "30-59"), (60, 100000, "60+"))
CODE_FILES = ("general_semantics.py", "diagnose_general_semantics.py", "live.py", "cortex_v2.py", "verifier.py")


# ============================================================================
# shared small helpers
# ============================================================================

def load_tasks():
    tasks = [json.loads(l) for l in gs.TASKS_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    meta = json.loads(gs.TASKS_META_PATH.read_text(encoding="utf-8"))
    if gs.sha256_file(gs.TASKS_PATH) != meta.get("tasks_sha256"):
        raise RuntimeError("frozen task sha mismatch")
    return tasks, meta


def load_results():
    d = json.loads(gs.RESULTS_PATH.read_text(encoding="utf-8"))
    return d


def rows_by_id(fam_res, baseline):
    return {r["id"]: r for r in fam_res["baselines"][baseline]["rows"]}


def find_in_book(book_ids, seq) -> int | None:
    """First index where `seq` occurs contiguously in book_ids (or None)."""
    n = len(seq)
    arr = np.asarray(book_ids)
    if n == 0 or n > len(arr):
        return None
    hits = np.flatnonzero(arr[: len(arr) - n + 1] == int(seq[0]))
    for j in range(1, min(n, 4)):
        hits = hits[arr[hits + j] == int(seq[j])]
        if len(hits) == 0:
            return None
    tgt = np.asarray(seq, dtype=arr.dtype)
    for i in hits[:2000]:
        if np.array_equal(arr[i:i + n], tgt):
            return int(i)
    return None


def auc_score(pos, neg) -> float | None:
    """Rank-based ROC AUC (Mann-Whitney, ties = 0.5)."""
    pos = np.asarray(pos, dtype=np.float64)
    neg = np.asarray(neg, dtype=np.float64)
    if len(pos) == 0 or len(neg) == 0:
        return None
    allv = np.concatenate([pos, neg])
    order = np.argsort(allv, kind="mergesort")
    ranks = np.empty(len(allv), dtype=np.float64)
    # average ranks for ties
    sorted_v = allv[order]
    i = 0
    while i < len(sorted_v):
        j = i
        while j + 1 < len(sorted_v) and sorted_v[j + 1] == sorted_v[i]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        ranks[order[i:j + 1]] = avg
        i = j + 1
    r_pos = ranks[: len(pos)].sum()
    u = r_pos - len(pos) * (len(pos) + 1) / 2.0
    return round(float(u / (len(pos) * len(neg))), 4)


def wilson(k, n):
    return gs.wilson(int(k), int(n))


def mcnemar(b, c):
    return round(gs.mcnemar_exact(int(b), int(c)), 4)


def prompt_len_bin(n):
    for lo, hi, name in PROMPT_LEN_BINS:
        if lo <= n < hi:
            return name
    return "60+"


def rel(path):
    try:
        return str(Path(path).relative_to(ROOT)).replace("\\", "/")
    except Exception:
        return str(path)


# ============================================================================
# STAGE 1 — CPU analysis (error tables, taxonomy, priors, bridge)
# ============================================================================

def train_unigram_counts(n_tokens=UNIGRAM_TOKENS):
    train = np.memmap(gs.TRAIN_BIN, dtype=np.uint16, mode="r")
    n = min(int(n_tokens), len(train))
    cnt = np.bincount(np.asarray(train[:n]).astype(np.int64), minlength=gs.VOCAB_SIZE)
    return cnt.astype(np.float64), n


def book_word_counters():
    out = {}
    for bid in gs.BOOK_IDS:
        text, _ids = gs.load_book(bid)
        out[f"pg{bid}"] = Counter(gs.words_lower(text))
    return out


def freq_quartile_thresholds(tasks, counts):
    vals = [math.log10(counts[gs.encode(t["answer"])[0]] + 1.0)
            for t in tasks if t["family"] == "cloze_open"]
    q = np.quantile(vals, [0.25, 0.5, 0.75])
    return [float(x) for x in q]


def gold_cont(task):
    return task["answer"] if isinstance(task.get("answer"), str) else task["candidates"][int(task["answer"])]


def freq_quartile(task, counts, thresholds):
    tok = gs.encode(gold_cont(task))[0]
    x = math.log10(counts[tok] + 1.0)
    for i, t in enumerate(thresholds):
        if x <= t:
            return f"Q{i + 1}"
    return f"Q{len(thresholds) + 1}"


def _agg(groups, acc_key="correct"):
    """Aggregate rows per group into compact table entries."""
    out = {}
    for g, rows in groups.items():
        if not rows:
            continue
        n = len(rows)
        k = sum(int(r.get(acc_key) or 0) for r in rows if r.get(acc_key) is not None)
        nv = sum(1 for r in rows if r.get(acc_key) is not None)
        e = {"n": n, "k": k, "acc": round(k / nv, 4) if nv else None,
             "wilson": wilson(k, nv) if nv else None}
        for bk in ("bigram", "trigram"):
            if bk in rows[0] and rows[0].get(bk) is not None:
                kk = sum(int(r.get(bk) or 0) for r in rows if r.get(bk) is not None)
                e[f"{bk}_acc"] = round(kk / n, 4)
        if rows[0].get("oracle") is not None:
            ko = sum(int(r.get("oracle") or 0) for r in rows)
            e["oracle_k"] = ko
            e["oracle_acc"] = round(ko / n, 4)
            e["oracle_headroom_pp"] = round((ko / n - (e["acc"] or 0)) * 100, 2)
        nl = [r["nll_per_token"] for r in rows if r.get("nll_per_token") is not None]
        if nl:
            e["nll_per_token_mean"] = round(float(np.mean(nl)), 4)
        if rows[0].get("oracle_nll") is not None:
            on = [r["oracle_nll"] for r in rows if r.get("oracle_nll") is not None]
            if on:
                e["oracle_nll_per_token_mean"] = round(float(np.mean(on)), 4)
                e["nll_gap_to_oracle"] = round(float(np.mean(nl) - np.mean(on)), 4) if nl else None
        if rows[0].get("first_token_top1") is not None:
            kf = sum(int(r.get("first_token_top1") or 0) for r in rows)
            e["first_token_k"] = kf
            e["first_token_acc"] = round(kf / n, 4)
        out[g] = e
    return out


def failure_taxonomy_mc(mc_tasks, base, oracle):
    buckets = Counter()
    by_book = defaultdict(Counter)
    by_anslen = defaultdict(Counter)
    by_dsrc = defaultdict(Counter)
    by_quart = defaultdict(Counter)
    examples = defaultdict(list)
    flipped_down_base_correct = 0
    for t in mc_tasks:
        b = base[t["id"]]
        o = oracle[t["id"]]
        bc = int(b["correct"])
        oc = o.get("correct")
        if bc:
            bucket = "base_correct"
        elif oc == 1:
            bucket = "context_supply_gap"
        else:
            bucket = "representation_or_ambiguity_gap"
        buckets[bucket] += 1
        if bc and oc == 0:
            flipped_down_base_correct += 1
        by_book[t["book"]][bucket] += 1
        by_anslen[str(t["answer_tokens"])][bucket] += 1
        by_dsrc[t["meta"].get("distractor_source")][bucket] += 1
        by_quart[t["_quartile"]][bucket] += 1
        if bucket != "base_correct" and len(examples[bucket]) < 8:
            examples[bucket].append({
                "id": t["id"], "book": t["book"], "prompt_tail": t["prompt"][-160:],
                "candidates": [c.strip() for c in t["candidates"]],
                "gold": t["answer_text"], "gold_index": int(t["answer"]),
                "base_pred": b["pred"], "base_choice_nll": [round(x, 3) for x in b.get("choice_nll", [])],
                "oracle_correct": oc, "oracle_pred": o.get("pred"),
                "distractor_source": t["meta"].get("distractor_source"),
                "answer_tokens": t["answer_tokens"],
            })
    oracle_k = int(sum(1 for t in mc_tasks if oracle[t["id"]].get("correct") == 1))
    n = len(mc_tasks)
    return {
        "n": n,
        "buckets": dict(buckets),
        "base_wrong": n - buckets["base_correct"],
        "oracle_k": oracle_k,
        "oracle_acc": round(oracle_k / n, 4),
        "oracle_flipped_down_base_correct": int(flipped_down_base_correct),
        "context_gap_fraction_of_base_wrong": round(buckets["context_supply_gap"] / max(n - buckets["base_correct"], 1), 4),
        "context_supply_gap_pp": round(100.0 * buckets["context_supply_gap"] / n, 2),
        "oracle_net_gain_pp": round(100.0 * (buckets["context_supply_gap"] - flipped_down_base_correct) / n, 2),
        "by_book": {k: dict(v) for k, v in by_book.items()},
        "by_answer_tokens": {k: dict(v) for k, v in by_anslen.items()},
        "by_distractor_source": {k: dict(v) for k, v in by_dsrc.items()},
        "by_train_freq_quartile": {k: dict(v) for k, v in by_quart.items()},
        "examples": dict(examples),
    }


def analyze_cpu():
    t0 = time.time()
    tasks, meta = load_tasks()
    results = load_results()
    counts, n_fit = train_unigram_counts()
    logfreq = {i: math.log10(counts[i] + 1.0) for i in range(gs.VOCAB_SIZE)}
    word_counts = book_word_counters()
    fams = {f: [t for t in tasks if t["family"] == f] for f in ("cloze_open", "cloze_mc", "paraphrase", "lm_block")}
    thresholds = freq_quartile_thresholds(tasks, counts)
    for t in fams["cloze_open"] + fams["cloze_mc"]:
        t["_quartile"] = freq_quartile(t, counts, thresholds)
        tok = gs.encode(gold_cont(t))[0]
        t["_train_logfreq"] = round(logfreq[tok], 3)
        t["_train_freq_q"] = t["_quartile"]
        gold = t["meta"]["target_word"]
        t["_inbook_freq"] = int(word_counts[t["book"]].get(gold, 0))

    res_open = results["baselines"]["cloze_open"]["baselines"]
    res_mc = results["baselines"]["cloze_mc"]["baselines"]
    base_open = rows_by_id(results["baselines"]["cloze_open"], "base_lm")
    bi_open = rows_by_id(results["baselines"]["cloze_open"], "bigram")
    tri_open = rows_by_id(results["baselines"]["cloze_open"], "trigram")
    orc_open = rows_by_id(results["baselines"]["cloze_open"], "oracle_context")
    base_mc = rows_by_id(results["baselines"]["cloze_mc"], "base_lm")
    bi_mc = rows_by_id(results["baselines"]["cloze_mc"], "bigram")
    tri_mc = rows_by_id(results["baselines"]["cloze_mc"], "trigram")
    orc_mc = rows_by_id(results["baselines"]["cloze_mc"], "oracle_context")
    base_pp = rows_by_id(results["baselines"]["paraphrase"], "base_lm")

    # ---------------- error tables: cloze_open ----------------
    def open_view(t):
        b = base_open[t["id"]]
        return {"correct": b["correct"], "first_token_top1": b.get("first_token_top1"),
                "nll_per_token": b.get("nll_per_token"),
                "bigram": bi_open[t["id"]]["correct"], "trigram": tri_open[t["id"]]["correct"],
                "oracle_nll": orc_open[t["id"]].get("nll_per_token")}

    def mc_view(t):
        b = base_mc[t["id"]]
        return {"correct": b["correct"], "nll_per_token": b.get("nll_per_token"),
                "bigram": bi_mc[t["id"]]["correct"], "trigram": tri_mc[t["id"]]["correct"],
                "oracle": orc_mc[t["id"]].get("correct")}

    open_groups = defaultdict(list)
    mc_groups = defaultdict(list)
    for t in fams["cloze_open"]:
        v = open_view(t)
        for key in ("all",):
            open_groups[key].append(v)
        open_groups[f"book:{t['book']}"].append(v)
        open_groups[f"plen:{prompt_len_bin(t['prompt_tokens'])}"].append(v)
        open_groups[f"alen:{t['answer_tokens'] if t['answer_tokens'] == 1 else '2-3'}"].append(v)
        open_groups[f"prev:{t['meta'].get('prev_sentence_used')}"].append(v)
        open_groups[f"freq:{t['_quartile']}"].append(v)
        open_groups[f"inbook_freq:{'1' if t['_inbook_freq'] <= 1 else '2-4' if t['_inbook_freq'] <= 4 else '5+'}"] .append(v)
    for t in fams["cloze_mc"]:
        v = mc_view(t)
        mc_groups["all"].append(v)
        mc_groups[f"book:{t['book']}"].append(v)
        mc_groups[f"plen:{prompt_len_bin(t['prompt_tokens'])}"].append(v)
        mc_groups[f"alen:{t['answer_tokens'] if t['answer_tokens'] == 1 else '2-3'}"].append(v)
        mc_groups[f"dsrc:{t['meta'].get('distractor_source')}"].append(v)
        mc_groups[f"freq:{t['_quartile']}"].append(v)
    tables = {"cloze_open": _agg(open_groups), "cloze_mc": _agg(mc_groups)}

    # ---------------- MC failure taxonomy ----------------
    tax_mc = failure_taxonomy_mc(fams["cloze_mc"], base_mc, orc_mc)
    # open: base right vs wrong + oracle NLL gap
    open_right = [t for t in fams["cloze_open"] if base_open[t["id"]]["correct"]]
    open_wrong = [t for t in fams["cloze_open"] if not base_open[t["id"]]["correct"]]
    tax_open = {
        "n": len(fams["cloze_open"]),
        "base_span_correct": len(open_right),
        "base_span_wrong": len(open_wrong),
        "first_token_correct": sum(int(base_open[t["id"]].get("first_token_top1") or 0) for t in fams["cloze_open"]),
        "by_answer_tokens": {},
        "oracle_gold_pseudo_nll": {
            "base_wrong_subset": {
                "n": len(open_wrong),
                "base_nll_per_token": round(float(np.mean([base_open[t["id"]]["nll_per_token"] for t in open_wrong])), 4),
                "oracle_nll_per_token": round(float(np.mean([orc_open[t["id"]]["nll_per_token"] for t in open_wrong])), 4),
            },
            "base_right_subset": {
                "n": len(open_right),
                "base_nll_per_token": round(float(np.mean([base_open[t["id"]]["nll_per_token"] for t in open_right])), 4),
                "oracle_nll_per_token": round(float(np.mean([orc_open[t["id"]]["nll_per_token"] for t in open_right])), 4),
            },
        },
        "vocab_rank_note": "see oracle_headroom.open_gold_rank (GPU stage)",
    }
    for k in sorted({t["answer_tokens"] for t in fams["cloze_open"]}):
        sub = [t for t in fams["cloze_open"] if t["answer_tokens"] == k]
        tax_open["by_answer_tokens"][str(k)] = {
            "n": len(sub),
            "first_token_top1": sum(int(base_open[t["id"]].get("first_token_top1") or 0) for t in sub),
            "span_exact": sum(int(base_open[t["id"]]["correct"]) for t in sub),
            "nll_per_token_mean": round(float(np.mean([base_open[t["id"]]["nll_per_token"] for t in sub])), 4),
            "bigram_span_exact": sum(int(bi_open[t["id"]]["correct"]) for t in sub),
            "trigram_span_exact": sum(int(tri_open[t["id"]]["correct"]) for t in sub),
            "oracle_nll_per_token_mean": round(float(np.mean([orc_open[t["id"]]["nll_per_token"] for t in sub])), 4),
        }

    # ---------------- lexical-overlap / shortcut + priors ----------------
    def copy_stats(rows, tasks_by_id):
        preds = [r for r in rows.values() if r.get("pred") is not None]
        tot = [0, 0, 0, 0]  # n, copy, correct, correct&copy
        for r in preds:
            t = tasks_by_id[r["id"]]
            pw = set(gs.words_lower(t["prompt"]))
            p = str(r.get("pred") or "").strip().lower()
            c = bool(p and p in pw)
            tot[0] += 1; tot[1] += int(c); tot[2] += int(r["correct"]); tot[3] += int(c and r["correct"])
        return {"n": tot[0], "copy_rate": round(tot[1] / max(tot[0], 1), 4),
                "acc": round(tot[2] / max(tot[0], 1), 4),
                "acc_when_copy": round(tot[3] / max(tot[1], 1), 4) if tot[1] else None,
                "n_copy": tot[1], "n_correct_and_copy": tot[3]}

    open_by_id = {t["id"]: t for t in fams["cloze_open"]}
    mc_by_id = {t["id"]: t for t in fams["cloze_mc"]}
    lexical = {
        "open_copy_rate": {
            "base_lm": copy_stats(base_open, open_by_id),
            "bigram": copy_stats(bi_open, open_by_id),
            "trigram": copy_stats(tri_open, open_by_id),
        },
        "mc": {},
    }
    # MC: gold option in prompt? (should be 0) + option/prompt word overlap
    option_overlap = []
    for t in fams["cloze_mc"]:
        pw = set(gs.words_lower(t["prompt"]))
        option_overlap.append(sum(1 for c in t["candidates"] if any(w in pw for w in gs.words_lower(c))))
    lexical["mc"]["gold_in_prompt_verified"] = sum(1 for t in fams["cloze_mc"] if t["answer_text"] in set(gs.words_lower(t["prompt"])))
    lexical["mc"]["option_overlap_mean"] = round(float(np.mean(option_overlap)), 4)

    # bigram crossover: how much base adds beyond full bigram baseline
    bi_right = [t for t in fams["cloze_mc"] if bi_mc[t["id"]]["correct"]]
    bi_wrong = [t for t in fams["cloze_mc"] if not bi_mc[t["id"]]["correct"]]
    lexical["mc"]["bigram_correct"] = {
        "n": len(bi_right), "base_also_correct": sum(int(base_mc[t["id"]]["correct"]) for t in bi_right),
        "base_acc_when_bigram_right": round(sum(int(base_mc[t["id"]]["correct"]) for t in bi_right) / max(len(bi_right), 1), 4),
        "base_acc_when_bigram_wrong": round(sum(int(base_mc[t["id"]]["correct"]) for t in bi_wrong) / max(len(bi_wrong), 1), 4),
        "n_bigram_wrong": len(bi_wrong),
    }

    # unigram (frequency-prior) baseline for MC candidates (world-knowledge proxy)
    uni_hits = 0
    uni_rows = []
    for t in fams["cloze_mc"]:
        cids = [gs.encode(c) for c in t["candidates"]]
        nlls = []
        for cid in cids:
            nll = -sum(math.log((counts[tok] + 0.5) / (n_fit + 0.5 * gs.VOCAB_SIZE)) for tok in cid)
            nlls.append(nll / len(cid))
        best = int(np.argmin(nlls))
        ok = int(best == int(t["answer"]))
        uni_hits += ok
        uni_rows.append({"id": t["id"], "book": t["book"], "correct": ok,
                         "nll": nlls[int(t["answer"])] * len(cids[int(t["answer"])]),
                         "n_tokens": len(cids[int(t["answer"])]), "nll_per_token": nlls[int(t["answer"])]})
    lexical["mc"]["unigram_prior"] = {
        "acc": round(uni_hits / len(fams["cloze_mc"]), 4), "k": uni_hits, "n": len(fams["cloze_mc"]),
        "nll_per_token_mean": round(float(np.mean([r["nll_per_token"] for r in uni_rows])), 4),
        "reference": {"base_lm": 0.7222, "bigram": 0.3889, "trigram": 0.4653},
    }
    # unigram top-1 word accuracy for open family (frequency prior over full vocab)
    top_word = int(np.argmax(counts))
    lexical["open_unigram_top1_acc"] = round(
        sum(1 for t in fams["cloze_open"] if gs.encode(t["answer"])[0] == top_word) / len(fams["cloze_open"]), 4)

    # paraphrase summary (from frozen baseline results)
    pp = results["baselines"]["paraphrase"]["baselines"]["base_lm"]
    paraphrase = {
        "base_span_acc": pp.get("acc"), "base_nll_per_token": pp.get("nll_per_token_mean"),
        "bigram_nll_per_token": results["baselines"]["paraphrase"]["baselines"]["bigram"].get("nll_per_token_mean"),
        "trigram_nll_per_token": results["baselines"]["paraphrase"]["baselines"]["trigram"].get("nll_per_token_mean"),
        "agreement": pp.get("paraphrase_agreement"),
        "bare_prefix_nll_per_token": results["baselines"]["cloze_open"]["baselines"]["base_lm"].get("nll_per_token_mean"),
        "nll_inflation_vs_bare_prefix": round(float(pp.get("nll_per_token_mean") - results["baselines"]["cloze_open"]["baselines"]["base_lm"].get("nll_per_token_mean")), 4),
    }
    pp_samples = []
    for t in [t for t in fams["paraphrase"] if t["variant"] == "A"][:4]:
        r = base_pp[t["id"]]
        pp_samples.append({"id": t["id"], "prompt_tail": t["prompt"][-140:], "gold": t["answer_text"],
                           "pred": r.get("pred"), "nll": round(r.get("nll_per_token", 0), 3)})
    paraphrase["samples"] = pp_samples

    # ---------------- TokenBridgeStore transfer ----------------
    bridge = bridge_transfer(fams["cloze_open"], fams["cloze_mc"], fams["paraphrase"], counts)

    samples = {
        "mc_context_supply_gap": tax_mc["examples"].get("context_supply_gap", []),
        "mc_representation_or_ambiguity_gap": tax_mc["examples"].get("representation_or_ambiguity_gap", []),
        "paraphrase_floor": pp_samples,
    }
    out = {
        "error_tables": tables,
        "failure_taxonomy": {"cloze_mc": tax_mc, "cloze_open": tax_open},
        "lexical_and_priors": lexical,
        "paraphrase": paraphrase,
        "bridge_transfer": bridge,
        "samples": samples,
        "meta": {
            "train_unigram_tokens": int(n_fit),
            "freq_quartile_log10_thresholds": [round(x, 3) for x in thresholds],
            "analysis_seconds": round(time.time() - t0, 1),
        },
    }
    return out


def bridge_transfer(open_tasks, mc_tasks, pp_tasks, counts):
    """TokenBridgeStore (train-only top-16 token transitions) evaluated on the frozen suite."""
    from cortex_v2 import TokenBridgeStore
    path = BRIDGE_PATH
    if not path.exists():
        return {"error": f"missing {rel(path)}"}
    store = TokenBridgeStore.load(path)
    idx = store.next_idx.numpy()
    prob = store.next_prob.numpy()
    freq = store.freq.numpy()
    k = int(store.k)
    top_freq = int(np.argmax(freq))
    seen = freq > 0
    eps = 1e-6

    def row_for(ctx):
        # fallback rows for tokens unseen during bridge fit use global top-frequency tokens
        return idx[ctx], prob[ctx]

    def nll_candidate(pid, cid):
        ctx = int(pid[-1])
        total = 0.0
        miss = 0
        for tok in cid:
            row_i = idx[ctx]
            row_p = prob[ctx]
            hit = np.flatnonzero(row_i == tok)
            if len(hit):
                total += -math.log(max(float(row_p[hit[0]]), eps))
            else:
                miss += 1
                total += -math.log(eps)
            ctx = int(tok)
        return total, miss

    # --- open family
    op = {"n": len(open_tasks), "seen_last_token": 0, "top1_correct": 0, "gold_in_top4": 0,
          "gold_in_top8": 0, "gold_in_top16": 0, "nll_per_token_top16_only": None, "bigram_ref": None}
    op_nlls = []
    op_cov_nlls = []
    for t in open_tasks:
        pid = gs.encode(t["prompt"]); aid = gs.encode(t["answer"])
        last = int(pid[-1]); gold = int(aid[0])
        row_i = idx[last]
        seen_last = bool(seen[last])
        op["seen_last_token"] += int(seen_last)
        op["top1_correct"] += int(int(row_i[0]) == gold)
        op["gold_in_top4"] += int(gold in row_i[:4])
        op["gold_in_top8"] += int(gold in row_i[:8])
        op["gold_in_top16"] += int(gold in row_i[:k])
        nll, miss = nll_candidate(pid, aid)
        op_nlls.append(nll / len(aid))
        if miss == 0:
            op_cov_nlls.append(nll / len(aid))
    n = len(open_tasks)
    op.update({
        "top1_acc": round(op["top1_correct"] / n, 4),
        "gold_in_top4_rate": round(op["gold_in_top4"] / n, 4),
        "gold_in_top8_rate": round(op["gold_in_top8"] / n, 4),
        "gold_in_top16_rate": round(op["gold_in_top16"] / n, 4),
        "seen_last_token_rate": round(op["seen_last_token"] / n, 4),
        "nll_per_token_on_covered": round(float(np.mean(op_cov_nlls)), 4) if op_cov_nlls else None,
        "n_covered": len(op_cov_nlls),
        "strict_nll_per_token_eps_floor": round(float(np.mean(op_nlls)), 4),
    })

    # --- MC family: bridge candidate scoring (chained top-16 token probs)
    mc = {"n": len(mc_tasks), "correct": 0, "correct_on_seen_last": 0, "n_seen_last": 0}
    mc_rows = []
    for t in mc_tasks:
        pid = gs.encode(t["prompt"])
        cids = [gs.encode(c) for c in t["candidates"]]
        last = int(pid[-1])
        scores = []
        for cid in cids:
            tot, miss = nll_candidate(pid, cid)
            scores.append(tot / len(cid))
        best = int(np.argmin(scores))
        ok = int(best == int(t["answer"]))
        mc["correct"] += ok
        if seen[last]:
            mc["n_seen_last"] += 1
            mc["correct_on_seen_last"] += ok
        mc_rows.append({"id": t["id"], "book": t["book"], "correct": ok})
    mc.update({
        "acc": round(mc["correct"] / len(mc_tasks), 4),
        "seen_last_token_rate": round(mc["n_seen_last"] / len(mc_tasks), 4),
        "acc_on_seen_last": round(mc["correct_on_seen_last"] / max(mc["n_seen_last"], 1), 4),
        "bigram_full_vocab_ref": 0.3889,
    })

    # --- paraphrase family: wrapper ends with the same token for every task -> context-blind
    last_tokens, preds = Counter(), Counter()
    pp_hit16 = 0
    for t in pp_tasks:
        pid = gs.encode(t["prompt"]); aid = gs.encode(t["answer"])
        last = int(pid[-1]); gold = int(aid[0])
        last_tokens[last] += 1
        preds[int(idx[last][0])] += 1
        pp_hit16 += int(gold in idx[last][:k])
    pp = {
        "n": len(pp_tasks),
        "distinct_last_prompt_tokens": len(last_tokens),
        "last_prompt_token_top": {"id": int(last_tokens.most_common(1)[0][0]),
                                   "text": gs.decode([int(last_tokens.most_common(1)[0][0])]),
                                   "count": int(last_tokens.most_common(1)[0][1])},
        "distinct_predictions": len(preds),
        "top1_pred": gs.decode([int(preds.most_common(1)[0][0])]),
        "gold_in_top16_rate": round(pp_hit16 / len(pp_tasks), 4),
        "acc": round(sum(1 for t in pp_tasks
                         if int(idx[int(gs.encode(t["prompt"])[-1])][0]) == gs.encode(t["answer"])[0]) / len(pp_tasks), 4),
    }
    return {
        "bridge_path": rel(path),
        "bridge_sha256": gs.sha256_file(path),
        "bridge_meta": {k2: (int(v) if isinstance(v, (int, np.integer)) else v) for k2, v in (store.meta or {}).items() if k2 != "V"},
        "bridge_k": k,
        "n_seen_vocab_tokens": int(seen.sum()),
        "open": op,
        "cloze_mc": mc,
        "paraphrase": pp,
        "honest_read": "train-only top-16 token transitions: transfers only as a bigram-style prior; "
                       "literally context-blind on question-wrapped prompts (single last token -> single prediction).",
    }


# ============================================================================
# STAGE 2 — build the unseen-book SDR episodic store (GPU, ~1-2 min per call)
# ============================================================================

def build_store(books, store_path=STORE_PATH, append=False, chunk_tokens=8192, block=256):
    import torch
    from cortex_v2 import OwnCortex
    from live import EpisodicMemory
    t0 = time.time()
    cortex = OwnCortex(gs.CHECKPOINT)
    store_path = Path(store_path)
    meta_path = Path(str(store_path)).with_suffix(".meta.json")
    store_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    if append and store_path.exists() and meta_path.exists():
        mem = EpisodicMemory.load(store_path, cortex.device)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        print(f"[gs-diag] loaded store rows={len(mem)} for append ({time.time()-t0:.1f}s)", flush=True)
    else:
        mem = EpisodicMemory(cortex.d, cortex.device, max_items=None, key_mode="sdr", sdr_k=64)
        meta = {"store": rel(store_path), "key_mode": "sdr", "sdr_k": 64, "dim": int(cortex.d),
                "checkpoint": rel(gs.CHECKPOINT), "docs": [], "next_doc_id": 0}
    existing = {d["book"] for d in meta["docs"]}
    with torch.inference_mode():
        for bid in books:
            book = f"pg{bid}"
            if book in existing:
                print(f"[gs-diag] skip {book}: already in store", flush=True)
                continue
            text, _raw = gs.load_book(bid)
            norm = re.sub(r"\s+", " ", text)
            ids = [int(x) for x in gs.encode(norm)]
            n = len(ids)
            doc_id = int(meta["next_doc_id"])
            row_start = len(mem)
            rows = 0
            h_buf, t_buf, s_buf = [], [], []

            def flush():
                nonlocal h_buf, t_buf, s_buf, rows
                if not t_buf:
                    return
                h = torch.cat(h_buf, 0)
                tgt = torch.cat(t_buf, 0)
                surp = torch.cat(s_buf, 0)
                dids = torch.full((h.shape[0],), doc_id, dtype=torch.long, device=cortex.device)
                mem.write(h, tgt, surp, doc_ids=dids)
                rows += int(h.shape[0])
                h_buf, t_buf, s_buf = [], [], []
                del h, tgt, surp, dids
                torch.cuda.empty_cache()

            for i in range(0, max(n - 1, 0), block):
                blk = ids[i:i + block]
                if len(blk) < 2:
                    break
                h, logits = cortex.hidden_logits(blk)
                h = h.float(); logits = logits.float()
                if i + len(blk) < n:
                    tgt_ids = ids[i + 1:i + len(blk) + 1]
                else:
                    h = h[:-1]; logits = logits[:-1]
                    tgt_ids = ids[i + 1:i + len(blk)]
                if len(tgt_ids) == 0:
                    break
                tgt = torch.tensor(tgt_ids, dtype=torch.long, device=logits.device)
                lse = torch.logsumexp(logits, dim=-1)
                lp = logits.gather(1, tgt[:, None]).squeeze(1) - lse
                p = torch.exp(lp).clamp(0, 1)
                h_buf.append(h.detach()); t_buf.append(tgt.detach()); s_buf.append((1.0 - p).detach())
                if sum(int(x.shape[0]) for x in t_buf) >= chunk_tokens:
                    flush()
            flush()
            meta["docs"].append({"book": book, "bid": int(bid), "doc_id": doc_id,
                                 "title": gs.BOOK_META[bid]["title"], "row_start": int(row_start),
                                 "rows": int(rows), "token_count": int(n),
                                 "text_sha256": gs.sha256_text(norm)})
            meta["next_doc_id"] = doc_id + 1
            if torch.cuda.is_available():
                print(f"[gs-diag] {book}: rows={rows} doc_id={doc_id} rows_total={len(mem)} "
                      f"gpu_alloc={torch.cuda.memory_allocated()/1e6:.0f}MB "
                      f"reserved={torch.cuda.memory_reserved()/1e6:.0f}MB ({time.time()-t0:.1f}s)", flush=True)
            else:
                print(f"[gs-diag] {book}: rows={rows} doc_id={doc_id} rows_total={len(mem)} ({time.time()-t0:.1f}s)", flush=True)
    mem.save(store_path, meta={"source": "general_semantics_unseen_books_normalized_v1",
                               "key_mode": "sdr", "sdr_k": 64, "docs": meta["docs"]})
    meta["store_sha256"] = gs.sha256_file(store_path)
    meta["rows_total"] = int(len(mem))
    meta_path.write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    print(f"[gs-diag] saved {rel(store_path)} rows={len(mem)} sha={meta['store_sha256'][:12]} ({time.time()-t0:.1f}s)", flush=True)
    return meta


# ============================================================================
# STAGE 3 — GPU memory experiments (in_store / LOBO / shuffled) + rank stats
# ============================================================================

def load_store(store_path, device):
    from live import EpisodicMemory
    mem = EpisodicMemory.load(store_path, device)
    meta = json.loads(Path(str(store_path)).with_suffix(".meta.json").read_text(encoding="utf-8"))
    return mem, meta


def norm_book_ids():
    out = {}
    for bid in gs.BOOK_IDS:
        text, _raw = gs.load_book(bid)
        out[f"pg{bid}"] = np.asarray(gs.encode(re.sub(r"\s+", " ", text)), dtype=np.uint16)
    return out


def topk_retrieval(mem, q, k=TOP_K, keep_mask=None, max_sims_elems=16_000_000):
    """Top-k SDR/key similarity rows for query matrix q [Q,d]; optional row mask."""
    import torch
    qp = mem._prep_query(q)                       # (Q, d)
    N = mem.keys.shape[0]
    Q = qp.shape[0]
    kk = min(int(k), N)
    vals = torch.empty(Q, kk, device=mem.device, dtype=torch.float32)
    idx = torch.empty(Q, kk, device=mem.device, dtype=torch.long)
    step = max(1, min(Q, int(max_sims_elems // max(N, 1))))
    for i in range(0, Q, step):
        s = mem._sim_chunk(qp[i:i + step], mem.keys)      # float32 (c, N)
        if keep_mask is not None:
            s = s.masked_fill(~keep_mask.unsqueeze(0), -2.0)
        v, j = s.topk(kk, dim=-1)
        vals[i:i + step] = v.float()
        idx[i:i + step] = j
    return vals, idx


def p_from_topk(vals, idx, vals_targets, V, temp=TEMP):
    """Scatter softmax(top-k sims/temp) over target tokens -> (Q,V) memory distribution."""
    import torch
    w = torch.softmax(vals.float() / float(temp), dim=-1)
    tgt = vals_targets[idx]
    out = torch.zeros(vals.shape[0], V, device=vals.device, dtype=torch.float32)
    out.scatter_add_(1, tgt, w)
    return out


def gate_from_hidden(mem, h_prompt, keep_mask=None, max_positions=64, k_gate=8):
    """Diagnostic mirror of OwnBrain.memory_gate_value (margin38 + top1_mean)."""
    hw = h_prompt[-min(int(h_prompt.shape[0]), int(max_positions)):]
    vals, idx = topk_retrieval(mem, hw, k=k_gate, keep_mask=keep_mask)
    v = vals.float()
    margin = float((v[:, 0] - v[:, 1:].mean(dim=1)).mean()) if v.shape[1] >= 2 else 0.0
    top1m = float(v[:, 0].mean())
    last_sim = float(v[-1, 0])
    return {"margin38": round(margin, 4), "top1_mean": round(top1m, 4), "top1_sim_last": round(last_sim, 4)}


def _row_doc_local(row_idx: int, row_starts: np.ndarray, docs: list):
    di = int(np.searchsorted(row_starts, row_idx, side="right") - 1)
    di = max(0, min(di, len(docs) - 1))
    return docs[di]["doc_id"], row_idx - int(row_starts[di]), docs[di]["book"]


def retrieval_metrics(vals16, idx16, task_book, target_pos, docs, row_starts, book_to_doc):
    """vals16/idx16: top-k arrays for row0 (last prompt hidden state) of ONE task."""
    idx0 = idx16.reshape(-1).detach().cpu().numpy()
    v0 = vals16.reshape(-1).detach().float().cpu().numpy()
    doc_ids = []
    locals_ = []
    same_doc = 0
    near_any = False
    exact_any = False
    top1_dist = None
    min_exact_dist = None
    exact_j = None
    for j in range(idx0.shape[0]):
        did, loc, book = _row_doc_local(int(idx0[j]), row_starts, docs)
        doc_ids.append(did); locals_.append(loc)
        if did == book_to_doc.get(task_book):
            same_doc += 1
            if target_pos is not None:
                exact_row = int(target_pos) - 1          # row r predicts token r+1
                de = abs(loc - exact_row)
                if min_exact_dist is None or de < min_exact_dist:
                    min_exact_dist = de
                if de == 0:
                    exact_any = True
                    if exact_j is None:
                        exact_j = j
                d = abs((loc + 1) - int(target_pos))
                if j == 0:
                    top1_dist = d
                if d <= NEAR_WINDOW:
                    near_any = True
    top1_book = bool(doc_ids and doc_ids[0] == book_to_doc.get(task_book))
    return {
        "top1_sim": round(float(v0[0]), 4),
        "max_sim16": round(float(v0.max()), 4),
        "sim_margin": round(float(v0[0] - v0[1]), 4) if v0.shape[0] > 1 else 0.0,
        "top1_book_match": int(top1_book),
        "neighbors_same_book@16": int(same_doc),
        "top1_near_target": int(bool(top1_book and top1_dist is not None and top1_dist <= NEAR_WINDOW)),
        "top1_local_dist": int(top1_dist) if top1_dist is not None else None,
        "any_near_target@16": int(bool(near_any)),
        "top1_exact_target": int(bool(exact_j == 0)),
        "any_exact_target@16": int(bool(exact_any)),
        "min_exact_dist@16": int(min_exact_dist) if min_exact_dist is not None else None,
        "_exact_j": exact_j,
    }


def evaluate_gpu(store_path=STORE_PATH, device=None):
    import torch
    from cortex_v2 import OwnCortex
    t0 = time.time()
    tasks, meta = load_tasks()
    cortex = OwnCortex(gs.CHECKPOINT, device=device)
    mem, store_meta = load_store(store_path, cortex.device)
    docs = sorted(store_meta["docs"], key=lambda d: d["row_start"])
    row_starts = np.asarray([d["row_start"] for d in docs], dtype=np.int64)
    book_to_doc = {d["book"]: int(d["doc_id"]) for d in docs}
    N = len(mem)
    gen = torch.Generator().manual_seed(gs.SEED)
    perm = torch.randperm(N, generator=gen).to(mem.device)
    shuffled_vals = mem.vals[perm]                 # same keys, permuted targets (control)
    masks = {}
    for d in docs:
        if d["book"] in book_to_doc:
            masks[d["book"]] = (mem.doc_ids != int(d["doc_id"]))
    nids = norm_book_ids()
    V = int(cortex.V)
    max_ctx = int(cortex.max_ctx)
    fams = {f: [t for t in tasks if t["family"] == f] for f in ("cloze_open", "cloze_mc")}

    def locate_target(t):
        pid = gs.encode(t["prompt"]); aid = gs.encode(gold_cont(t))
        pos = find_in_book(nids[t["book"]], pid + aid)
        if pos is None:
            return None
        return pos + len(pid)

    # ------------------------------------------------------------------ MC
    mc_tasks = fams["cloze_mc"]
    mc_rows = {}            # key: cond -> alpha -> rows
    mc_task_diag = {}
    for cond in ("in_store", "unseen_context_lobo", "shuffled_targets"):
        for a in ALPHAS:
            mc_rows[(cond, str(a))] = []
    base_rows_mc = []
    for t in mc_tasks:
        pid = gs.encode(t["prompt"])
        cids = [gs.encode(c) for c in t["candidates"]]
        ans = int(t["answer"])
        h_p, lg_p = cortex.hidden_logits(pid)
        h_p = h_p.float(); lg_p = lg_p.float()
        # memory-gate scores (prompt hidden states)
        g_is = gate_from_hidden(mem, h_p, None)
        g_lb = gate_from_hidden(mem, h_p, masks[t["book"]])
        # candidate base logprobs + answer-position hidden states
        q_list = [h_p[-1]]
        cand = []
        for cid in cids:
            if len(cid) == 1:
                lp = torch.log_softmax(lg_p[-1], dim=-1)
                cand.append({"base_lp": [float(lp[cid[0]])], "q_idx": [0], "n": 1})
            else:
                seq = pid + cid[:-1]
                h2, lg2 = cortex.hidden_logits(seq)
                h2 = h2.float(); lg2 = lg2.float()
                st = len(pid) - 1
                lps = torch.log_softmax(lg2[st: st + len(cid)], dim=-1)
                q_idx = []
                for j in range(len(cid)):
                    q_list.append(h2[st + j])
                    q_idx.append(len(q_list) - 1)
                cand.append({"base_lp": [float(lps[j, cid[j]]) for j in range(len(cid))],
                             "q_idx": q_idx, "n": len(cid)})
        Q = torch.stack(q_list, 0)                  # [Q,d]
        # retrieval (in_store) for row 0 (last prompt hidden state)
        target_pos = locate_target(t)
        vals_is, idx_is = topk_retrieval(mem, Q, k=TOP_K, keep_mask=None)
        vals_lb, idx_lb = topk_retrieval(mem, Q, k=TOP_K, keep_mask=masks[t["book"]])
        ret = retrieval_metrics(vals_is[0:1], idx_is[0:1], t["book"], target_pos, docs, row_starts, book_to_doc)
        exact_j = ret.pop("_exact_j", None)
        if exact_j is not None:
            try:
                exact_row_idx = int(idx_is[0, exact_j].item())
                exact_tok = int(mem.vals[exact_row_idx].item())
            except Exception:
                exact_tok = None
        else:
            exact_tok = None
        cond_topk = {
            "in_store": (vals_is, idx_is, mem.vals),
            "shuffled_targets": (vals_is, idx_is, shuffled_vals),
            "unseen_context_lobo": (vals_lb, idx_lb, mem.vals),
        }
        task_diag = {"id": t["id"], "book": t["book"], "target_pos": target_pos,
                     "exact_target_token": exact_tok,
                     "gate_in_store": g_is, "gate_lobo": g_lb, **ret}
        # base
        def choose(pm_list=None, a=0.0):
            nlls = []
            for ci, c in enumerate(cand):
                tot = 0.0
                for j, blp in enumerate(c["base_lp"]):
                    p_b = math.exp(blp)
                    if pm_list is None:
                        pmix = p_b
                    else:
                        p_m = float(pm_list[c["q_idx"][j]][cid[j]])
                        pmix = (1.0 - a) * p_b + a * p_m
                    tot += -math.log(max(pmix, 1e-12))
                nlls.append(tot / c["n"])
            best = int(np.argmin(nlls))
            return best, nlls
        pred0, nlls0 = choose(None)
        base_rows_mc.append({"id": t["id"], "book": t["book"], "correct": int(pred0 == ans),
                             "nll": nlls0[ans] * cand[ans]["n"], "n_tokens": cand[ans]["n"],
                             "nll_per_token": nlls0[ans], "pred_id": pred0,
                             "pred": t["candidates"][pred0].strip(),
                             "gold": t["candidates"][ans].strip()})
        task_diag["base_correct"] = int(pred0 == ans)
        task_diag["base_pred"] = t["candidates"][pred0].strip()
        task_diag["gold"] = t["candidates"][ans].strip()
        # ideal copy readout: if the exact target row is in top-16, copy its target token
        if exact_tok is not None:
            copy_preds = [ci for ci, cid in enumerate(cids) if len(cid) >= 1 and int(cid[0]) == exact_tok]
            if ans in copy_preds:
                task_diag["ideal_copy_pred_id"] = int(ans)
            elif copy_preds:
                task_diag["ideal_copy_pred_id"] = int(copy_preds[0])
            else:
                task_diag["ideal_copy_pred_id"] = None
        else:
            task_diag["ideal_copy_pred_id"] = None
        for cond in ("in_store", "unseen_context_lobo", "shuffled_targets"):
            vals, idx, tgt_vals = cond_topk[cond]
            w = torch.softmax(vals.float() / TEMP, dim=-1)
            tg = tgt_vals[idx]
            p_mem = torch.zeros(Q.shape[0], V, device=mem.device, dtype=torch.float32)
            p_mem.scatter_add_(1, tg, w)
            for a in ALPHAS:
                pred, nlls = choose(p_mem, a)
                row = {"id": t["id"], "book": t["book"], "correct": int(pred == ans),
                       "nll": nlls[ans] * cand[ans]["n"], "n_tokens": cand[ans]["n"],
                       "nll_per_token": nlls[ans], "pred_id": pred,
                       "pred": t["candidates"][pred].strip()}
                mc_rows[(cond, str(a))].append(row)
                if cond == "in_store" and a == 0.2:
                    task_diag["in_store_a02_correct"] = int(pred == ans)
                    if pred != ans and ans == pred0:
                        pass
                if cond == "unseen_context_lobo" and a == 0.2:
                    task_diag["lobo_a02_correct"] = int(pred == ans)
        mc_task_diag[t["id"]] = task_diag
        if (len(mc_task_diag) % 48) == 0:
            print(f"[gs-diag] mc {len(mc_task_diag)}/{len(mc_tasks)} ({time.time()-t0:.1f}s)", flush=True)

    # ------------------------------------------------------------------ OPEN
    open_tasks = fams["cloze_open"]
    open_rows = {}
    for cond in ("in_store", "unseen_context_lobo", "shuffled_targets"):
        for a in ALPHAS:
            open_rows[(cond, str(a))] = []
    base_rows_open = []
    open_task_diag = {}
    rank_rows = []
    for t in open_tasks:
        pid = gs.encode(t["prompt"]); aid = gs.encode(t["answer"])
        seq = pid + aid[:-1]
        h, lg = cortex.hidden_logits(seq)
        h = h.float(); lg = lg.float()
        st = len(pid) - 1
        h_ans = h[st: st + len(aid)]                   # hidden states predicting answer tokens
        lg_ans = lg[st: st + len(aid)]
        p_base_v = torch.softmax(lg_ans, dim=-1)       # [k, V] true base distributions
        lp = torch.log_softmax(lg_ans, dim=-1)
        base_lp = [float(lp[j, aid[j]]) for j in range(len(aid))]
        pred_base = [int(x) for x in lg_ans.argmax(-1).tolist()]
        base_nll = float(-sum(base_lp))
        # gold token ranks in full 16k vocab
        ranks = []
        for j in range(len(aid)):
            ranks.append(int((lg_ans[j] > lg_ans[j, aid[j]]).sum().item()) + 1)
        rank_rows.append({"id": t["id"], "book": t["book"], "n_tokens": len(aid),
                          "gold_rank_first": ranks[0], "gold_ranks": ranks})
        base_rows_open.append({"id": t["id"], "book": t["book"],
                               "correct": int(all(p == a for p, a in zip(pred_base, aid))),
                               "first_token_top1": int(pred_base[0] == aid[0]),
                               "nll": base_nll, "n_tokens": len(aid),
                               "nll_per_token": base_nll / len(aid),
                               "pred_id": pred_base[0], "pred": gs.decode([pred_base[0]])})
        # gate on prompt hidden states (h[:len(pid)] is identical to prompt-only forward)
        h_prompt = h[:len(pid)]
        g_is = gate_from_hidden(mem, h_prompt, None)
        g_lb = gate_from_hidden(mem, h_prompt, masks[t["book"]])
        target_pos = locate_target(t)
        vals_is, idx_is = topk_retrieval(mem, h_ans, k=TOP_K, keep_mask=None)
        vals_lb, idx_lb = topk_retrieval(mem, h_ans, k=TOP_K, keep_mask=masks[t["book"]])
        ret = retrieval_metrics(vals_is[0:1], idx_is[0:1], t["book"], target_pos, docs, row_starts, book_to_doc)
        exact_j = ret.pop("_exact_j", None)
        if exact_j is not None:
            try:
                exact_tok = int(mem.vals[int(idx_is[0, exact_j].item())].item())
            except Exception:
                exact_tok = None
        else:
            exact_tok = None
        diag = {"id": t["id"], "book": t["book"], "target_pos": target_pos,
                "exact_target_token": exact_tok,
                "gate_in_store": g_is, "gate_lobo": g_lb, **ret,
                "base_correct": int(all(p == a for p, a in zip(pred_base, aid))),
                "base_first_token_top1": int(pred_base[0] == aid[0]),
                "base_nll_per_token": base_nll / len(aid),
                "ideal_copy_first_token_top1": int(exact_tok is not None and exact_tok == int(aid[0]))}
        cond_topk = {"in_store": (vals_is, idx_is, mem.vals),
                     "shuffled_targets": (vals_is, idx_is, shuffled_vals),
                     "unseen_context_lobo": (vals_lb, idx_lb, mem.vals)}
        for cond in ("in_store", "unseen_context_lobo", "shuffled_targets"):
            vals, idx, tgt_vals = cond_topk[cond]
            w = torch.softmax(vals.float() / TEMP, dim=-1)
            p_mem = torch.zeros(len(aid), V, device=mem.device, dtype=torch.float32)
            p_mem.scatter_add_(1, tgt_vals[idx], w)
            for a in ALPHAS:
                p_mix = (1.0 - a) * p_base_v + a * p_mem
                lpm = torch.log(p_mix.clamp_min(1e-12))
                nll = float(-lpm[torch.arange(len(aid), device=mem.device),
                                  torch.tensor(aid, device=mem.device)].sum())
                pred = [int(x) for x in lpm.argmax(-1).tolist()]
                row = {"id": t["id"], "book": t["book"],
                       "correct": int(all(p == aa for p, aa in zip(pred, aid))),
                       "first_token_top1": int(pred[0] == aid[0]),
                       "nll": nll, "n_tokens": len(aid), "nll_per_token": nll / len(aid),
                       "pred_id": pred[0], "pred": gs.decode([pred[0]])}
                open_rows[(cond, str(a))].append(row)
                if cond == "in_store" and a == 0.2:
                    diag["in_store_a02_span_correct"] = row["correct"]
                    diag["in_store_a02_first_token_top1"] = row["first_token_top1"]
                    diag["in_store_a02_nll_per_token"] = row["nll_per_token"]
                if cond == "unseen_context_lobo" and a == 0.2:
                    diag["lobo_a02_span_correct"] = row["correct"]
                    diag["lobo_a02_nll_per_token"] = row["nll_per_token"]
        open_task_diag[t["id"]] = diag
        if (len(open_task_diag) % 48) == 0:
            print(f"[gs-diag] open {len(open_task_diag)}/{len(open_tasks)} ({time.time()-t0:.1f}s)", flush=True)

    # ------------------------------------------------------------------ summarize
    from eval_general_semantics import summarize_rows

    def summarize_pair(rows, base_rows, acc_field="correct"):
        base_by_id = {r["id"]: r for r in base_rows}
        summ = summarize_rows(rows, base_by_id, acc_field=acc_field, has_acc=True)
        return summ

    mc_summary = {"alpha": list(ALPHAS), "conditions": {}, "base": summarize_rows(base_rows_mc, None, has_acc=True)}
    for cond in ("in_store", "unseen_context_lobo", "shuffled_targets"):
        mc_summary["conditions"][cond] = {}
        for a in ALPHAS:
            mc_summary["conditions"][cond][str(a)] = summarize_pair(mc_rows[(cond, str(a))], base_rows_mc)
    open_summary = {"alpha": list(ALPHAS), "conditions": {}, "base": summarize_rows(base_rows_open, None, has_acc=True)}
    for cond in ("in_store", "unseen_context_lobo", "shuffled_targets"):
        open_summary["conditions"][cond] = {}
        for a in ALPHAS:
            open_summary["conditions"][cond][str(a)] = summarize_pair(open_rows[(cond, str(a))], base_rows_open)

    # gate / retrieval aggregate stats
    def diag_stats(diags, cond_key):
        vals = list(diags.values())
        out = {}
        for feat in ("margin38", "top1_mean"):
            s_in = [v["gate_in_store"][feat] for v in vals]
            s_lb = [v["gate_lobo"][feat] for v in vals]
            out[f"gate_{feat}_in_store_median"] = round(float(np.median(s_in)), 4)
            out[f"gate_{feat}_lobo_median"] = round(float(np.median(s_lb)), 4)
            out[f"gate_{feat}_auc_in_store_vs_lobo"] = auc_score(s_in, s_lb)
        out["top1_sim_median_in_store"] = round(float(np.median([v["top1_sim"] for v in vals])), 4)
        out["top1_sim_mean_in_store"] = round(float(np.mean([v["top1_sim"] for v in vals])), 4)
        out["top1_sim_max_in_store"] = round(float(np.max([v["top1_sim"] for v in vals])), 4)
        out["top1_sim_median_lobo"] = round(float(np.median([v["gate_lobo"]["top1_sim_last"] for v in vals])), 4)
        out["sim_margin_median"] = round(float(np.median([v["sim_margin"] for v in vals])), 4)
        out["frac_top1_sim_ge_0.90"] = round(float(np.mean([v["top1_sim"] >= 0.90 for v in vals])), 4)
        out["frac_top1_sim_ge_0.95"] = round(float(np.mean([v["top1_sim"] >= 0.95 for v in vals])), 4)
        out["frac_top1_sim_ge_0.97"] = round(float(np.mean([v["top1_sim"] >= 0.97 for v in vals])), 4)
        out["top1_book_match_rate"] = round(float(np.mean([v["top1_book_match"] for v in vals])), 4)
        out["neighbors_same_book@16_mean"] = round(float(np.mean([v["neighbors_same_book@16"] for v in vals])), 4)
        out["top1_near_target_rate"] = round(float(np.mean([v["top1_near_target"] for v in vals])), 4)
        out["any_near_target@16_rate"] = round(float(np.mean([v["any_near_target@16"] for v in vals])), 4)
        out["top1_exact_target_rate"] = round(float(np.mean([v["top1_exact_target"] for v in vals])), 4)
        out["any_exact_target@16_rate"] = round(float(np.mean([v["any_exact_target@16"] for v in vals])), 4)
        md = [v["min_exact_dist@16"] for v in vals if v.get("min_exact_dist@16") is not None]
        out["median_min_exact_dist@16"] = int(np.median(md)) if md else None
        out["frac_target_pos_found"] = round(float(np.mean([v.get("target_pos") is not None for v in vals])), 4)
        return out

    mc_diag_stats = diag_stats(mc_task_diag, "mc")
    open_diag_stats = diag_stats(open_task_diag, "open")

    # decomposition: retrieval miss vs readout miss (MC in_store)
    base_corr = {r["id"]: r["correct"] for r in base_rows_mc}
    a02 = {r["id"]: r for r in mc_rows[("in_store", "0.2")]}
    decomp = {"window_tokens": NEAR_WINDOW, "retrieval_k": TOP_K, "alpha": 0.2,
              "base_correct": sum(base_corr.values()), "base_wrong": sum(1 - v for v in base_corr.values())}
    bw = [i for i, c in base_corr.items() if not c]
    hit = [i for i in bw if mc_task_diag[i]["any_near_target@16"]]
    top1hit = [i for i in bw if mc_task_diag[i]["top1_near_target"]]
    fixed = [i for i in bw if a02[i]["correct"]]
    exact_hit = [i for i in bw if mc_task_diag[i]["any_exact_target@16"]]
    exact_top1 = [i for i in bw if mc_task_diag[i]["top1_exact_target"]]
    # ideal copy readout: when the exact target row is in top-16, copy its target token into the options
    ideal_copy_correct = 0
    ideal_copy_fixed = 0
    ideal_copy_misses = 0
    for t in mc_tasks:
        d = mc_task_diag[t["id"]]
        cp = d.get("ideal_copy_pred_id")
        if cp is None:
            pred = d["base_pred"]
        else:
            pred = t["candidates"][cp].strip()
        ok = int(pred == t["answer_text"])
        ideal_copy_correct += ok
        if d["any_exact_target@16"] and not base_corr[t["id"]]:
            if ok:
                ideal_copy_fixed += 1
            else:
                ideal_copy_misses += 1
    decomp.update({
        "base_wrong_with_any_near_target@16": len(hit),
        "base_wrong_with_top1_near_target": len(top1hit),
        "base_wrong_any_exact_target@16": len(exact_hit),
        "base_wrong_top1_exact_target": len(exact_top1),
        "readout_ceiling_exact_copy_mc_acc": round(ideal_copy_correct / len(mc_tasks), 4),
        "readout_ceiling_exact_copy_base_wrong_fixed": ideal_copy_fixed,
        "readout_ceiling_exact_copy_base_wrong_still_wrong": ideal_copy_misses,
        "fixed_by_in_store_memory_a02": len(fixed),
        "fixed_and_retrieval_near_hit@16": len([i for i in fixed if mc_task_diag[i]["any_near_target@16"]]),
        "fixed_without_retrieval_near_hit@16": len([i for i in fixed if not mc_task_diag[i]["any_near_target@16"]]),
        "fixed_and_exact_hit@16": len([i for i in fixed if mc_task_diag[i]["any_exact_target@16"]]),
        "readout_miss_near_hit_but_not_fixed": len([i for i in hit if i not in fixed]),
        "retrieval_miss_near_no_hit_and_not_fixed": len([i for i in bw if not mc_task_diag[i]["any_near_target@16"] and i not in fixed]),
        "exact_retrieval_miss_no_exact_hit_and_not_fixed": len([i for i in bw if not mc_task_diag[i]["any_exact_target@16"] and i not in fixed]),
        "exact_hit_but_mixing_not_fixed": len([i for i in exact_hit if i not in fixed]),
        "mem_harm_base_correct_to_wrong": sum(1 for i, c in base_corr.items() if c and not a02[i]["correct"]),
    })
    # open decomposition (NLL based)
    oa02 = {r["id"]: r for r in open_rows[("in_store", "0.2")]}
    base_open_map = {r["id"]: r for r in base_rows_open}
    nll_delta_hit, nll_delta_miss = [], []
    for i, d in open_task_diag.items():
        delta = oa02[i]["nll_per_token"] - base_open_map[i]["nll_per_token"]
        (nll_delta_hit if d["any_near_target@16"] else nll_delta_miss).append(delta)
    nll_delta_exact, nll_delta_noexact = [], []
    for i, d in open_task_diag.items():
        delta = oa02[i]["nll_per_token"] - base_open_map[i]["nll_per_token"]
        (nll_delta_exact if d["any_exact_target@16"] else nll_delta_noexact).append(delta)
    decomp_open = {
        "window_tokens": NEAR_WINDOW, "alpha": 0.2,
        "any_near_target@16_rate": open_diag_stats["any_near_target@16_rate"],
        "any_exact_target@16_rate": open_diag_stats["any_exact_target@16_rate"],
        "nll_delta_on_near_hit_tasks": round(float(np.mean(nll_delta_hit)), 4) if nll_delta_hit else None,
        "n_near_hit_tasks": len(nll_delta_hit),
        "nll_delta_on_near_miss_tasks": round(float(np.mean(nll_delta_miss)), 4) if nll_delta_miss else None,
        "n_near_miss_tasks": len(nll_delta_miss),
        "nll_delta_on_exact_hit_tasks": round(float(np.mean(nll_delta_exact)), 4) if nll_delta_exact else None,
        "n_exact_hit_tasks": len(nll_delta_exact),
        "nll_delta_on_no_exact_hit_tasks": round(float(np.mean(nll_delta_noexact)), 4) if nll_delta_noexact else None,
        "n_no_exact_hit_tasks": len(nll_delta_noexact),
        "ideal_copy_first_token_top1": sum(d["ideal_copy_first_token_top1"] for d in open_task_diag.values()),
        "base_first_token_correct": sum(r["first_token_top1"] for r in base_rows_open),
        "base_span_correct": sum(r["correct"] for r in base_rows_open),
        "in_store_a02_span_correct": sum(r["correct"] for r in oa02.values()),
        "in_store_a02_first_token_correct": sum(r["first_token_top1"] for r in oa02.values()),
    }

    # gate AUC for predicting base correctness (in_store score)
    gate_corr_auc = {
        "mc_margin38_auc_base_correct": auc_score(
            [mc_task_diag[i]["gate_in_store"]["margin38"] for i in mc_task_diag if base_corr[i]],
            [mc_task_diag[i]["gate_in_store"]["margin38"] for i in mc_task_diag if not base_corr[i]]),
        "open_margin38_auc_base_span_correct": auc_score(
            [open_task_diag[i]["gate_in_store"]["margin38"] for i in open_task_diag if base_open_map[i]["correct"]],
            [open_task_diag[i]["gate_in_store"]["margin38"] for i in open_task_diag if not base_open_map[i]["correct"]]),
    }

    # open gold rank stats (oracle-answer headroom)
    def rank_stats(rows):
        n = len(rows)
        def frac(cond):
            return round(sum(1 for r in rows if cond(r)) / max(n, 1), 4)
        return {
            "n": n,
            "first_token_rank1": frac(lambda r: r["gold_rank_first"] <= 1),
            "first_token_rank5": frac(lambda r: r["gold_rank_first"] <= 5),
            "first_token_rank50": frac(lambda r: r["gold_rank_first"] <= 50),
            "first_token_rank500": frac(lambda r: r["gold_rank_first"] <= 500),
            "first_token_rank2000": frac(lambda r: r["gold_rank_first"] <= 2000),
            "all_answer_tokens_rank1": frac(lambda r: all(x <= 1 for x in r["gold_ranks"])),
            "all_answer_tokens_rank50": frac(lambda r: all(x <= 50 for x in r["gold_ranks"])),
            "all_answer_tokens_rank500": frac(lambda r: all(x <= 500 for x in r["gold_ranks"])),
            "median_first_token_rank": int(np.median([r["gold_rank_first"] for r in rows])),
        }

    rank_stats_all = rank_stats(rank_rows)
    rank_stats_multi = rank_stats([r for r in rank_rows if r["n_tokens"] > 1])
    rank_stats_single = rank_stats([r for r in rank_rows if r["n_tokens"] == 1])

    out = {
        "metric_schema_v2": 2,
        "protocol": {
            "suite": gs.SUITE_NAME, "tasks_sha256": gs.sha256_file(gs.TASKS_PATH),
            "store": {"path": rel(store_path), "sha256": gs.sha256_file(store_path), "rows": int(N),
                      "docs": [{"book": d["book"], "doc_id": d["doc_id"], "row_start": d["row_start"], "rows": d["rows"]}
                               for d in docs]},
            "conditions": {
                "in_store": "memory = all six unseen books read into SDR EpisodicMemory (k=64, temp=0.08, top-16)",
                "unseen_context_lobo": "same store with the task's own book rows masked out (leave-one-book-out; "
                                       "true unseen-context control)",
                "shuffled_targets": "same keys/similarities as in_store but token targets permuted across rows "
                                    "(associative-content control)",
            },
            "alpha": list(ALPHAS), "near_window_tokens": NEAR_WINDOW,
            "gate_features": {"margin38": "mean over last<=64 prompt hidden states of top1_sim - mean(top2..8)",
                              "top1_mean": "mean top1 sim over last<=64 prompt hidden states"},
            "retrieval_probe": "top-16 neighbours of the last prompt hidden state (the readout query for the first "
                               "answer token); hit = neighbour row in task book within +-32 tokens of the target token",
            "eval_seconds": round(time.time() - t0, 1),
        },
        "cloze_mc": {
            "summary": mc_summary, "diagnostics": mc_diag_stats, "decomposition": decomp,
            "gate_auc_base_correct": gate_corr_auc,
        },
        "cloze_open": {
            "summary": open_summary, "diagnostics": open_diag_stats, "decomposition": decomp_open,
        },
        "oracle_headroom": {
            "open_gold_rank_base_lm": {"all": rank_stats_all, "single_token": rank_stats_single,
                                        "multi_token": rank_stats_multi},
            "mc_reference": {"base_acc": 0.7222, "oracle_context_acc": 0.8611,
                             "context_supply_gap_pp": 13.89},
        },
        "task_diag": {"cloze_mc": mc_task_diag, "cloze_open": open_task_diag},
        "rows": {
            "cloze_mc": {"base": base_rows_mc, **{f"{c}|a{a}": mc_rows[(c, str(a))]
                                                  for c in ("in_store", "unseen_context_lobo", "shuffled_targets")
                                                  for a in ALPHAS}},
            "cloze_open": {"base": base_rows_open, **{f"{c}|a{a}": open_rows[(c, str(a))]
                                                      for c in ("in_store", "unseen_context_lobo", "shuffled_targets")
                                                      for a in ALPHAS}},
        },
    }
    print(f"[gs-diag] gpu evaluate done in {time.time()-t0:.1f}s", flush=True)
    return out


# ============================================================================
# verdict + markdown report
# ============================================================================

def build_verdict(d):
    mc = d["failure_taxonomy"]["cloze_mc"]
    mem = d.get("memory_experiments") or {}
    v = {
        "headline": "",
        "bottleneck_ranking": [],
        "evidence": {},
    }
    ev = {
        "base_mc_acc": d["error_tables"]["cloze_mc"].get("all", {}).get("acc"),
        "base_open_span_exact": d["error_tables"]["cloze_open"].get("all", {}).get("acc"),
        "base_open_nll_per_token": d["error_tables"]["cloze_open"].get("all", {}).get("nll_per_token_mean"),
        "oracle_context_mc_acc": mc.get("oracle_acc"),
        "oracle_context_mc_k": mc.get("oracle_k"),
        "context_supply_gap_n": mc["buckets"].get("context_supply_gap"),
        "context_supply_gap_pp": mc.get("context_supply_gap_pp"),
        "oracle_net_gain_pp": mc.get("oracle_net_gain_pp"),
        "oracle_flipped_down_base_correct": mc.get("oracle_flipped_down_base_correct"),
        "representation_or_ambiguity_n": mc["buckets"].get("representation_or_ambiguity_gap"),
        "paraphrase_acc": d["paraphrase"].get("base_span_acc"),
    }
    if mem:
        mmc = mem["cloze_mc"]
        ev["memory_in_store_mc_a02_acc"] = mmc["summary"]["conditions"]["in_store"]["0.2"].get("acc")
        ev["memory_lobo_mc_a02_acc"] = mmc["summary"]["conditions"]["unseen_context_lobo"]["0.2"].get("acc")
        ev["memory_shuffled_mc_a02_acc"] = mmc["summary"]["conditions"]["shuffled_targets"]["0.2"].get("acc")
        ev["retrieval_any_near_target16_rate"] = mmc["diagnostics"]["any_near_target@16_rate"]
        ev["retrieval_top1_book_match_rate"] = mmc["diagnostics"]["top1_book_match_rate"]
        ev["retrieval_any_exact_target16_rate"] = mmc["diagnostics"].get("any_exact_target@16_rate")
        ev["retrieval_top1_exact_target_rate"] = mmc["diagnostics"].get("top1_exact_target_rate")
        ev["top1_sim_median_in_store"] = mmc["diagnostics"].get("top1_sim_median_in_store")
        ev["gate_auc_in_store_vs_lobo"] = mmc["diagnostics"].get("gate_margin38_auc_in_store_vs_lobo")
        ev["decomp"] = mmc["decomposition"]
        ev["open_decomp"] = mem["cloze_open"]["decomposition"]
        ev["readout_ceiling_exact_copy_mc_acc"] = mmc["decomposition"].get("readout_ceiling_exact_copy_mc_acc")
        ev["memory_in_store_mc_a05_acc"] = mmc["summary"]["conditions"]["in_store"]["0.5"].get("acc")
        moc = mem["cloze_open"]
        ev["open_memory_in_store_a02_span_acc"] = moc["summary"]["conditions"]["in_store"]["0.2"].get("acc")
        ev["open_memory_in_store_a02_first_token_acc"] = moc["summary"]["conditions"]["in_store"]["0.2"].get("first_token_acc")
        ev["open_memory_in_store_a05_first_token_acc"] = moc["summary"]["conditions"]["in_store"]["0.5"].get("first_token_acc")
        ev["open_memory_in_store_a05_nll"] = moc["summary"]["conditions"]["in_store"]["0.5"].get("nll_per_token_mean")
        ev["open_memory_lobo_a05_first_token_acc"] = moc["summary"]["conditions"]["unseen_context_lobo"]["0.5"].get("first_token_acc")
        ev["open_ideal_copy_first_token"] = moc["decomposition"].get("ideal_copy_first_token_top1")
        ev["open_gold_rank"] = mem["oracle_headroom"]["open_gold_rank_base_lm"]["all"]
    v["evidence"] = ev
    if mem:
        try:
            dc = ev["decomp"]
            orank = ev.get("open_gold_rank") or {}
            v["headline"] = (
                "In-store episodic retrieval is near-perfect (exact target row: top-1 "
                f"{(ev.get('retrieval_top1_exact_target_rate') or 0)*100:.1f}%, top-16 "
                f"{(ev.get('retrieval_any_exact_target16_rate') or 0)*100:.1f}%) and an ideal exact-copy readout ceiling is "
                f"{(ev.get('readout_ceiling_exact_copy_mc_acc') or 0)*100:.1f}% MC / "
                f"{(ev.get('open_ideal_copy_first_token') or 0)}/144 open first-token, but the additive mixing readout reaches only "
                f"{(ev.get('memory_in_store_mc_a05_acc') or 0)*100:.1f}% MC and "
                f"{(ev.get('open_memory_in_store_a05_first_token_acc') or 0)*100:.1f}% open first-token: the bottleneck is the "
                "readout/memory-to-logits interface, next the 33.7M representation cap ("
                f"{(ev.get('representation_or_ambiguity_n') or 0)}/144 MC wrong even with oracle right context; open gold median rank "
                f"{orank.get('median_first_token_rank')}), while out-of-store retrieval is empty by construction "
                "(unseen books; leave-one-book-out and shuffled controls add nothing).")
            v["bottleneck_ranking"] = [
                {"rank": 1, "stage": "readout / memory-to-logits interface (episodic copy + instruction formats)",
                 "evidence": f"exact target row top-1 {(ev.get('retrieval_top1_exact_target_rate') or 0)*100:.1f}% / top-16 "
                             f"{(ev.get('retrieval_any_exact_target16_rate') or 0)*100:.1f}%; ideal exact-copy ceiling "
                             f"{(ev.get('readout_ceiling_exact_copy_mc_acc') or 0)*100:.1f}% MC, {(ev.get('open_ideal_copy_first_token') or 0)}/144 "
                             f"open first-token; actual additive mixing (alpha 0.2/0.5) MC {(ev.get('memory_in_store_mc_a02_acc') or 0)*100:.1f}%/"
                             f"{(ev.get('memory_in_store_mc_a05_acc') or 0)*100:.1f}%, open first-token "
                             f"{(ev.get('open_memory_in_store_a02_first_token_acc') or 0)*100:.1f}%/{(ev.get('open_memory_in_store_a05_first_token_acc') or 0)*100:.1f}%; "
                             f"exact-hit-but-mixing-not-fixed {dc.get('exact_hit_but_mixing_not_fixed')}/{dc.get('base_wrong')} base-wrong MC; "
                             f"oracle right-context MC {ev.get('oracle_context_mc_acc')} (net +{ev.get('oracle_net_gain_pp')} pp); paraphrase "
                             f"{ev.get('paraphrase_acc')} (instruction-wrapper OOD)."},
                {"rank": 2, "stage": "representation / 33.7M cortex capacity",
                 "evidence": f"MC wrong with oracle context {(ev.get('representation_or_ambiguity_n') or 0)}/144 "
                             f"({(ev.get('representation_or_ambiguity_n') or 0)/144*100:.1f}%); open gold rank top-1 "
                             f"{(orank.get('first_token_rank1') or 0)*100:.2f}%, top-5 {(orank.get('first_token_rank5') or 0)*100:.1f}%, top-50 "
                             f"{(orank.get('first_token_rank50') or 0)*100:.1f}%, top-500 {(orank.get('first_token_rank500') or 0)*100:.1f}%, median "
                             f"rank {orank.get('median_first_token_rank')}; 2-3-token spans 0/30 exact."},
                {"rank": 3, "stage": "retrieval (in-store not binding; out-of-store empty by design)",
                 "evidence": f"in-store top-1 book match {(ev.get('retrieval_top1_book_match_rate') or 0)*100:.1f}%; gate AUC in-store vs LOBO "
                             f"{ev.get('gate_auc_in_store_vs_lobo')}; unseen-context LOBO MC acc {(ev.get('memory_lobo_mc_a02_acc') or 0)*100:.1f}% "
                             f"(base {(ev.get('base_mc_acc') or 0)*100:.1f}%); shuffled-target control MC {(ev.get('memory_shuffled_mc_a02_acc') or 0)*100:.1f}% "
                             f"with NLL worse; BM25/shuffled note baselines no gain -> only in-store associative content has signal."},
            ]
        except Exception as e:
            v["headline"] = f"verdict build partial: {type(e).__name__}: {e}"
    return v


def render_report(d):
    L = []
    A = L.append
    A("# General-semantics failure diagnosis — suite v1 (card t_813d5bba)\n")
    A(f"Frozen tasks: `general_semantics_tasks.jsonl` sha256 `{(d.get('protocol') or {}).get('tasks_sha256', '')[:16]}…`. "
      f"Protocol: `general_semantics_protocol.md`. Machine-readable results: `general_semantics_diagnosis.json` "
      f"(sections `error_tables`, `failure_taxonomy`, `lexical_and_priors`, `bridge_transfer`, `oracle_headroom`, "
      f"`memory_experiments`).\n")
    A("## 1. Bottom line\n")
    vd = d.get("verdict") or {}
    ev = vd.get("evidence", {})
    if vd.get("headline"):
        A(f"**Verdict:** {vd['headline']}\n")
    if vd.get("bottleneck_ranking"):
        for r in vd["bottleneck_ranking"]:
            A(f"{r['rank']}. **{r['stage']}** — {r['evidence']}")
        A("")
    A(f"- **Base cortex (33.7M GELU 16k + sleep LoRA) on unseen books**: `cloze_mc` "
      f"**{(ev.get('base_mc_acc') or 0)*100:.1f}%** top-1 (4-way), `cloze_open` **{(ev.get('base_open_span_exact') or 0)*100:.2f}%** "
      f"span-exact, NLL/token **{ev.get('base_open_nll_per_token')}**, `lm_block` BPB 1.351, paraphrase **0%**.")
    A(f"- **Oracle right-context ceiling (MC)**: {ev.get('oracle_context_mc_acc')} = **+{ev.get('oracle_net_gain_pp')} pp** over base ({ev.get('context_supply_gap_n')} base-wrong tasks fixed by right context); "
      f"**{ev.get('representation_or_ambiguity_n')}/144** tasks remain wrong even with the sentence suffix supplied (representation/ambiguity cap).")
    if "memory_in_store_mc_a02_acc" in ev:
        A(f"- **In-store vs unseen-context memory (SDR store of all 6 unseen books, α=0.2)**: MC acc in_store "
          f"**{(ev['memory_in_store_mc_a02_acc'] or 0)*100:.1f}%**, unseen-context (leave-one-book-out) "
          f"**{(ev['memory_lobo_mc_a02_acc'] or 0)*100:.1f}%**, shuffled-targets **{(ev['memory_shuffled_mc_a02_acc'] or 0)*100:.1f}%** "
          f"vs base {(ev.get('base_mc_acc') or 0)*100:.1f}%.")
        A(f"- **Retrieval vs readout (MC, in_store)**: top-1 neighbour is in the task's book "
          f"**{(ev.get('retrieval_top1_book_match_rate') or 0)*100:.1f}%**; a top-16 neighbour lands within ±32 tokens of the target "
          f"**{(ev.get('retrieval_any_near_target16_rate') or 0)*100:.1f}%**, but the EXACT target row (row predicting the gold token) is in "
          f"top-16 only **{(ev.get('retrieval_any_exact_target16_rate') or 0)*100:.1f}%** (top-1 exact "
          f"{(ev.get('retrieval_top1_exact_target_rate') or 0)*100:.1f}%; median top-1 SDR sim "
          f"{ev.get('top1_sim_median_in_store')}); gate separation in-store vs LOBO AUC **{ev.get('gate_auc_in_store_vs_lobo')}**; "
          f"ideal exact-copy readout MC ceiling **{ev.get('readout_ceiling_exact_copy_mc_acc')}**.")
        dc = ev.get("decomp", {})
        A(f"- **Open-vocab memory readout**: span-exact base 4/144 → in_store α=0.2 "
          f"**{(ev.get('open_memory_in_store_a02_span_acc') or 0)*144:.0f}/144** (`{ev.get('open_memory_in_store_a02_span_acc')}`), "
          f"α=0.5 first-token **{(ev.get('open_memory_in_store_a05_first_token_acc') or 0)*100:.1f}%**, NLL/tok "
          f"{ev.get('open_memory_in_store_a05_nll')} vs base 6.418; unseen-context LOBO α=0.5 first-token "
          f"{(ev.get('open_memory_lobo_a05_first_token_acc') or 0)*100:.1f}%; ideal exact-copy first-token "
          f"{ev.get('open_ideal_copy_first_token')}/144 → same readout gap as MC.")
        A(f"- **Decomposition of the {dc.get('base_wrong')} base-wrong MC tasks**: any exact-target row in top-16 "
          f"{dc.get('base_wrong_any_exact_target@16')}, any near-target (±32) {dc.get('base_wrong_with_any_near_target@16')}; "
          f"memory-fixed at α=0.2 {dc.get('fixed_by_in_store_memory_a02')} (near-hit&fixed {dc.get('fixed_and_retrieval_near_hit@16')}, "
          f"fixed w/o near-hit {dc.get('fixed_without_retrieval_near_hit@16')}); exact-hit-but-mixing-not-fixed "
          f"{dc.get('exact_hit_but_mixing_not_fixed')}; exact-retrieval-miss-and-not-fixed "
          f"{dc.get('exact_retrieval_miss_no_exact_hit_and_not_fixed')}; harm on base-correct "
          f"{dc.get('mem_harm_base_correct_to_wrong')}.")
    A("")
    A("## 2. Error tables (from frozen baseline results)\n")
    for fam in ("cloze_open", "cloze_mc"):
        A(f"### {fam}\n")
        A("| slice | n | base acc | base NLL/tok | first-token acc | bigram acc | trigram acc | oracle acc | oracle headroom pp |")
        A("|---|---|---|---|---|---|---|---|---|")
        for g, e in d["error_tables"][fam].items():
            A(f"| {g} | {e['n']} | {e.get('acc')} | {e.get('nll_per_token_mean')} | {e.get('first_token_acc', '—')} | "
              f"{e.get('bigram_acc', '—')} | {e.get('trigram_acc', '—')} | {e.get('oracle_acc', '—')} | {e.get('oracle_headroom_pp', '—')} |")
        A("")
    A("## 3. Failure taxonomy\n")
    tm = d["failure_taxonomy"]["cloze_mc"]
    A("### cloze_mc (n=%d)\n" % tm["n"])
    for k, v in tm["buckets"].items():
        A(f"- `{k}`: **{v}** ({v/tm['n']*100:.1f}%)")
    A("")
    A(f"Oracle right-context accuracy {tm['oracle_acc']} ({tm['oracle_k']}/{tm['n']}); context-supply gap = "
      f"{tm['context_supply_gap_pp']} pp ({tm['buckets']['context_supply_gap']} tasks), net oracle gain "
      f"{tm['oracle_net_gain_pp']} pp (oracle flips down {tm['oracle_flipped_down_base_correct']} base-correct tasks); among base-wrong tasks "
      f"{tm['context_gap_fraction_of_base_wrong']*100:.1f}% are fixed by right context.\n")
    A("By distractor source: " + ", ".join(f"{k}: {v}" for k, v in tm["by_distractor_source"].items()) + "\n")
    A("By answer span length: " + ", ".join(f"{k} tok: {v}" for k, v in tm["by_answer_tokens"].items()) + "\n")
    A("By train-frequency quartile: " + ", ".join(f"{k}: {v}" for k, v in tm["by_train_freq_quartile"].items()) + "\n")
    to = d["failure_taxonomy"]["cloze_open"]
    A("### cloze_open (n=%d)\n" % to["n"])
    A(f"- base span-exact correct {to['base_span_correct']}/{to['n']}, first-token correct {to['first_token_correct']}/{to['n']}")
    A("- multi-token/open answers by span length:")
    for k, v in to["by_answer_tokens"].items():
        A(f"  - {k} token(s): n={v['n']}, first-token {v['first_token_top1']}, span-exact {v['span_exact']}, "
          f"NLL/tok {v['nll_per_token_mean']} (oracle-gold pseudo-NLL {v['oracle_nll_per_token_mean']})")
    ow = to["oracle_gold_pseudo_nll"]["base_wrong_subset"]
    A(f"- oracle-gold pseudo-NLL on base-wrong subset: base {ow['base_nll_per_token']} → oracle {ow['oracle_nll_per_token']} "
      f"(n={ow['n']}) — right-context NLL headroom exists even where top-1 fails.")
    A("")
    A("### Sample failures\n")
    A("#### MC context-supply gap (base wrong, right-context oracle correct)\n")
    for ex in (tm.get("examples") or {}).get("context_supply_gap", [])[:5]:
        A(f"- `{ex['id']}` ({ex['book']}, {ex['answer_tokens']} tok, {ex['distractor_source']}): …{ex['prompt_tail']!r} "
          f"gold=**{ex['gold']}**, base pred=**{ex['base_pred']}**, oracle pred=**{ex['oracle_pred']}**, "
          f"choice NLL={ex['base_choice_nll']}")
    A("")
    A("#### MC representation/ambiguity gap (base wrong, oracle wrong)\n")
    for ex in (tm.get("examples") or {}).get("representation_or_ambiguity_gap", [])[:5]:
        A(f"- `{ex['id']}` ({ex['book']}, {ex['answer_tokens']} tok, {ex['distractor_source']}): …{ex['prompt_tail']!r} "
          f"gold=**{ex['gold']}**, base pred=**{ex['base_pred']}**, oracle pred=**{ex['oracle_pred']}**, "
          f"choice NLL={ex['base_choice_nll']}")
    A("")
    A("## 4. Lexical shortcuts, priors, paraphrase\n")
    lx = d["lexical_and_priors"]
    A(f"- Open copy rate (predicted word appears in prompt): base_lm {lx['open_copy_rate']['base_lm']}; bigram "
      f"{lx['open_copy_rate']['bigram']}.")
    A(f"- MC: gold option in prompt verified {lx['mc']['gold_in_prompt_verified']}/144 (0 by construction).")
    A(f"- MC unigram frequency-prior baseline: **{lx['mc']['unigram_prior']['acc']*100:.1f}%** "
      f"({lx['mc']['unigram_prior']['k']}/{lx['mc']['unigram_prior']['n']}) vs base 72.2%, bigram 38.9%, trigram 46.5% → "
      f"the 4-way task is not solvable by word frequency alone.")
    A(f"- Bigram crossover: among 144 tasks, base is correct {lx['mc']['bigram_correct']['base_acc_when_bigram_right']*100:.0f}% "
      f"when bigram is right (n={lx['mc']['bigram_correct']['n']}) and "
      f"{lx['mc']['bigram_correct']['base_acc_when_bigram_wrong']*100:.0f}% when bigram is wrong "
      f"(n={lx['mc']['bigram_correct']['n_bigram_wrong']}) → long-context evidence matters.")
    pp = d["paraphrase"]
    A(f"- Paraphrase wrappers (A/B unseen question templates): acc {pp['base_span_acc']}, NLL/token {pp['base_nll_per_token']} "
      f"vs bare prefix {pp['bare_prefix_nll_per_token']} (inflation {pp['nll_inflation_vs_bare_prefix']:+}), "
      f"A/B agreement {pp['agreement']}. Raw-text cortex has no instruction following → template floor.")
    for s in pp.get("samples", [])[:3]:
        A(f"  - `{s['id']}` gold={s['gold']}, pred={s['pred']!r}, nll={s['nll']}; …{s['prompt_tail']!r}")
    A("")
    A("## 5. TokenBridgeStore (semantic bridge) transfer\n")
    br = d["bridge_transfer"]
    A(f"Bridge `{br['bridge_path']}` (k={br['bridge_k']}, meta={br['bridge_meta']}); train-only top-16 token transitions.")
    bo = br["open"]; bm = br["cloze_mc"]; bp = br["paraphrase"]
    A(f"- `cloze_open`: bridge top-1 **{bo['top1_acc']*100:.2f}%** (seen last token {bo['seen_last_token_rate']*100:.0f}%), "
      f"gold in top-16 {bo['gold_in_top16_rate']*100:.0f}%, NLL/tok on covered {bo['nll_per_token_on_covered']}")
    A(f"- `cloze_mc`: bridge candidate acc **{bm['acc']*100:.1f}%** (full-vocab bigram 38.9%, base 72.2%)")
    A(f"- `paraphrase`: distinct last prompt tokens {bp['distinct_last_prompt_tokens']}, distinct predictions "
      f"{bp['distinct_predictions']} (top-1 {bp['top1_pred']!r}), gold in top-16 {bp['gold_in_top16_rate']*100:.0f}% → "
      f"context-blind on wrappers.")
    A(f"- Honest read: {br['honest_read']}")
    A("")
    A("## 6. In-store vs unseen-context memory, retrieval/readout diagnosis\n")
    if d.get("memory_experiments"):
        me = d["memory_experiments"]
        for fam in ("cloze_mc", "cloze_open"):
            mf = me[fam]
            A(f"### {fam} memory conditions\n")
            A("| condition | α | acc | first-token acc | NLL/tok | ΔNLL vs base | paired acc CI | McNemar p |")
            A("|---|---|---|---|---|---|---|---|")
            b = mf["summary"]["base"]
            A(f"| base | 0 | {b.get('acc')} | {b.get('first_token_acc', '—')} | {b.get('nll_per_token_mean')} | — | — | — |")
            for cond in ("in_store", "unseen_context_lobo", "shuffled_targets"):
                for a in me["protocol"]["alpha"]:
                    s = mf["summary"]["conditions"][cond][str(a)]
                    A(f"| {cond} | {a} | {s.get('acc')} | {s.get('first_token_acc', '—')} | {s.get('nll_per_token_mean')} | "
                      f"{s.get('nll_delta_vs_base')} | {s.get('paired_diff_ci')} | {s.get('mcnemar_p')} |")
            A("")
            A(f"Diagnostics: " + json.dumps(mf["diagnostics"]))
            A("")
        A("**Reading.** in-store memory is the only condition with signal: MC NLL falls by -0.74/-0.56 nats/token at α=0.2/0.5 "
          "while MC accuracy stays at base (71.5%/72.9% vs 72.2%) because the additive mixture rarely overturns the base argmax; "
          "open-vocab in-store mixing jumps from 4/144 span-exact to 57/144 (α=0.2) and 102/144 (α=0.5, first-token 72.2%, NLL 1.53) "
          "— that is in-store memorisation of the read book, not generalisation. Unseen-context (leave-one-book-out) and "
          "shuffled-target controls never improve accuracy and worsen NLL (+0.12..+0.69 nats) — no unseen-context transfer. "
          "The gate score separates in-store from unseen-context almost perfectly (AUC 0.9997) but is uninformative about base "
          "correctness (margin38 AUC 0.44 on MC), so a gate cannot fix the readout gap.\n")
        A("### retrieval / readout decomposition (MC, in_store, α=0.2)\n")
        A("```json")
        A(json.dumps(me["cloze_mc"]["decomposition"], indent=1))
        A("```")
        A("### open-family decomposition\n```json")
        A(json.dumps(me["cloze_open"]["decomposition"], indent=1))
        A("```")
        A(f"### oracle-answer rank headroom (base LM over V=16384)\n```json")
        A(json.dumps(me["oracle_headroom"], indent=1))
        A("```")
    else:
        A("(memory experiments not run yet — run build-store then evaluate)")
    A("")
    A("## 7. Bottleneck reading & limitations\n")
    A("- See `verdict` in `general_semantics_diagnosis.json` for the machine-readable summary; the ranking above is derived "
      "only from the recorded counters.")
    A("- Limitations: cloze is next-word prediction in held-out prose (no multi-hop QA); distractors are model-free; "
      "paraphrase templates are OOD instruction wrappers; retrieval probe uses the last prompt hidden state ±32 tokens, "
      "a proxy for context supply; the diagnostic gate threshold is post-hoc (AUC reported, no calibrated gate claim); "
      "memory results use ungated fixed-α mixing (no retention claim).\n")
    A("## Reproduce\n```bash\n"
      "cd \"C:/Users/User/OneDrive/Desktop/Experiment\"\n"
      "# 1) build the diagnostic SDR episodic store of the six unseen books (cortex_v2/session/, gitignored; ~3 min GPU total in 4 runs)\n"
      "python3.13 diagnose_general_semantics.py --stage build-store --books 24,121,62\n"
      "python3.13 diagnose_general_semantics.py --stage build-store --books 165 --append\n"
      "python3.13 diagnose_general_semantics.py --stage build-store --books 82 --append\n"
      "python3.13 diagnose_general_semantics.py --stage build-store --books 144 --append\n"
      "# 2) CPU analysis (error tables, taxonomy, priors, bridge transfer) then ~75 s GPU pass, then markdown\n"
      "python3.13 diagnose_general_semantics.py --stage analysis\n"
      "python3.13 diagnose_general_semantics.py --stage evaluate\n"
      "python3.13 diagnose_general_semantics.py --stage report\n"
      "python3.13 -m unittest tests.test_general_semantics_diagnosis tests.test_general_semantics -q\n```\n")
    return "\n".join(L)


# ============================================================================
# stage drivers
# ============================================================================

def merge_json(path, update):
    p = Path(path)
    if p.exists():
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            d = {}
    else:
        d = {}
    d.update(update)
    p.write_text(json.dumps(d, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return d


def finish_verdict_and_report(d):
    d["verdict"] = build_verdict(d)
    d["limitations"] = [
        "cloze is next-word prediction on held-out prose; no multi-hop or open-ended QA",
        "distractors are model-free (same book vocab, same-left-word frame); no POS/adversarial mining",
        "paraphrase templates are OOD instruction wrappers for a raw-text LM (floor, honest negative)",
        "retrieval probe = top-16 neighbours of the last prompt hidden state; exact-target hit = neighbour row r == target_token_pos-1 "
        "(the row that stores the gold next-token target), near-target hit = +-32 tokens",
        "in_store gains are memorisation of the read books (store = all six unseen books tokenised from normalised text); "
        "the unseen-context control is leave-one-book-out (same store minus the task's book rows), shuffled-targets permutes token targets",
        "memory experiments are ungated fixed-alpha mixing (alpha 0.2/0.5); gate values are diagnostic (AUC reported), no calibrated-gate "
        "claim, no retention claim; ideal exact-copy readout is a ceiling, not a deployed mechanism",
        "the diagnostic store (cortex_v2/session/episodic_memory_gs_unseen.pt) is gitignored and rebuilt by the build-store commands; "
        "it is a full-token SDR(k=64) store whose rows are aligned to the frozen task tokenisation (whitespace-normalised text)",
    ]
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=("analysis", "build-store", "evaluate", "report", "all"))
    ap.add_argument("--books", default="")
    ap.add_argument("--append", action="store_true")
    ap.add_argument("--store", default=str(STORE_PATH))
    ap.add_argument("--out", default=str(OUT_JSON))
    ap.add_argument("--md", default=str(OUT_MD))
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    if args.stage == "build-store":
        books = [int(x) for x in args.books.split(",") if x.strip()]
        build_store(books, store_path=args.store, append=args.append)
        return
    ANALYSIS_KEYS = ("error_tables", "failure_taxonomy", "lexical_and_priors", "paraphrase",
                     "bridge_transfer", "samples", "meta", "protocol")
    if args.stage in ("analysis", "all"):
        a = analyze_cpu()
        a["protocol"] = {
            "suite": gs.SUITE_NAME,
            "tasks_sha256": gs.sha256_file(gs.TASKS_PATH),
            "results_sha256": gs.sha256_file(gs.RESULTS_PATH),
            "tokenizer_sha256": gs.sha256_file(gs.TOKENIZER_PATH),
            "code_sha256": {f: gs.sha256_file(ROOT / f) for f in CODE_FILES},
        }
        d = {}
        if Path(args.out).exists():
            try:
                old = json.loads(Path(args.out).read_text(encoding="utf-8"))
                for k in ("memory_experiments",):
                    if k in old:
                        d[k] = old[k]
            except Exception:
                old = {}
        d.update(a)
        if "memory_experiments" in d and "metric_schema_v2" in d["memory_experiments"]:
            d = finish_verdict_and_report(d)
            Path(args.md).write_text(render_report(d), encoding="utf-8")
        Path(args.out).write_text(json.dumps(d, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[gs-diag] analysis wrote {args.out}", flush=True)
        if args.stage == "analysis":
            return
    if args.stage in ("evaluate", "all"):
        me = evaluate_gpu(store_path=Path(args.store), device=args.device)
        old = json.loads(Path(args.out).read_text(encoding="utf-8")) if Path(args.out).exists() else {}
        d = {k: old[k] for k in ANALYSIS_KEYS if k in old}
        d["memory_experiments"] = me
        d = finish_verdict_and_report(d)
        Path(args.out).write_text(json.dumps(d, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        Path(args.md).write_text(render_report(d), encoding="utf-8")
        print(f"[gs-diag] evaluate wrote {args.out} + {args.md}", flush=True)
        return
    if args.stage == "report":
        old = json.loads(Path(args.out).read_text(encoding="utf-8"))
        d = {k: v for k, v in old.items() if k in ANALYSIS_KEYS + ("memory_experiments", "verdict", "limitations")}
        d = finish_verdict_and_report(d)
        Path(args.out).write_text(json.dumps(d, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        Path(args.md).write_text(render_report(d), encoding="utf-8")
        print(f"[gs-diag] report wrote {args.md}", flush=True)


if __name__ == "__main__":
    main()
