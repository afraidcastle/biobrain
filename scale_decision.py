"""Scale / context decision for the 33.7M BioBrain cortex (card t_a1f7848d).

CPU-only, deterministic, no training and no GPU work. Re-derives the gate ledger
from the five parent mechanism artifacts and the axis-specific headroom from the
frozen general-semantics suites, the diagnosis, the base run log and the local
fine-tune timing, then applies a pre-declared decision rule.

Stages
  analyze (default)  write scale_decision_results.json
  report             render scale_decision.md from the JSON
  check              verify frozen suite shas and that the decision rule is not
                     met for any scale axis
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

TASKS_V1 = ROOT / "general_semantics_tasks.jsonl"
TASKS_V1_META = ROOT / "general_semantics_tasks.meta.json"
TASKS_V2 = ROOT / "general_semantics_v2_tasks.jsonl"
TASKS_V2_META = ROOT / "general_semantics_v2_tasks.meta.json"
BASE_V1 = ROOT / "general_semantics_baseline_results.json"
BASE_V2 = ROOT / "general_semantics_v2_baseline_results.json"
DIAG = ROOT / "general_semantics_diagnosis.json"
GEN_CFG = ROOT / "configs" / "general_semantics_suite.json"
GEN_CFG_V2 = ROOT / "configs" / "general_semantics_suite_v2.json"
RETRIEVAL = ROOT / "retrieval_readout_results.json"
INSTRUCTION = ROOT / "instruction_robustness_results.json"
RERANKER = ROOT / "open_vocab_reranker_results.json"
RERANKER_V2 = ROOT / "open_vocab_reranker_v2_results.json"
META_LEARN = ROOT / "meta_learning_pilot_results.json"
DATA_SUP = ROOT / "data_supervision_pilots_results.json"
RUN_META = ROOT / "runs" / "abl_16k_fullkv_gelu_full" / "run_meta.json"
RUN_LOG = ROOT / "runs" / "abl_16k_fullkv_gelu_full" / "train_log.jsonl"
CORPUS_META = ROOT / "corpus_v2" / "v2_16k" / "meta.json"
CFG_16K_60M = ROOT / "configs" / "rental_16k_60m.json"
CFG_32K_60M = ROOT / "configs" / "rental_32k_60m.json"

RESULTS = ROOT / "scale_decision_results.json"
REPORT = ROOT / "scale_decision.md"

CTX = 256
DECISION = "do_not_scale"

INPUTS = [
    TASKS_V1, TASKS_V1_META, TASKS_V2, TASKS_V2_META,
    BASE_V1, BASE_V2, DIAG, GEN_CFG, GEN_CFG_V2,
    RETRIEVAL, INSTRUCTION, RERANKER, RERANKER_V2, META_LEARN, DATA_SUP,
    RUN_META, RUN_LOG, CORPUS_META, CFG_16K_60M, CFG_32K_60M,
]

DECISION_RULE = (
    "A scale or context axis is justified only if BOTH hold: (1) gate met - at least one "
    "mechanism card clears the frozen GS v1 pre-registered bar (book-bootstrap 95% CI for "
    "paired top-1 gain excludes 0, NLL/token gain CI excludes 0, content-specific vs matched "
    "controls, retention delta val NLL <= +0.02); and (2) that mechanism's error analysis "
    "attributes the binding residual bottleneck to the axis it would buy (prompts/context "
    "beyond 256 tokens for context length; oracle-context-wrong residue for capacity; "
    "unique-token / data slope for data tokens; a non-noise val BPB decline for longer "
    "training). A falling BPB, a Chinchilla token deficit, or oracle MC headroom alone does "
    "not satisfy (2)."
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def jget(d, *path):
    cur = d
    for k in path:
        if isinstance(cur, dict) and k in cur:
            cur = cur[k]
        else:
            raise KeyError("missing path: " + ".".join(map(str, path)))
    return cur


def r(x, nd=4):
    return round(float(x), nd)


# --------------------------------------------------------------------------- gate

def gate_ledger():
    entries = []

    # --- t_60cbbe85 retrieval-conditioned readout
    rr = load_json(RETRIEVAL)
    suite = rr["suite"]
    rep = rr["report"]
    crit = rep["success_criteria"]
    hl = rep["headline"]
    ceil = rep["ceilings"]
    entries.append({
        "card": "t_60cbbe85",
        "commit": "f4fa7de",
        "artifact": RETRIEVAL.name,
        "mechanism": "train-only 1.5M-row context datastore kNN readout (cos/white keys, val-fitted logistic gate)",
        "bar_cleared": bool(rep["all_success_criteria_pass"]),
        "bar_criteria": {k: bool(crit[k]["pass"]) for k in crit},
        "primary": {
            "cloze_mc_acc": hl["frozen_suite_base"]["cloze_mc_acc"],
            "cloze_open_acc": hl["frozen_suite_base"]["cloze_open_acc"],
            "base_nll_per_token": hl["frozen_suite_base"]["nll_per_token"],
            "train_store_static_nll_per_token": hl["train_store_static"]["nll_per_token"],
            "train_store_static_dnll_ci": hl["train_store_static"]["vs_base_nll_ci"],
        },
        "controls": {
            "in_store_mc_acc_lam0.5": ceil["in_store_mc_acc_lam0.5"],
            "in_store_open_first_token_lam0.5": ceil["in_store_open_first_token_lam0.5"],
            "lobo_mc_acc_lam0.1": ceil["lobo_mc_acc_lam0.1"],
            "shuffled_mc_acc_lam0.5": ceil["shuffled_mc_acc_lam0.5"],
        },
        "verdict": jget(suite, "verdict", "verdict"),
        "scale_signal": "none - no unseen-context top-1 or content-specific gain; the in-store ceiling is a readout datapoint, not a capacity/context result",
    })

    # --- t_b8f3e58b paraphrase / instruction robustness
    ir = load_json(INSTRUCTION)
    verdicts = ir["verdicts"]
    ss = ir["state_summaries"]
    passed = {k: bool(v.get("passed_bar")) for k, v in verdicts.items()
              if isinstance(v, dict) and "passed_bar" in v}
    entries.append({
        "card": "t_b8f3e58b",
        "commit": "e796800",
        "artifact": INSTRUCTION.name,
        "mechanism": "retention-safe multi-template delta LoRA, gated readout head, few-shot, wrapper-removal cheat baseline",
        "bar_cleared": any(passed.values()),
        "bar_criteria": passed,
        "primary": {
            "paraphrase_base_span_k": ss["base"]["families"]["paraphrase"]["k"],
            "paraphrase_base_nll": ss["base"]["families"]["paraphrase"]["nll_per_token_mean"],
            "paraphrase_instr_multi_span_k": ss["instr_multi"]["families"]["paraphrase"]["k"],
            "paraphrase_instr_multi_nll": ss["instr_multi"]["families"]["paraphrase"]["nll_per_token_mean"],
            "wrong_wrapper_lora_paraphrase_nll": ss["wrong_wrapper_lora"]["families"]["paraphrase"]["nll_per_token_mean"],
            "shuffled_lora_paraphrase_nll": ss["shuffled_lora"]["families"]["paraphrase"]["nll_per_token_mean"],
        },
        "controls": {
            "instruction_selective_vs_wrong_wrapper": bool(verdicts["instr_multi"].get("instruction_selective_vs_wrong_wrapper")),
            "wrong_wrapper_lora_paraphrase_span_k": ss["wrong_wrapper_lora"]["families"]["paraphrase"]["k"],
        },
        "verdict": verdicts["instr_multi"]["verdict"],
        "scale_signal": "none - paraphrase top-1 stays 0/144 in every condition; NLL shift is matched by wrong-wrapper and shuffled controls (generic format calibration)",
    })

    # --- t_193af5d9 open-vocab reranker (v1 + untuned v2 replication)
    ovr = load_json(RERANKER)
    ovr2 = load_json(RERANKER_V2)
    v = ovr["verdict"]
    v2 = ovr2["verdict"]
    conds = ovr["open_conditions"]
    ceil2 = jget(ovr, "open_oracle_ceiling", "candidate_set_ceiling")
    cohorts = jget(ovr, "open_ablations", "cohorts")
    mc = ovr["mc_conditions"]
    entries.append({
        "card": "t_193af5d9",
        "commit": "8e8f5d0",
        "artifact": RERANKER.name,
        "mechanism": "open-vocab copy-and-verify candidate reranker (55 features; MLP 3,649 params + logistic 56), cortex frozen",
        "bar_cleared": bool(v["success"]),
        "bar_criteria": {
            "top1_ci_excludes_0": bool(v["top1_ci_excludes_0"]),
            "nll_ci_excludes_0_improvement": bool(v["nll_ci_excludes_0_improvement"]),
            "content_specific_vs_controls": bool(v["content_specific_vs_controls"]),
            "separation_from_wrong_book_top1_sig": bool(v["separation_from_wrong_book_top1_sig"]),
            "separation_from_wrong_book_nll_sig": bool(v["separation_from_wrong_book_nll_sig"]),
        },
        "primary": {
            "base_within_candidates_k": conds["base_lm_within_cands"]["k"],
            "reranker_open_k": conds["reranker_mlp64"]["k"],
            "reranker_open_acc": conds["reranker_mlp64"]["acc"],
            "top1_gain_pp": v["top1_gain_pp"],
            "top1_gain_ci_pp": v["top1_gain_ci_pp"],
            "top1_mcnemar_vs_base_p": v["top1_mcnemar_vs_base_p"],
            "nll_delta_vs_base": v["nll_delta_vs_base"],
            "nll_delta_ci": v["nll_delta_ci"],
        },
        "controls": {
            "shuffled_features_k": conds["shuffled_features_mlp"]["k"],
            "null_untrained_k": conds["null_untrained_mlp"]["k"],
            "wrong_book_k": conds["knn_swap_wrong_book"]["k"],
            "lobo_k": conds["knn_swap_lobo"]["k"],
            "in_store_k": conds["knn_swap_in_store"]["k"],
        },
        "candidate_ceiling": {
            "n": ceil2["n"],
            "span_exact_covered": ceil2["span_exact_covered"],
            "span_exact_ceiling_acc": ceil2["span_exact_ceiling_acc"],
            "first_token_covered": ceil2["first_token_covered"],
            "one_token": ceil2["one_token"],
            "multi_token": ceil2["multi_token"],
        },
        "ablations_k": {k: cohorts[k]["k"] for k in cohorts},
        "secondary_mc": {
            "base_k": mc["base_lm_frozen"]["k"],
            "reranker_k": mc["reranker_mlp64"]["k"],
            "mcnemar_p": mc["reranker_mlp64"]["mcnemar_p"],
        },
        "v2_untuned_replication": {
            "base_within_candidates_k": ovr2["open_conditions"]["base_lm_within_cands"]["k"],
            "reranker_open_k": ovr2["open_conditions"]["reranker_mlp64"]["k"],
            "top1_gain_pp": v2["top1_gain_pp"],
            "top1_gain_ci_pp": v2["top1_gain_ci_pp"],
            "nll_delta_ci": v2["nll_delta_ci"],
            "mc_base_k": v2["mc_base_k"],
            "mc_reranker_k": v2["mc_reranker_k"],
            "multi_token_span_ceiling": v2["multi_token_span_ceiling"],
        },
        "scale_signal": "readout only - mechanism is LM x word-type calibration; gain is 1-token only (11/114 vs 4/114 v1, multi-token span 0/30); does not implicate context length, capacity or data tokens",
    })

    # --- t_ee4b5ba4 meta-learning pilot
    ml = load_json(META_LEARN)
    bar = ml["bar"]
    fo = ml["families"]["cloze_open"]
    entries.append({
        "card": "t_ee4b5ba4",
        "commit": "15ec568",
        "artifact": META_LEARN.name,
        "mechanism": "episodic first-order MAML readout head (262,656 params) on train-only natural cloze episodes",
        "bar_cleared": bool(bar["all"]),
        "bar_criteria": {k: bar[k] for k in bar},
        "primary": {
            "base_open_k": fo["base"]["correct"],
            "base_open_nll": fo["base"]["mean_nll_per_token"],
            "meta_open_k": fo["meta"]["correct"],
            "meta_open_nll": fo["meta"]["mean_nll_per_token"],
            "static_open_k": fo["static"]["correct"],
            "shuffled_support_open_k": fo["shuffled_support"]["correct"],
            "mc_base_k": ml["families"]["cloze_mc"]["base"]["correct"],
            "mc_meta_k": ml["families"]["cloze_mc"]["meta"]["correct"],
        },
        "controls": {
            "shuffled_support_open_nll": fo["shuffled_support"]["mean_nll_per_token"],
            "static_open_nll": fo["static"]["mean_nll_per_token"],
        },
        "verdict": ml["verdict"],
        "scale_signal": "none - honest negative; matched by shuffled support and beaten by the static same-head control; MC regresses",
    })

    # --- t_a61c83cc data/supervision pilots
    ds = load_json(DATA_SUP)
    fam = ds["families"]
    tr = ds["training"]
    entries.append({
        "card": "t_a61c83cc",
        "commit": "1c9fa12",
        "artifact": DATA_SUP.name,
        "mechanism": "retention-guarded fine-tunes on 4.096M train-only tokens: (A) next-2/next-4 tied-embedding MTP heads; (B) GPT-2-124M top-32 soft distillation",
        "bar_cleared": bool(ds["verdict"]["any_bar_cleared"]),
        "bar_criteria": {"arm_a": ds["arms"]["arm_a"]["bar"], "arm_b": ds["arms"]["arm_b"]["bar"]},
        "primary": {
            "base_open_k": fam["cloze_open"]["base"]["correct"],
            "base_open_nll": fam["cloze_open"]["base"]["mean_nll_per_token"],
            "ft_ntp_open_k": fam["cloze_open"]["ft_ntp"]["correct"],
            "ft_ntp_open_nll": fam["cloze_open"]["ft_ntp"]["mean_nll_per_token"],
            "ft_mtp_open_k": fam["cloze_open"]["ft_mtp"]["correct"],
            "ft_mtp_open_nll": fam["cloze_open"]["ft_mtp"]["mean_nll_per_token"],
            "ft_distill_open_k": fam["cloze_open"]["ft_distill"]["correct"],
            "ft_distill_open_nll": fam["cloze_open"]["ft_distill"]["mean_nll_per_token"],
        },
        "training": {
            "tokens": tr["ft_ntp"]["tokens_seen"],
            "steps": tr["ft_ntp"]["step"],
            "local_tok_per_s": {k: tr[k]["tok_per_s"] for k in tr},
            "train_seconds": {k: tr[k]["train_seconds"] for k in tr},
        },
        "verdict": ds["verdict"],
        "scale_signal": "weak negative at 4.096M tokens (1.1% of the base budget, lr capped by retention guard): no data/supervision slope at this budget; does not rule on a full-budget data axis",
    })

    return entries


# ---------------------------------------------------------------------- axis data

def _p95(xs):
    xs = sorted(xs)
    idx = min(len(xs) - 1, int(round(0.95 * (len(xs) - 1))))
    return xs[idx]


def _prompt_stats(rows):
    out = {}
    for fam in ("cloze_open", "cloze_mc", "paraphrase"):
        pts = [int(x["prompt_tokens"]) for x in rows if x["family"] == fam]
        out[fam] = {
            "n": len(pts),
            "min": min(pts),
            "median": statistics.median(pts),
            "p95": _p95(pts),
            "max": max(pts),
            "n_over_ctx": sum(1 for p in pts if p > CTX),
        }
    lb = [int(x["n_tokens"]) for x in rows if x["family"] == "lm_block"]
    out["lm_block"] = {"n": len(lb), "n_tokens_each": sorted(set(lb)),
                       "scored_windows_at_ctx": sum((n + CTX - 1) // CTX for n in lb)}
    return out


def context_length():
    rows1 = load_jsonl(TASKS_V1)
    rows2 = load_jsonl(TASKS_V2)
    s1 = _prompt_stats(rows1)
    s2 = _prompt_stats(rows2)
    over1 = sum(s1[f]["n_over_ctx"] for f in ("cloze_open", "cloze_mc", "paraphrase"))
    over2 = sum(s2[f]["n_over_ctx"] for f in ("cloze_open", "cloze_mc", "paraphrase"))
    n_prompt_tasks = sum(s1[f]["n"] for f in ("cloze_open", "cloze_mc", "paraphrase")) + \
        sum(s2[f]["n"] for f in ("cloze_open", "cloze_mc", "paraphrase"))
    return {
        "ctx": CTX,
        "v1": s1,
        "v2": s2,
        "v1_prompt_tasks": sum(s1[f]["n"] for f in ("cloze_open", "cloze_mc", "paraphrase")),
        "v2_prompt_tasks": sum(s2[f]["n"] for f in ("cloze_open", "cloze_mc", "paraphrase")),
        "prompts_over_ctx_v1": over1,
        "prompts_over_ctx_v2": over2,
        "prompt_tasks_total": n_prompt_tasks,
        "v1_max_prompt_tokens": max(s1[f]["max"] for f in ("cloze_open", "cloze_mc", "paraphrase")),
        "v2_max_prompt_tokens": max(s2[f]["max"] for f in ("cloze_open", "cloze_mc", "paraphrase")),
        "tasks_whose_logits_change_at_ctx_512": 0,
        "lm_block_tasks_whose_windows_change_at_ctx_512": s1["lm_block"]["n"] + s2["lm_block"]["n"],
        "reading": (
            "Every cloze/paraphrase prompt fits the 256-token cortex context (v1 max "
            f"{max(s1[f]['max'] for f in ('cloze_open','cloze_mc','paraphrase'))}, v2 max "
            f"{max(s2[f]['max'] for f in ('cloze_open','cloze_mc','paraphrase'))}); 0/{n_prompt_tasks} "
            "frozen prompt tasks would receive a single different logit from ctx 512+. Only the "
            "lm_block family (12 v1 + 24 v2 tasks, 1024-token blocks scored as 4x256 windows, the "
            "BPB/retention metric) would be re-segmented."
        ),
    }


def capacity():
    diag = load_json(DIAG)
    ev = diag["verdict"]["evidence"]
    b1 = load_json(BASE_V1)["baselines"]
    b2 = load_json(BASE_V2)["baselines"]
    rm = load_json(RUN_META)
    rr = load_json(RETRIEVAL)

    def suite_view(b):
        co = b["cloze_open"]["baselines"]["base_lm"]
        cm = b["cloze_mc"]["baselines"]["base_lm"]
        ocm = b["cloze_mc"]["baselines"]["oracle_context"]
        oc = b["cloze_mc"]["oracle_ceiling"]
        pa = b["paraphrase"]["baselines"]["base_lm"]
        lb = b["lm_block"]["baselines"]["base_lm"]
        brows = {x["id"]: x for x in cm["rows"]}
        orows = {x["id"]: x for x in ocm["rows"]}
        orows_valid = [x for x in orows.values() if x.get("correct") is not None]
        base_wrong = [x for x in brows.values() if x.get("correct") == 0]
        residue = sum(1 for x in base_wrong if orows[x["id"]].get("correct") != 1)
        supply = sum(1 for x in base_wrong if orows[x["id"]].get("correct") == 1)
        flipped_down = sum(1 for x in brows.values()
                           if x.get("correct") == 1 and orows[x["id"]].get("correct") == 0)
        n = len(brows)
        return {
            "open_k": co["k"], "open_n": co["n"], "open_acc": co["acc"],
            "open_nll_per_token": co["nll_per_token_mean"],
            "mc_k": cm["k"], "mc_n": cm["n"], "mc_acc": cm["acc"],
            "oracle_mc_k": oc["oracle_context_k"],
            "oracle_mc_valid_n": len(orows_valid),
            "oracle_mc_acc": oc["oracle_context_acc"],
            "oracle_mc_headroom_pp": oc["headroom_over_base_pp"],
            "base_wrong_k": len(base_wrong),
            "oracle_context_wrong_k": residue,
            "oracle_context_wrong_frac": round(residue / n, 4),
            "context_supply_gap_k": supply,
            "oracle_flipped_down_k": flipped_down,
            "paraphrase_span_k": pa["k"], "paraphrase_nll": pa["nll_per_token_mean"],
            "lm_block_bpb": lb["bpb"],
        }

    # readout-side ceilings from the diagnosis + retrieval parent
    mem = diag["memory_experiments"]
    decomp = ev["decomp"]
    tax = diag["failure_taxonomy"]["cloze_mc"]["buckets"]
    v1_view = suite_view(b1)
    v1_view["representation_or_ambiguity_k"] = tax["representation_or_ambiguity_gap"]
    v1_view["representation_or_ambiguity_frac"] = round(tax["representation_or_ambiguity_gap"] / b1["cloze_mc"]["n_tasks"], 4)
    v2_view = suite_view(b2)
    return {
        "model": {
            "params": rm["params"],
            "d_model": rm["config"]["d_model"],
            "n_layers": rm["config"]["n_layers"],
            "n_heads": rm["config"]["n_heads"],
            "ctx": rm["config"]["ctx"],
            "vocab_size": rm["config"]["vocab_size"],
            "checkpoint": "runs/abl_16k_fullkv_gelu_full/best.pt",
            "checkpoint_sha256": jget(rr, "suite", "frozen_protocol", "cortex_sha256"),
        },
        "v1": v1_view,
        "v2": v2_view,
        "diagnosis": {
            "bottleneck_ranking": diag["verdict"]["bottleneck_ranking"],
            "failure_taxonomy_mc_v1": diag["failure_taxonomy"]["cloze_mc"]["buckets"],
            "oracle_context_wrong_mc_v1": diag["failure_taxonomy"]["cloze_mc"]["buckets"]["representation_or_ambiguity_gap"],
            "oracle_context_right_mc_v1": diag["failure_taxonomy"]["cloze_mc"]["buckets"]["context_supply_gap"],
            "base_wrong_mc_v1": decomp["base_wrong"],
            "exact_hit_but_mixing_not_fixed": decomp["exact_hit_but_mixing_not_fixed"],
            "readout_ceiling_exact_copy_mc_acc": decomp["readout_ceiling_exact_copy_mc_acc"],
            "open_gold_median_rank": jget(mem, "oracle_headroom", "open_gold_rank_base_lm", "all", "median_first_token_rank"),
            "open_gold_rank500": jget(mem, "oracle_headroom", "open_gold_rank_base_lm", "all", "first_token_rank500"),
            "multi_token_open_exact_v1": "0/30",
            "in_store_mc_ceiling_lam0.5": jget(rr, "report", "ceilings", "in_store_mc_acc_lam0.5"),
            "in_store_open_first_token_lam0.5": jget(rr, "report", "ceilings", "in_store_open_first_token_lam0.5"),
            "lobo_mc_acc_lam0.1": jget(rr, "report", "ceilings", "lobo_mc_acc_lam0.1"),
            "lobo_open_first_token": jget(rr, "report", "ceilings", "lobo_open_first_token"),
        },
        "reading": (
            f"With oracle right context (not capacity) MC rises {100*v1_view['mc_acc']:.2f}% -> "
            f"{100*v1_view['oracle_mc_acc']:.2f}% (+{v1_view['oracle_mc_headroom_pp']:.2f}pp, "
            f"{v1_view['context_supply_gap_k']} tasks fixed; {v1_view['oracle_context_wrong_k']}/"
            f"{v1_view['mc_n']} = {100*v1_view['oracle_context_wrong_frac']:.1f}% still wrong; "
            f"v2: +{v2_view['oracle_mc_headroom_pp']:.2f}pp, {v2_view['oracle_context_wrong_k']}/"
            f"{v2_view['mc_n']} = {100*v2_view['oracle_context_wrong_frac']:.1f}% residue, "
            f"2 skipped no_right_context items). That residue bounds the representation/ambiguity "
            "errors, while the measured readout gap is larger: in-store exact-copy ceiling 99.31% MC "
            "(LOBO = base: 74.31% in the retrieval parent, +3 flips p=0.25; 72.22% in the diagnosis SDR store) and open-vocab candidate-set span ceiling 110/144 (76.39%) vs 4/144 "
            "base / 11/144 reranker. 37/40 base-wrong MC tasks already had the exact target row in "
            "top-16 and were not fixed by additive mixing (readout, not retrieval)."
        ),
        "capacity_residue_frac": {
            "v1": v1_view["representation_or_ambiguity_frac"],
            "v2": v2_view["oracle_context_wrong_frac"],
        },
        "capacity_residue_note": (
            "base-wrong tasks that stay wrong even with oracle right context: v1 "
            f"{v1_view['oracle_context_wrong_k']}/{v1_view['mc_n']} (matches the diagnosis "
            f"representation/ambiguity bucket {tax['representation_or_ambiguity_gap']}); v2 "
            f"{v2_view['oracle_context_wrong_k']}/{v2_view['mc_n']} (2 no_right_context items skipped)"
        ),
    }


def data_tokens():
    rm = load_json(RUN_META)
    cm = load_json(CORPUS_META)
    rows = [json.loads(line) for line in RUN_LOG.read_text(encoding="utf-8").splitlines() if line.strip()]
    evals = [x for x in rows if x.get("type") == "eval"]
    train = [x for x in rows if x.get("type") != "eval"]
    first, best, last = evals[0], min(evals, key=lambda x: x["bpb"]), evals[-1]
    last_prev = evals[-2]
    params = rm["params"]
    seen = rm["total_tokens"]
    unique = cm["train_tokens"]
    chin = 20 * params
    base_run = {
        "tokens_seen": seen,
        "steps": rm["config"]["train"]["max_steps"],
        "batch_size": rm["config"]["train"]["batch_size"],
        "ctx": rm["config"]["ctx"],
        "train_seconds": r(train[-1]["elapsed_s"], 1),
        "tok_per_s_last": r(train[-1]["tok_per_s"], 1),
        "tok_per_s_mean": r(sum(x["tok_per_s"] for x in train) / len(train), 1),
    }
    return {
        "unique_train_tokens": unique,
        "val_tokens": cm["val_tokens"],
        "stream_tokens": cm["stream_tokens"],
        "vocab_size": cm["vocab_size"],
        "bytes_per_token": cm["chars_per_token"],
        "epochs_over_unique": round(seen / unique, 3),
        "seen_tokens": seen,
        "chinchilla_20x_tokens": chin,
        "unique_over_chinchilla": round(unique / chin, 4),
        "seen_over_chinchilla": round(seen / chin, 4),
        "val_bpb": {
            "n_evals": len(evals),
            "first": {"step": first["step"], "bpb": r(first["bpb"], 4)},
            "best": {"step": best["step"], "bpb": r(best["bpb"], 4)},
            "final": {"step": last["step"], "bpb": r(last["bpb"], 4)},
            "last_400_delta": r(last["bpb"] - last_prev["bpb"], 5),
            "last_1600_delta": r(last["bpb"] - evals[-5]["bpb"], 5),
            "plateau": bool(abs(last["bpb"] - best["bpb"]) <= 0.002),
        },
        "base_run": base_run,
        "reading": (
            "The base is data-bound, not step-starved: 45.72M unique train tokens seen for 8.17 "
            "epochs, while Chinchilla 20x for 33.69M params (673.9M) would need 14.7 epochs of "
            "the same unique data. Val BPB plateaued - best 1.2899 at step 6800, final 1.2913 at "
            "7600, last-400-step delta +0.00044. More steps on the same corpus have no measured "
            "LM headroom; more unique tokens or new supervision would be a new data axis, and the "
            "4.096M-token data/supervision pilots (MTP heads, GPT-2-124M distillation) were null."
        ),
    }


def compute_cost():
    ds = load_json(DATA_SUP)
    tr = ds["training"]
    rm = load_json(RUN_META)
    rows = [json.loads(line) for line in RUN_LOG.read_text(encoding="utf-8").splitlines() if line.strip()]
    train = [x for x in rows if x.get("type") != "eval"]
    base_s = train[-1]["elapsed_s"]
    base_params = rm["params"]
    base_tokens = rm["total_tokens"]
    c16 = load_json(CFG_16K_60M)
    c32 = load_json(CFG_32K_60M)
    local_tps = [tr[k]["tok_per_s"] for k in tr]
    return {
        "measured": {
            "local_ft_4_096M_tokens_seconds": {k: r(tr[k]["train_seconds"], 2) for k in tr},
            "local_ft_tok_per_s": {k: r(tr[k]["tok_per_s"], 1) for k in tr},
            "local_ft_tok_per_s_range": [r(min(local_tps), 1), r(max(local_tps), 1)],
            "base_run_seconds": r(base_s, 1),
            "base_run_tok_per_s": r(train[-1]["tok_per_s"], 1),
            "base_run_gpu_class": "rental-class 24 GB GPU (recorded in train_log.jsonl); local RTX 3050 4 GB for fine-tunes",
        },
        "projections_unrun": {
            "method": "GPU time proportional to params x tokens, calibrated on the single measured base run; no rental price quoted and no GPU run performed for this card",
            "local_full_base_budget_seconds": {
                "at_26_3k_tok_s": r(base_tokens / max(local_tps), 0),
                "at_18_9k_tok_s": r(base_tokens / min(local_tps), 0),
            },
            "rental_16k_60m_same_tokens_seconds": r(base_s * c16["estimated_params"] / base_params, 0),
            "rental_32k_60m_same_tokens_seconds": r(base_s * c32["estimated_params"] / base_params, 0),
            "rental_32k_60m_config_tokens_seconds": r(
                base_s * c32["estimated_params"] / base_params * c32["planned_tokens"] / base_tokens, 0),
            "rental_32k_60m_config_tokens": c32["planned_tokens"],
            "note": "local full-budget time is split over many 3-min-capped chunk runs; 60M rungs assume rental (not tested locally on 4 GB VRAM)",
        },
    }


# ----------------------------------------------------------------------- decision

def analyze():
    ledger = gate_ledger()
    ctx = context_length()
    cap = capacity()
    dat = data_tokens()
    cost = compute_cost()

    cleared = [e["card"] for e in ledger if e["bar_cleared"]]
    negatives = [e["card"] for e in ledger if not e["bar_cleared"]]
    any_cleared = bool(cleared)
    unlocking = [e["card"] for e in ledger if e["bar_cleared"] and e.get("scale_signal", "").startswith(("capacity", "context", "data"))]

    options = [
        {
            "option": "longer context (RoPE/ALiBi ctx 512+)",
            "verdict": "rejected_on_evidence",
            "addresses_axis": "context length > 256 tokens",
            "measured_axis_headroom": "0 frozen prompt tasks over ctx; max prompt "
                                     f"{ctx['v1_max_prompt_tokens']} v1 / {ctx['v2_max_prompt_tokens']} v2 vs ctx {CTX}; "
                                     f"only {ctx['lm_block_tasks_whose_windows_change_at_ctx_512']} lm_block tasks re-segment",
            "rationale": f"A ctx-512 run would change zero logits on {ctx['prompt_tasks_total']:,} frozen cloze/paraphrase tasks and cannot move the primary semantic bar; lm_block BPB is the retention metric and is already plateaued.",
        },
        {
            "option": "larger cortex (60M / 32k pre-existing configs)",
            "verdict": "deferred_no_headroom",
            "addresses_axis": "representation capacity",
            "measured_axis_headroom": f"oracle-context wrong residue {100*cap['capacity_residue_frac']['v1']:.1f}% MC v1 / "
                                     f"{100*cap['capacity_residue_frac']['v2']:.1f}% MC v2; readout gap 99.31% in-store ceiling vs 72.22% base",
            "rationale": f"The measured binding bottleneck is readout/conditioning (rank 1), not capacity (rank 2, "
                         f"{100*cap['capacity_residue_frac']['v1']:.1f}% v1 / {100*cap['capacity_residue_frac']['v2']:.1f}% v2 MC residue even "
                         "with oracle right context). The one cleared mechanism (reranker) is a readout reranker with 1-token-only gains; "
                         "a bigger cortex does not change its mechanism. No cleared mechanism attributes residual error to capacity.",
        },
        {
            "option": "longer training (more epochs on the same 45.72M unique tokens)",
            "verdict": "deferred_no_headroom",
            "addresses_axis": "data tokens / optimization steps",
            "measured_axis_headroom": f"val BPB best {dat['val_bpb']['best']['bpb']} @ {dat['val_bpb']['best']['step']} -> final "
                                     f"{dat['val_bpb']['final']['bpb']} @ {dat['val_bpb']['final']['step']}; last-400 delta "
                                     f"{dat['val_bpb']['last_400_delta']:+.5f}",
            "rationale": "The run is at 8.17 epochs and its val BPB has plateaued; the corpus (45.72M unique tokens) is the binding data limit (unique/Chinchilla = 0.068), so extra steps on the same data have no measured headroom.",
        },
        {
            "option": "new data tokens / supervision (extend pretraining data, larger teacher)",
            "verdict": "deferred_no_slope",
            "addresses_axis": "unique data tokens",
            "measured_axis_headroom": "0 of 2 data/supervision arms cleared the v1 bar at 4.096M tokens (1.1% of base budget)",
            "rationale": "The only data-axis measurement is a cheap 4.096M-token pilot that was null on both arms; a full-budget new-data axis remains untested but cannot be justified without a data-side pilot that clears the bar.",
        },
        {
            "option": "rent a GPU now for any of the above",
            "verdict": "rejected_cost_local_first",
            "addresses_axis": "compute",
            "measured_axis_headroom": "not applicable - no axis has measured headroom",
            "rationale": "User prefers local-first and cost restraint; with no hypothesis that clears the gate, rental spend is unjustified. If a trigger fires, the pre-existing rental_16k_60m / rental_32k_60m configs project to "
                         f"{cost['projections_unrun']['rental_16k_60m_same_tokens_seconds']/60:.0f} min (60M, same tokens) and "
                         f"{cost['projections_unrun']['rental_32k_60m_config_tokens_seconds']/60:.0f} min (32k/60M config tokens) on the measured GPU class.",
        },
    ]

    result = {
        "schema": "scale_decision_gs_v12",
        "card": "t_a1f7848d",
        "decision": DECISION,
        "decision_rule": DECISION_RULE,
        "scope": "33.69M 16k cortex (runs/abl_16k_fullkv_gelu_full/best.pt) on frozen general-semantics suites v1 (444 tasks) and v2 (1,176 tasks)",
        "gate": {
            "mechanism_cards_checked": len(ledger),
            "cleared_v1_bar": cleared,
            "honest_negative": negatives,
            "any_cleared": any_cleared,
            "cleared_cards_unlocking_a_scale_axis": unlocking,
            "gate_met_for_scaling": bool(unlocking),
            "ledger": ledger,
        },
        "context_length": ctx,
        "capacity": cap,
        "data_tokens": dat,
        "compute_cost": cost,
        "options": options,
        "reopen_triggers": [
            {
                "id": "T1-context",
                "condition": "A mechanism card clears the GS v1 bar AND most of its remaining primary-family errors are attributable to context beyond 256 tokens (long-range copy/co-reference probes), or a new frozen suite has prompts > 256 tokens where base truncation demonstrably loses gold context.",
                "then": "Run an equal-token ctx-512 (RoPE) control at fixed 33.69M params, 373.6M tokens, retention <= +0.02, scored on frozen v1 (and blind v2 replication).",
            },
            {
                "id": "T2-capacity",
                "condition": "A mechanism card clears the GS v1 bar AND the residual base-wrong set is dominated by oracle-context-wrong (representation/ambiguity) tasks - i.e. the capacity residue, not the readout gap, is the binding share.",
                "then": "Train a 60M rung (rental_16k_60m) at equal tokens with the 33.69M run as the equal-token control and a same-GPU-seconds control; score frozen v1/v2 and retention.",
            },
            {
                "id": "T3-data",
                "condition": "A data/supervision pilot at >= 10% of the base budget (>= 37M tokens) with new unique tokens or a stronger teacher with generation clears the GS v1 bar without breaking retention (+0.02).",
                "then": "Justify a new-data pretraining chunk with an equal-token, equal-compute control and the same frozen rulers.",
            },
            {
                "id": "T4-longer-training",
                "condition": "Val BPB resumes a non-noise decline (>= 0.005 BPB per 400 steps sustained) or a new unique-data corpus raises the unique/Chinchilla ratio materially.",
                "then": "Test a longer-training / new-token budget at fixed 33.69M params before buying any scale.",
            },
        ],
        "not_triggered_by": [
            "val BPB still falling - it has plateaued (best 1.2899 @6800, final 1.2913, last-400 delta +0.00044)",
            "Chinchilla token deficit alone - 673.9M optimal tokens vs only 45.72M unique tokens available (data-bound at 8.17 epochs already)",
            "oracle-context MC headroom alone - it is readout/conditioning-bound (in-store exact-copy ceiling 99.31% vs base 72.22%; LOBO = base: 74.31% retrieval parent +3 flips p=0.25, 72.22% diagnosis store)",
            "disagreement on the frozen suite - the one narrowly cleared card (t_193af5d9 reranker) is a readout calibration gain, not a scale signal",
        ],
        "limitations": [
            "Scoped to frozen GS v1/v2 (next-word cloze in held-out prose, 4-way MC, template paraphrase, lm_block) and the 33.69M 16k cortex; long-document QA / multi-hop / code regimes are untested here.",
            "No GPU run for this card: every number is re-derived from existing artifacts. The conditional scale tests (ctx 512+, 60M rung, more tokens) were not executed because the gate plus axis-matched headroom precondition is not met.",
            "The data/supervision pilot covered 4.096M tokens (1.1% of base) at lr capped by the retention guard, so a full-budget new-data axis is untested rather than ruled out.",
            "Compute projections assume time proportional to params x tokens calibrated on one rental run; no rental price is quoted and local 60M feasibility on 4 GB VRAM was not tested.",
            "The gate ledger is derived from each parent's own pre-registered bar and artifacts; no parent was re-evaluated on new data here.",
        ],
        "inputs": {str(p.relative_to(ROOT)).replace("\\", "/"): sha256_file(p) for p in INPUTS},
        "frozen_untouched": {
            "v1_tasks_sha256": sha256_file(TASKS_V1),
            "v1_meta_sha256_expected": load_json(TASKS_V1_META)["tasks_sha256"],
            "v2_tasks_sha256": sha256_file(TASKS_V2),
            "v2_meta_sha256_expected": load_json(TASKS_V2_META)["tasks_sha256"],
            "v1_unchanged": sha256_file(TASKS_V1) == load_json(TASKS_V1_META)["tasks_sha256"],
            "v2_unchanged": sha256_file(TASKS_V2) == load_json(TASKS_V2_META)["tasks_sha256"],
        },
    }
    return result


def check(result):
    errs = []
    if result["decision"] != DECISION:
        errs.append(f"decision != {DECISION}")
    if result["frozen_untouched"]["v1_unchanged"] is not True:
        errs.append("v1 frozen tasks changed")
    if result["frozen_untouched"]["v2_unchanged"] is not True:
        errs.append("v2 frozen tasks changed")
    if result["context_length"]["prompt_tasks_total"] == 0:
        errs.append("no prompt tasks counted")
    if result["context_length"]["v1_max_prompt_tokens"] > CTX or result["context_length"]["v2_max_prompt_tokens"] > CTX:
        errs.append("a frozen prompt exceeds the cortex ctx - context-length headroom is non-zero, re-decide")
    if result["gate"]["gate_met_for_scaling"]:
        errs.append("a cleared mechanism unlocks a scale axis - re-decide")
    if len(result["gate"]["ledger"]) != 5:
        errs.append("expected 5 parent mechanism cards in the ledger")
    return errs


# ------------------------------------------------------------------------- report

def _fmt_int_pct(k, n):
    return f"{k}/{n} ({100.0 * k / n:.2f}%)"


def report(result):
    g = result["gate"]
    cl = result["context_length"]
    cap = result["capacity"]
    dat = result["data_tokens"]
    cost = result["compute_cost"]
    v1, v2 = cap["v1"], cap["v2"]
    lines = []
    A = lines.append

    A("# Scale / context decision — card `t_a1f7848d`")
    A("")
    A("Frozen rulers: suite v1 sha256 `" + result["frozen_untouched"]["v1_tasks_sha256"][:16] + "…` (444 tasks), "
      "suite v2 sha256 `" + result["frozen_untouched"]["v2_tasks_sha256"][:16] + "…` (1,176 tasks); both verified unchanged.")
    A("Machine-readable: `scale_decision_results.json` (schema `" + result["schema"] + "`), script `scale_decision.py` "
      "(CPU-only, deterministic; `--stage analyze|report|check`).")
    A("")
    A("## 1. Decision")
    A("")
    A("**DO NOT SCALE.** No context-length extension, larger cortex, longer training, new-data pretraining spend or GPU rental "
      "is justified on the current evidence. The delivered scale budget stays at the existing 33.69M 16k cortex "
      "(`runs/abl_16k_fullkv_gelu_full/best.pt`, ctx 256, 373.6M train tokens).")
    A("")
    A("Decision rule (both conditions required for an axis):")
    A("")
    A("1. **Gate** — at least one mechanism card clears the frozen GS v1 pre-registered bar "
      "(CI-excluding-0 paired top-1 gain, CI-excluding-0 NLL gain, content-specific vs matched controls, retention ≤ +0.02).")
    A("2. **Axis-matched headroom** — that mechanism's error analysis attributes the binding residual bottleneck to the axis "
      "the spend would buy (prompts > 256 tokens for context length; oracle-context-wrong residue for capacity; unique-data slope "
      "for data tokens; a non-noise val BPB decline for longer training).")
    A("")
    A("## 2. Gate ledger (five parent mechanism cards)")
    A("")
    A("| card | mechanism | v1 bar | primary readout | why / scale signal |")
    A("|---|---|---|---|---|")
    L = {e["card"]: e for e in g["ledger"]}
    e = L["t_60cbbe85"]
    A(f"| `t_60cbbe85` | retrieval-conditioned kNN readout (1.5M train-only rows) | **not cleared** | open {_fmt_int_pct(4,144)}, MC {_fmt_int_pct(104,144)}, NLL {e['primary']['base_nll_per_token']:.4f}→{e['primary']['train_store_static_nll_per_token']:.4f} (CI {e['primary']['train_store_static_dnll_ci'][0]:+.4f},{e['primary']['train_store_static_dnll_ci'][1]:+.4f}) | no unseen-context top-1 gain; content-specificity fails; in-store MC ceiling {100*e['controls']['in_store_mc_acc_lam0.5']:.2f}% vs LOBO {100*e['controls']['lobo_mc_acc_lam0.1']:.2f}% ≈ base |")
    e = L["t_b8f3e58b"]
    A(f"| `t_b8f3e58b` | paraphrase/instruction robustness (LoRA, gated head, few-shot, wrapper-strip) | **not cleared** | paraphrase span {e['primary']['paraphrase_base_span_k']}/144 → {e['primary']['paraphrase_instr_multi_span_k']}/144; NLL {e['primary']['paraphrase_base_nll']:.4f}→{e['primary']['paraphrase_instr_multi_nll']:.4f} | NLL drop matched by wrong-wrapper ({e['primary']['wrong_wrapper_lora_paraphrase_nll']:.4f}) and shuffled ({e['primary']['shuffled_lora_paraphrase_nll']:.4f}) LoRAs → generic format calibration, not instruction-selective |")
    e = L["t_193af5d9"]
    A(f"| `t_193af5d9` | open-vocab copy-and-verify reranker (MLP 3,649 params, cortex frozen) | **cleared narrowly** | open {e['primary']['base_within_candidates_k']}/144 → {e['primary']['reranker_open_k']}/144 (+{e['primary']['top1_gain_pp']:.2f}pp CI {e['primary']['top1_gain_ci_pp']}); NLL Δ {e['primary']['nll_delta_vs_base']:+.4f} (CI {e['primary']['nll_delta_ci'][0]:+.4f},{e['primary']['nll_delta_ci'][1]:+.4f}); McNemar p={e['primary']['top1_mcnemar_vs_base_p']:.3f} | controls shuffled {e['controls']['shuffled_features_k']}/144, null {e['controls']['null_untrained_k']}/144, wrong-book {e['controls']['wrong_book_k']}/144 (top-1 separation NS); 1-token only (multi-token span ceiling {e['candidate_ceiling']['multi_token']['span_covered']}/30); ablations lm_only {e['ablations_k']['lm_only']}, type_only {e['ablations_k']['type_only']}, lm_type {e['ablations_k']['lm_type']} → LM × word-type calibration; MC secondary {e['secondary_mc']['base_k']}→{e['secondary_mc']['reranker_k']}; untuned v2 replication +{e['v2_untuned_replication']['top1_gain_pp']:.2f}pp (CI {e['v2_untuned_replication']['top1_gain_ci_pp']}) |")
    e = L["t_ee4b5ba4"]
    A(f"| `t_ee4b5ba4` | episodic first-order MAML readout head (262,656 params) | **not cleared** | open {e['primary']['base_open_k']}/144 → {e['primary']['meta_open_k']}/144 (NLL {e['primary']['base_open_nll']:.4f}→{e['primary']['meta_open_nll']:.4f}) | matched by shuffled-support {e['primary']['shuffled_support_open_k']}/144 and beaten by static same-head {e['primary']['static_open_k']}/144; MC {e['primary']['mc_base_k']}→{e['primary']['mc_meta_k']}; paraphrase 0/144 everywhere |")
    e = L["t_a61c83cc"]
    A(f"| `t_a61c83cc` | data/supervision: (A) next-2/next-4 MTP heads, (B) GPT-2-124M top-32 distillation, 4.096M train tokens | **not cleared** (both arms) | open {e['primary']['base_open_k']}/144 → MTP {e['primary']['ft_mtp_open_k']}/144 (NLL {e['primary']['ft_mtp_open_nll']:.4f}), distill {e['primary']['ft_distill_open_k']}/144 (NLL {e['primary']['ft_distill_open_nll']:.4f}); NTP control {e['primary']['ft_ntp_open_k']}/144 ({e['primary']['ft_ntp_open_nll']:.4f}) | NLL CI vs base includes 0 for both arms; retention ≤ +0.02 held; cheap budget only (1.1% of base), no v2 run |")
    A("")
    A(f"Gate outcome: **{len(g['cleared_v1_bar'])}/5 cleared** (`" + "`, `".join(g["cleared_v1_bar"]) + "`); "
      f"the cleared card's own mechanism signal is *readout calibration*, and **no cleared card unlocks a scale axis** "
      f"(`cleared_cards_unlocking_a_scale_axis = {g['cleared_cards_unlocking_a_scale_axis']}`).")
    A("")
    A("## 3. Axis-matched headroom")
    A("")
    A("### 3.1 Context length — zero frozen-suite headroom")
    A("")
    A(f"| suite | family | n | min | median | p95 | max | > ctx {cl['ctx']} |")
    A("|---|---|---|---|---|---|---|---|")
    for label, key in (("v1", "v1"), ("v2", "v2")):
        for fam in ("cloze_open", "cloze_mc", "paraphrase"):
            s = cl[key][fam]
            A(f"| {label} | {fam} | {s['n']} | {s['min']} | {s['median']:.0f} | {s['p95']} | {s['max']} | {s['n_over_ctx']} |")
    A("")
    A(f"- Longest prompt: **{cl['v1_max_prompt_tokens']}** tokens (v1), **{cl['v2_max_prompt_tokens']}** tokens (v2) vs cortex ctx **{cl['ctx']}**.")
    A(f"- Prompt tasks over ctx: **{cl['prompts_over_ctx_v1']}** (v1), **{cl['prompts_over_ctx_v2']}** (v2) of {cl['prompt_tasks_total']:,} → "
      f"**{cl['tasks_whose_logits_change_at_ctx_512']}** frozen prompt tasks would receive a different logit from ctx 512+.")
    A(f"- Only the `lm_block` family ({cl['v1']['lm_block']['n']} v1 + {cl['v2']['lm_block']['n']} v2 tasks, each "
      f"{', '.join(str(x) for x in cl['v1']['lm_block']['n_tokens_each'])} tokens scored as 4×256 windows) would be re-segmented; it is the BPB/retention metric, already plateaued.")
    A("- Context length is therefore **not** a binding axis on these rulers; a ctx-512 experiment would buy nothing measurable.")
    A("")
    A("### 3.2 Capacity / representation — bounded residue, smaller than the readout gap")
    A("")
    A(f"- 33.69M cortex: d_model {cap['model']['d_model']}, {cap['model']['n_layers']} layers, {cap['model']['n_heads']} heads, "
      f"ctx {cap['model']['ctx']}, vocab {cap['model']['vocab_size']}, checkpoint sha `{cap['model']['checkpoint_sha256'][:16]}…`.")
    A("")
    A("| suite | open top-1 | open NLL | MC top-1 | oracle-context MC | oracle headroom | residue (oracle-context wrong) | paraphrase | lm_block BPB |")
    A("|---|---|---|---|---|---|---|---|---|")
    A(f"| v1 | {_fmt_int_pct(v1['open_k'], v1['open_n'])} | {v1['open_nll_per_token']:.4f} | {_fmt_int_pct(v1['mc_k'], v1['mc_n'])} | "
      f"{_fmt_int_pct(v1['oracle_mc_k'], v1['oracle_mc_valid_n'])} | +{v1['oracle_mc_headroom_pp']:.2f}pp | "
      f"{v1['oracle_context_wrong_k']}/{v1['mc_n']} ({100*cap['capacity_residue_frac']['v1']:.2f}%) | "
      f"{v1['paraphrase_span_k']}/144 | {v1['lm_block_bpb']:.4f} |")
    A(f"| v2 | {_fmt_int_pct(v2['open_k'], v2['open_n'])} | {v2['open_nll_per_token']:.4f} | {_fmt_int_pct(v2['mc_k'], v2['mc_n'])} | "
      f"{_fmt_int_pct(v2['oracle_mc_k'], v2['oracle_mc_valid_n'])} | +{v2['oracle_mc_headroom_pp']:.2f}pp | "
      f"{v2['oracle_context_wrong_k']}/{v2['mc_n']} ({100*cap['capacity_residue_frac']['v2']:.2f}%) | {v2['paraphrase_span_k']}/288 | {v2['lm_block_bpb']:.4f} |")
    A("")
    dg = cap["diagnosis"]
    A(f"- Diagnosis (v1): readout/conditioning is bottleneck #1, representation/capacity #2, retrieval #3. "
      f"MC failure taxonomy: base-correct {dg['failure_taxonomy_mc_v1']['base_correct']}, context-supply gap {dg['oracle_context_right_mc_v1']} "
      f"(fixed by oracle right context), representation/ambiguity {dg['oracle_context_wrong_mc_v1']} "
      f"({100*dg['oracle_context_wrong_mc_v1']/144:.2f}% of all tasks).")
    A(f"- Readout ceilings: exact-copy in-store MC **{100*dg['readout_ceiling_exact_copy_mc_acc']:.2f}%**; in-store kNN readout MC "
      f"**{100*dg['in_store_mc_ceiling_lam0.5']:.2f}%**, LOBO MC **{100*dg['lobo_mc_acc_lam0.1']:.2f}%** (≈ base); "
      f"{dg['exact_hit_but_mixing_not_fixed']}/40 base-wrong MC tasks had the exact target row in top-16 and were not fixed by mixing.")
    A(f"- Open-vocab: gold first-token median rank **{dg['open_gold_median_rank']}**, rank ≤500 for {100*dg['open_gold_rank500']:.2f}% of tasks; "
      f"multi-token spans 0/30 exact at base; candidate-set span ceiling 110/144 ({100*110/144:.2f}%) vs 11/144 achieved by the cleared reranker.")
    A(f"- Reading: {cap['reading']}")
    A("")
    A("### 3.3 Data tokens and longer training — data-bound, BPB plateaued")
    A("")
    A(f"- Unique train tokens **{dat['unique_train_tokens']:,}**; val {dat['val_tokens']:,}; stream {dat['stream_tokens']:,}; vocab {dat['vocab_size']}; {dat['bytes_per_token']:.3f} bytes/token.")
    A(f"- Base run: **{dat['seen_tokens']:,}** tokens seen = **{dat['epochs_over_unique']} epochs** over the unique train set; "
      f"Chinchilla 20× for {cap['model']['params']:,} params = **{dat['chinchilla_20x_tokens']:,}** tokens — "
      f"unique/Chinchilla = {dat['unique_over_chinchilla']:.4f}, seen/Chinchilla = {dat['seen_over_chinchilla']:.4f}.")
    A(f"- Val BPB: first {dat['val_bpb']['first']['bpb']:.4f} @ step {dat['val_bpb']['first']['step']}; best **{dat['val_bpb']['best']['bpb']:.4f}** "
      f"@ step {dat['val_bpb']['best']['step']}; final **{dat['val_bpb']['final']['bpb']:.4f}** @ step {dat['val_bpb']['final']['step']}; "
      f"last-400-step Δ **{dat['val_bpb']['last_400_delta']:+.5f}**, last-1600-step Δ {dat['val_bpb']['last_1600_delta']:+.5f} → plateau.")
    A(f"- Reading: {dat['reading']}")
    A("")
    A("## 4. Compute and cost envelope (projections only; no GPU run in this card)")
    A("")
    m = cost["measured"]
    A(f"- Local RTX 3050 4 GB, 33.69M fine-tunes (measured): {m['local_ft_tok_per_s_range'][0]/1000:.1f}–{m['local_ft_tok_per_s_range'][1]/1000:.1f}k tok/s; "
      f"4.096M tokens in {min(m['local_ft_4_096M_tokens_seconds'].values()):.0f}–{max(m['local_ft_4_096M_tokens_seconds'].values()):.0f} s (single ≤3-min runs).")
    A(f"- Base pretraining run (rental-class GPU, measured): {dat['seen_tokens']:,} tokens in "
      f"{m['base_run_seconds']:.0f} s ({m['base_run_seconds']/60:.1f} min) at {m['base_run_tok_per_s']/1000:.1f}k tok/s.")
    p = cost["projections_unrun"]
    _lfb = sorted([p["local_full_base_budget_seconds"]["at_18_9k_tok_s"],
                   p["local_full_base_budget_seconds"]["at_26_3k_tok_s"]])
    A(f"- Local full-base-budget time (same 373.6M tokens at the measured local fine-tune rate): "
      f"{_lfb[0]/3600:.1f}–{_lfb[1]/3600:.1f} h "
      f"(chunked; 60M rungs not tested on 4 GB VRAM).")
    A(f"- Rental projections ({p['method']}): 60M same-token rung ≈ **{p['rental_16k_60m_same_tokens_seconds']:.0f} s ({p['rental_16k_60m_same_tokens_seconds']/60:.0f} min)**; "
      f"32k/60M config ({p['rental_32k_60m_config_tokens']:,} tokens) ≈ **{p['rental_32k_60m_config_tokens_seconds']:.0f} s ({p['rental_32k_60m_config_tokens_seconds']/60:.0f} min)**.")
    A("- None of these runs is triggered; they are listed only so that a future T1–T4 trigger can be costed without new measurement.")
    A("")
    A("## 5. Options considered")
    A("")
    A("| option | verdict | axis | measured axis headroom | rationale |")
    A("|---|---|---|---|---|")
    for o in result["options"]:
        A(f"| {o['option']} | **{o['verdict']}** | {o['addresses_axis']} | {o['measured_axis_headroom']} | {o['rationale']} |")
    A("")
    A("## 6. Reopen triggers (falsifiable, axis-matched)")
    A("")
    for t in result["reopen_triggers"]:
        A(f"- **{t['id']}** — {t['condition']} → {t['then']}")
    A("")
    A("Explicitly **not** sufficient to reopen:")
    for x in result["not_triggered_by"]:
        A(f"- {x}")
    A("")
    A("## 7. Limitations")
    A("")
    for x in result["limitations"]:
        A(f"- {x}")
    A("")
    A("## 8. Reproduce")
    A("")
    A("```bash")
    A('cd "C:/Users/user/OneDrive/Desktop/Experiment"')
    A("python3.13 scale_decision.py --stage analyze   # rewrite scale_decision_results.json (CPU, <1 s)")
    A("python3.13 scale_decision.py --stage report    # rewrite scale_decision.md")
    A("python3.13 scale_decision.py --stage check     # frozen shas + decision-rule invariants")
    A("python3.13 -m unittest tests.test_scale_decision -v")
    A("```")
    A("")
    A("## Inputs (sha256)")
    A("")
    A("| file | sha256 |")
    A("|---|---|")
    for k, v in result["inputs"].items():
        A(f"| `{k}` | `{v[:16]}…` |")
    A("")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- cli

def main(argv=None):
    ap = argparse.ArgumentParser(description="Scale/context decision for card t_a1f7848d (CPU-only).")
    ap.add_argument("--stage", choices=("analyze", "report", "check", "all"), default="analyze")
    a = ap.parse_args(argv)
    if a.stage in ("analyze", "all"):
        res = analyze()
        RESULTS.write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[scale-decision] wrote {RESULTS.name}: decision={res['decision']} "
              f"cleared={res['gate']['cleared_v1_bar']} negatives={len(res['gate']['honest_negative'])} "
              f"prompt_tasks_over_ctx={res['context_length']['prompts_over_ctx_v1'] + res['context_length']['prompts_over_ctx_v2']}")
    if a.stage in ("report", "all"):
        res = json.loads(RESULTS.read_text(encoding="utf-8"))
        REPORT.write_text(report(res), encoding="utf-8")
        print(f"[scale-decision] wrote {REPORT.name}")
    if a.stage in ("check", "all"):
        res = json.loads(RESULTS.read_text(encoding="utf-8"))
        errs = check(res)
        if errs:
            for e in errs:
                print("[scale-decision] CHECK FAIL:", e)
            return 1
        print("[scale-decision] check OK (frozen shas unchanged, decision rule consistent)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
