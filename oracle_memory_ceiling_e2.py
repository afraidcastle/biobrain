"""oracle_memory_ceiling_e2.py — E2 -> 2L/8k port: sparse high-d bio key geometry in the E1 oracle arm.

Card t_dfc29030 (parent E1 card t_d0b7cb05). Pre-registered in
`pattern_separation_completion_protocol.md` section 5: the E2 synthetic testbed winner
`sparse_highd_512_16` (bio k-WTA key geometry d_k=512, k=16, k/d=0.031) is ported into
the unchanged E1 oracle-copy task by swapping ONLY the FastWeightLayer key geometry of
the `oracle-2l-p1` bio fill arm (parent: d_k=64, k-WTA 32, k/d=0.5):

    arm        oracle-2l-p1-e2-d512k16
    base       ../../plastic_8k_2l.py 2l-p1 (2-layer 8k CortexLM, fill layout, bio kind)
    change     plastic_dk 64 -> 512, plastic_kwta 32 -> 16 (softplus -> k-WTA -> L2 norm
               key ops unchanged); dv=64, heads=4, learned w_k (unchanged parent code)
    unchanged  seed 20261224, train/dev plans, loss (CE_ntp + 1.0*CE_oracle_answer),
               oracle/wrong_book/shuffled/none dev conditions, 4,096 tokens/step, AdamW
               schedule, eval protocol, frozen 8k dev ruler v1.

Nothing in the parent modules is mutated: `oracle_memory_ceiling.py`, `plastic_8k.py`,
`plastic_8k_2l.py` stay untouched; this module only monkey-patches the E1 module inside
a context manager for the duration of one command and writes all artifacts under
`runs/oracle_memory_ceiling_e2/` (new files only).

Port gate (pre-registered): run fast 300 steps = 1,228,800 tokens first. Fast is
PROMISING iff the port arm's dev oracle-condition span-exact top-1 >= 10% (>= 35/348)
AND the P3 (oracle - none) comparison clears the E1 bar (Holm m=3 p<0.05 with both CIs
below 0 and above the control). E1 fast was at the floor for both parents (p0 2.6%,
p1 1.7%), so a port fast at the floor -> honest uninformative port, NO mid run.
Only a PROMISING fast would run the exploratory mid (4,883 steps) in an isolated
snapshot; no full 140M/280M run, no rent, no push.

Subcommands
  layout     geometry / param count / analytic breakdown / parent backbone-init equality
  train      fast 300-step run (same E1 loop via om.train_cmd) -> runs/oracle_memory_ceiling_e2/fast/
  eval       dev oracle 4-condition eval + frozen 8k dev ruler v1 -> .../fast/evals/
  summarize  results vs E1 fast parent arms + fast port gate + ruler no-harm -> json/md
  all        train -> eval -> summarize
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import oracle_memory_ceiling as om  # noqa: E402
import pattern_separation_completion as psc  # noqa: E402
import plastic_8k as p8  # noqa: E402
import plastic_8k_2l as m2  # noqa: E402
import stats_conventions as sc  # noqa: E402

CARD = "t_dfc29030"
PORT_ARM = "oracle-2l-p1-e2-d512k16"
BASE_ARM = "2l-p1"
PLASTIC_HEADS = 4
PLASTIC_DK = 512
PLASTIC_DV = 64
PLASTIC_KWTA = 16
E2_SOURCE = {"synthetic_winner": "sparse_highd_512_16", "synthetic_full_pattern_exact": 0.4125,
             "synthetic_verdict": "SUPPORTED_CURRENT_CODES_HIGH_OVERLAP_SPARSE_HIGHD_WINS",
             "key_ops": "projection -> softplus -> k-WTA -> L2 normalize (parent FastWeightLayer bio)",
             "readout": "parent dual-trace normalized coincidence read (unchanged; completion readout not ported - no streaming form)"}
EVIDENCE_FAST = ("FAST_PORT_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE — 300 steps x 4,096 = 1,228,800 tokens; "
                 "same non-evidential class as E1 fast. E1 fast was at the floor for both parents.")
FAST_PROMISING_ACC_MIN = 0.10
FAST_PROMISING_K_MIN = int(math.ceil(FAST_PROMISING_ACC_MIN * om.N_DEV_EXAMPLES))  # 35/348

ART2 = ROOT / "runs" / "oracle_memory_ceiling_e2"
OUT_JSON = ROOT / "oracle_memory_ceiling_e2_results.json"
OUT_MD = ROOT / "oracle_memory_ceiling_e2_results.md"
E1_FAST_EVALS = ROOT / "runs" / "oracle_memory_ceiling" / "fast" / "evals"
CONFIG_MIRROR = ROOT / "configs" / "oracle_memory_ceiling_e2.json"


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def tree_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ------------------------------------------------------------------ geometry / params
def port_geometry() -> dict:
    return {"layout": "fill", "base": BASE_ARM, "kind": "bio",
            "plastic_heads": PLASTIC_HEADS, "plastic_dk": PLASTIC_DK, "plastic_dv": PLASTIC_DV,
            "plastic_kwta": PLASTIC_KWTA, "k_over_d": round(PLASTIC_KWTA / PLASTIC_DK, 5),
            "n_plastic_layers": len(m2.PLASTIC_LAYERS_FILL),
            "parent_dk": m2.DK, "parent_kwta": m2.KWTA,
            "parent_k_over_d": round(m2.KWTA / m2.DK, 5)}


def port_param_breakdown() -> dict:
    """Closed-form breakdown for the port arm (same accounting as m2.analytic_param_breakdown)."""
    d, V, T, d_ff = m2.D_MODEL, m2.VOCAB, m2.CTX, m2.D_FF
    H, dk, dv = PLASTIC_HEADS, PLASTIC_DK, PLASTIC_DV
    emb = V * d + T * d + 2 * d
    attn = 2 * (2 * d + 3 * d * d + d * d)
    mlp = 2 * (2 * d + 2 * d * d_ff)
    n_scal = 2 * H
    per_layer = 2 * d + 2 * d * H * dk + 2 * d * H * dv + n_scal
    plastic = 2 * per_layer
    return {"total": emb + attn + mlp + plastic, "embedding": emb, "attention": attn,
            "mlp": mlp, "plastic": plastic, "plastic_per_layer": per_layer,
            "n_attn_layers": 2, "n_plastic_layers": 2, "d_ff": d_ff, "layout": "fill",
            "plastic_heads": H, "plastic_dk": dk, "plastic_dv": dv, "plastic_kwta": PLASTIC_KWTA}


def port_flops_per_token(T: int | None = None) -> dict:
    """Analytic matmul FLOPs/token with the port's d_k (same accounting as m2.flops_per_token)."""
    T = int(T or m2.CTX)
    d, V, d_ff = m2.D_MODEL, m2.VOCAB, m2.D_FF
    H, dk, dv = PLASTIC_HEADS, PLASTIC_DK, PLASTIC_DV
    keys_eff = (T + 1) / 2.0
    n_pl, n_tr = 2, 2
    head = 2 * V * d
    attn_proj = 2 * (2 * (3 * d * d) + 2 * (d * d))
    attn_bilin = 2 * (2 * 2 * d * keys_eff)
    mlp = 2 * (2 * (2 * d * d_ff))
    pl_proj = n_pl * (2 * (2 * d * H * dk + 2 * d * H * dv))
    pl_read = n_pl * (H * (2 * T * dk + n_tr * 2 * T * dv))
    pl_state = n_pl * (n_tr * 2 * H * dk * dv)
    total = head + attn_proj + attn_bilin + mlp + pl_proj + pl_read + pl_state
    return {"total": int(round(total)), "lm_head": int(round(head)),
            "attn_proj": int(round(attn_proj)), "attn_bilinear": int(round(attn_bilin)),
            "mlp": int(round(mlp)), "plastic_proj": int(round(pl_proj)),
            "plastic_read": int(round(pl_read)), "plastic_state": int(round(pl_state)),
            "keys_eff": round(float(keys_eff), 2), "T": T, "n_attn_layers": 2,
            "n_plastic_layers": n_pl}


def arm_spec() -> dict:
    pb = port_param_breakdown()
    parent_pb = m2.analytic_param_breakdown(BASE_ARM)
    return {"base": BASE_ARM, "layout": "fill", "kind": "bio", "d_ff": m2.D_FF,
            "params": int(pb["total"]), "added": int(pb["plastic"]),
            "parent_params": int(parent_pb["total"]), "parent_added": int(parent_pb["plastic"]),
            "param_ratio_vs_parent": round(pb["total"] / parent_pb["total"], 4),
            "param_breakdown": pb, "flops_per_token": port_flops_per_token(),
            "desc": ("bio plastic side-path (fill, after both blocks) with the E2 synthetic "
                     "winner key geometry d_k=512, k-WTA 16 (k/d=0.031); parent 2l-p1 code "
                     "otherwise (dv=64, 4 heads, learned w_k, dual-trace read)")}


def port_cfg(tiny: bool = False) -> dict:
    cfg = m2.cfg_for_arm(BASE_ARM, tiny=tiny, seed=om.SEED)
    cfg = dict(cfg)
    cfg["plastic_heads"] = PLASTIC_HEADS
    cfg["plastic_dk"] = PLASTIC_DK
    cfg["plastic_dv"] = PLASTIC_DV
    cfg["plastic_kwta"] = PLASTIC_KWTA
    cfg["arm"] = PORT_ARM
    cfg["card_2l"] = om.CARD
    cfg["e2_card"] = CARD
    cfg["e2_source"] = E2_SOURCE["synthetic_winner"]
    return cfg


def build_port_model(tiny: bool = False, seed: int = om.SEED, device=None):
    """Same seed_all(seed) -> TwoLLM(cfg) stream as the parent; backbone init identical."""
    p8.seed_all(seed)
    model = m2.TwoLLM(port_cfg(tiny=tiny))
    if device is not None:
        model = model.to(device)
    return model, port_cfg(tiny=tiny)


@contextlib.contextmanager
def patched(out_root: Path = ART2):
    """Point the E1 pipeline at the port arm and the E2 artifact dir for one command."""
    orig = {"ARMS": om.ARMS, "build_model": om.build_model, "budget_dir": om.budget_dir,
            "train_dir": om.train_dir, "evals_dir": om.evals_dir,
            "results_paths": om.results_paths}
    had_spec = PORT_ARM in om.ARM_SPECS
    spec = arm_spec()
    om.ARM_SPECS[PORT_ARM] = spec
    om.ARMS = (PORT_ARM,)

    def _build(arm, tiny=False, seed=om.SEED, device=None):
        if arm == PORT_ARM:
            return build_port_model(tiny=tiny, seed=seed, device=device)
        return orig["build_model"](arm, tiny=tiny, seed=seed, device=device)

    def _budget_dir(budget):
        if budget == om.FAST:
            return Path(out_root) / "fast"
        return Path(out_root) / "exploratory_mid_snapshot"

    def _train_dir(budget, arm):
        return _budget_dir(budget) / arm

    def _evals_dir(budget):
        return _budget_dir(budget) / "evals"

    def _results_paths(budget):
        return (ROOT / f"oracle_memory_ceiling_e2_results_{budget}.json",
                ROOT / f"oracle_memory_ceiling_e2_results_{budget}.md")

    om.build_model = _build
    om.budget_dir = _budget_dir
    om.train_dir = _train_dir
    om.evals_dir = _evals_dir
    om.results_paths = _results_paths
    try:
        yield spec
    finally:
        om.ARMS = orig["ARMS"]
        om.build_model = orig["build_model"]
        om.budget_dir = orig["budget_dir"]
        om.train_dir = orig["train_dir"]
        om.evals_dir = orig["evals_dir"]
        om.results_paths = orig["results_paths"]
        if not had_spec:
            om.ARM_SPECS.pop(PORT_ARM, None)


def parent_backbone_equal(seed: int = om.SEED) -> dict:
    """Backbone (non-plastic) params of the port model vs parent 2l-p1 built from the same seed."""
    port, _ = build_port_model(tiny=False, seed=seed)
    parent, _ = m2.build_model(BASE_ARM, tiny=False, seed=seed)
    sp, sq = port.state_dict(), parent.state_dict()
    common = [k for k in sq if k in sp and not k.startswith("plastic.")]
    eq = all(torch.equal(sp[k], sq[k]) for k in common)
    plastic_shapes = {k: list(v.shape) for k, v in sp.items() if k.startswith("plastic.")}
    parent_plastic_shapes = {k: list(v.shape) for k, v in sq.items() if k.startswith("plastic.")}
    return {"backbone_keys_equal": bool(eq), "n_backbone_keys": len(common),
            "port_plastic_shapes": plastic_shapes, "parent_plastic_shapes": parent_plastic_shapes}


# ------------------------------------------------------------------ commands
def cmd_layout(args=None):
    t0 = time.time()
    spec = arm_spec()
    port, cfg = build_port_model(tiny=False, seed=om.SEED)
    parent, pcfg = m2.build_model(BASE_ARM, tiny=False, seed=om.SEED)
    eq = parent_backbone_equal()
    plast = [m for m in port.modules() if isinstance(m, p8.FastWeightLayer)]
    pl_check = [{"dk": m.dk, "dv": m.dv, "kwta": m.kwta, "heads": m.H, "mode": m.mode,
                 "w_k_shape": list(m.w_k.weight.shape), "w_q_shape": list(m.w_q.weight.shape),
                 "w_v_shape": list(m.w_v.weight.shape), "w_o_shape": list(m.w_o.weight.shape)}
                for m in plast]
    out = {"schema": "oracle_memory_ceiling_e2_layout_v1", "card": CARD, "created_utc": now_utc(),
           "arm": PORT_ARM, "geometry": port_geometry(), "spec": spec,
           "model_params": int(port.num_params()), "model_added_params": int(port.n_added_params()),
           "analytic_params": int(spec["params"]), "analytic_added": int(spec["added"]),
           "params_match_analytic": bool(port.num_params() == spec["params"]
                                         and port.n_added_params() == spec["added"]),
           "parent_model_params": int(parent.num_params()),
           "parent_added_params": int(parent.n_added_params()),
           "plastic_layers": pl_check, "backbone_init_equality": eq,
           "parent_code_unchanged": {"plastic_8k_2l_cfg_for_arm_source": "plastic_8k_2l.py",
                                     "note": "port overrides only plastic_dk/kwta/dv/heads in the cfg"},
           "elapsed_s": round(time.time() - t0, 2)}
    ART2.mkdir(parents=True, exist_ok=True)
    (ART2 / "port_layout.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("arm", "model_params", "model_added_params",
                                          "parent_model_params", "params_match_analytic",
                                          "plastic_layers")}, indent=1))
    print("backbone_init_equality:", out["backbone_init_equality"]["backbone_keys_equal"],
          f"({out['backbone_init_equality']['n_backbone_keys']} keys)")
    return out


def _fix_meta(path: Path, spec: dict):
    """Replace the parent-based param_breakdown/flops fields with the port arm's values."""
    d = json.loads(path.read_text(encoding="utf-8"))
    d["param_breakdown"] = spec["param_breakdown"]
    d["flops_per_token"] = spec["flops_per_token"]
    d["port"] = {"arm": PORT_ARM, "e2_source": E2_SOURCE, "geometry": port_geometry(),
                 "parent_base": BASE_ARM, "parent_params": spec["parent_params"],
                 "param_ratio_vs_parent": spec["param_ratio_vs_parent"]}
    path.write_text(json.dumps(d, indent=1), encoding="utf-8")
    return d


def cmd_train(args):
    budget = getattr(args, "budget", om.FAST) or om.FAST
    t0 = time.time()
    ns = SimpleNamespace(arm=PORT_ARM, budget=budget, resume=bool(getattr(args, "resume", False)),
                         max_steps=getattr(args, "max_steps", None),
                         max_seconds=getattr(args, "max_seconds", None) or None,
                         log_every=None, probe_every=None, out_dir=None, device=None,
                         tiny=False, no_probe=False)
    with patched(ART2) as spec:
        out = om.train_cmd(ns)
    for name in ("run_meta.json", "train.json"):
        pth = ART2 / budget / PORT_ARM / name
        if pth.exists():
            _fix_meta(pth, spec)
    print(f"[omc-e2-train] done in {round(time.time() - t0, 1)}s", flush=True)
    return out


def cmd_eval(args):
    budget = getattr(args, "budget", om.FAST) or om.FAST
    ns = SimpleNamespace(arm=PORT_ARM, budget=budget, plug=None, ckpt=None, force=True,
                         no_amp=bool(getattr(args, "no_amp", False)), skip_oracle=False,
                         skip_ruler=False, device=None)
    with patched(ART2) as spec:
        out = om.eval_cmd(ns)
    pth = ART2 / budget / "evals" / f"eval_{PORT_ARM}.json"
    if pth.exists():
        _fix_meta(pth, spec)
    return out


# ------------------------------------------------------------------ summarize
def _read_json(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def _comparisons(oracle_mem: dict) -> dict:
    """E1 primary family (P1/P2/P3) for one arm; same code path as om.summarize_cmd."""
    comp, raw_ps = {}, []
    for cid, a_cond, b_cond, ts in om.COMPARISONS:
        ra = oracle_mem["conditions"][a_cond]["rows"]
        rb = oracle_mem["conditions"][b_cond]["rows"]
        if ts == "L>=2":
            ra = [r for r in ra if int(r["n_tokens"]) >= 2]
            rb = [r for r in rb if int(r["n_tokens"]) >= 2]
        elif ts != "all":
            raise ValueError(ts)
        pt, ct = om._pair_top1_nll(ra, rb)
        comp[cid] = {"comparison": f"{a_cond} - {b_cond}", "task_set": ts,
                     "n_tasks": int(pt.get("n", 0)), "top1": pt, "nll": ct}
        raw_ps.append(pt.get("mcnemar_exact_p", 1.0))
    adjs = sc.holm(raw_ps)
    for (cid, _a, _b, _ts), p_adj in zip(om.COMPARISONS, adjs):
        r = comp[cid]
        pt = r["top1"]
        ci_cl = pt["cluster_bootstrap_pooled_ci_pp"]
        ci_task = pt["task_bootstrap_ci_pp"]
        improved = pt["diff_pp"] > 0
        ci_cl_excl = bool((ci_cl[0] > 0) if improved else (ci_cl[1] < 0))
        ci_task_excl = bool((ci_task[0] > 0) if improved else (ci_task[1] < 0))
        r["holm_adjusted_p"] = round(float(p_adj), 6)
        r["ci_cluster_excludes_zero"] = ci_cl_excl
        r["ci_task_excludes_zero"] = ci_task_excl
        r["cleared"] = bool(improved and ci_cl_excl and ci_task_excl and p_adj < 0.05)
        r["direction"] = "gain" if improved else ("loss" if pt["diff_pp"] < 0 else "tie")
    return {"by_id": comp, "holm_m": om.HOLM_M, "verdict": om._arm_verdict(comp)}


def _ruler_vs_parent(ev: dict, base: str, budget: str) -> dict:
    """No-harm rule copied from om.summarize_cmd (parent baseline of the same base arm/budget)."""
    par, par_path = om.parent_baseline_eval(base, budget)
    rul = {"families": {fam: ev["ruler"]["families"][fam]["summary"] for fam in p8.FAMILIES},
           "tasks_sha256": ev["ruler"].get("tasks_sha256"),
           "parent_baseline_path": str(par_path), "parent_baseline_found": bool(par is not None)}
    if par is not None:
        harm_ps, harm_fams, vs_parent = [], [], {}
        for fam in ("cloze_open", "cloze_mc", "recall_near"):
            ra = ev["ruler"]["families"][fam]["rows"]
            rb = par["families"][fam]["rows"]
            pt, ct = om._pair_top1_nll(ra, rb)
            vs_parent[fam] = {"top1": pt, "nll": ct}
            harm_ps.append(pt.get("mcnemar_exact_p", 1.0))
            harm_fams.append(fam)
        adjs = sc.holm(harm_ps)
        for fam, pa in zip(harm_fams, adjs):
            r = vs_parent[fam]
            ci = r["top1"]["cluster_bootstrap_pooled_ci_pp"]
            r["holm_mcnemar_p"] = round(float(pa), 6)
            r["harm"] = bool(r["top1"]["diff_pp"] < 0 and ci[1] < 0 and pa < 0.05)
            r["gain"] = bool(r["top1"]["diff_pp"] > 0 and ci[0] > 0 and pa < 0.05)
        ra = ev["ruler"]["families"]["lm_block"]["rows"]
        rb = par["families"]["lm_block"]["rows"]
        lb = p8.cont_pair_test(ra, rb, field="bpb", n_boot=om.N_BOOT)
        vs_parent["lm_block"] = {"bpb_diff_mean_block": lb["mean_diff"],
                                 "ci_block_bootstrap": lb["cluster_bootstrap_ci"],
                                 "n_blocks": lb["n"],
                                 "harm": bool(lb["cluster_bootstrap_ci"][0] > 0),
                                 "gain": bool(lb["cluster_bootstrap_ci"][1] < 0)}
        harm_list = [f for f in ("cloze_open", "cloze_mc", "recall_near")
                     if vs_parent[f]["harm"]] + (["lm_block"] if vs_parent["lm_block"]["harm"] else [])
        rul["vs_parent_baseline"] = vs_parent
        rul["harm_families"] = harm_list
        rul["no_harm"] = bool(not harm_list)
    return rul


def fast_port_gate(ev: dict, comp: dict) -> dict:
    """Pre-registered fast gate: oracle >= 10% (35/348) AND P3 (oracle - none) cleared."""
    s = ev["oracle_memory"]["conditions"]["oracle"]["summary"]
    k, n = int(s["correct"]), int(s["n"])
    p3 = comp["by_id"]["P3"]
    promising = bool(k >= FAST_PROMISING_K_MIN and p3["cleared"])
    return {"rule": "oracle span-exact top-1 >= 10% (>= 35/348) AND P3 oracle-none cleared (Holm m=3)",
            "oracle_k": k, "oracle_n": n, "oracle_acc": round(k / max(n, 1), 4),
            "k_min": FAST_PROMISING_K_MIN, "acc_min": FAST_PROMISING_ACC_MIN,
            "p3_cleared": bool(p3["cleared"]), "p3_holm_p": p3["holm_adjusted_p"],
            "promising": promising,
            "next": ("PROMISING -> exploratory mid 4,883 steps in isolated snapshot is allowed"
                     if promising else "AT_FLOOR -> stop; no mid run (honest uninformative port)")}


def cmd_summarize(args=None):
    budget = getattr(args, "budget", om.FAST) or om.FAST
    ev_path = ART2 / budget / "evals" / f"eval_{PORT_ARM}.json"
    tr_path = ART2 / budget / PORT_ARM / "train.json"
    ev = _read_json(ev_path)
    tr = _read_json(tr_path) if tr_path.exists() else None
    spec = arm_spec()
    comp = _comparisons(ev["oracle_memory"])
    gate = fast_port_gate(ev, comp) if budget == om.FAST else None
    rul = _ruler_vs_parent(ev, BASE_ARM, budget)
    # E1 same-budget parent evals (read-only) for the side-by-side table
    e1 = {}
    for arm in ("oracle-2l-p0", "oracle-2l-p1", "oracle-2l-p1-replace"):
        p = E1_FAST_EVALS / f"eval_{arm}.json"
        if p.exists():
            e1[arm] = _read_json(p)
    e1_arms = {}
    for arm, e in e1.items():
        omem = e["oracle_memory"]
        e1_arms[arm] = {"conditions": {c: omem["conditions"][c]["summary"] for c in om.CONDITIONS},
                        "by_L": {str(L): {c: omem["by_L"][str(L)][c] for c in om.CONDITIONS}
                                 for L in om.TARGET_LENS},
                        "primary_comparisons": _comparisons(omem),
                        "params": e.get("params")}
    port_om = ev["oracle_memory"]
    res = {
        "schema": "oracle_memory_ceiling_e2_results_v1", "card": CARD, "parent_card": om.CARD,
        "created_utc": now_utc(), "budget": budget, "pre_registered": bool(budget == om.FAST),
        "evidence_label": EVIDENCE_FAST, "protocol": "pattern_separation_completion_protocol.md (section 5)",
        "port": {"arm": PORT_ARM, "base_arm": BASE_ARM, "geometry": port_geometry(),
                 "e2_source": E2_SOURCE, "spec": spec,
                 "parent_code_unchanged": ["oracle_memory_ceiling.py", "plastic_8k.py", "plastic_8k_2l.py"],
                 "isolated_artifacts": str(ART2.relative_to(ROOT)).replace("\\", "/"),
                 "same_seed": om.SEED, "same_plans": True,
                 "plans": {"train_plan_meta_sha256": om.sha_or_none(om.TRAIN_PLAN_META),
                           "dev_plan_meta_sha256": om.sha_or_none(om.DEV_PLAN_META)}},
        "training": ({"step": tr.get("step"), "target_steps": tr.get("target_steps"),
                      "completed": tr.get("completed"), "tokens_seen": tr.get("tokens_seen"),
                      "train_seconds": tr.get("train_seconds"), "tok_per_s": tr.get("tok_per_s"),
                      "n_params": tr.get("n_params"), "n_added_params": tr.get("n_added_params"),
                      "probe_first": tr.get("probe_first"), "probe_last": tr.get("probe_last")}
                     if tr else None),
        "port_eval": {"arm": PORT_ARM, "params": ev.get("params"), "added_params": ev.get("added_params"),
                      "train_step": ev.get("train_step"), "eval_elapsed_s": ev.get("elapsed_s"),
                      "checkpoint_sha256": ev.get("checkpoint_sha256"),
                      "conditions": {c: port_om["conditions"][c]["summary"] for c in om.CONDITIONS},
                      "by_L": {str(L): {c: port_om["by_L"][str(L)][c] for c in om.CONDITIONS}
                               for L in om.TARGET_LENS},
                      "primary_comparisons": comp},
        "e1_fast_parents": e1_arms,
        "fast_port_gate": gate,
        "ruler_v1": rul,
        "gate_diagnostics": ({"gate": m2._gate_summary(tr), "openness_class": om._gate_openness(m2._gate_summary(tr))}
                             if tr and spec["kind"] != "none" else None),
        "reading": None,
    }
    # reading / final port verdict
    if gate is not None:
        if gate["promising"]:
            reading = "PORT_FAST_PROMISING_NEEDS_MID"
        else:
            reading = "PORT_FAST_AT_FLOOR_NOT_INFORMATIVE_HONEST_NEGATIVE"
    else:
        reading = "PORT_MID_EXPLORATORY"
    res["reading"] = reading
    OUT_JSON.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    OUT_MD.write_text(render_md(res), encoding="utf-8")
    print(f"[omc-e2-sum] reading={reading} gate={gate}")
    print(f"[omc-e2-sum] wrote {OUT_JSON} + {OUT_MD}")
    return res


def _pct(x):
    return f"{100.0 * float(x):.1f}%"


def render_md(res: dict) -> str:
    lines = []
    A = lines.append
    g = res["port"]["geometry"]
    A(f"# E2 port — sparse high-d bio key geometry in the 2L/8k E1 oracle arm (card `{res['card']}`)")
    A("")
    A(f"_created {res['created_utc']} · budget `{res['budget']}` · **{res['evidence_label']}**_")
    A("")
    A("## Verdict")
    A("")
    A(f"- reading: **`{res['reading']}`**")
    gate = res.get("fast_port_gate")
    if gate:
        A(f"- fast port gate ({gate['rule']}): oracle **{gate['oracle_k']}/{gate['oracle_n']} "
          f"({_pct(gate['oracle_acc'])})**, k_min {gate['k_min']}, P3 cleared={gate['p3_cleared']} "
          f"(Holm p {gate['p3_holm_p']}) → **promising={gate['promising']}** ({gate['next']})")
    rul = res["ruler_v1"]
    A(f"- frozen 8k dev ruler v1 no-harm vs parent `2l-p1` baseline (same budget): "
      f"**no_harm={rul.get('no_harm')}**, harm families {rul.get('harm_families')}")
    A("")
    A("## Ported setting (E2 synthetic winner → 2L/8k)")
    A("")
    A(f"- synthetic winner `{res['port']['e2_source']['synthetic_winner']}`: completion full-pattern exact "
      f"{_pct(res['port']['e2_source']['synthetic_full_pattern_exact'])} at the operating point "
      f"(vs current k-WTA 32/64 0.0%); verdict `{res['port']['e2_source']['synthetic_verdict']}`")
    A(f"- port arm **`{res['port']['arm']}`** = base `{res['port']['base_arm']}` with only the bio key "
      f"geometry swapped: d_k {g['parent_dk']}→**{g['plastic_dk']}**, k-WTA {g['parent_kwta']}→**{g['plastic_kwta']}** "
      f"(k/d {g['parent_k_over_d']}→{g['k_over_d']}); dv {g['plastic_dv']}, heads {g['plastic_heads']} unchanged")
    A(f"- params {res['port']['spec']['params']:,} vs parent {res['port']['spec']['parent_params']:,} "
      f"(+{res['port']['spec']['added'] - res['port']['spec']['parent_added']:,}, ratio {res['port']['spec']['param_ratio_vs_parent']}) — "
      f"NOT parameter matched (dk 8× grows w_q/w_k); backbone init bitwise equal to parent (layout check)")
    A(f"- unchanged: seed {res['port']['same_seed']}, E1 train/dev plans, loss, 4 conditions, eval protocol, "
      f"frozen 8k dev ruler v1; parents `oracle_memory_ceiling.py`/`plastic_8k.py`/`plastic_8k_2l.py` untouched; "
      f"artifacts isolated in `{res['port']['isolated_artifacts']}/`")
    A("")
    tr = res.get("training")
    if tr:
        A("## Training (fast port)")
        A("")
        A(f"- step {tr['step']}/{tr['target_steps']} completed={tr['completed']}, tokens {tr['tokens_seen']:,}, "
          f"{tr['train_seconds']} s, {tr['tok_per_s']} tok/s, params {tr['n_params']:,} (+{tr['n_added_params']:,})")
        if tr.get("probe_first") and tr.get("probe_last"):
            p0, p1 = tr["probe_first"], tr["probe_last"]
            A(f"- probe (64 train-domain episodes) oracle acc: first {_pct(p0['oracle']['acc'])} → "
              f"last {_pct(p1['oracle']['acc'])}; controls last: wrong_book {_pct(p1['wrong_book']['acc'])}, "
              f"shuffled {_pct(p1['shuffled']['acc'])}, none {_pct(p1['none']['acc'])}")
        A("")
    A("## Four-condition dev table (held-out 348 = 29 books × 12; span-exact top-1)")
    A("")
    A("| arm | params | condition | correct/n | span-exact | first-token | NLL/token |")
    A("|---|---|---|---|---|---|---|")
    pe = res["port_eval"]
    for c in om.CONDITIONS:
        s = pe["conditions"][c]
        A(f"| `{pe['arm']}` | {pe['params']:,} | {c} | {s['correct']}/{s['n']} | {_pct(s['acc'])} | "
          f"{_pct(s['first_token_acc'])} | {s['mean_nll_per_token']:.4f} |")
    for arm, e in res["e1_fast_parents"].items():
        for c in om.CONDITIONS:
            s = e["conditions"][c]
            A(f"| `{arm}` (E1 fast) | {e['params']:,} | {c} | {s['correct']}/{s['n']} | {_pct(s['acc'])} | "
              f"{_pct(s['first_token_acc'])} | {s['mean_nll_per_token']:.4f} |")
    A("")
    A("By-length breakdown (span-exact top-1):")
    A("")
    A("| arm | L | n | oracle | wrong_book | shuffled | none |")
    A("|---|---|---|---|---|---|---|")
    for L in om.TARGET_LENS:
        b = pe["by_L"][str(L)]
        A(f"| `{pe['arm']}` | {L} | {b['oracle']['n']} | {_pct(b['oracle']['acc'])} | "
          f"{_pct(b['wrong_book']['acc'])} | {_pct(b['shuffled']['acc'])} | {_pct(b['none']['acc'])} |")
    for arm, e in res["e1_fast_parents"].items():
        for L in om.TARGET_LENS:
            b = e["by_L"][str(L)]
            A(f"| `{arm}` (E1 fast) | {L} | {b['oracle']['n']} | {_pct(b['oracle']['acc'])} | "
              f"{_pct(b['wrong_book']['acc'])} | {_pct(b['shuffled']['acc'])} | {_pct(b['none']['acc'])} |")
    A("")
    A("## Primary mechanism check (E1 family, Holm m=3; span-exact top-1)")
    A("")
    A("| arm | comp | task set | n | arm | control | diff pp | cluster CI pp | task CI pp | McNemar p | Holm p | cleared | NLL diff |")
    A("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for arm, comps in [(pe["arm"], pe["primary_comparisons"])] + [
            (a, e["primary_comparisons"]) for a, e in res["e1_fast_parents"].items()]:
        for cid, r in comps["by_id"].items():
            pt, ct = r["top1"], r["nll"]
            A(f"| `{arm}` | {cid} {r['comparison']} | {r['task_set']} | {r['n_tasks']} | "
              f"{_pct(pt['a_acc'])} | {_pct(pt['b_acc'])} | {pt['diff_pp']:+.2f} | "
              f"{pt['cluster_bootstrap_pooled_ci_pp']} | {pt['task_bootstrap_ci_pp']} | "
              f"{pt['mcnemar_exact_p']:.3g} | {r['holm_adjusted_p']:.3g} | "
              f"**{r['cleared']}** | {ct['mean_diff']:+.3f} |")
    A("")
    A(f"Port arm primary verdict: `{pe['primary_comparisons']['verdict']}`")
    A("")
    A("## Frozen 8k dev ruler v1 (no-harm vs parent `2l-p1` baseline, same budget)")
    A("")
    A("| arm | family | value |")
    A("|---|---|---|")
    for fam in p8.FAMILIES:
        s = rul["families"][fam]
        if isinstance(s, dict) and "correct" in s and "n" in s:
            cell = f"{s['correct']}/{s['n']} ({_pct(s['acc'])})"
        elif isinstance(s, dict) and "bpb" in s:
            cell = f"BPB {float(s['bpb']):.4f}"
        else:
            cell = str(s)
        A(f"| `{pe['arm']}` | {fam} | {cell} |")
    A("")
    vp = rul.get("vs_parent_baseline")
    if vp:
        A("| family | arm | parent | diff pp | cluster CI pp | Holm p | harm | gain |")
        A("|---|---|---|---|---|---|---|---|")
        for fam in ("cloze_open", "cloze_mc", "recall_near"):
            pt = vp[fam]["top1"]
            A(f"| {fam} | {_pct(pt['a_acc'])} | {_pct(pt['b_acc'])} | {pt['diff_pp']:+.2f} | "
              f"{pt['cluster_bootstrap_pooled_ci_pp']} | {vp[fam]['holm_mcnemar_p']:.3g} | "
              f"{vp[fam]['harm']} | {vp[fam]['gain']} |")
        lb = vp["lm_block"]
        A(f"| lm_block BPB | — | — | {lb['bpb_diff_mean_block']:+.4f} | {lb['ci_block_bootstrap']} | — | "
          f"{lb['harm']} | {lb['gain']} |")
    A("")
    gd = res.get("gate_diagnostics")
    if gd and gd.get("gate"):
        ggate = gd["gate"]
        A("## Gate diagnostics (diagnostic only)")
        A("")
        A(f"- gate_mean_tail {ggate.get('gate_mean_tail')}, gate_slow_mean_tail {ggate.get('gate_slow_mean_tail')}, "
          f"sf_norm_tail {ggate.get('sf_norm_tail')}, out_rms_tail {ggate.get('out_rms_tail')} → {gd.get('openness_class')}")
        A("")
    A("## Cost / timing")
    A("")
    A(f"- train {tr['train_seconds']} s, eval {pe['eval_elapsed_s']} s; local GPU only (no rent, no push).")
    A("")
    A(f"Honest port scope: single seed {om.SEED}; fast is a 1.23M-token smoke (non-evidential); "
      f"the completion readout was not ported (no streaming form); dk=512 is not parameter matched to the parent. "
      f"See `pattern_separation_completion_protocol.md` section 5 for the pre-registered gate.")
    A("")
    return "\n".join(lines) + "\n"


def cmd_all(args):
    cmd_train(args)
    cmd_eval(args)
    return cmd_summarize(args)


def main(argv=None):
    ap = argparse.ArgumentParser(description="E2 port: sparse high-d bio key geometry in the 2L/8k oracle arm")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("layout").set_defaults(fn=cmd_layout)
    for name in ("train", "eval", "summarize", "all"):
        p = sub.add_parser(name)
        p.add_argument("--budget", default=om.FAST, choices=(om.FAST, om.MID))
        p.add_argument("--resume", action="store_true")
        p.add_argument("--max-steps", type=int, default=None)
        p.add_argument("--max-seconds", type=float, default=None)
        p.add_argument("--no-amp", action="store_true")
        p.set_defaults(fn={"train": cmd_train, "eval": cmd_eval, "summarize": cmd_summarize,
                           "all": cmd_all}[name])
    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
