"""plastic_8k_2l_e2.py — E2b: sparse high-d bio key geometry in the 2L/8k plastic language pilot.

Card t_f70a94e0. Add-on over the frozen parents `plastic_8k_2l.py` (t_247094ac) and
`plastic_8k.py` (t_b68d52d0) — neither is modified. Pre-registered in
`plastic_8k_2l_e2_protocol.md` before any run; see also `pattern_separation_completion_results.md`
(E2 synthetic verdict, t_dfc29030) and `oracle_memory_ceiling_results_mid.md` (E1, t_d0b7cb05).

Question: test the E2 winning key geometry (sparse high-d bio k-WTA codes) where memory is
REQUIRED — the 2L/8k plastic language pilot (literal masked-recall episodes + NTP, frozen 8k
development ruler v1) — instead of the E1 oracle-copy task (answer in context) or the fast
300-step budget (below floor).

New arms (<= 3; layout fill, bio FastWeightLayer math unchanged except the key constants):
  2l-p1-e2-d512k16   bio   d_k 64->512, k-WTA 32->16 (k/d 0.03125)   10,327,312 params
  2l-p1-e2-d256k16   bio   d_k 64->256, k-WTA 32->16 (k/d 0.0625)     8,754,448 params
  2l-p0-wide         plain d_ff 3841 (parameter-matched to d512: -16 params = 10,327,296)
Reused parent references (read-only at fast; 2l-p1 also trained at mid in the isolated
snapshot as the matched parent baseline):
  2l-p0 (6,786,816), 2l-p0b (7,574,784), 2l-p1 (7,574,800, parent primary)

Budgets:
  fast  (pre-registered smoke)   300 steps x 4,096 = 1,228,800 tokens, warmup 30
         -> FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE (new arms trained; parent refs reused
            read-only from runs/plastic_8k_2l/fast/evals/)
  mid   (EXPLORATORY, NOT pre-registered, isolated snapshot only)
         4,883 steps x 4,096 = 20,000,768 tokens, warmup 300, log every 50, ckpt every 250
         -> EXPLORATORY_MID_NOT_PREREGISTERED (directional probe only; far below ~140M)
Parent full 140M / rental budget is NOT run. Local chunked <=150 s slices with --resume.

Subcommands
  snapshot-mid  write isolated mid snapshot (code/protocol/config hashes + code copy)
  leakage       16-token shingle audit of the fast + mid frozen-plan prefixes vs 29 dev books
  train         --arm <arm> --budget fast|mid [--resume] [--max-seconds S] [--max-steps N]
  val           --arm <arm> --budget ...
  eval          --arm <arm> --budget ... [--plug gateoff|gate1|stateoff|randomwrite]
  summarize     --budget fast|mid [--arms ...] -> plastic_8k_2l_e2_results_<budget>.{json,md}
  smoke         4-step GPU smoke per arm -> runs/plastic_8k_2l_e2/smoke/
  sanity        tiny 2-layer loss-decrease + gate gradient flow -> runs/plastic_8k_2l_e2/sanity.json
  layout        print analytic param / FLOPs-per-token table (no model build)
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import plastic_8k as p8  # noqa: E402
import plastic_8k_2l as m2  # noqa: E402
import stats_conventions as sc  # noqa: E402

# --------------------------------------------------------------------- constants
CARD = "t_f70a94e0"
PARENT_CARD_2L = m2.CARD_2L          # t_247094ac
E2_CARD = "t_dfc29030"
PROTOCOL = "plastic_8k_2l_e2_protocol.md"

ART = ROOT / "runs" / "plastic_8k_2l_e2"
FAST_DIR = ART / "fast"
MID_DIR = ART / "exploratory_mid_snapshot"
SMOKE_DIR = ART / "smoke"
SANITY_PATH = ART / "sanity.json"
LEAKAGE_PATH = ART / "leakage_2l_e2.json"
CONFIG_MIRROR = ROOT / "configs" / "plastic_8k_2l_e2.json"
PARENT_FAST_EVALS = ROOT / "runs" / "plastic_8k_2l" / "fast" / "evals"
PARENT_FAST_DIR = ROOT / "runs" / "plastic_8k_2l" / "fast"
E2_ORACLE_FAST_EVAL = (ROOT / "runs" / "oracle_memory_ceiling_e2" / "fast" / "evals"
                       / "eval_oracle-2l-p1-e2-d512k16.json")

VOCAB, CTX, D_MODEL, N_LAYERS = m2.VOCAB, m2.CTX, m2.D_MODEL, m2.N_LAYERS
N_HEADS, PLASTIC_H, DV = m2.N_HEADS, m2.PLASTIC_H, m2.DV
DK_PARENT, KWTA_PARENT = m2.DK, m2.KWTA
SEED = m2.SEED
TOKENS_PER_STEP = m2.TOKENS_PER_STEP
NTP_SLOTS, EP_SLOTS, EP_LEN = m2.NTP_SLOTS, m2.EP_SLOTS, m2.EP_LEN

LAYOUT_PLAIN, LAYOUT_FILL = m2.LAYOUT_PLAIN, m2.LAYOUT_FILL

FAST, MID, DEFAULT_BUDGET = "fast", "mid", "fast"
N_MID_STEPS = 4883
BUDGETS = {
    # pre-registered plumbing/sanity smoke (same tokens/warmup as parent fast; ckpt_every 100
    # so a >150 s arm can be chunked/resumed locally)
    FAST: {"steps": 300, "warmup": 30, "val_every": 0, "ckpt_every": 100, "log_every": 25,
           "tokens_total": 300 * TOKENS_PER_STEP},
    # exploratory mid: NOT pre-registered, isolated snapshot only; same convention as parent
    # E1 mid (4,883 steps x 4,096 = 20,000,768 tokens, warmup 300, log every 50, ckpt 250)
    MID: {"steps": N_MID_STEPS, "warmup": 300, "val_every": 1000, "ckpt_every": 250,
          "log_every": 50, "tokens_total": N_MID_STEPS * TOKENS_PER_STEP},
}
FAST_TRAIN_LIMIT_S = 120.0

EVIDENCE_LABEL = {
    FAST: ("FAST 2-min plumbing/mechanism smoke pilot ONLY (~1.23M tokens = 0.12-0.18 "
           "tok/param, far below Chinchilla ~140M) — NOT semantic evidence; do not interpret "
           "accuracy/nulls as evidence. A positive/interesting signal => re-run --budget mid."),
    MID: ("EXPLORATORY_MID_NOT_PREREGISTERED — 4,883 steps x 4,096 = 20,000,768 tokens "
          "(2.00 tok/param 2l-p1-e2-d512k16; 1.94 2l-p1), isolated snapshot, NOT "
          "pre-registered: directional probe only, far below the ~140M full budget; do not "
          "treat accuracy/nulls as semantic evidence."),
}

# ---- arm specs (new arms carry dk/kwta/tiny_dk/tiny_kwta; parent refs keep 64/32) ----
NEW_ARM_SPECS = {
    "2l-p1-e2-d512k16": {
        "status": "NEW_PRIMARY", "layout": LAYOUT_FILL, "kind": "bio", "d_ff": 1536,
        "plastic_layers": [0, 1], "replace_blocks": [], "dk": 512, "kwta": 16,
        "tiny_dk": 64, "tiny_kwta": 2, "params": 10327312,
        "desc": "bio fill arm with the E2 synthetic winner key geometry: d_k 64->512, "
                "k-WTA 32->16 (k/d 0.03125); dv 64, 4 heads, parent FastWeightLayer math"},
    "2l-p1-e2-d256k16": {
        "status": "NEW_SECONDARY", "layout": LAYOUT_FILL, "kind": "bio", "d_ff": 1536,
        "plastic_layers": [0, 1], "replace_blocks": [], "dk": 256, "kwta": 16,
        "tiny_dk": 32, "tiny_kwta": 2, "params": 8754448,
        "desc": "bio fill arm with sparse high-d key geometry d_k 64->256, k-WTA 32->16 "
                "(k/d 0.0625); dv 64, 4 heads"},
    "2l-p0-wide": {
        "status": "NEW_CONTROL", "layout": LAYOUT_PLAIN, "kind": "none", "d_ff": 3841,
        "plastic_layers": [], "replace_blocks": [], "dk": None, "kwta": None,
        "tiny_dk": None, "tiny_kwta": None, "params": 10327296,
        "desc": "plain 2-layer 8k cortex parameter-matched to the d512 arm (d_ff 3841; "
                "-16 params vs 2l-p1-e2-d512k16, 0.0002%)"},
}
REUSED_ARMS = ("2l-p0", "2l-p0b", "2l-p1")
NEW_ARMS = ("2l-p1-e2-d512k16", "2l-p1-e2-d256k16", "2l-p0-wide")
ARMS = ("2l-p0", "2l-p0b", "2l-p1", "2l-p0-wide", "2l-p1-e2-d256k16", "2l-p1-e2-d512k16")
BIO_ARMS = ("2l-p1", "2l-p1-e2-d256k16", "2l-p1-e2-d512k16")
NEW_BIO_ARMS = ("2l-p1-e2-d256k16", "2l-p1-e2-d512k16")
PLAIN_ARMS = ("2l-p0", "2l-p0b", "2l-p0-wide")
FAST_RUN_ARMS = NEW_ARMS                      # parent fast refs reused read-only
MID_PRIMARY_ARMS = ("2l-p1", "2l-p0-wide", "2l-p1-e2-d512k16")
MID_OPTIONAL_ARMS = ("2l-p1-e2-d256k16", "2l-p0b")


def _build_arm_specs():
    out = {}
    for arm in REUSED_ARMS:
        s = dict(m2.ARM_SPECS[arm])
        s["status"] = "REUSED_PARENT"
        s["dk"] = DK_PARENT if s["kind"] != "none" else None
        s["kwta"] = KWTA_PARENT if s["kind"] != "none" else None
        s["tiny_dk"] = 8 if s["kind"] != "none" else None
        s["tiny_kwta"] = 4 if s["kind"] != "none" else None
        out[arm] = s
    out.update({k: dict(v) for k, v in NEW_ARM_SPECS.items()})
    return out


ARM_SPECS = _build_arm_specs()

PLUGS = {arm: ("gateoff", "gate1", "stateoff", "randomwrite") for arm in BIO_ARMS}

# primary confirmatory family (Holm m = 2) on recall_far span-exact top-1
PRIMARY_COMPARISONS = (
    ("2l-p1-e2-d512k16", "2l-p1"),
    ("2l-p1-e2-d512k16", "2l-p0-wide"),
)
HARM_FAMILIES = ("cloze_open", "cloze_mc", "recall_near")
N_BOOT = 4000
P_NEAR_FLOOR = 0.05

TINY_BASE = {"vocab_size": VOCAB, "d_model": 64, "n_layers": N_LAYERS, "n_heads": 2,
             "d_ff": 128, "ctx": CTX, "dropout": 0.0, "plastic_heads": 2, "plastic_dv": 8}


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha_or_none(path):
    p = Path(path)
    return p8.gs.sha256_file(p) if p.exists() else None


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def budget_dir(budget: str) -> Path:
    if budget == FAST:
        return FAST_DIR
    if budget == MID:
        return MID_DIR
    raise ValueError(f"unknown budget {budget}")


def train_dir(budget: str, arm: str) -> Path:
    return budget_dir(budget) / arm


def val_dir(budget: str) -> Path:
    return budget_dir(budget) / "val" if budget == FAST else budget_dir(budget) / "val"


def evals_dir(budget: str) -> Path:
    return budget_dir(budget) / "evals"


def results_paths(budget: str):
    return (ROOT / f"plastic_8k_2l_e2_results_{budget}.json",
            ROOT / f"plastic_8k_2l_e2_results_{budget}.md")


# ================================================================ layout / budgets
def arm_layout(arm: str) -> dict:
    s = ARM_SPECS[arm]
    kind = str(s["kind"])
    n_pl = len(s["plastic_layers"]) if kind != "none" else 0
    n_rep = len(s["replace_blocks"]) if s["layout"] == m2.LAYOUT_REPLACE else 0
    return {"d_model": D_MODEL, "n_layers": N_LAYERS, "n_heads": N_HEADS, "vocab": VOCAB,
            "d_ff": int(s["d_ff"]), "n_attn": N_LAYERS - n_rep, "n_plastic": n_pl,
            "kind": kind, "plastic_heads": PLASTIC_H, "dk": s["dk"], "kwta": s["kwta"],
            "dv": DV, "layout": s["layout"], "replace_blocks": list(s["replace_blocks"])}


def analytic_param_breakdown(arm: str) -> dict:
    """Closed-form parameter breakdown for an E2b arm (asserted against models in tests)."""
    L = arm_layout(arm)
    d, V, T, d_ff = L["d_model"], L["vocab"], CTX, L["d_ff"]
    H, dk, dv = L["plastic_heads"], L["dk"], L["dv"]
    emb = V * d + T * d + 2 * d
    attn = L["n_attn"] * (2 * d + 3 * d * d + d * d)
    mlp = L["n_layers"] * (2 * d + 2 * d * d_ff)
    n_scal = 2 * H if L["kind"] != "none" else 0
    if L["n_plastic"]:
        plastic = L["n_plastic"] * (2 * d + 2 * d * H * dk + 2 * d * H * dv + n_scal)
    else:
        plastic = 0
    return {"total": emb + attn + mlp + plastic, "embedding": emb, "attention": attn,
            "mlp": mlp, "plastic": plastic, "n_attn_layers": L["n_attn"],
            "n_plastic_layers": L["n_plastic"], "d_ff": d_ff, "layout": L["layout"],
            "dk": dk, "kwta": L["kwta"], "dv": dv, "plastic_heads": H}


def flops_per_token(arm: str, T: int | None = None) -> dict:
    """Analytic matmul FLOPs/token for a T-token chunk (2 x MACs; LN/softmax skipped)."""
    T = int(T or CTX)
    L = arm_layout(arm)
    d, V, d_ff = L["d_model"], L["vocab"], L["d_ff"]
    H, dk, dv = L["plastic_heads"], L["dk"], L["dv"]
    keys_eff = (T + 1) / 2.0
    head = 2 * V * d
    attn_proj = L["n_attn"] * (2 * (3 * d * d) + 2 * (d * d))
    attn_bilin = L["n_attn"] * (2 * 2 * d * keys_eff)
    mlp = L["n_layers"] * (2 * (2 * d * d_ff))
    n_tr = 2 if L["kind"] == "bio" else (1 if L["kind"] == "generic" else 0)
    pl_proj = L["n_plastic"] * (4 * d * H * dk + 4 * d * H * dv) if n_tr else 0
    pl_read = L["n_plastic"] * (H * (2 * T * dk + n_tr * 2 * T * dv)) if n_tr else 0
    pl_state = L["n_plastic"] * (n_tr * 2 * H * dk * dv) if n_tr else 0
    total = head + attn_proj + attn_bilin + mlp + pl_proj + pl_read + pl_state
    return {"total": int(round(total)), "lm_head": int(round(head)),
            "attn_proj": int(round(attn_proj)), "attn_bilinear": int(round(attn_bilin)),
            "mlp": int(round(mlp)), "plastic_proj": int(round(pl_proj)),
            "plastic_read": int(round(pl_read)), "plastic_state": int(round(pl_state)),
            "keys_eff": round(float(keys_eff), 2), "T": T,
            "n_attn_layers": L["n_attn"], "n_plastic_layers": L["n_plastic"]}


def lr_at_step(s: int, steps: int, warmup: int) -> float:
    if warmup > 0 and s < warmup:
        return p8.LR * (s + 1) / float(warmup)
    prog = (s - warmup) / max(1, steps - warmup)
    prog = min(1.0, max(0.0, float(prog)))
    return p8.LR_MIN + 0.5 * (p8.LR - p8.LR_MIN) * (1.0 + math.cos(math.pi * prog))


def budget_spec(budget: str) -> dict:
    if budget not in BUDGETS:
        raise ValueError(f"unknown budget {budget}")
    b = dict(BUDGETS[budget])
    b["budget"] = budget
    b["tokens_per_step"] = TOKENS_PER_STEP
    b["tokens_total"] = int(b["steps"]) * TOKENS_PER_STEP
    b["seed"] = SEED
    b["pre_registered"] = bool(budget == FAST)
    b["tokens_per_param"] = {arm: round(b["tokens_total"] / ARM_SPECS[arm]["params"], 3)
                             for arm in ARMS}
    b["evidence_label"] = EVIDENCE_LABEL[budget]
    return b


# ============================================================== snapshot isolation
def snapshot_mid_cmd(args=None):
    """Write the isolated mid snapshot (code copy + manifest) before any mid training."""
    MID_DIR.mkdir(parents=True, exist_ok=True)
    man_path = MID_DIR / "snapshot_manifest.json"
    code_path = MID_DIR / "code_snapshot_plastic_8k_2l_e2.py"
    force = bool(getattr(args, "force", False))
    cur_sha = sha_or_none(Path(__file__))
    if man_path.exists() and not force:
        man = _read_json(man_path)
        if man.get("module_sha256") == cur_sha:
            print(f"[p8-2l-e2-snap] exists and matches current module ({cur_sha[:12]})",
                  flush=True)
            return man
        raise RuntimeError("mid snapshot exists but module changed; rerun with --force")
    dev_meta = _read_json(p8.DEV_META)
    man = {
        "schema": "plastic_8k_2l_e2_mid_snapshot_v1",
        "created_utc": now_utc(),
        "card": CARD,
        "label": EVIDENCE_LABEL[MID],
        "budget_spec": budget_spec(MID),
        "note": ("exploratory mid-budget run (4,883 steps = 20,000,768 tokens), NOT "
                 "pre-registered; isolated snapshot: code/protocol/config hashed and code "
                 "copied before training; the pre-registered fast protocol/constants are "
                 "unchanged."),
        "arms": list(MID_PRIMARY_ARMS),
        "optional_arms": list(MID_OPTIONAL_ARMS),
        "module_sha256": cur_sha,
        "protocol_sha256": sha_or_none(ROOT / PROTOCOL),
        "config_sha256": sha_or_none(CONFIG_MIRROR),
        "parent_plastic_8k_2l_sha256": sha_or_none(ROOT / "plastic_8k_2l.py"),
        "parent_plastic_8k_sha256": sha_or_none(ROOT / "plastic_8k.py"),
        "stats_conventions_sha256": sha_or_none(ROOT / "stats_conventions.py"),
        "train_bin_sha256": sha_or_none(p8.TRAIN_BIN),
        "windows_json_sha256": sha_or_none(p8.WINDOWS_PATH),
        "episodes_npz_sha256": sha_or_none(p8.EPISODES_PATH),
        "frozen_ruler_sha256": dev_meta["tasks_sha256"],
        "code_snapshot": code_path.name,
    }
    man_path.write_text(json.dumps(man, indent=1), encoding="utf-8")
    code_path.write_text(Path(__file__).read_text(encoding="utf-8"), encoding="utf-8")
    print(f"[p8-2l-e2-snap] wrote {man_path} + {code_path.name} "
          f"(module {cur_sha[:12]})", flush=True)
    return man


def check_mid_snapshot():
    man_path = MID_DIR / "snapshot_manifest.json"
    if not man_path.exists():
        raise RuntimeError("mid snapshot missing; run `plastic_8k_2l_e2.py snapshot-mid` first")
    man = _read_json(man_path)
    cur = sha_or_none(Path(__file__))
    if man.get("module_sha256") != cur:
        raise RuntimeError(f"module changed since mid snapshot ({cur[:12]} != "
                           f"{str(man.get('module_sha256'))[:12]}); mid run must use the "
                           f"snapshot code")
    return man


# ================================================================== model build
def cfg_for_arm(arm: str, tiny: bool = False, seed: int = SEED) -> dict:
    if arm not in ARM_SPECS:
        raise ValueError(f"unknown E2b arm {arm}")
    spec = ARM_SPECS[arm]
    if arm in REUSED_ARMS:
        # exact parent cfg (init stream identical to the parent arm)
        cfg = m2.cfg_for_arm(arm, tiny=tiny, seed=seed)
        cfg["card_e2b"] = CARD
        return cfg
    if tiny:
        cfg = dict(TINY_BASE)
        if spec["kind"] == "none":
            cfg["plastic_dk"] = 8
            cfg["plastic_kwta"] = 4
        else:
            cfg["plastic_dk"] = int(spec["tiny_dk"]) if spec["tiny_dk"] is not None else int(spec["dk"])
            cfg["plastic_kwta"] = int(spec["tiny_kwta"]) if spec["tiny_kwta"] is not None else int(spec["kwta"])
    else:
        cfg = {"name": "plastic_8k_2l_e2", "vocab_size": VOCAB, "d_model": D_MODEL,
               "n_layers": N_LAYERS, "n_heads": N_HEADS, "d_ff": int(spec["d_ff"]),
               "ctx": CTX, "dropout": 0.0, "plastic_heads": PLASTIC_H,
               "plastic_dk": int(spec["dk"]) if spec["dk"] is not None else DK_PARENT,
               "plastic_dv": DV,
               "plastic_kwta": int(spec["kwta"]) if spec["kwta"] is not None else KWTA_PARENT}
    cfg["layout_2l"] = spec["layout"]
    cfg["plastic_kind"] = spec["kind"]
    cfg["plastic_layers"] = list(spec["plastic_layers"])
    cfg["replace_blocks"] = list(spec["replace_blocks"])
    cfg["arm"] = arm
    cfg["card_e2b"] = CARD
    cfg["e2_card"] = E2_CARD
    cfg["seed"] = int(seed)
    return cfg


def build_model(arm: str, tiny: bool = False, seed: int = SEED, device=None):
    cfg = cfg_for_arm(arm, tiny=tiny, seed=seed)
    p8.seed_all(seed)
    model = m2.TwoLLM(cfg)
    if device is not None:
        model = model.to(device)
    return model, cfg


def build_model_from_cfg(cfg: dict, device=None):
    model = m2.TwoLLM(cfg)
    if device is not None:
        model = model.to(device)
    return model


# ============================================================== leakage audit
def leakage_cmd(args=None):
    """16-token shingle audit of the fast + mid frozen-plan prefixes vs the 29 dev books."""
    ART.mkdir(parents=True, exist_ok=True)
    win = p8.load_windows()
    eps = p8.load_episodes()
    sh = p8.heldout_shingles()
    mm = np.memmap(p8.TRAIN_BIN, dtype=np.uint16, mode="r")
    _, boundaries = p8.load_boundaries()
    steps_avail = len(win["steps_data"])
    ep_avail = len(eps["off"])
    t0 = time.time()
    per = {}
    for budget in (FAST, MID):
        steps = int(BUDGETS[budget]["steps"])
        n_ep = steps * EP_SLOTS
        if steps > steps_avail or n_ep > ep_avail:
            raise RuntimeError(f"budget {budget} exceeds frozen asset plan ({steps}>{steps_avail} "
                               f"or {n_ep}>{ep_avail})")
        hit_ntp = n_ntp = hit_ep = bad = 0
        for step in win["steps_data"][:steps]:
            for j, (off, bid) in enumerate(step):
                length = CTX if j < NTP_SLOTS else EP_LEN
                b = next((x for x in boundaries if int(x["book_id"]) == int(bid)), None)
                if b is None or int(off) < int(b["tok_start"]) or int(off) + length > int(b["tok_end"]):
                    bad += 1
            for off, _bid in step[:NTP_SLOTS]:
                n_ntp += 1
                arr = np.asarray(mm[int(off):int(off) + CTX], dtype=np.uint64)
                if p8._has_hit(sh, p8.window_hashes(arr, p8.SHINGLE_K)):
                    hit_ntp += 1
        for i in range(n_ep):
            off = int(eps["off"][i])
            arr = np.asarray(mm[off:off + EP_LEN], dtype=np.uint64)
            if p8._has_hit(sh, p8.window_hashes(arr, p8.SHINGLE_K)):
                hit_ep += 1
        per[budget] = {"steps": steps, "tokens": steps * TOKENS_PER_STEP,
                       "n_windows_checked": int(n_ntp), "n_windows_with_heldout_shingle": int(hit_ntp),
                       "n_episode_streams_checked": int(n_ep),
                       "n_episode_streams_with_heldout_shingle": int(hit_ep),
                       "n_anchor_boundary_violations": int(bad)}
        print(f"[p8-2l-e2-leak] {budget}: ntp {hit_ntp}/{n_ntp} ep {hit_ep}/{n_ep} "
              f"boundary_viol {bad} ({time.time()-t0:.0f}s)", flush=True)
    dev_meta = _read_json(p8.DEV_META)
    leak = {
        "schema": "plastic_8k_2l_e2_leakage_v1", "created_utc": now_utc(), "card": CARD,
        "shingle_k": p8.SHINGLE_K,
        "heldout_books": sorted(int(k[2:]) for k in p8.load_heldout_books()),
        "n_heldout_shingles": int(len(sh)), "budgets": per,
        "episode_plan": "parent literal masked-recall plan (episodes.npz), 100% literal; "
                        "no paraphrase/abstract mixture; frozen v1/v2 books/tasks untouched",
        "train_bin_sha256": sha_or_none(p8.TRAIN_BIN),
        "windows_sha256": sha_or_none(p8.WINDOWS_PATH),
        "episodes_sha256": sha_or_none(p8.EPISODES_PATH),
        "frozen_ruler_sha256": dev_meta["tasks_sha256"],
        "elapsed_s": round(time.time() - t0, 1),
    }
    LEAKAGE_PATH.write_text(json.dumps(leak, indent=1) + "\n", encoding="utf-8")
    bad_any = any(v["n_windows_with_heldout_shingle"] or v["n_episode_streams_with_heldout_shingle"]
                  or v["n_anchor_boundary_violations"] for v in per.values())
    if bad_any:
        raise RuntimeError(f"leakage/boundary audit failed: {leak['budgets']}")
    print(f"[p8-2l-e2-leak] wrote {LEAKAGE_PATH}", flush=True)
    return leak


# ====================================================================== trainer
def train_cmd(args):
    arm = args.arm
    if arm not in ARM_SPECS:
        raise ValueError(arm)
    budget = args.budget or DEFAULT_BUDGET
    if budget == MID:
        check_mid_snapshot()
    bspec = budget_spec(budget)
    out_dir = Path(args.out_dir) if args.out_dir else train_dir(budget, arm)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = p8.device_of(args.device)
    p8.seed_all(SEED)
    win = p8.load_windows()
    eps = p8.load_episodes()
    mm = np.memmap(p8.TRAIN_BIN, dtype=np.uint16, mode="r")
    model, cfg = build_model(arm, tiny=bool(args.tiny), seed=SEED, device=device)
    if model.head.weight.data_ptr() != model.tok_emb.weight.data_ptr():
        raise RuntimeError("tied embedding/head weights expected")
    opt = torch.optim.AdamW(model.parameters(), lr=p8.LR, betas=(p8.BETA1, p8.BETA2),
                            weight_decay=p8.WD)
    target_steps = int(args.max_steps) if args.max_steps else int(bspec["steps"])
    warmup = int(min(bspec["warmup"], max(1, target_steps // 10))) if budget == FAST else int(bspec["warmup"])
    if args.max_steps and budget == MID:
        warmup = int(min(bspec["warmup"], max(1, target_steps // 10)))
    log_every = int(args.log_every if args.log_every is not None else bspec["log_every"])
    val_every = int(args.val_every if args.val_every is not None else bspec["val_every"])
    ckpt_every = int(bspec["ckpt_every"])
    state = {"arm": arm, "budget": budget, "step": 0, "target_steps": target_steps,
             "warmup": warmup, "completed": False, "history": [], "train_seconds": 0.0,
             "tokens_seen": 0, "seed": SEED, "tokens_per_step": TOKENS_PER_STEP,
             "n_params": model.num_params(), "n_added_params": model.n_added_params(),
             "card_e2b": CARD, "layout_2l": cfg["layout_2l"], "from_scratch": True,
             "init": "random (seed_all(SEED) before TwoLLM construction; skeleton == parent 2L)"}
    ckpt_path = out_dir / "ckpt.pt"
    log_path = out_dir / "train_log.jsonl"
    if args.resume and ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        if ck.get("opt") is not None:
            opt.load_state_dict(ck["opt"])
        state = ck["state"]
        target_steps = int(state["target_steps"])
        warmup = int(state.get("warmup", warmup))
        print(f"[p8-2l-e2-train] resumed {arm} [{budget}] step={state['step']}/{state['target_steps']}",
              flush=True)
    if model.head.weight.data_ptr() != model.tok_emb.weight.data_ptr():
        raise RuntimeError("tied weights broken after load_state_dict")
    (out_dir / "run_meta.json").write_text(json.dumps({
        "arm": arm, "budget": budget, "budget_spec": bspec, "config": cfg,
        "arm_spec": ARM_SPECS[arm],
        "params": model.num_params(), "added_params": model.n_added_params(),
        "param_breakdown": analytic_param_breakdown(arm), "flops_per_token": flops_per_token(arm),
        "seed": SEED, "steps": target_steps, "warmup": warmup,
        "tokens_per_step": TOKENS_PER_STEP, "tokens_total": target_steps * TOKENS_PER_STEP,
        "lr": p8.LR, "lr_min": p8.LR_MIN, "wd": p8.WD, "episode_beta": p8.EP_BETA,
        "from_scratch": True, "device": str(device), "started": now_utc()}, indent=1),
        encoding="utf-8")
    print(f"[p8-2l-e2-train] arm={arm} budget={budget} dk={cfg.get('plastic_dk')} "
          f"kwta={cfg.get('plastic_kwta')} layout={cfg['layout_2l']} kind={cfg['plastic_kind']} "
          f"params={model.num_params()} added={model.n_added_params()} steps={target_steps} "
          f"warmup={warmup} device={device} max_seconds={args.max_seconds}", flush=True)
    val_mm = np.memmap(p8.VAL_BIN, dtype=np.uint16, mode="r")
    val_starts = p8.val_starts_grid(len(val_mm))
    steps_data = win["steps_data"]
    t0 = time.time()
    run_t0 = t0
    while state["step"] < state["target_steps"]:
        if args.max_seconds and (time.time() - run_t0) >= float(args.max_seconds):
            break
        s = int(state["step"])
        lr = lr_at_step(s, target_steps, warmup) if not args.tiny else p8.LR
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            loss, info = p8.train_step_loss(model, mm, steps_data[s % len(steps_data)], eps, s, device)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), p8.GRAD_CLIP)
        opt.step()
        state["step"] = s + 1
        state["tokens_seen"] = int(state["step"]) * TOKENS_PER_STEP
        if not math.isfinite(float(info["loss"])):
            (out_dir / "train.json").write_text(json.dumps({**state, "diverged_at": state["step"]}),
                                                encoding="utf-8")
            raise RuntimeError(f"non-finite loss at step {state['step']}")
        if state["step"] % log_every == 0 or state["step"] == 1 or state["step"] == state["target_steps"]:
            rec = {"step": state["step"], "lr": round(lr, 8), "elapsed_s": round(time.time() - t0, 1),
                   "tok_per_s": round(state["tokens_seen"] / max(time.time() - run_t0, 1e-6), 1),
                   **info, "weight_norms": m2.param_norms(model)}
            state["history"].append(rec)
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"[p8-2l-e2-train] {arm} step={state['step']}/{state['target_steps']} "
                  f"loss={info['loss']:.4f} ntp={info['ce_ntp']:.4f} ep={info['ce_ep']:.4f} "
                  f"lr={lr:.2e} ({rec['elapsed_s']}s)", flush=True)
        if val_every > 0 and state["step"] % val_every == 0 and state["step"] < state["target_steps"]:
            ev = p8.eval_val_nll(model, val_mm, val_starts, device)
            rec = {"type": "val", "step": state["step"], **ev, "elapsed_s": round(time.time() - t0, 1)}
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"[p8-2l-e2-val] {arm} step={state['step']} val_nll={ev['val_nll']:.4f} "
                  f"top1={ev['val_top1']:.4f}", flush=True)
        if ckpt_every > 0 and state["step"] % ckpt_every == 0 and state["step"] < state["target_steps"]:
            state["train_seconds"] = float(state.get("train_seconds", 0.0)) + (time.time() - t0)
            p8.save_ckpt(ckpt_path, model, opt, state)
            t0 = time.time()
            print(f"[p8-2l-e2-train] saved resume checkpoint at step {state['step']}", flush=True)
    if state["step"] >= state["target_steps"]:
        state["completed"] = True
    state["train_seconds"] = float(state.get("train_seconds", 0.0)) + (time.time() - t0)
    p8.save_ckpt(ckpt_path, model, opt, state if not state["completed"] else {**state, "opt_saved": False})
    out = {
        "created_utc": now_utc(), "card_e2b": CARD, "arm": arm, "budget": budget,
        "budget_spec": bspec, "config": cfg, "arm_spec": ARM_SPECS[arm],
        "completed": bool(state["completed"]),
        "step": int(state["step"]), "target_steps": int(state["target_steps"]),
        "warmup": int(warmup), "tokens_seen": int(state["tokens_seen"]),
        "tokens_target": int(state["target_steps"]) * TOKENS_PER_STEP,
        "train_seconds": round(float(state["train_seconds"]), 2),
        "tok_per_s": round(float(state["tokens_seen"]) / max(float(state["train_seconds"]), 1e-9), 1),
        "n_params": model.num_params(), "n_added_params": model.n_added_params(),
        "param_breakdown": analytic_param_breakdown(arm), "flops_per_token": flops_per_token(arm),
        "seed": SEED, "lr": p8.LR, "lr_min": p8.LR_MIN,
        "episode_beta": p8.EP_BETA, "from_scratch": True,
        "history": state["history"], "ckpt_sha256": sha_or_none(ckpt_path),
        "train_bin_sha256": sha_or_none(p8.TRAIN_BIN), "windows_sha256": sha_or_none(p8.WINDOWS_PATH),
        "episodes_sha256": sha_or_none(p8.EPISODES_PATH),
        "evidence_label": EVIDENCE_LABEL[budget],
    }
    (out_dir / "train.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"[p8-2l-e2-train] {arm} step={state['step']}/{state['target_steps']} "
          f"completed={out['completed']} train_s={out['train_seconds']} tok/s={out['tok_per_s']} "
          f"wrote {out_dir / 'train.json'}", flush=True)
    del model, opt
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


def val_cmd(args):
    arm = args.arm
    budget = args.budget or DEFAULT_BUDGET
    vd = val_dir(budget)
    vd.mkdir(parents=True, exist_ok=True)
    out_path = vd / f"val_{arm}.json"
    if out_path.exists() and not args.force:
        print(f"[p8-2l-e2-val] exists, skipping {out_path}", flush=True)
        return _read_json(out_path)
    ckpt_path = Path(args.ckpt) if getattr(args, "ckpt", None) else (train_dir(budget, arm) / "ckpt.pt")
    if not ckpt_path.exists():
        raise FileNotFoundError(f"missing checkpoint {ckpt_path}")
    device = p8.device_of(args.device)
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if not ck["state"].get("completed", False):
        raise RuntimeError(f"{arm} training not completed at step {ck['state'].get('step')}")
    model = build_model_from_cfg(ck["config"])
    model.load_state_dict(ck["model"])
    model = model.to(device).eval()
    val_mm = np.memmap(p8.VAL_BIN, dtype=np.uint16, mode="r")
    starts = p8.val_starts_grid(len(val_mm))
    t0 = time.time()
    ev = p8.eval_val_nll(model, val_mm, starts, device)
    bpt = float(_read_json(p8.CORPUS_META).get("bytes_per_token", 3.705))
    out = {"schema": "plastic_8k_2l_e2_val_v1", "created_utc": now_utc(), "card_e2b": CARD,
           "arm": arm, "budget": budget, "step": int(ck["state"].get("step", -1)),
           "checkpoint_sha256": sha_or_none(ckpt_path),
           "val_nll": round(ev["val_nll"], 6), "val_top1": round(ev["val_top1"], 5),
           "val_bpb": round(ev["val_nll"] / math.log(2) / bpt, 5), "n_tokens": ev["n_tokens"],
           "val_eval_batches": p8.VAL_EVAL_BATCHES, "val_batch": p8.VAL_BATCH, "val_ctx": CTX,
           "val_bin_sha256": sha_or_none(p8.VAL_BIN), "elapsed_s": round(time.time() - t0, 1),
           "evidence_label": EVIDENCE_LABEL[budget]}
    out_path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"[p8-2l-e2-val] {arm} [{budget}] val_nll={out['val_nll']:.5f} bpb={out['val_bpb']:.4f} "
          f"({out['elapsed_s']}s)", flush=True)
    return out


# ====================================================================== scoring
def eval_tag(arm, plug=None):
    return f"eval_{arm}" + (f"_plug_{plug}" if plug else "")


PLUG_DESCRIPTION = dict(m2.PLUG_DESCRIPTION)


def eval_cmd(args):
    arm = args.arm
    if arm not in ARM_SPECS:
        raise ValueError(arm)
    budget = args.budget or DEFAULT_BUDGET
    plug = args.plug
    if plug is not None and plug not in PLUGS.get(arm, ()):
        raise ValueError(f"plug {plug} not registered for arm {arm}")
    ed = evals_dir(budget)
    ed.mkdir(parents=True, exist_ok=True)
    out_path = ed / f"{eval_tag(arm, plug)}.json"
    if out_path.exists() and not args.force:
        print(f"[p8-2l-e2-eval] exists, skipping {out_path}", flush=True)
        return _read_json(out_path)
    ckpt_path = Path(args.ckpt) if args.ckpt else (train_dir(budget, arm) / "ckpt.pt")
    if not ckpt_path.exists():
        raise FileNotFoundError(f"missing checkpoint {ckpt_path}")
    device = p8.device_of(args.device)
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if not ck["state"].get("completed", False):
        raise RuntimeError(f"{arm} training not completed at step {ck['state'].get('step')}")
    cfg = ck["config"]
    model = build_model_from_cfg(cfg)
    model.load_state_dict(ck["model"])
    if model.head.weight.data_ptr() != model.tok_emb.weight.data_ptr():
        raise RuntimeError("tied weights broken after load_state_dict")
    model = model.to(device).eval()
    tasks, meta, by_fam, tsha = p8.load_dev_tasks()
    scorer = p8.StreamScorer(model, device, plug=plug, use_amp=not bool(args.no_amp))
    t0 = time.time()
    fams = {}
    for fam in p8.FAMILIES:
        fams[fam] = p8.eval_family(scorer, by_fam[fam], fam)
        print(f"[p8-2l-e2-eval] {arm}{'@' + plug if plug else ''} [{budget}] {fam}: "
              f"{fams[fam]['summary']} ({fams[fam]['elapsed_s']}s)", flush=True)
    out = {
        "schema": "plastic_8k_2l_e2_eval_v1", "created_utc": now_utc(), "card_e2b": CARD,
        "arm": arm, "budget": budget, "plug": plug, "config": cfg,
        "layout_2l": cfg.get("layout_2l"),
        "params": model.num_params(), "added_params": m2.TwoLLM.n_added_params(model),
        "param_breakdown": analytic_param_breakdown(arm), "flops_per_token": flops_per_token(arm),
        "checkpoint": str(ckpt_path.relative_to(ROOT)).replace("\\", "/") if ckpt_path.is_relative_to(ROOT) else str(ckpt_path),
        "checkpoint_sha256": sha_or_none(ckpt_path),
        "train_step": int(ck["state"].get("step", -1)),
        "tasks_sha256": tsha, "dev_meta_schema": meta["schema"],
        "families": fams, "elapsed_s": round(time.time() - t0, 1),
        "device": str(device), "amp": not bool(args.no_amp) and device.type == "cuda",
        "plug_description": PLUG_DESCRIPTION.get(plug, "learned"),
        "evidence_label": EVIDENCE_LABEL[budget],
    }
    out_path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"[p8-2l-e2-eval] wrote {out_path} ({out['elapsed_s']}s)", flush=True)
    return out


# ======================================================================= stats
def _fams_rows(ev, fam):
    return ev["families"][fam]["rows"]


def _top1_pair(rows_a, rows_b):
    return m2._top1_pair(rows_a, rows_b)


def _lm_block_pair(rows_a, rows_b, bpt):
    return m2._lm_block_pair(rows_a, rows_b, bpt)


def mcnemar_min_discordant(alpha: float = 0.05, m_holm: int = 1):
    k = 1
    while sc.mcnemar_exact(k, 0) > alpha / max(int(m_holm), 1) and k < 100000:
        k += 1
    return int(k)


def _load_eval_for_summary(budget: str, arm: str):
    """Own eval file, or (fast only) the parent fast eval reused read-only."""
    own = evals_dir(budget) / f"{eval_tag(arm)}.json"
    if own.exists():
        return _read_json(own), "own"
    if budget == FAST and arm in REUSED_ARMS:
        p = PARENT_FAST_EVALS / f"{eval_tag(arm)}.json"
        if not p.exists():
            raise FileNotFoundError(f"missing parent fast eval reference {p}")
        return _read_json(p), "parent_fast_reference_readonly"
    raise FileNotFoundError(f"missing eval {own}")


def _load_val_for_summary(budget: str, arm: str):
    vp = val_dir(budget) / f"val_{arm}.json"
    if vp.exists():
        return _read_json(vp), "own"
    if budget == FAST and arm in REUSED_ARMS:
        p = PARENT_FAST_DIR / "val" / f"val_{arm}.json"
        if p.exists():
            return _read_json(p), "parent_fast_reference_readonly"
    return None, None


def _load_train_for_summary(budget: str, arm: str):
    tp = train_dir(budget, arm) / "train.json"
    if tp.exists():
        return _read_json(tp), "own"
    if budget == FAST and arm in REUSED_ARMS:
        p = PARENT_FAST_DIR / arm / "train.json"
        if p.exists():
            return _read_json(p), "parent_fast_reference_readonly"
    return None, None


def _oracle_fast_port_eval():
    """Parent E2 oracle fast port eval (read-only diagnostic reference; cross-objective)."""
    if not E2_ORACLE_FAST_EVAL.exists():
        return None
    ev = _read_json(E2_ORACLE_FAST_EVAL)
    if "families" not in ev and isinstance(ev.get("ruler"), dict) and "families" in ev["ruler"]:
        ev["families"] = ev["ruler"]["families"]
    ev["_source"] = str(E2_ORACLE_FAST_EVAL.relative_to(ROOT)).replace("\\", "/")
    return ev


def _jsonable(o):
    """Recursively make a results structure JSON-safe (tuple/dict keys -> str)."""
    if isinstance(o, dict):
        return {(k if isinstance(k, str) else str(k)): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def classify_reading(primary_cleared_both: bool, any_harm: bool, p1_acc):
    """Pre-registered reading rule (protocol section 5) from primary bar + harm + floor."""
    if primary_cleared_both and not any_harm:
        return "SPARSE_KEY_GEOMETRY_SUPPORTED_IN_LANGUAGE_CANDIDATE_FOR_E3"
    if any_harm:
        return "HARM"
    if p1_acc is not None and float(p1_acc) < P_NEAR_FLOOR:
        return "AT_FLOOR_OR_UNINFORMATIVE"
    return "NULL_NO_GAIN_AT_MID"


def summarize_cmd(args=None):
    budget = getattr(args, "budget", None) or DEFAULT_BUDGET
    bspec = budget_spec(budget)
    if budget == MID:
        arms_default = list(MID_PRIMARY_ARMS)
    else:
        arms_default = list(ARMS)
    arms_arg = getattr(args, "arms", None)
    if arms_arg:
        arms = [a for a in str(arms_arg).replace(",", " ").split() if a]
        for a in arms:
            if a not in ARM_SPECS:
                raise ValueError(f"unknown arm {a}")
    else:
        arms = arms_default
    evs, ev_src = {}, {}
    for arm in arms:
        evs[arm], ev_src[arm] = _load_eval_for_summary(budget, arm)
    if "lm_block" not in evs[arms[0]]["families"]:
        raise RuntimeError("eval missing families")
    # plug evals present for any arm in arms
    plug_evs = {}
    for arm in arms:
        for plug in PLUGS.get(arm, ()):
            p = evals_dir(budget) / f"{eval_tag(arm, plug)}.json"
            if p.exists():
                plug_evs[(arm, plug)] = _read_json(p)
    meta = _read_json(p8.DEV_META)
    bpt = float(meta["bytes_per_token"])
    out_json, out_md = results_paths(budget)

    res = {"schema": "plastic_8k_2l_e2_results_v1", "created_utc": now_utc(), "card_e2b": CARD,
           "parent_card_2l": PARENT_CARD_2L, "e2_card": E2_CARD, "budget": budget,
           "budget_spec": bspec, "seed": SEED, "single_seed_pilot": True,
           "evidence_label": EVIDENCE_LABEL[budget],
           "pre_registered": bool(budget == FAST),
           "protocol": PROTOCOL, "parent_protocol": "plastic_8k_2l_protocol.md",
           "dev_tasks_sha256": meta["tasks_sha256"], "dev_meta_schema": meta["schema"],
           "arms_in_summary": arms, "eval_sources": ev_src,
           "geometry": {"primary_new_arm": "2l-p1-e2-d512k16",
                        "new_primary": {"dk": 512, "kwta": 16, "k_over_d": round(16 / 512, 5),
                                        "dv": DV, "heads": PLASTIC_H},
                        "new_secondary": {"dk": 256, "kwta": 16, "k_over_d": round(16 / 256, 5),
                                          "dv": DV, "heads": PLASTIC_H},
                        "parent": {"dk": DK_PARENT, "kwta": KWTA_PARENT,
                                   "k_over_d": round(KWTA_PARENT / DK_PARENT, 5),
                                   "dv": DV, "heads": PLASTIC_H},
                        "e2_synthetic_winner": "sparse_highd_512_16"},
           "arms": {}}
    for arm in arms:
        ev = evs[arm]
        v, vsrc = _load_val_for_summary(budget, arm)
        tr, tsrc = _load_train_for_summary(budget, arm)
        res["arms"][arm] = {
            "status": ARM_SPECS[arm].get("status"),
            "layout": ARM_SPECS[arm]["layout"], "kind": ARM_SPECS[arm]["kind"],
            "d_ff": ARM_SPECS[arm]["d_ff"],
            "dk": ARM_SPECS[arm]["dk"], "kwta": ARM_SPECS[arm]["kwta"],
            "k_over_d": (round(ARM_SPECS[arm]["kwta"] / ARM_SPECS[arm]["dk"], 5)
                         if ARM_SPECS[arm]["dk"] else None),
            "config": ev.get("config"),
            "params": ev.get("params"), "added_params": ev.get("added_params"),
            "param_breakdown": analytic_param_breakdown(arm),
            "flops_per_token": flops_per_token(arm)["total"],
            "checkpoint_sha256": ev.get("checkpoint_sha256"),
            "train_step": ev.get("train_step"),
            "eval_source": ev_src[arm], "train_source": tsrc, "val_source": vsrc,
            "train": ({"completed": tr.get("completed"), "step": tr.get("step"),
                       "target_steps": tr.get("target_steps"),
                       "tokens_seen": tr.get("tokens_seen"),
                       "train_seconds": tr.get("train_seconds"),
                       "tok_per_s": tr.get("tok_per_s")} if tr else None),
            "val": v,
            "summaries": {fam: ev["families"][fam]["summary"] for fam in p8.FAMILIES},
            "gate_stats": (m2._gate_summary(tr) if tr else None),
            "eval_elapsed_s": ev.get("elapsed_s"),
        }

    # ---- primary endpoint: recall_far top-1, Holm m = 2
    prim = {}
    for a, b in PRIMARY_COMPARISONS:
        if a not in evs or b not in evs:
            continue
        pt, ct = _top1_pair(_fams_rows(evs[a], p8.PRIMARY_FAMILY), _fams_rows(evs[b], p8.PRIMARY_FAMILY))
        prim[f"{a}_vs_{b}"] = {"top1": pt, "nll": ct}
    raw_ps = [prim[f"{a}_vs_{b}"]["top1"]["mcnemar_exact_p"]
              for a, b in PRIMARY_COMPARISONS if f"{a}_vs_{b}" in prim]
    adj = sc.holm(raw_ps) if raw_ps else []
    for (a, b), p_adj in zip([(a, b) for a, b in PRIMARY_COMPARISONS if f"{a}_vs_{b}" in prim], adj):
        rec = prim[f"{a}_vs_{b}"]
        pt = rec["top1"]
        ci_cl = pt["cluster_bootstrap_pooled_ci_pp"]
        ci_task = pt["task_bootstrap_ci_pp"]
        improving = pt["diff_pp"] > 0
        ci_cl_excl = (ci_cl[0] > 0) if improving else (ci_cl[1] < 0)
        ci_task_excl = (ci_task[0] > 0) if improving else (ci_task[1] < 0)
        rec["holm_adjusted_p"] = round(float(p_adj), 6)
        rec["ci_cluster_excludes_zero"] = bool(ci_cl_excl)
        rec["ci_task_excludes_zero"] = bool(ci_task_excl)
        rec["cleared_gain"] = bool(improving and ci_cl_excl and ci_task_excl and p_adj < 0.05)
        rec["direction"] = "gain" if improving else ("loss" if pt["diff_pp"] < 0 else "tie")
    res["primary_recall_far"] = {"comparisons": prim, "holm_m": len(PRIMARY_COMPARISONS),
                                 "endpoint": "recall_far span-exact top-1 (paired, book-cluster + "
                                             "task bootstrap 95% CI, exact two-sided McNemar, Holm)",
                                 "bar": "both comparisons cleared AND no-harm vs 2l-p1"}

    # ---- secondary / exploratory comparisons (not confirmatory)
    sec_pairs = [("2l-p1-e2-d256k16", "2l-p1"), ("2l-p1-e2-d256k16", "2l-p0-wide"),
                 ("2l-p0-wide", "2l-p1"), ("2l-p1-e2-d512k16", "2l-p0b"),
                 ("2l-p1-e2-d256k16", "2l-p0b")]
    sec = {}
    for a, b in sec_pairs:
        if a not in evs or b not in evs:
            continue
        pt, ct = _top1_pair(_fams_rows(evs[a], p8.PRIMARY_FAMILY), _fams_rows(evs[b], p8.PRIMARY_FAMILY))
        sec[f"{a}_vs_{b}"] = {"top1": pt, "nll": ct, "holm_applied": False}
    res["secondary_exploratory"] = sec

    # ---- harm checks vs matched parent 2l-p1 (new bio arms in summary)
    others = {}
    new_bio = [a for a in arms if a in NEW_BIO_ARMS]
    harm_base = "2l-p1"
    if harm_base in evs:
        for fam in ("cloze_open", "cloze_mc", "recall_near"):
            famrec = {}
            ps = []
            for arm in new_bio:
                pt, ct = _top1_pair(_fams_rows(evs[arm], fam), _fams_rows(evs[harm_base], fam))
                ci = pt["cluster_bootstrap_pooled_ci_pp"]
                famrec[arm] = {"vs_p1": {"top1": pt, "nll": ct,
                                         "harm_top1_ci": bool(ci[1] < 0), "gain_top1_ci": bool(ci[0] > 0)}}
                ps.append(pt["mcnemar_exact_p"])
            if ps:
                adjs = sc.holm(ps)
                for arm, pa in zip(new_bio, adjs):
                    r = famrec[arm]["vs_p1"]
                    r["holm_mcnemar_p"] = round(float(pa), 6)
                    r["holm_m"] = len(new_bio)
                    r["harm"] = bool(r["harm_top1_ci"] and pa < 0.05)
                    r["gain"] = bool(r["gain_top1_ci"] and pa < 0.05)
            others[fam] = famrec
        lb = {}
        for arm in new_bio:
            r = _lm_block_pair(_fams_rows(evs[arm], "lm_block"),
                               _fams_rows(evs[harm_base], "lm_block"), bpt)
            lb[arm] = {"vs_p1": r}
        # also plain-wide vs p1 (capacity diagnostic) and d256 vs p0-wide BPB diagnostic
        for arm in ("2l-p0-wide",):
            if arm in evs:
                lb[arm] = {"vs_p1": _lm_block_pair(_fams_rows(evs[arm], "lm_block"),
                                                   _fams_rows(evs[harm_base], "lm_block"), bpt)}
        others["lm_block"] = lb
    res["other_families_vs_p1"] = others

    # ---- E2 oracle fast port cross-objective diagnostic (ruler v1, different objective/budget)
    oev = _oracle_fast_port_eval()
    if oev is not None and "2l-p1-e2-d512k16" in evs:
        opairs = [("2l-p1-e2-d512k16", None), ("2l-p1", None)]
        orac = {}
        for arm, _ in opairs:
            if arm not in evs:
                continue
            pt, ct = _top1_pair(_fams_rows(evs[arm], p8.PRIMARY_FAMILY),
                                _fams_rows(oev, p8.PRIMARY_FAMILY))
            lb = _lm_block_pair(_fams_rows(evs[arm], "lm_block"),
                                _fams_rows(oev, "lm_block"), bpt)
            orac[f"{arm}_vs_oracle_e2_fast_d512k16"] = {
                "top1": pt, "nll": ct, "lm_block": lb,
                "note": "cross-objective diagnostic only (E2 port trained on E1 oracle-copy task at "
                        "fast 300 steps; not a matched comparison)"}
        if orac:
            rawp = [v["top1"]["mcnemar_exact_p"] for v in orac.values()]
            for (k, v), pa in zip(orac.items(), sc.holm(rawp)):
                v["holm_adjusted_p"] = round(float(pa), 6)
                v["holm_m"] = len(orac)
            res["vs_e2_oracle_fast_port"] = {
                "reference": {"arm": "oracle-2l-p1-e2-d512k16", "budget": "fast",
                              "source": oev.get("_source"), "params": oev.get("params"),
                              "summaries": {fam: oev["families"][fam]["summary"]
                                            for fam in p8.FAMILIES}},
                "comparisons": orac,
                "caveat": "different training objective/data (E1 oracle-copy episodes + NTP) "
                          "and budget class (fast 300 steps vs this run); reference only"}

    # ---- MDE / floor diagnostics at observed rates
    mde_obs = {}
    for base in [a for a in ("2l-p1", "2l-p0-wide", "2l-p1-e2-d512k16") if a in evs]:
        mde_obs[base] = {}
        for fam in ("cloze_open", "cloze_mc", "recall_far", "recall_near"):
            sm = evs[base]["families"][fam]["summary"]
            p = sm.get("acc", 0.0)
            mde_obs[base][fam] = {"acc": p, "n": sm["n"], "mde_pp": sc.mde_pp(p, sm["n"]),
                                  "normal_approx_degenerate_at_zero": bool(p == 0.0)}
    res["mde_observed"] = mde_obs
    p1_far = evs["2l-p1"]["families"]["recall_far"]["summary"]["acc"] if "2l-p1" in evs else None
    n_far = int(evs["2l-p1"]["families"]["recall_far"]["summary"]["n"]) if "2l-p1" in evs else 232
    k_min = mcnemar_min_discordant(0.05, len(PRIMARY_COMPARISONS))
    res["mde_near_floor"] = {
        "primary_family": p8.PRIMARY_FAMILY, "n": n_far, "p1_acc": p1_far,
        "normal_approx_mde_pp_at_p1": (sc.mde_pp(p1_far, n_far) if p1_far is not None else None),
        "min_discordant_net_gains_holm2_zero_losses": k_min,
        "min_discordant_pp": round(100.0 * k_min / max(n_far, 1), 2),
        "note": ("at p1=0 the 2.8*sqrt(2p(1-p)/n) MDE degenerates to 0 pp; the exact two-sided "
                 "McNemar bar after Holm (m=%d) needs >= %d net discordant gains with zero losses "
                 "(= %.1f pp on n=%d)" % (len(PRIMARY_COMPARISONS), k_min,
                                          100.0 * k_min / max(n_far, 1), n_far)),
    }

    # ---- plug-in controls
    plugs_out = {}
    for (arm, plug), pev in plug_evs.items():
        key = f"{arm}@{plug}"
        rec = {"summaries": {fam: pev["families"][fam]["summary"] for fam in p8.FAMILIES},
               "elapsed_s": pev.get("elapsed_s")}
        for fam in ("recall_far", "cloze_open", "cloze_mc", "recall_near"):
            pt, ct = _top1_pair(_fams_rows(evs[arm], fam), _fams_rows(pev, fam))
            rec[f"{fam}_learned_vs_plug"] = {"top1": pt, "nll": ct}
        rec["lm_block_learned_vs_plug"] = p8.cont_pair_test(
            _fams_rows(evs[arm], "lm_block"), _fams_rows(pev, "lm_block"), field="bpb",
            n_boot=int(N_BOOT))
        plugs_out[key] = rec
    res["plugs"] = plugs_out

    # ---- gate / openness diagnostics + mechanism classification
    gate_diag = {}
    for arm in [a for a in arms if a in BIO_ARMS]:
        gs = res["arms"][arm]["gate_stats"]
        mech = {}
        for plug in ("gateoff", "stateoff", "randomwrite"):
            key = f"{arm}@{plug}"
            if key not in plugs_out:
                continue
            pt = plugs_out[key][f"{p8.PRIMARY_FAMILY}_learned_vs_plug"]["top1"]
            nt = plugs_out[key][f"{p8.PRIMARY_FAMILY}_learned_vs_plug"]["nll"]
            lb = plugs_out[key]["lm_block_learned_vs_plug"]
            ci_t = pt["cluster_bootstrap_pooled_ci_pp"]
            ci_n = nt["cluster_bootstrap_ci"]
            mech[plug] = {"top1_diff_pp": pt["diff_pp"], "top1_cluster_ci": ci_t,
                          "mcnemar_p": pt["mcnemar_exact_p"], "nll_diff": nt["mean_diff"],
                          "nll_cluster_ci": ci_n,
                          "top1_ci_gain": bool(ci_t[0] > 0),
                          "nll_ci_gain": bool(ci_n[1] < 0),
                          "lm_block_bpb_diff": lb["mean_diff"], "lm_block_ci": lb["cluster_bootstrap_ci"]}
        status = m2.classify_mechanism(gs, mech)
        gate_diag[arm] = {
            "gate_mean_tail": (gs or {}).get("gate_mean_tail"),
            "gate_mean_last": (gs or {}).get("gate_mean_last"),
            "gate_slow_mean_tail": (gs or {}).get("gate_slow_mean_tail"),
            "sf_norm_tail": (gs or {}).get("sf_norm_tail"),
            "ss_norm_tail": (gs or {}).get("ss_norm_tail"),
            "out_rms_tail": (gs or {}).get("out_rms_tail"),
            "openness_thresholds": {"open_min": m2.GATE_OPEN_MIN, "saturated_max": m2.GATE_SAT_MAX},
            "mechanism_plugs": mech, "mechanism_status": status,
            "layers": (gs or {}).get("layers")}
    res["gate_diagnostics"] = gate_diag

    # ---- pre-registered bars / verdict
    bars = {"primary_family": p8.PRIMARY_FAMILY, "primary_comparisons": [list(x) for x in PRIMARY_COMPARISONS],
            "primary_cleared": {}, "no_harm": {}}
    both_cleared = True
    for a, b in PRIMARY_COMPARISONS:
        rec = prim.get(f"{a}_vs_{b}")
        cl = bool(rec and rec["cleared_gain"])
        bars["primary_cleared"][f"{a}_vs_{b}"] = cl
        both_cleared = both_cleared and cl
    harm_fams, lm_harm = {}, {}
    for arm in new_bio:
        hf = []
        for fam in HARM_FAMILIES:
            r = others.get(fam, {}).get(arm, {}).get("vs_p1")
            if r and r.get("harm"):
                hf.append(fam)
        harm_fams[arm] = hf
        lr_ = others.get("lm_block", {}).get(arm, {}).get("vs_p1")
        lm_harm[arm] = bool(lr_ and lr_["ci_block_bootstrap"][0] > 0.0)
    any_harm = any(harm_fams.get(a) or lm_harm.get(a) for a in new_bio)
    bars["no_harm"] = {a: {"harm_families": harm_fams.get(a, []), "lm_block_harm": lm_harm.get(a, False),
                           "no_harm": bool(not harm_fams.get(a) and not lm_harm.get(a))} for a in new_bio}
    bars["any_harm"] = bool(any_harm)
    bars["all_primary_cleared"] = bool(both_cleared and not any_harm)
    sci = classify_reading(bars["all_primary_cleared"], any_harm, p1_far)
    bars["verdict"] = ("FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE" if budget == FAST
                       else "EXPLORATORY_MID_NOT_PREREGISTERED")
    bars["directional_if_mid_budget"] = sci
    bars["reading"] = sci
    bars["verdict_note"] = ("single-seed exploratory probe (seed 20261224): mid is NOT "
                            "pre-registered; a positive is a candidate for E3 only and needs "
                            "replication at the full ~140M budget / seed 20261225 with this frozen "
                            "protocol before any scale-up or 6L port; honest negative/uninformative "
                            "accepted. 2L is a minimal-cortex mechanism harness — do NOT compare "
                            "its absolute numbers with the 6-layer runs.")
    res["bars"] = bars

    # ---- timing
    res["timing"] = {
        "train_seconds": {arm: (res["arms"][arm]["train"] or {}).get("train_seconds") for arm in arms},
        "val_seconds": {arm: (res["arms"][arm]["val"] or {}).get("elapsed_s") for arm in arms},
        "arm_eval_seconds": {arm: evs[arm].get("elapsed_s") for arm in arms},
        "plug_eval_seconds": {k: v.get("elapsed_s") for k, v in plug_evs.items()},
    }
    if LEAKAGE_PATH.exists():
        lk = _read_json(LEAKAGE_PATH)
        res["leakage"] = {"source": str(LEAKAGE_PATH.relative_to(ROOT)).replace("\\", "/"),
                          "budgets": lk["budgets"], "frozen_ruler_sha256": lk.get("frozen_ruler_sha256")}
    if budget == MID and (MID_DIR / "snapshot_manifest.json").exists():
        res["mid_snapshot_manifest"] = _read_json(MID_DIR / "snapshot_manifest.json")

    out_json.write_text(json.dumps(_jsonable(res), indent=1), encoding="utf-8")
    out_md.write_text(render_results_md(res, evs, meta), encoding="utf-8")
    print(f"[p8-2l-e2-sum] budget={budget} verdict={bars['verdict']} reading={bars['reading']} "
          f"primary_cleared={bars['primary_cleared']} any_harm={any_harm} wrote {out_json.name}",
          flush=True)
    return res


def _fmt_ci(ci):
    return f"[{ci[0]:.3f}, {ci[1]:.3f}]"


def render_results_md(res, evs, meta):
    L = []
    L.append(f"# E2b — sparse key geometry (d512/k16) in the 2L/8k plastic language pilot — "
             f"budget `{res['budget']}` (card {CARD})\n")
    L.append(f"_created {res['created_utc']} · single seed {res['seed']} · 8k development ruler v1 "
             f"({meta['n_tasks']} tasks, sha `{meta['tasks_sha256'][:16]}`) — NOT the frozen 16k suite_\n")
    L.append(f"**Evidence class:** {res['evidence_label']}\n")
    b = res["bars"]
    L.append("## Verdict\n")
    L.append(f"- budget verdict: **{b['verdict']}** (directional reading: **`{b['reading']}`**)")
    L.append(f"- primary comparisons cleared (Holm m={res['primary_recall_far']['holm_m']}): "
             f"{b['primary_cleared']}; any_harm={b['any_harm']}")
    for arm, nh in b["no_harm"].items():
        L.append(f"- `{arm}` no-harm vs `2l-p1`: {nh['no_harm']} "
                 f"(harm families {nh['harm_families']}; lm_block harm={nh['lm_block_harm']})")
    L.append(f"- {b['verdict_note']}\n")
    L.append("## Geometry (only constants changed vs parent bio arm)\n")
    g = res["geometry"]
    L.append(f"- parent `2l-p1`: d_k {g['parent']['dk']}, k-WTA {g['parent']['kwta']} "
             f"(k/d {g['parent']['k_over_d']}), dv {g['parent']['dv']}, heads {g['parent']['heads']}")
    L.append(f"- new primary `2l-p1-e2-d512k16`: d_k {g['new_primary']['dk']}, k-WTA "
             f"{g['new_primary']['kwta']} (k/d {g['new_primary']['k_over_d']}), dv "
             f"{g['new_primary']['dv']}, heads {g['new_primary']['heads']}")
    L.append(f"- new secondary `2l-p1-e2-d256k16`: d_k {g['new_secondary']['dk']}, k-WTA "
             f"{g['new_secondary']['kwta']} (k/d {g['new_secondary']['k_over_d']}), dv "
             f"{g['new_secondary']['dv']}, heads {g['new_secondary']['heads']}")
    L.append(f"- E2 synthetic winner: `{g['e2_synthetic_winner']}`; completion readout NOT ported "
             f"(no streaming form)\n")
    L.append("## Budget and timings\n")
    bs = res["budget_spec"]
    L.append(f"- steps {bs['steps']} x {bs['tokens_per_step']} = {bs['tokens_total']:,} tokens; "
             f"warmup {bs['warmup']} steps; seed {bs['seed']}; pre_registered={bs['pre_registered']}")
    L.append(f"- tokens/param: {bs['tokens_per_param']}")
    tm = res.get("timing", {})
    L.append(f"- train seconds: {tm.get('train_seconds')}")
    L.append(f"- val seconds: {tm.get('val_seconds')}")
    L.append(f"- arm eval seconds: {tm.get('arm_eval_seconds')}")
    if tm.get("plug_eval_seconds"):
        L.append(f"- plug eval seconds: {tm.get('plug_eval_seconds')}")
    if res.get("mid_snapshot_manifest"):
        mn = res["mid_snapshot_manifest"]
        L.append(f"- mid snapshot: module sha `{str(mn.get('module_sha256'))[:12]}`, rule "
                 f"`{mn.get('frozen_ruler_sha256', '')[:16]}`, code `{mn.get('code_snapshot')}`")
    L.append("\n## Arm summaries\n")
    L.append("| arm | status | layout | d_k | k-WTA | params | cloze_open | cloze_mc | recall_far | recall_near | lm_block BPB | val NLL | train s | tok/s |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for arm in res["arms_in_summary"]:
        r = res["arms"][arm]
        s = r["summaries"]
        v = r["val"]
        tr = r["train"] or {}
        L.append(f"| {arm} | {r['status']} | {r['layout']} | {r['dk'] if r['dk'] else '—'} | "
                 f"{r['kwta'] if r['kwta'] else '—'} | {r['params']:,} | "
                 f"{s['cloze_open']['correct']}/{s['cloze_open']['n']} | "
                 f"{s['cloze_mc']['correct']}/{s['cloze_mc']['n']} | "
                 f"{s['recall_far']['correct']}/{s['recall_far']['n']} "
                 f"(nll {s['recall_far']['mean_nll_per_token']}) | "
                 f"{s['recall_near']['correct']}/{s['recall_near']['n']} | {s['lm_block']['bpb']:.4f} | "
                 f"{('%.4f' % v['val_nll']) if v else 'n/a'} | "
                 f"{tr.get('train_seconds', 'n/a')} | {tr.get('tok_per_s', 'n/a')} |")
    L.append(f"\n## Primary endpoint `recall_far` (top-1, Holm m={res['primary_recall_far']['holm_m']}; "
             f"cleared = diff>0 & both CIs exclude 0 & Holm p<.05)\n")
    L.append("| comparison | a | b | diff pp | cluster CI pp | task CI pp | McNemar p | Holm p | cleared gain | NLL diff | NLL cluster CI |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for a, bb in PRIMARY_COMPARISONS:
        key = f"{a}_vs_{bb}"
        if key not in res["primary_recall_far"]["comparisons"]:
            continue
        r = res["primary_recall_far"]["comparisons"][key]
        pt, nt = r["top1"], r["nll"]
        L.append(f"| {a} vs {bb} | {pt['a_acc']*100:.1f}% | {pt['b_acc']*100:.1f}% | {pt['diff_pp']:+.2f} | "
                 f"{pt['cluster_bootstrap_pooled_ci_pp']} | {pt['task_bootstrap_ci_pp']} | "
                 f"{pt['mcnemar_exact_p']:.4g} | {r['holm_adjusted_p']:.4g} | {r['cleared_gain']} | "
                 f"{nt['mean_diff']:+.4f} | {nt['cluster_bootstrap_ci']} |")
    if res.get("secondary_exploratory"):
        L.append("\n## Secondary / exploratory `recall_far` comparisons (NOT confirmatory)\n")
        L.append("| comparison | a | b | diff pp | cluster CI pp | task CI pp | McNemar p | NLL diff | NLL cluster CI |")
        L.append("|---|---|---|---|---|---|---|---|---|")
        for key, r in res["secondary_exploratory"].items():
            pt, nt = r["top1"], r["nll"]
            L.append(f"| {key} | {pt['a_acc']*100:.1f}% | {pt['b_acc']*100:.1f}% | {pt['diff_pp']:+.2f} | "
                     f"{pt['cluster_bootstrap_pooled_ci_pp']} | {pt['task_bootstrap_ci_pp']} | "
                     f"{pt['mcnemar_exact_p']:.4g} | {nt['mean_diff']:+.4f} | {nt['cluster_bootstrap_ci']} |")
    if res.get("other_families_vs_p1"):
        L.append("\n## Other families vs matched parent `2l-p1` (harm checks)\n")
        L.append("| family | arm | a | b | diff pp | cluster CI pp | Holm p (m) | harm |")
        L.append("|---|---|---|---|---|---|---|---|")
        for fam in HARM_FAMILIES:
            for arm, rr in res["other_families_vs_p1"].get(fam, {}).items():
                pt = rr["vs_p1"]["top1"]
                L.append(f"| {fam} | {arm} | {pt['a_acc']*100:.1f}% | {pt['b_acc']*100:.1f}% | "
                         f"{pt['diff_pp']:+.2f} | {pt['cluster_bootstrap_pooled_ci_pp']} | "
                         f"{rr['vs_p1'].get('holm_mcnemar_p')} (m={rr['vs_p1'].get('holm_m')}) | "
                         f"{rr['vs_p1'].get('harm')} |")
        for arm, rr in res["other_families_vs_p1"].get("lm_block", {}).items():
            r_ = rr["vs_p1"]
            L.append(f"| lm_block BPB | {arm} | — | — | {r_['bpb_diff_mean_block']:+.4f} | "
                     f"{r_['ci_block_bootstrap']} | — | {r_['harm']} |")
    if res.get("gate_diagnostics"):
        L.append("\n## Gate / openness diagnostics (training log; mechanism status)\n")
        L.append("| arm | gate_mean_tail | gate_mean_last | gate_slow_tail | sf_norm_tail | ss_norm_tail | out_rms_tail | mechanism_status |")
        L.append("|---|---|---|---|---|---|---|---|")
        for arm, gd in res["gate_diagnostics"].items():
            L.append(f"| {arm} | {gd.get('gate_mean_tail', '—')} | {gd.get('gate_mean_last', '—')} | "
                     f"{gd.get('gate_slow_mean_tail', '—')} | {gd.get('sf_norm_tail', '—')} | "
                     f"{gd.get('ss_norm_tail', '—')} | {gd.get('out_rms_tail', '—')} | "
                     f"**{gd['mechanism_status']}** |")
    if res.get("plugs"):
        L.append("\n## Plug-in controls (learned minus plug; positive diff pp = learned better)\n")
        L.append("| arm@plug | recall_far diff pp | cluster CI | McNemar p | lm_block BPB diff | CI |")
        L.append("|---|---|---|---|---|---|")
        for key, pr in res["plugs"].items():
            pt = pr[f"{p8.PRIMARY_FAMILY}_learned_vs_plug"]["top1"]
            lb = pr["lm_block_learned_vs_plug"]
            L.append(f"| {key} | {pt['diff_pp']:+.2f} | {pt['cluster_bootstrap_pooled_ci_pp']} | "
                     f"{pt['mcnemar_exact_p']:.4g} | {lb['mean_diff']:+.4f} | {lb['cluster_bootstrap_ci']} |")
    if res.get("vs_e2_oracle_fast_port"):
        op = res["vs_e2_oracle_fast_port"]
        L.append("\n## Diagnostic vs E2 oracle fast port `oracle-2l-p1-e2-d512k16` (cross-objective, NOT comparable)\n")
        L.append(f"- reference: params {op['reference']['params']}, source `{op['reference']['source']}`, "
                 f"summaries: recall_far {op['reference']['summaries']['recall_far']['correct']}/"
                 f"{op['reference']['summaries']['recall_far']['n']}, lm_block BPB "
                 f"{op['reference']['summaries']['lm_block']['bpb']:.4f}")
        L.append("\n| comparison | a | oracle | diff pp | cluster CI pp | McNemar p | Holm p (m) | lm_block BPB diff | CI |")
        L.append("|---|---|---|---|---|---|---|---|---|")
        for key, r in op["comparisons"].items():
            pt = r["top1"]
            lb = r["lm_block"]
            L.append(f"| {key} | {pt['a_acc']*100:.1f}% | {pt['b_acc']*100:.1f}% | {pt['diff_pp']:+.2f} | "
                     f"{pt['cluster_bootstrap_pooled_ci_pp']} | {pt['mcnemar_exact_p']:.4g} | "
                     f"{r['holm_adjusted_p']:.4g} (m={r['holm_m']}) | {lb['bpb_diff_mean_block']:+.4f} | "
                     f"{lb['ci_block_bootstrap']} |")
        L.append(f"\n- caveat: {op['caveat']}")
    L.append("\n## MDE / floor diagnostics\n")
    for base, md in res["mde_observed"].items():
        for fam, r in md.items():
            L.append(f"- {base} {fam}: acc {r['acc']:.3f} (n={r['n']}), MDE ~{r['mde_pp']} pp"
                     f"{' (DEGENERATE at 0)' if r['normal_approx_degenerate_at_zero'] else ''}")
    mnf = res["mde_near_floor"]
    L.append(f"- floor-aware MDE (`{mnf['primary_family']}`): parent `2l-p1` acc {mnf['p1_acc']}; "
             f"exact McNemar after Holm (m={len(PRIMARY_COMPARISONS)}) needs >= "
             f"{mnf['min_discordant_net_gains_holm2_zero_losses']} net discordant gains with zero losses "
             f"= {mnf['min_discordant_pp']} pp")
    if res.get("leakage"):
        L.append("\n## Leakage audit\n")
        for bud, v in res["leakage"]["budgets"].items():
            L.append(f"- {bud}: windows {v['n_windows_with_heldout_shingle']}/{v['n_windows_checked']}, "
                     f"episodes {v['n_episode_streams_with_heldout_shingle']}/{v['n_episode_streams_checked']}, "
                     f"boundary_viol {v['n_anchor_boundary_violations']}")
        L.append(f"- frozen ruler v1 sha `{res['leakage']['frozen_ruler_sha256']}`")
    L.append("\nHonest negative/uninformative accepted; see `plastic_8k_2l_e2_protocol.md` for the "
             "pre-registered arms, primary comparisons, bar and caveats.")
    return "\n".join(L) + "\n"


# ================================================================= smoke / sanity
def smoke_cmd(args):
    SMOKE_DIR.mkdir(parents=True, exist_ok=True)
    win = p8.load_windows()
    eps = p8.load_episodes()
    mm = np.memmap(p8.TRAIN_BIN, dtype=np.uint16, mode="r")
    device = p8.device_of(args.device)
    arms = (args.arm,) if getattr(args, "arm", None) else NEW_ARMS
    out = {}
    for arm in arms:
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        p8.seed_all(SEED)
        model, cfg = build_model(arm, tiny=False, seed=SEED, device=device)
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=p8.LR, betas=(p8.BETA1, p8.BETA2),
                                weight_decay=p8.WD)
        peak_mb = 0.0
        step_times = []
        losses = []
        grad_stat = {}
        info = {}
        for s in range(int(args.steps)):
            ts = time.time()
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                loss, info = p8.train_step_loss(model, mm, win["steps_data"][s], eps, s, device)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), p8.GRAD_CLIP)
            opt.step()
            if device.type == "cuda":
                peak_mb = max(peak_mb, torch.cuda.max_memory_allocated() / 1e6)
            step_times.append(time.time() - ts)
            losses.append(float(info["loss"]))
            if s == 0:
                grad_stat = {"grad_norm_total": float(gn)}
                for name, prm in model.named_parameters():
                    if prm.grad is not None and any(k in name for k in
                                                    ("gate_a", "gate_b", "w_q", "w_k", "w_v", "w_o")):
                        grad_stat[name] = float(prm.grad.abs().max())
            if not math.isfinite(float(info["loss"])):
                raise RuntimeError(f"non-finite loss in smoke {arm}")
        steady = float(np.median(step_times[1:])) if len(step_times) > 1 else float(step_times[0])
        rec = {"schema": "plastic_8k_2l_e2_smoke_v1", "created_utc": now_utc(), "card_e2b": CARD,
               "arm": arm, "config": cfg, "params": model.num_params(),
               "added_params": m2.TwoLLM.n_added_params(model),
               "param_breakdown": analytic_param_breakdown(arm),
               "flops_per_token": flops_per_token(arm),
               "device": str(device),
               "cuda_device": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
               "steps": int(args.steps), "losses": [round(x, 5) for x in losses],
               "step_seconds": [round(x, 4) for x in step_times],
               "steady_step_s": round(steady, 4),
               "tokens_per_s": round(TOKENS_PER_STEP / steady, 1),
               "estimated_fast_train_s": round(steady * BUDGETS[FAST]["steps"], 1),
               "estimated_mid_train_s": round(steady * BUDGETS[MID]["steps"], 1),
               "estimated_full_train_s": round(steady * m2.BUDGETS[m2.FULL]["steps"], 1),
               "peak_vram_mb": round(peak_mb, 1), "elapsed_s": round(time.time() - t0, 2),
               "first_step_stats": info.get("stats", {}), "grad_stats_step0": grad_stat,
               "from_scratch": True, "loaded_existing_checkpoint": False,
               "tokens_per_step": TOKENS_PER_STEP}
        (SMOKE_DIR / f"smoke_{arm}.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
        out[arm] = rec
        print(f"[p8-2l-e2-smoke] {arm} params={rec['params']} losses={rec['losses']} "
              f"step_s={rec['step_seconds']} steady={rec['steady_step_s']}s "
              f"tok/s={rec['tokens_per_s']} peak_vram={rec['peak_vram_mb']}MB "
              f"est_fast={rec['estimated_fast_train_s']}s est_mid={rec['estimated_mid_train_s']}s "
              f"({rec['elapsed_s']}s)", flush=True)
        del model, opt
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return out


def sanity_cmd(args):
    """Tiny 2-layer sanity: loss decreases for all E2b arms + gate gradient flow."""
    ART.mkdir(parents=True, exist_ok=True)
    device = p8.device_of(args.device)
    rng = np.random.default_rng(1234)
    base = rng.integers(0, VOCAB, size=1024, dtype=np.int64)
    seq = np.concatenate([base, base]).astype(np.int64)
    out = {}
    for arm in ARMS:
        p8.seed_all(SEED)
        model, cfg = build_model(arm, tiny=True, seed=SEED, device=device)
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, betas=(p8.BETA1, p8.BETA2), weight_decay=0.0)
        losses = []
        gate_grads = {}
        lstats = {}
        for step in range(int(args.steps)):
            a = (step * 37) % (len(seq) - cfg["ctx"] - 1)
            x = torch.from_numpy(seq[a:a + cfg["ctx"]]).unsqueeze(0).to(device)
            y = torch.from_numpy(seq[a + 1:a + cfg["ctx"] + 1]).unsqueeze(0).to(device)
            opt.zero_grad(set_to_none=True)
            logits, _h, st, lstats = model.forward_chunk(x)
            loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1))
            loss.backward()
            if step == 0:
                for name, prm in model.named_parameters():
                    if prm.grad is not None and any(k in name for k in ("gate_a", "gate_b", "lam_logit", "step_logit")):
                        gate_grads[name] = float(prm.grad.abs().max())
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.detach()))
        rec = {"schema": "plastic_8k_2l_e2_sanity_v1", "created_utc": now_utc(), "card_e2b": CARD,
               "arm": arm, "tiny_cfg": cfg, "params": model.num_params(),
               "added_params": m2.TwoLLM.n_added_params(model), "steps": int(args.steps),
               "loss_start": round(losses[0], 5), "loss_end": round(losses[-1], 5),
               "loss_min": round(min(losses), 5),
               "losses": [round(x, 5) for x in losses[:5]] + ["..."] + [round(x, 5) for x in losses[-3:]],
               "decreased": bool(losses[-1] < losses[0]), "gate_grads_step0": gate_grads,
               "final_stats": lstats, "device": str(device)}
        plastic_arm = ARM_SPECS[arm]["kind"] != "none"
        if plastic_arm:
            if not gate_grads:
                raise RuntimeError(f"no gate/scale gradients found for {arm}")
            for name, g in gate_grads.items():
                if g <= 0:
                    raise RuntimeError(f"zero gate gradient for {arm} {name}")
        if not rec["decreased"]:
            raise RuntimeError(f"tiny sanity loss did not decrease for {arm}: {losses[0]} -> {losses[-1]}")
        out[arm] = rec
        print(f"[p8-2l-e2-sanity] {arm} loss {rec['loss_start']} -> {rec['loss_end']} "
              f"gate_grads={ {k: round(v, 6) for k, v in gate_grads.items()} }", flush=True)
        del model, opt
    SANITY_PATH.write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def layout_table():
    rows = []
    for arm in ARMS:
        pb = analytic_param_breakdown(arm)
        fl = flops_per_token(arm)
        rows.append({"arm": arm, "status": ARM_SPECS[arm].get("status"),
                     "layout": ARM_SPECS[arm]["layout"], "kind": ARM_SPECS[arm]["kind"],
                     "d_ff": ARM_SPECS[arm]["d_ff"], "dk": ARM_SPECS[arm]["dk"],
                     "kwta": ARM_SPECS[arm]["kwta"], **pb, "flops_total": fl["total"],
                     "flops_plastic_proj": fl["plastic_proj"],
                     "flops_plastic_read": fl["plastic_read"],
                     "flops_plastic_state": fl["plastic_state"], "keys_eff": fl["keys_eff"]})
    return rows


# ==================================================================== CLI
def main():
    ap = argparse.ArgumentParser(description="E2b sparse key geometry in the 2L/8k plastic language pilot")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("snapshot-mid")
    p.add_argument("--force", action="store_true")
    sub.add_parser("leakage")
    p = sub.add_parser("train")
    p.add_argument("--arm", required=True, choices=ARMS)
    p.add_argument("--budget", default=DEFAULT_BUDGET, choices=(FAST, MID))
    p.add_argument("--resume", action="store_true")
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--max-seconds", type=float, default=None)
    p.add_argument("--log-every", type=int, default=None)
    p.add_argument("--val-every", type=int, default=None)
    p.add_argument("--out-dir", default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--tiny", action="store_true")
    p = sub.add_parser("val")
    p.add_argument("--arm", required=True, choices=ARMS)
    p.add_argument("--budget", default=DEFAULT_BUDGET, choices=(FAST, MID))
    p.add_argument("--ckpt", default=None)
    p.add_argument("--force", action="store_true")
    p.add_argument("--device", default=None)
    p = sub.add_parser("eval")
    p.add_argument("--arm", required=True, choices=ARMS)
    p.add_argument("--budget", default=DEFAULT_BUDGET, choices=(FAST, MID))
    p.add_argument("--plug", default=None)
    p.add_argument("--ckpt", default=None)
    p.add_argument("--force", action="store_true")
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--device", default=None)
    p = sub.add_parser("summarize")
    p.add_argument("--budget", default=DEFAULT_BUDGET, choices=(FAST, MID))
    p.add_argument("--arms", default=None)
    p = sub.add_parser("smoke")
    p.add_argument("--steps", type=int, default=4)
    p.add_argument("--arm", default=None, choices=ARMS)
    p.add_argument("--device", default=None)
    p = sub.add_parser("sanity")
    p.add_argument("--steps", type=int, default=40)
    p.add_argument("--device", default=None)
    sub.add_parser("layout")
    args = ap.parse_args()
    if args.cmd == "snapshot-mid":
        snapshot_mid_cmd(args)
    elif args.cmd == "leakage":
        leakage_cmd(args)
    elif args.cmd == "train":
        train_cmd(args)
    elif args.cmd == "val":
        val_cmd(args)
    elif args.cmd == "eval":
        eval_cmd(args)
    elif args.cmd == "summarize":
        summarize_cmd(args)
    elif args.cmd == "smoke":
        smoke_cmd(args)
    elif args.cmd == "sanity":
        sanity_cmd(args)
    elif args.cmd == "layout":
        for r in layout_table():
            print(json.dumps(r))


if __name__ == "__main__":
    main()
