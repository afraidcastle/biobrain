"""plastic_8k_obj.py — 6L/8k objective repair: NTP-only vs episode-loss-weight ablation
(card t_14581379).

Isolated objective variant module over the frozen parent `plastic_8k.py` (read-only import;
parent module, arms, results, frozen suites and checkpoints are never modified). The parent
6L/8k pilot trained `p0` (plain 6L cortex, 13,870,848 params) with a 50/50 token mix of 8 NTP
windows (2,048 NTP targets/step) + 2 masked-recall episodes (2,048 stream tokens, <= 6 scored
gold tokens/step) and the loss `CE_ntp + 1.0 * CE_episodes` (mean over <= 6 tokens). Its
language health was compromised (lm_block BPB 2.09935, val NLL 5.288773) versus the earlier
8k NTP-only 13.87M model `rental_8k` (val BPB 1.387978 at 147.5M NTP-only tokens).

This module pre-registers four matched 280M-token objective arms on the unchanged 6L p0
skeleton/data/seed and freezes the loss configuration explicitly:

  obj-ntp-only : pure NTP, 4,096 NTP targets/step = 279,998,464 NTP tokens
                 (8 frozen NTP windows + 2 x 4 contiguous 256-token chunks of the 2 frozen
                 1,024-token episode anchors, raw unmasked train.bin tokens)
  obj-ep-0.0   : parent 50/50 token mix (2,048 NTP + 2,048 episode-stream tokens/step),
                 loss = CE_ntp + 0.0  * CE_ep (episode forward kept; zero episode gradient)
  obj-ep-0.01  : identical mix, loss = CE_ntp + 0.01 * CE_ep
  obj-ep-0.1   : identical mix, loss = CE_ntp + 0.1  * CE_ep
  parent p0 (read-only reference, lambda_ep = 1.0): archived 280M-token run.

All arms: 68,359 steps x 4,096 tokens/step = 279,998,464 tokens, AdamW lr 5e-4 -> 5e-5
cosine (warmup 500), betas (0.9, 0.95), wd 0.1, clip 1.0, bf16 autocast on CUDA, seed
20261224, from scratch, identical frozen windows.json / episodes.npz / frozen 8k dev ruler v1
(sha 013f9f75d411f01f).

Subcommands
  config        write configs/plastic_8k_obj.json (documentation mirror of the constants)
  refs          verify frozen assets + read-only parent p0 reference (sha + expected values)
  probe-build   build the deterministic eval-only masked-recall episode probe (128 episodes)
  audit         refs + full leakage/boundary audit (0 hits) + probe checks -> audit_obj.json
  sanity        tiny-model CPU loss-decrease + objective-gradient mechanics checks
  train         --arm ... [--resume] [--max-steps N] [--max-seconds S]
  val           --arm ...   trainer-val NLL/BPB on v2_8k/val.bin (parent fixed grid)
  eval          --arm ...   frozen 8k dev ruler eval (same scorer as parent)
  probe-eval    --arm ...   masked-recall episode dev probe eval (CE / top-1 / span-exact)
  summarize     --budget full  paired stats vs read-only parent p0 + decision-rule verdict
  smoke         --steps 60     short local GPU smoke (NON-evidential) -> smoke JSON/MD
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import general_semantics as gs  # noqa: E402
import plastic_8k as p8  # noqa: E402  (FROZEN parent: read-only import, never mutated)
import stats_conventions as sc  # noqa: E402

# --------------------------------------------------------------------- constants
CARD = "t_14581379"
PROTOCOL = "plastic_8k_obj_protocol.md"
CONFIG_MIRROR = ROOT / "configs" / "plastic_8k_obj.json"

ART = ROOT / "runs" / "plastic_8k_obj"
SMOKE_DIR = ART / "smoke"
FULL_DIR = ART / "full"
PROBE_PATH = ART / "episode_probe.npz"
AUDIT_PATH = ART / "audit_obj.json"
LEAKAGE_PATH = ART / "leakage_obj.json"
REFS_PATH = ART / "refs_obj.json"
SANITY_PATH = ART / "sanity_obj.json"
SMOKE_JSON = ROOT / "plastic_8k_obj_smoke.json"
SMOKE_MD = ROOT / "plastic_8k_obj_smoke.md"
OUT_JSON_FULL = ROOT / "plastic_8k_obj_results_full.json"
OUT_MD_FULL = ROOT / "plastic_8k_obj_results_full.md"

PARENT_REF_DIR = ROOT / "_archive" / "remote_plastic_8k_20261225" / "runs" / "plastic_8k"
PARENT_EVAL = PARENT_REF_DIR / "evals" / "eval_p0.json"
PARENT_VAL = PARENT_REF_DIR / "val" / "val_p0.json"
PARENT_P1_TRAIN = PARENT_REF_DIR / "p1" / "train.json"
PARENT_RESULTS = ROOT / "_archive" / "remote_plastic_8k_20261225" / "plastic_8k_results.json"
PARENT_MD = ROOT / "_archive" / "remote_plastic_8k_20261225" / "plastic_8k_results.md"

# architecture: exact parent p0 skeleton (plain 6L cortex, 13,870,848 params)
ARCH_ARM = "p0"
PARAMS_EXPECTED = p8.P0_PARAMS_EXPECTED  # 13,870,848
SEED = p8.SEED  # 20261224
DATA_SEED = p8.DATA_SEED  # 20261224

# matched 280M-token budget / step count / LR schedule identical to the parent pilot
STEPS = p8.STEPS  # 68,359
TOKENS_PER_STEP = p8.TOKENS_PER_STEP  # 4,096
TOKENS_TOTAL = p8.TOKENS_TOTAL  # 279,998,464
NTP_SLOTS = p8.NTP_SLOTS  # 8
EP_SLOTS = p8.EP_SLOTS  # 2
CTX = p8.CTX  # 256
EP_LEN = p8.EP_LEN  # 1,024
EP_CHUNKS = p8.EP_CHUNKS  # 4
NTP_TOKENS_PARENT = NTP_SLOTS * CTX  # 2,048
EP_TOKENS_PER_STEP = EP_SLOTS * EP_LEN  # 2,048
assert STEPS == 68359 and TOKENS_PER_STEP == 4096 and TOKENS_TOTAL == 279998464
assert NTP_TOKENS_PARENT + EP_TOKENS_PER_STEP == TOKENS_PER_STEP

# parent objective reference (read-only, lambda_ep = 1.0)
PARENT_REF_ARM = "p0"
PARENT_REF_LAM = float(p8.EP_BETA)  # 1.0

# ---- pre-registered objective arms (<= 4, all 280M tokens, 68,359 steps x 4,096 tok/step)
ARM_SPECS = {
    "obj-ntp-only": {
        "mix": "ntp16", "lam_ep": 0.0,
        "ntp_windows_per_step": 16, "ntp_targets_per_step": 4096,
        "episode_stream_tokens_per_step": 0, "episode_grad": False,
        "loss_formula": "CE_ntp(16 windows x 256 targets = 4,096 targets)",
        "desc": "pure NTP: 8 frozen NTP windows + 8 contiguous 256-token NTP windows derived "
                "from the 2 frozen 1,024-token episode anchors (raw unmasked train.bin tokens); "
                "4,096 NTP targets/step",
    },
    "obj-ep-0.0": {
        "mix": "parent_50_50", "lam_ep": 0.0,
        "ntp_windows_per_step": 8, "ntp_targets_per_step": 2048,
        "episode_stream_tokens_per_step": 2048, "episode_grad": False,
        "loss_formula": "CE_ntp(8 windows = 2,048 targets) + 0.0 * CE_episodes(<=6 gold tokens)",
        "desc": "parent 50/50 token mix; episode CE weighted 0.0 (episode forward kept for "
                "identical token mix + diagnostics; zero episode gradient)",
    },
    "obj-ep-0.01": {
        "mix": "parent_50_50", "lam_ep": 0.01,
        "ntp_windows_per_step": 8, "ntp_targets_per_step": 2048,
        "episode_stream_tokens_per_step": 2048, "episode_grad": True,
        "loss_formula": "CE_ntp(8 windows = 2,048 targets) + 0.01 * CE_episodes(<=6 gold tokens)",
        "desc": "parent 50/50 token mix; episode CE scaled by lambda_ep 0.01",
    },
    "obj-ep-0.1": {
        "mix": "parent_50_50", "lam_ep": 0.1,
        "ntp_windows_per_step": 8, "ntp_targets_per_step": 2048,
        "episode_stream_tokens_per_step": 2048, "episode_grad": True,
        "loss_formula": "CE_ntp(8 windows = 2,048 targets) + 0.1 * CE_episodes(<=6 gold tokens)",
        "desc": "parent 50/50 token mix; episode CE scaled by lambda_ep 0.1",
    },
}
ARMS = ("obj-ntp-only", "obj-ep-0.0", "obj-ep-0.01", "obj-ep-0.1")
PRIMARY_ADOPT_ORDER = ("obj-ep-0.1", "obj-ep-0.01", "obj-ep-0.0", "obj-ntp-only")
assert len(ARMS) <= 4
for _a in ARMS:
    _s = ARM_SPECS[_a]
    assert _s["ntp_targets_per_step"] + _s["episode_stream_tokens_per_step"] == TOKENS_PER_STEP
    assert _s["ntp_windows_per_step"] * CTX == _s["ntp_targets_per_step"]

BUDGETS = {"full": {"steps": STEPS, "tokens_total": TOKENS_TOTAL,
                    "label": "PREREGISTERED_OBJECTIVE_ABLATION"}}
DEFAULT_BUDGET = "full"

# ---- eval-only masked-recall episode probe (built from train.bin, never trained on)
PROBE_N_LONG = 64
PROBE_N_SHORT = 64
PROBE_N = PROBE_N_LONG + PROBE_N_SHORT
PROBE_SEED = SEED
PROBE_STREAM_TAG = 7001
PROBE_MAX_DRAWS = 128
PROBE_SCHEMA = "plastic_8k_obj_episode_probe_v1"

# ---- pre-registered language-health / episode-learning bands
RECOVERY_TARGET_RANGE = (1.39, 1.45)  # earlier 8k 13.87M NTP-only model (val-grid BPB 1.388)
FULL_RECOVERY_MAX_BPB = 1.55
PARTIAL_RECOVERY_MAX_BPB = 1.85
EP_LEARNED_MIN_SHORT_SPAN_EXACT = 0.25   # >= 16/64 short-range probe episodes exact
EP_PARTIAL_MIN_SHORT_SPAN_EXACT = 0.05   # >= 4/64
LONG_RANGE_LOOSE_CE = 3.0

# ---- frozen asset hashes (parent training assets, read-only)
FROZEN = {
    "dev_tasks_sha256": "013f9f75d411f01fb5218759ef5675bc351937d7bbd8359751aa841fc98c408c",
    "windows_sha256": "52f47a5723260feac67c383f82c1d1f021517107d0f2e714784d3358c4ac24b5",
    "episodes_sha256": "13b1574cd976305830d6717c714b767195ca15608c83ea669c4ef224350927b3",
    "train_bin_sha256": "e53f54f0a191d613ac806053e10dc1f43237997fab4c77cbceeb2af608ccf8b6",
    "val_bin_sha256": "10b27dbcebdc475838ba850a5b61c97d08a443c8b64cc3a961c3cce0680a58c3",
    "boundaries_sha256": "f833913a3a8d68d00ad4799be2de1ba499a9eef594ee900c3a75c87187c04811",
    "leakage_sha256": "dbf15cb8687a29484ca5a10daf30d6a371c32df406c99167ffd1faa7f25a1505",
    "heldout_books_sha256": "2d8b89703cfa3c175675af2b5a9168f9c9be3b681aeb276427d9228906e09d69",
    "dev_meta_sha256": "d83f9afd71c7b9fe05d1b94cbe8bd61a8bd5c759f06761ae1fcb8b03327de507",
}
FROZEN_DEV_META = {
    "schema": "general_semantics_8k_dev_v1", "n_tasks": 696,
    "families": {"cloze_open": 174, "cloze_mc": 174, "recall_far": 232,
                 "recall_near": 87, "lm_block": 29},
    "primary_family": "recall_far", "bytes_per_token": 3.705,
}
PARENT_LEAKAGE_COUNTS = {"n_windows_checked": 546872, "n_windows_with_heldout_shingle": 0,
                         "n_episode_streams_checked": 136718,
                         "n_episode_streams_with_heldout_shingle": 0,
                         "n_anchor_boundary_violations": 0}

# ---- read-only archived parent p0 reference (full 280M-token run, lambda_ep = 1.0)
PARENT_EVAL_SHA = "7e9ff46247df6beb7682950a3e5ebd6d9727c326f3c5109bf717315328c44e35"
PARENT_VAL_SHA = "31d1612223beb85e78df8ef6311222ce2eb8d3215248a958d7f4a3d814861e25"
PARENT_RESULTS_SHA = "f713a696b2766b458c44d0a346be2a4bdbc0eb164205f7f492ef0533bbf9d76c"
PARENT_MD_SHA = "0f4cf0cf843f662464cbb8c2d8516245215258deea9374655517c003bab22bb1"
PARENT_EXPECT = {
    "params": 13870848, "train_step": 68359,
    "checkpoint_sha256": "c07b77059ee8370d8fb86ec0b84d89cec0027f4e8320ccc8cc7edf8a047e48a9",
    "val_nll": 5.288773, "val_bpb": 2.0594, "val_top1": 0.15068, "val_n_tokens": 245760,
    "cloze_open": {"n": 174, "correct": 1, "first_token_top1": 1, "mean_nll_per_token": 7.93507},
    "cloze_mc": {"n": 174, "correct": 79, "mean_gold_nll_per_token": 7.93507},
    "recall_far": {"n": 232, "correct": 11, "first_token_top1": 11, "mean_nll_per_token": 7.00827},
    "recall_near": {"n": 87, "correct": 3, "first_token_top1": 3, "mean_nll_per_token": 7.41481},
    "lm_block": {"n_blocks": 29, "n_tokens": 237568, "bpb": 2.09935,
                 "mean_nll_per_token": 5.39137, "top1": 0.14366},
}

# ---- earlier 8k 13.87M NTP-only model (reference target range, NOT retrained)
RENTAL_8K = {
    "checkpoint": "runs/rental_8k/best.pt", "params": 13870848,
    "steps": 9000, "tokens_per_step": 16384, "tokens_total": 147456000,
    "lr": 6e-4, "lr_min": 6e-5, "warmup_frac": 0.03, "seed": 1337,
    "val_bpb": 1.3879784283111567, "val_nll": 3.5644817034403484,
    "lm_block_bpb": None,
    "note": "earlier 8k 13.87M NTP-only model (147.5M tokens, batch 16,384 tok/step); its "
            "1.388 is the val-grid BPB on a different 122,880-token eval grid, lm_block BPB "
            "not measured; target range 1.39-1.45 is a rough ceiling reference, not an exact match",
}

DECISION_RULE_TEXT = (
    "Pre-registered decision rule: (1) if a weighted-episode arm or obj-ntp-only recovers "
    "language health (lm_block BPB in FULL_RECOVERY <= 1.55 or PARTIAL_RECOVERY <= 1.85 with "
    "paired block-bootstrap CI upper bound < 0 vs parent p0 and val BPB likewise reported) "
    "while preserving episode learning (episode probe short-range span-exact >= 25%), adopt "
    "that objective for future 6L mechanism heads; (2) if obj-ntp-only also fails to recover "
    "(NO_RECOVERY > 1.85, i.e. ~2.09 like parent), investigate implementation / lr / batch "
    "before blaming episodes; (3) if downweighting kills episode learning, record the "
    "trade-off and propose a better normalization (e.g. sum-CE/token-count rather than a "
    "per-episode mean)."
)

LOG_EVERY_DEFAULT = 25
VAL_EVERY_DEFAULT = 2000
CKPT_EVERY = 1000


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha_or_none(path):
    p = Path(path)
    return gs.sha256_file(p) if p.exists() else None


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def objective_cfg(arm: str) -> dict:
    s = ARM_SPECS[arm]
    return {
        "arm": arm, "mix": s["mix"], "lam_ep": float(s["lam_ep"]),
        "ntp_windows_per_step": int(s["ntp_windows_per_step"]),
        "ntp_targets_per_step": int(s["ntp_targets_per_step"]),
        "episode_stream_tokens_per_step": int(s["episode_stream_tokens_per_step"]),
        "tokens_per_step": TOKENS_PER_STEP, "steps": STEPS, "tokens_total": TOKENS_TOTAL,
        "loss_formula": s["loss_formula"], "episode_grad": bool(s["episode_grad"]),
        "desc": s["desc"],
    }


def config_mirror_dict() -> dict:
    return {
        "schema": "plastic_8k_obj_config_v1",
        "note": "documentation mirror of the module constants in plastic_8k_obj.py; code constants are authoritative",
        "card": CARD,
        "protocol": PROTOCOL,
        "architecture": {
            "arch": "CortexLM 8k plain 6L cortex (parent p0): d384/6 layers/6 heads/d_ff 1536/"
                    "ctx 256/vocab 8192/learned pos/LayerNorm/GELU/tied emb",
            "arch_arm": ARCH_ARM, "params": PARAMS_EXPECTED, "from_scratch": True,
            "no_existing_checkpoint_init": True, "seed": SEED, "data_seed": DATA_SEED,
        },
        "parent": {
            "module": "plastic_8k.py", "protocol": "plastic_8k_protocol.md",
            "parent_arm": PARENT_REF_ARM, "parent_lam_ep": PARENT_REF_LAM,
            "parent_eval": "_archive/remote_plastic_8k_20261225/runs/plastic_8k/evals/eval_p0.json",
            "parent_val": "_archive/remote_plastic_8k_20261225/runs/plastic_8k/val/val_p0.json",
            "parent_results": "_archive/remote_plastic_8k_20261225/plastic_8k_results.json",
            "parent_eval_sha256": PARENT_EVAL_SHA, "parent_val_sha256": PARENT_VAL_SHA,
            "parent_results_sha256": PARENT_RESULTS_SHA, "parent_md_sha256": PARENT_MD_SHA,
            "expected": PARENT_EXPECT,
        },
        "frozen_assets": dict(FROZEN),
        "frozen_dev_meta": FROZEN_DEV_META,
        "parent_leakage_counts": PARENT_LEAKAGE_COUNTS,
        "budget": {"steps": STEPS, "tokens_per_step": TOKENS_PER_STEP, "tokens_total": TOKENS_TOTAL,
                   "ntp_slots": NTP_SLOTS, "ep_slots": EP_SLOTS, "ep_len": EP_LEN,
                   "ep_chunks": EP_CHUNKS, "ntp_tokens_parent": NTP_TOKENS_PARENT,
                   "episode_stream_tokens": EP_TOKENS_PER_STEP, "ctx": CTX},
        "arms": list(ARMS),
        "objectives": {a: objective_cfg(a) for a in ARMS},
        "optim": {"lr": p8.LR, "lr_min": p8.LR_MIN, "warmup": p8.WARMUP,
                  "lr_schedule": "warmup 500 steps linear; cosine to 5e-5 over the remaining "
                                 "68,359 steps (parent lr_at_step; identical for all arms)",
                  "betas": [p8.BETA1, p8.BETA2], "weight_decay": p8.WD, "grad_clip": p8.GRAD_CLIP,
                  "precision": "bf16 autocast on CUDA", "ckpt_every": CKPT_EVERY,
                  "val_every": VAL_EVERY_DEFAULT, "log_every": LOG_EVERY_DEFAULT},
        "episodes": {"definitions": "unchanged parent episodes.npz (masked-recall episodes, "
                                    "sentinel id 93; slot 0 long-range 300-1000 tokens, slot 1 "
                                    "short-range 8-186 tokens in the final chunk)",
                     "sentinel_id": p8.SENTINEL_ID, "long_dist": list(p8.LONG_DIST),
                     "short_dist": list(p8.SHORT_DIST), "q_min": p8.EP_Q_MIN,
                     "n_episodes": 136718, "fallbacks": 859},
        "episode_probe": {
            "schema": PROBE_SCHEMA, "path": "runs/plastic_8k_obj/episode_probe.npz",
            "n_long": PROBE_N_LONG, "n_short": PROBE_N_SHORT, "n_episodes": PROBE_N,
            "seed": PROBE_SEED, "stream_tag": PROBE_STREAM_TAG, "max_draws": PROBE_MAX_DRAWS,
            "construction": "same rules as parent episodes.npz (L in {1,2,3} p .5/.3/.2, "
                            "q in [770, 1024-L], sentinel id 93, long-range 300-1000 / "
                            "short-range 8-186 with p>=768) sampled from train.bin only; "
                            "offsets and raw 1,024-token streams disjoint from all 136,718 "
                            "training episode anchors; eval-only, never trained on",
        },
        "language_health_bands": {
            "target_range_bpb": list(RECOVERY_TARGET_RANGE),
            "full_recovery_max_bpb": FULL_RECOVERY_MAX_BPB,
            "partial_recovery_max_bpb": PARTIAL_RECOVERY_MAX_BPB,
            "metrics": ["frozen 8k ruler lm_block BPB (29 blocks x 8,192 tokens, bytes/token "
                        "3.705)", "trainer-val NLL/BPB on v2_8k/val.bin (960-window grid)"],
            "note": "target range 1.39-1.45 comes from rental_8k's val-grid BPB 1.388 "
                    "(different eval set/spacing); report the gap honestly; bands apply to "
                    "lm_block BPB and are reported for val BPB as secondary",
        },
        "episode_learning_bands": {
            "metric": "episode probe short-range span-exact accuracy (attention-reachable by "
                      "plain p0; long-range needs recurrent state and is reported separately)",
            "learned_min": EP_LEARNED_MIN_SHORT_SPAN_EXACT,
            "partial_min": EP_PARTIAL_MIN_SHORT_SPAN_EXACT,
            "long_range_loose_ce": LONG_RANGE_LOOSE_CE,
        },
        "reference_rental_8k": RENTAL_8K,
        "decision_rule": DECISION_RULE_TEXT,
    }


def config_cmd(args=None):
    CONFIG_MIRROR.parent.mkdir(parents=True, exist_ok=True)
    d = config_mirror_dict()
    CONFIG_MIRROR.write_text(json.dumps(d, indent=1) + "\n", encoding="utf-8")
    print(f"[p8-obj-config] wrote {CONFIG_MIRROR}", flush=True)
    return d


# ====================================================================== model / helpers
def build_model(seed: int = SEED, tiny: bool = False, device=None):
    """Exact parent p0 skeleton via the frozen parent builder (backbone init stream identical)."""
    model, cfg = p8.build_model(ARCH_ARM, tiny=bool(tiny), seed=seed, device=device)
    if not tiny:
        if model.num_params() != PARAMS_EXPECTED:
            raise RuntimeError(f"p0 params {model.num_params()} != {PARAMS_EXPECTED}")
    if len(model.plastic) != 0 or model.kind != "none":
        raise RuntimeError("objective probe arm must be the plain p0 skeleton (no plastic layers)")
    if model.head.weight.data_ptr() != model.tok_emb.weight.data_ptr():
        raise RuntimeError("tied embedding/head weights expected")
    return model, cfg


def derived_anchor_windows(win_row):
    """8 contiguous 256-token NTP windows from the 2 frozen 1,024-token episode anchors."""
    out = []
    for slot in range(EP_SLOTS):
        off = int(win_row[NTP_SLOTS + slot][0])
        bid = int(win_row[NTP_SLOTS + slot][1])
        for c in range(EP_CHUNKS):
            out.append((off + c * CTX, bid))
    return out


def _merge_stats(acc, st):
    for k, v in st.items():
        acc.setdefault(k, []).append(float(v))


def _mean_stats(acc):
    return {k: round(float(np.mean(v)), 6) for k, v in acc.items()}


def obj_step_loss(model, mm, win_row, eps, step, device, arm="obj-ep-0.01", flags=None,
                  lam_ep=None):
    """One optimisation step for an objective arm -> (loss, info).

    `mix == "parent_50_50"`: the NTP forward (8 windows, 2,048 targets) and the 2 x 4-chunk
    episode forward are byte-for-byte the parent `plastic_8k.train_step_loss` data path (same
    batch construction, same forward order, same scored positions); loss =
    `ce_ntp + lam_ep * ce_ep` (parent is lam_ep = 1.0). `lam_ep` overrides the arm weight
    (used by the equivalence/gradient tests; default = arm's pre-registered lambda).
    `mix == "ntp16"`: 8 frozen NTP windows + 8 derived contiguous chunks of the 2 episode
    anchors scored as pure next-token prediction (16 x 256 = 4,096 targets); loss = CE mean.
    """
    if arm not in ARM_SPECS and lam_ep is None:
        raise ValueError(f"unknown objective arm {arm}")
    spec = ARM_SPECS.get(arm)
    mix = spec["mix"] if spec is not None else "parent_50_50"
    lam = float(spec["lam_ep"] if lam_ep is None else lam_ep)
    st_acc = {}

    if mix == "ntp16":
        pairs = [(int(win_row[j][0]), int(win_row[j][1])) for j in range(NTP_SLOTS)]
        pairs += derived_anchor_windows(win_row)
        if len(pairs) != 16:
            raise RuntimeError(f"ntp16 expects 16 windows, got {len(pairs)}")
        xs = np.stack([np.asarray(mm[off:off + CTX], dtype=np.int64) for off, _ in pairs])
        ys = np.stack([np.asarray(mm[off + 1:off + CTX + 1], dtype=np.int64) for off, _ in pairs])
        x = torch.from_numpy(xs).to(device)
        y = torch.from_numpy(ys).to(device)
        logits, _h, _st, lstats = model.forward_chunk(x, state=None, flags=flags)
        ce_ntp = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1))
        for lk, st in lstats.items():
            _merge_stats(st_acc, {f"L{lk}.{k}": v for k, v in st.items()})
        loss = ce_ntp
        info = {
            "arm": arm, "mix": mix, "lam_ep": lam,
            "ce_ntp": float(ce_ntp.detach()), "ntp_targets": int(y.numel()),
            "ntp_windows": 16, "episode_stream_tokens": 0,
            "ce_ep": None, "ep_n_scored": 0, "ep_tok_acc": None, "ep_span_acc": None,
            "ce_long": None, "ce_short": None, "per_kind": None,
            "loss": float(loss.detach()), "stats": _mean_stats(st_acc),
        }
        return loss, info

    # ---- parent 50/50 mix: 8 NTP windows (identical to plastic_8k.train_step_loss)
    xs, ys = [], []
    for j in range(NTP_SLOTS):
        off = int(win_row[j][0])
        xs.append(np.asarray(mm[off:off + CTX], dtype=np.int64))
        ys.append(np.asarray(mm[off + 1:off + CTX + 1], dtype=np.int64))
    x = torch.from_numpy(np.stack(xs)).to(device)
    y = torch.from_numpy(np.stack(ys)).to(device)
    logits, _h, _st, lstats = model.forward_chunk(x, state=None, flags=flags)
    ce_ntp = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1))
    for lk, st in lstats.items():
        _merge_stats(st_acc, {f"L{lk}.{k}": v for k, v in st.items()})

    # ---- 2 episodes x 4 chunks (identical to parent; p0 has no plastic state)
    streams = []
    for slot in range(EP_SLOTS):
        idx = step * EP_SLOTS + slot
        sx, lpos, sgold = p8.make_episode_stream(mm, eps, idx)
        streams.append((sx, lpos, sgold, int(eps["kind"][idx])))
    xb = torch.from_numpy(np.stack([s[0] for s in streams])).to(device)      # (2,1024)
    state = None
    ep_logits_last = None
    for c in range(EP_CHUNKS):
        xc = xb[:, c * CTX:(c + 1) * CTX]
        logits_c, _h, state, lstats_c = model.forward_chunk(xc, state=state, flags=flags)
        if c == EP_CHUNKS - 1:
            ep_logits_last = logits_c.float()
        for lk, st in lstats_c.items():
            _merge_stats(st_acc, {f"L{lk}.{k}": v for k, v in st.items()})

    tot = 0.0
    n_sc = 0
    tok_ok = 0
    span_ok = 0
    per_kind = {}
    for b, (sx, lpos, sgold, kind_b) in enumerate(streams):
        ep_ok = 0
        for i, p in enumerate(lpos):
            local = p - (EP_CHUNKS - 1) * CTX
            if not (0 <= local < CTX):
                raise RuntimeError(f"episode loss position {p} outside final chunk")
            lp = ep_logits_last[b, local]
            ce = F.cross_entropy(lp.unsqueeze(0), torch.tensor([sgold[i]], device=device))
            tot = tot + ce
            good = int(int(lp.argmax()) == int(sgold[i]))
            tok_ok += good
            ep_ok += good
            pk = per_kind.setdefault(int(kind_b), [0.0, 0])
            pk[0] += float(ce.detach())
            pk[1] += 1
            n_sc += 1
        if lpos and ep_ok == len(lpos):
            span_ok += 1
    ce_ep = tot / max(n_sc, 1)
    loss = ce_ntp + lam * ce_ep
    info = {
        "arm": arm, "mix": mix, "lam_ep": lam,
        "ce_ntp": float(ce_ntp.detach()), "ntp_targets": int(y.numel()),
        "ntp_windows": 8, "episode_stream_tokens": int(xb.numel()),
        "ce_ep": float(ce_ep.detach()), "ep_n_scored": int(n_sc),
        "ep_tok_acc": round(float(tok_ok / max(n_sc, 1)), 6),
        "ep_span_acc": round(float(span_ok / max(len(streams), 1)), 6),
        "ce_long": (per_kind[0][0] / per_kind[0][1]) if per_kind.get(0, [0, 0])[1] else None,
        "ce_short": (per_kind[1][0] / per_kind[1][1]) if per_kind.get(1, [0, 0])[1] else None,
        "per_kind": {str(k): {"ce": round(v[0] / max(v[1], 1), 6), "n_scored": int(v[1])}
                     for k, v in sorted(per_kind.items())},
        "loss": float(loss.detach()), "stats": _mean_stats(st_acc),
    }
    return loss, info


# ====================================================================== refs / config
def _approx(a, b, tol=2e-4):
    return abs(float(a) - float(b)) <= tol


def refs_check(write=True):
    """Verify frozen assets, frozen 8k dev ruler sha and the read-only parent p0 reference."""
    checks = {}
    bad = []

    tasks, meta, by_fam, tsha = p8.load_dev_tasks()
    checks["dev_ruler"] = {
        "tasks_sha256": tsha, "sha_ok": tsha == FROZEN["dev_tasks_sha256"],
        "prefix_ok": tsha.startswith("013f9f75d411f01f"), "schema": meta["schema"],
        "n_tasks": len(tasks), "families": dict(meta["families"]),
        "primary_family": meta["primary_family"], "bytes_per_token": meta.get("bytes_per_token"),
        "dev_meta_sha256": sha_or_none(p8.DEV_META),
    }
    if not (checks["dev_ruler"]["sha_ok"] and checks["dev_ruler"]["prefix_ok"]):
        bad.append("frozen 8k dev ruler sha mismatch")
    if meta["schema"] != FROZEN_DEV_META["schema"] or len(tasks) != FROZEN_DEV_META["n_tasks"]:
        bad.append("frozen 8k dev ruler schema/count mismatch")
    if dict(meta["families"]) != FROZEN_DEV_META["families"]:
        bad.append("frozen 8k dev ruler family counts mismatch")
    if meta["primary_family"] != FROZEN_DEV_META["primary_family"]:
        bad.append("primary family mismatch")
    if not _approx(meta.get("bytes_per_token"), FROZEN_DEV_META["bytes_per_token"], 1e-9):
        bad.append("bytes_per_token mismatch")
    if checks["dev_ruler"]["dev_meta_sha256"] != FROZEN["dev_meta_sha256"]:
        bad.append("dev meta sha mismatch")

    asset_paths = {
        "train_bin_sha256": p8.TRAIN_BIN, "val_bin_sha256": p8.VAL_BIN,
        "windows_sha256": p8.WINDOWS_PATH, "episodes_sha256": p8.EPISODES_PATH,
        "boundaries_sha256": p8.BOUNDARIES_PATH, "leakage_sha256": p8.LEAKAGE_PATH,
        "heldout_books_sha256": p8.DEV_BOOKS_NPZ,
    }
    checks["assets"] = {}
    for key, path in asset_paths.items():
        got = sha_or_none(path)
        checks["assets"][key] = {"path": str(Path(path).relative_to(ROOT)).replace("\\", "/"),
                                 "sha256": got, "ok": got == FROZEN[key]}
        if got != FROZEN[key]:
            bad.append(f"frozen asset {key} sha mismatch ({str(got)[:12]})")

    leak = _read_json(p8.LEAKAGE_PATH) if p8.LEAKAGE_PATH.exists() else {}
    lc = {k: leak.get(k) for k in PARENT_LEAKAGE_COUNTS}
    checks["parent_leakage"] = {"counts": lc, "ok": lc == PARENT_LEAKAGE_COUNTS,
                                "windows_sha256": leak.get("windows_sha256"),
                                "episodes_sha256": leak.get("episodes_sha256"),
                                "train_bin_sha256": leak.get("train_bin_sha256")}
    if lc != PARENT_LEAKAGE_COUNTS:
        bad.append(f"parent leakage audit counts mismatch: {lc}")

    pe = _read_json(PARENT_EVAL) if PARENT_EVAL.exists() else None
    pv = _read_json(PARENT_VAL) if PARENT_VAL.exists() else None
    pr = _read_json(PARENT_RESULTS) if PARENT_RESULTS.exists() else None
    psha = {"eval": sha_or_none(PARENT_EVAL), "val": sha_or_none(PARENT_VAL),
            "results": sha_or_none(PARENT_RESULTS), "md": sha_or_none(PARENT_MD)}
    checks["parent_reference_files"] = {
        "eval_sha256": psha["eval"], "val_sha256": psha["val"],
        "results_sha256": psha["results"], "md_sha256": psha["md"],
        "ok": (psha["eval"] == PARENT_EVAL_SHA and psha["val"] == PARENT_VAL_SHA and
               psha["results"] == PARENT_RESULTS_SHA and psha["md"] == PARENT_MD_SHA),
    }
    if not checks["parent_reference_files"]["ok"]:
        bad.append("parent reference file sha mismatch")
    if pe is None or pv is None or pr is None:
        bad.append("parent reference files missing")
    else:
        exp = PARENT_EXPECT
        pe_checks = {
            "arm": pe.get("arm") == "p0", "params_ok": pe.get("params") == exp["params"],
            "added_params_zero": pe.get("added_params") == 0,
            "train_step_ok": pe.get("train_step") == exp["train_step"],
            "tasks_sha_ok": pe.get("tasks_sha256") == FROZEN["dev_tasks_sha256"],
            "ckpt_sha_ok": pe.get("checkpoint_sha256") == exp["checkpoint_sha256"],
            "config_kind_none": pe.get("config", {}).get("plastic_kind") == "none",
            "seed_ok": pe.get("config", {}).get("seed") == SEED,
            "families": {},
        }
        for fam in p8.FAMILIES:
            got = pe.get("families", {}).get(fam, {}).get("summary", {})
            want = exp[fam]
            ok = all(_approx(got.get(k, float("nan")), v, 1e-3) if isinstance(v, float)
                     else got.get(k) == v for k, v in want.items())
            pe_checks["families"][fam] = {"got": got, "ok": bool(ok)}
            if not ok:
                bad.append(f"parent p0 {fam} summary mismatch: {got}")
        if not all(pe_checks[k] for k in ("arm", "params_ok", "added_params_zero", "train_step_ok",
                                          "tasks_sha_ok", "ckpt_sha_ok", "config_kind_none", "seed_ok")):
            bad.append("parent p0 eval identity checks failed")
        checks["parent_eval"] = pe_checks

        pv_checks = {
            "arm": pv.get("arm") == "p0", "step_ok": pv.get("step") == exp["train_step"],
            "val_nll_ok": _approx(pv.get("val_nll"), exp["val_nll"], 1e-5),
            "val_bpb_ok": _approx(pv.get("val_bpb"), exp["val_bpb"], 1e-4),
            "val_top1_ok": _approx(pv.get("val_top1"), exp["val_top1"], 1e-5),
            "n_tokens_ok": pv.get("n_tokens") == exp["val_n_tokens"],
            "val_bin_sha_ok": pv.get("val_bin_sha256") == FROZEN["val_bin_sha256"],
            "ckpt_sha_ok": pv.get("checkpoint_sha256") == exp["checkpoint_sha256"],
        }
        checks["parent_val"] = {"got": {k: pv.get(k) for k in ("val_nll", "val_bpb", "val_top1", "n_tokens")},
                                "checks": pv_checks}
        if not all(pv_checks.values()):
            bad.append(f"parent p0 val checks failed: {pv_checks}")

        pr_checks = {
            "card": pr.get("card") == "t_b68d52d0", "seed": pr.get("seed") == SEED,
            "dev_tasks_sha": pr.get("dev_tasks_sha256") == FROZEN["dev_tasks_sha256"],
            "p0_lm_block_bpb": _approx(pr["arms"]["p0"]["summaries"]["lm_block"]["bpb"],
                                       exp["lm_block"]["bpb"], 1e-5),
            "verdict_null": pr.get("bars", {}).get("verdict") == "NULL",
        }
        checks["parent_results"] = {"checks": pr_checks}
        if not all(pr_checks.values()):
            bad.append(f"parent results checks failed: {pr_checks}")

    cfgp = CONFIG_MIRROR
    if not cfgp.exists():
        bad.append(f"config mirror missing: {cfgp}")
    else:
        cfg = _read_json(cfgp)
        cok = (cfg.get("schema") == "plastic_8k_obj_config_v1" and cfg.get("card") == CARD and
               cfg.get("arms") == list(ARMS) and
               cfg.get("budget", {}).get("steps") == STEPS and
               cfg.get("budget", {}).get("tokens_total") == TOKENS_TOTAL and
               cfg.get("architecture", {}).get("params") == PARAMS_EXPECTED and
               cfg.get("frozen_assets") == FROZEN and
               cfg.get("objectives") == {a: objective_cfg(a) for a in ARMS})
        checks["config_mirror"] = {"path": str(cfgp.relative_to(ROOT)).replace("\\", "/"),
                                   "sha256": sha_or_none(cfgp), "ok": bool(cok)}
        if not cok:
            bad.append("config mirror does not match module constants")

    checks["probe"] = {"path": str(PROBE_PATH.relative_to(ROOT)).replace("\\", "/"),
                       "exists": PROBE_PATH.exists(), "sha256": sha_or_none(PROBE_PATH)}
    out = {"schema": "plastic_8k_obj_refs_v1", "created_utc": now_utc(), "card": CARD,
           "ok": not bad, "failures": bad, "checks": checks}
    if write:
        REFS_PATH.parent.mkdir(parents=True, exist_ok=True)
        REFS_PATH.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    if bad:
        raise RuntimeError(f"refs check FAILED: {bad}")
    print(f"[p8-obj-refs] ok frozen shas + parent p0 reference (lm_block BPB "
          f"{PARENT_EXPECT['lm_block']['bpb']}, val NLL {PARENT_EXPECT['val_nll']})", flush=True)
    return out


def refs_cmd(args=None):
    return refs_check(write=True)


# ====================================================================== episode probe
def build_probe():
    """Deterministic eval-only masked-recall episode probe (64 long + 64 short) from train.bin."""
    ART.mkdir(parents=True, exist_ok=True)
    _, boundaries = p8.load_boundaries()
    mm = np.memmap(p8.TRAIN_BIN, dtype=np.uint16, mode="r")
    sh = p8.heldout_shingles()
    eps = p8.load_episodes()
    anchor_offsets = set(int(x) for x in eps["off"])

    def _digest(arr_u16):
        return hashlib.blake2b(np.ascontiguousarray(arr_u16).tobytes(), digest_size=16).digest()

    train_digests = set()
    for o in eps["off"]:
        o = int(o)
        train_digests.add(_digest(np.asarray(mm[o:o + EP_LEN], dtype=np.uint16)))

    e_ranges = p8._book_ranges(boundaries, EP_LEN + 1)
    lens = np.asarray([e - s for _, s, e in e_ranges], dtype=np.float64)
    probs = lens / lens.sum()

    n = PROBE_N
    kind_a = np.zeros(n, dtype=np.int8)
    off_a = np.zeros(n, dtype=np.int32)
    q_a = np.zeros(n, dtype=np.int16)
    p_a = np.zeros(n, dtype=np.int16)
    L_a = np.zeros(n, dtype=np.int8)
    gold_a = np.zeros((n, 3), dtype=np.int16)
    draws_a = np.zeros(n, dtype=np.int32)
    kinds = [0] * PROBE_N_LONG + [1] * PROBE_N_SHORT
    t0 = time.time()
    for i, kind_want in enumerate(kinds):
        rng = np.random.default_rng([PROBE_SEED, PROBE_STREAM_TAG, i])
        got = None
        draws = 0
        for _attempt in range(PROBE_MAX_DRAWS):
            draws += 1
            bid, a, e = e_ranges[int(rng.choice(len(e_ranges), p=probs))]
            off = int(rng.integers(int(a), int(e)))
            if off in anchor_offsets:
                continue
            raw = np.asarray(mm[off:off + EP_LEN], dtype=np.uint16)
            if _digest(raw) in train_digests:
                continue
            span = np.asarray(mm[off:off + EP_LEN + 1], dtype=np.uint64)
            if p8._has_hit(sh, p8.window_hashes(span, p8.SHINGLE_K)):
                continue
            for tries in range(p8.EP_FALLBACK_MAX_TRIES):
                if tries == p8.EP_FALLBACK_MAX_TRIES - 1:
                    L = 1
                else:
                    L = int(rng.choice([1, 2, 3], p=(0.5, 0.3, 0.2)))
                q = int(rng.integers(p8.EP_Q_MIN, EP_LEN - L))
                g = [int(x) for x in np.asarray(mm[off + q: off + q + L])]
                if p8.SENTINEL_ID in g:
                    continue
                if kind_want == 0:
                    pp = p8._find_earlier_occurrence(mm, off, q, p8.LONG_DIST[0], p8.LONG_DIST[1], L, g)
                    if pp < 0:
                        continue
                    kk = 0
                else:
                    pp = p8._find_earlier_occurrence(mm, off, q, p8.SHORT_DIST[0], p8.SHORT_DIST[1], L, g)
                    if pp < 0 or pp < 768:
                        continue
                    kk = 1
                got = (kk, off, int(bid), q, pp, L, g)
                break
            if got is not None:
                break
        if got is None:
            raise RuntimeError(f"probe episode {i} failed after {PROBE_MAX_DRAWS} draws")
        kk, off, _bid, q, pp, L, g = got
        kind_a[i], off_a[i], q_a[i], p_a[i], L_a[i] = kk, off, q, pp, L
        gold_a[i, :L] = g
        draws_a[i] = draws

    # unigram reference on train.bin (train-only token frequency table)
    counts = np.zeros(p8.VOCAB, dtype=np.int64)
    total = 0
    chunk = 5_000_000
    for start in range(0, len(mm), chunk):
        seg = np.asarray(mm[start:min(start + chunk, len(mm))], dtype=np.int64)
        counts += np.bincount(seg, minlength=p8.VOCAB)
        total += int(len(seg))

    meta = {
        "schema": PROBE_SCHEMA, "created_utc": now_utc(), "card": CARD,
        "seed": PROBE_SEED, "stream_tag": PROBE_STREAM_TAG,
        "n_episodes": int(n), "n_long": int((kind_a == 0).sum()), "n_short": int((kind_a == 1).sum()),
        "ep_len": EP_LEN, "ep_chunks": EP_CHUNKS, "q_min": int(p8.EP_Q_MIN),
        "long_dist": list(p8.LONG_DIST), "short_dist": list(p8.SHORT_DIST),
        "sentinel_id": int(p8.SENTINEL_ID), "shingle_k": int(p8.SHINGLE_K),
        "train_bin_sha256": FROZEN["train_bin_sha256"],
        "windows_sha256": FROZEN["windows_sha256"],
        "episodes_sha256": FROZEN["episodes_sha256"],
        "heldout_books_sha256": FROZEN["heldout_books_sha256"],
        "unigram_top1_token": int(np.argmax(counts)), "unigram_total_tokens": int(total),
        "fallbacks": 0,
        "note": "eval-only masked-recall episode dev probe from train.bin only; never trained "
                "on; offsets and raw 1,024-token streams disjoint from all 136,718 training "
                "episode anchors; no dev book shingles (16-token shingle audit = 0 hits over "
                "the full 1,025-token spans)",
    }
    tmp = Path(str(PROBE_PATH) + ".tmp.npz")
    np.savez(tmp, kind=kind_a, off=off_a, q=q_a, p=p_a, L=L_a, gold=gold_a, draws=draws_a,
             unigram_counts=counts, meta=json.dumps(meta))
    tmp.replace(PROBE_PATH)
    print(f"[p8-obj-probe] wrote {PROBE_PATH} n={n} (64 long/64 short) "
          f"draws_mean={draws_a.mean():.2f} ({time.time()-t0:.1f}s)", flush=True)
    return meta


def probe_build_cmd(args=None):
    build_probe()
    return _read_json_bytes_meta()


def _read_json_bytes_meta():
    d = np.load(PROBE_PATH, allow_pickle=False)
    return json.loads(str(d["meta"]))


def load_probe():
    if not PROBE_PATH.exists():
        raise FileNotFoundError(f"missing {PROBE_PATH}; run `plastic_8k_obj.py probe-build`")
    d = np.load(PROBE_PATH, allow_pickle=False)
    out = {k: d[k] for k in d.files if k != "meta"}
    out["meta"] = json.loads(str(d["meta"]))
    return out


def unigram_reference(counts, probe):
    p = np.asarray(counts, dtype=np.float64)
    p = p / p.sum()
    top = int(np.argmax(counts))
    rows = []
    for i in range(len(probe["off"])):
        L = int(probe["L"][i])
        kind = int(probe["kind"][i])
        for j in range(L):
            g = int(probe["gold"][i][j])
            rows.append((kind, -math.log(max(float(p[g]), 1e-30)), int(g == top)))

    def agg(sel):
        vals = [r for r in rows if sel(r[0])]
        return {"n_tokens": len(vals),
                "ce_per_token": round(float(np.mean([v[1] for v in vals])), 6),
                "tok_top1": round(float(np.mean([v[2] for v in vals])), 6)}
    return {"overall": agg(lambda k: True), "long": agg(lambda k: k == 0),
            "short": agg(lambda k: k == 1), "unigram_top1_token": top}


def eval_episode_probe(model, mm, probe, device, batch=32, use_amp=True):
    """Teacher-forced masked-recall probe: CE/top-1/span-exact overall + per kind."""
    model.eval()
    n = len(probe["off"])
    amp = bool(use_amp) and device.type == "cuda"
    rows = []
    with torch.inference_mode():
        for i0 in range(0, n, int(batch)):
            idxs = list(range(i0, min(n, i0 + int(batch))))
            streams = [p8.make_episode_stream(mm, probe, i) for i in idxs]
            xb = torch.from_numpy(np.stack([s[0] for s in streams])).to(device)
            logits_last = None
            for c in range(EP_CHUNKS):
                xc = xb[:, c * CTX:(c + 1) * CTX]
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                    logits_c, _h, _st, _ls = model.forward_chunk(xc, state=None, flags=None)
                if c == EP_CHUNKS - 1:
                    logits_last = logits_c.float()
            for bi, idx in enumerate(idxs):
                _sx, lpos, sgold = streams[bi]
                tot_ce = 0.0
                tok_ok = 0
                for j, ppos in enumerate(lpos):
                    local = ppos - (EP_CHUNKS - 1) * CTX
                    lp = logits_last[bi, local]
                    ce = F.cross_entropy(lp.unsqueeze(0), torch.tensor([sgold[j]], device=device))
                    tot_ce += float(ce.detach())
                    tok_ok += int(int(lp.argmax()) == int(sgold[j]))
                rows.append({"idx": int(idx), "kind": int(probe["kind"][idx]), "L": int(len(sgold)),
                             "ce_sum": tot_ce, "ce_mean": tot_ce / max(len(sgold), 1),
                             "tok_top1": tok_ok / max(len(sgold), 1),
                             "span_exact": int(tok_ok == len(sgold))})
    model.train()

    def agg(sel):
        rs = [r for r in rows if sel(r)]
        nt = sum(r["L"] for r in rs)
        return {"n_episodes": len(rs), "n_tokens": int(nt),
                "ce_per_token": round(sum(r["ce_sum"] for r in rs) / max(nt, 1), 6),
                "tok_top1": round(sum(r["tok_top1"] * r["L"] for r in rs) / max(nt, 1), 6),
                "span_exact": round(sum(r["span_exact"] for r in rs) / max(len(rs), 1), 6)}
    out = {"schema": "plastic_8k_obj_probe_eval_v1", "created_utc": now_utc(), "card": CARD,
           "n_episodes": n, "overall": agg(lambda r: True),
           "long": agg(lambda r: r["kind"] == 0), "short": agg(lambda r: r["kind"] == 1),
           "unigram": unigram_reference(probe["unigram_counts"], probe), "rows": rows}
    return out


# ========================================================================== audit
def _span_hit(sh, mm, off, length):
    arr = np.asarray(mm[int(off):int(off) + int(length)], dtype=np.uint64)
    return bool(p8._has_hit(sh, p8.window_hashes(arr, p8.SHINGLE_K)))


def _probe_audit(mm, sh, eps, probe):
    _, boundaries = p8.load_boundaries()
    book_by_id = {int(b["book_id"]): b for b in boundaries}
    anchor_offsets = set(int(x) for x in eps["off"])

    def _digest(arr_u16):
        return hashlib.blake2b(np.ascontiguousarray(arr_u16).tobytes(), digest_size=16).digest()

    train_digests = set(_digest(np.asarray(mm[int(o):int(o) + EP_LEN], dtype=np.uint16))
                        for o in eps["off"])
    n = len(probe["off"])
    overlap_off = overlap_stream = 0
    hit_shingle = bad_geom = bad_gold = masked_ok = 0
    long_in_ctx = 0
    for i in range(n):
        off = int(probe["off"][i]); q = int(probe["q"][i]); pp = int(probe["p"][i])
        L = int(probe["L"][i]); kind = int(probe["kind"][i])
        off_b = int(probe["off"][i])
        if off in anchor_offsets:
            overlap_off += 1
        if _digest(np.asarray(mm[off:off + EP_LEN], dtype=np.uint16)) in train_digests:
            overlap_stream += 1
        if _span_hit(sh, mm, off, EP_LEN + 1):
            hit_shingle += 1
        if not (p8.EP_Q_MIN <= q < EP_LEN and 1 <= L <= 3 and q + L <= EP_LEN):
            bad_geom += 1
        if not (0 <= pp and pp + L <= q):
            bad_geom += 1
        if kind == 0:
            dist = q - pp
            if not (p8.LONG_DIST[0] <= dist <= p8.LONG_DIST[1] and pp + L <= 768):
                bad_geom += 1
            if pp + L > 768:
                long_in_ctx += 1
        else:
            dist = q - pp
            if not (p8.SHORT_DIST[0] <= dist <= p8.SHORT_DIST[1] and pp >= 768):
                bad_geom += 1
        gold = [int(x) for x in probe["gold"][i][:L]]
        stream_gold = [int(x) for x in np.asarray(mm[off + q:off + q + L])]
        if gold != stream_gold or p8.SENTINEL_ID in gold:
            bad_gold += 1
        sx, lpos, sgold = p8.make_episode_stream(mm, probe, i)
        if all(int(sx[q + j]) == p8.SENTINEL_ID for j in range(L)) and sgold == gold:
            masked_ok += 1
    return {
        "n_episodes": int(n), "n_long": int((probe["kind"] == 0).sum()),
        "n_short": int((probe["kind"] == 1).sum()),
        "overlap_with_train_anchor_offsets": int(overlap_off),
        "overlap_with_train_anchor_streams": int(overlap_stream),
        "heldout_shingle_hits": int(hit_shingle),
        "geometry_violations": int(bad_geom), "gold_mismatch": int(bad_gold),
        "sentinel_masking_ok": int(masked_ok),
        "long_range_inside_final_chunk": int(long_in_ctx),
        "ok": bool(overlap_off == 0 and overlap_stream == 0 and hit_shingle == 0 and
                   bad_geom == 0 and bad_gold == 0 and masked_ok == n and long_in_ctx == 0),
    }


def audit_cmd(args=None):
    t0 = time.time()
    ART.mkdir(parents=True, exist_ok=True)
    refs = refs_check(write=True)
    win = p8.load_windows()
    eps = p8.load_episodes()
    _, boundaries = p8.load_boundaries()
    book_by_id = {int(b["book_id"]): b for b in boundaries}
    mm = np.memmap(p8.TRAIN_BIN, dtype=np.uint16, mode="r")
    sh = p8.heldout_shingles()
    if not PROBE_PATH.exists():
        raise RuntimeError(f"missing {PROBE_PATH}; run `plastic_8k_obj.py probe-build` first")
    probe = load_probe()

    if len(win["steps_data"]) != STEPS:
        raise RuntimeError(f"windows steps {len(win['steps_data'])} != {STEPS}")
    sk = int(p8.SHINGLE_K)
    n_ntp = hit_ntp = hit_ntp_ext = 0
    n_ep = hit_ep = hit_ep_ext = bad = 0
    ext_hits_ntp = []
    for s, step in enumerate(win["steps_data"]):
        if len(step) != NTP_SLOTS + EP_SLOTS:
            raise RuntimeError(f"step {s} has {len(step)} slots")
        for j, (off, bid) in enumerate(step):
            off = int(off); bid = int(bid)
            b = book_by_id.get(bid)
            if j < NTP_SLOTS:
                n_ntp += 1
                if b is None or off < int(b["tok_start"]) or off + CTX + 1 > int(b["tok_end"]):
                    bad += 1
                # pre-registered parent criterion: 256-token input window (241 shingles)
                if _span_hit(sh, mm, off, CTX):
                    hit_ntp += 1
                # stricter boundary check: the single extra 16-token shingle ending on the
                # next-token target mm[off + 256] (the only shingle not covered above)
                ext = np.asarray(mm[off + CTX - sk:off + CTX + 1], dtype=np.uint64)
                if p8._has_hit(sh, p8.window_hashes(ext, sk)):
                    hit_ntp_ext += 1
                    if len(ext_hits_ntp) < 32:
                        ext_hits_ntp.append({
                            "step": int(s), "slot": int(j), "off": off, "book": bid,
                            "span_tokens": [int(x) for x in ext],
                            "target": int(mm[off + CTX]),
                        })
            else:
                n_ep += 1
                if b is None or off < int(b["tok_start"]) or off + EP_LEN + 1 > int(b["tok_end"]):
                    bad += 1
                # pre-registered parent criterion: 1,024-token episode stream (1,009 shingles)
                if _span_hit(sh, mm, off, EP_LEN):
                    hit_ep += 1
                ext = np.asarray(mm[off + EP_LEN - sk:off + EP_LEN + 1], dtype=np.uint64)
                if p8._has_hit(sh, p8.window_hashes(ext, sk)):
                    hit_ep_ext += 1
        if (s + 1) % 10000 == 0:
            print(f"[p8-obj-audit] leakage {s+1}/{len(win['steps_data'])} "
                  f"hits ntp={hit_ntp} ep={hit_ep} ext_ntp={hit_ntp_ext} bad={bad} "
                  f"({time.time()-t0:.0f}s)", flush=True)

    bad_list = []
    if hit_ntp or hit_ep or hit_ep_ext or bad:
        bad_list.append(f"leakage/boundary audit failed ntp={hit_ntp} ep={hit_ep} "
                        f"ep_ext={hit_ep_ext} bad={bad}")
    if n_ntp != STEPS * NTP_SLOTS:
        bad_list.append(f"NTP window count {n_ntp} != {STEPS * NTP_SLOTS}")
    if n_ep != STEPS * EP_SLOTS:
        bad_list.append(f"episode anchor count {n_ep} != {STEPS * EP_SLOTS}")

    probe_res = _probe_audit(mm, sh, eps, probe)
    if not probe_res["ok"]:
        bad_list.append(f"probe audit failed: {probe_res}")
    meta = probe["meta"]
    if meta.get("schema") != PROBE_SCHEMA or meta.get("n_episodes") != PROBE_N or \
            probe_res["n_long"] != PROBE_N_LONG or probe_res["n_short"] != PROBE_N_SHORT or \
            meta.get("seed") != PROBE_SEED or meta.get("stream_tag") != PROBE_STREAM_TAG:
        bad_list.append("probe meta mismatch")

    # model identity check at init
    p8.seed_all(SEED)
    model, cfg = build_model(seed=SEED, device=torch.device("cpu"))
    params = model.num_params()
    if params != PARAMS_EXPECTED:
        bad_list.append(f"p0 params {params}")
    del model

    leak = {
        "schema": "plastic_8k_obj_leakage_v1", "created_utc": now_utc(), "card": CARD,
        "shingle_k": int(p8.SHINGLE_K),
        "criterion": "parent leakage criterion: 0 hits of the 16-token shingle set of the 29 "
                     "held-out dev books over every 256-token NTP input window (546,872) and "
                     "every 1,024-token episode stream (136,718); 0 anchor boundary violations. "
                     "Additionally (diagnostic, frozen parent stream untouched): the single "
                     "extra 16-token shingle ending on each window's final next-token target "
                     "(257th token / 1,025th token) was checked.",
        "n_windows_checked": int(n_ntp), "n_windows_with_heldout_shingle": int(hit_ntp),
        "n_episode_anchors_checked": int(n_ep),
        "n_episode_streams_with_heldout_shingle": int(hit_ep),
        "n_episode_anchors_with_heldout_shingle": int(hit_ep),
        "n_anchor_boundary_violations": int(bad),
        "extended_target_token_check": {
            "note": "checks the single additional 16-token shingle that includes the last "
                    "next-token target token of each window (not covered by the parent audit)",
            "ntp_windows_matching": int(hit_ntp_ext),
            "ntp_window_match_rate": round(hit_ntp_ext / max(n_ntp, 1), 8),
            "episode_anchors_matching": int(hit_ep_ext),
            "ntp_matches": ext_hits_ntp,
            "interpretation": "the 4 matching NTP windows are frozen in the parent windows.json "
                              "and shared by every arm; each affects only its final target "
                              "token (4 target tokens out of 279,998,464 = 0.0000014%); the "
                              "pre-registered criterion (0 input-window / episode-stream hits) "
                              "holds; no frozen asset was modified",
        },
        "derived_ntp_windows": {"n_per_step": 8, "total": int(STEPS * 8),
                                "derived_from_episode_anchors": True,
                                "anchor_spans_checked": int(n_ep)},
        "train_bin_sha256": FROZEN["train_bin_sha256"],
        "windows_sha256": FROZEN["windows_sha256"],
        "episodes_sha256": FROZEN["episodes_sha256"],
        "heldout_books_sha256": FROZEN["heldout_books_sha256"],
        "window_match_rate": round(hit_ntp / max(n_ntp, 1), 8),
        "episode_match_rate": round(hit_ep / max(n_ep, 1), 8),
    }
    LEAKAGE_PATH.write_text(json.dumps(leak, indent=1) + "\n", encoding="utf-8")

    out = {
        "schema": "plastic_8k_obj_audit_v1", "created_utc": now_utc(), "card": CARD,
        "protocol": PROTOCOL,
        "architecture": {"arm": ARCH_ARM, "params": int(params), "cfg": cfg,
                         "tied_weights": True, "from_scratch": True, "seed": SEED},
        "budget": {"steps": STEPS, "tokens_per_step": TOKENS_PER_STEP, "tokens_total": TOKENS_TOTAL},
        "objectives": {a: objective_cfg(a) for a in ARMS},
        "refs_ok": bool(refs["ok"]),
        "leakage": {k: leak[k] for k in ("n_windows_checked", "n_windows_with_heldout_shingle",
                                         "n_episode_anchors_checked",
                                         "n_episode_anchors_with_heldout_shingle",
                                         "n_anchor_boundary_violations",
                                         "window_match_rate", "episode_match_rate")},
        "leakage_extended_target_token_check": {
            "ntp_windows_matching": int(hit_ntp_ext),
            "episode_anchors_matching": int(hit_ep_ext),
            "ntp_matches": ext_hits_ntp,
        },
        "leakage_path": str(LEAKAGE_PATH.relative_to(ROOT)).replace("\\", "/"),
        "leakage_sha256": sha_or_none(LEAKAGE_PATH),
        "probe": {**probe_res, "path": str(PROBE_PATH.relative_to(ROOT)).replace("\\", "/"),
                  "sha256": sha_or_none(PROBE_PATH), "meta_schema": meta.get("schema"),
                  "unigram_top1_token": meta.get("unigram_top1_token")},
        "frozen_v1_ruler": {"tasks_sha256": FROZEN["dev_tasks_sha256"],
                            "prefix_013f9f75d411f01f": True, "unchanged": True},
        "text_data_used": True,
        "text_data_note": "train.bin only for training windows/episodes/probe; the 8k dev ruler "
                          "is eval-only; frozen 16k suite v1/v2 and dev books are never used as "
                          "training data and frozen task files are read-only",
        "elapsed_s": round(time.time() - t0, 1),
    }
    AUDIT_PATH.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    if bad_list:
        raise RuntimeError(f"obj audit failed: {bad_list}")
    print(f"[p8-obj-audit] ok ntp={hit_ntp}/{n_ntp} ep={hit_ep}/{n_ep} bad={bad} "
          f"probe_overlap={probe_res['overlap_with_train_anchor_streams']} "
          f"frozen_v1=ok wrote {AUDIT_PATH} ({out['elapsed_s']}s)", flush=True)
    return out


# ============================================================== sanity / smoke
def _grad_snapshot(model):
    return {n: (p.grad.detach().clone() if p.grad is not None else None)
            for n, p in model.named_parameters()}


def _max_grad_diff(ga, gb):
    mx = 0.0
    for k in ga:
        a, b = ga[k], gb[k]
        if a is None and b is None:
            continue
        if a is None or b is None:
            return float("inf")
        mx = max(mx, float((a - b).abs().max()))
    return mx


def objective_checks(mm, win_row, eps, device):
    """Exact objective mechanics on a tiny p0 model (same weights for every check)."""
    p8.seed_all(SEED)
    model, _ = build_model(seed=SEED, tiny=True, device=device)
    base_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}

    def run(arm=None, lam=None, custom=None):
        model.load_state_dict(base_sd)
        model.train()
        model.zero_grad(set_to_none=True)
        if custom is not None:
            loss, info = custom()
        else:
            loss, info = obj_step_loss(model, mm, win_row, eps, 0, device, arm=arm, lam_ep=lam)
        loss.backward()
        return float(loss.detach()), info, _grad_snapshot(model)

    def ntp_only_custom():
        xs, ys = [], []
        for j in range(NTP_SLOTS):
            off = int(win_row[j][0])
            xs.append(np.asarray(mm[off:off + CTX], dtype=np.int64))
            ys.append(np.asarray(mm[off + 1:off + CTX + 1], dtype=np.int64))
        x = torch.from_numpy(np.stack(xs)).to(device)
        y = torch.from_numpy(np.stack(ys)).to(device)
        logits, _h, _st, _ls = model.forward_chunk(x, state=None, flags=None)
        ce = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1))
        return ce, {"ce_ntp": float(ce.detach())}

    def ntp16_custom():
        pairs = [(int(win_row[j][0]), int(win_row[j][1])) for j in range(NTP_SLOTS)]
        pairs += derived_anchor_windows(win_row)
        xs = np.stack([np.asarray(mm[o:o + CTX], dtype=np.int64) for o, _ in pairs])
        ys = np.stack([np.asarray(mm[o + 1:o + CTX + 1], dtype=np.int64) for o, _ in pairs])
        x = torch.from_numpy(xs).to(device)
        y = torch.from_numpy(ys).to(device)
        logits, _h, _st, _ls = model.forward_chunk(x, state=None, flags=None)
        ce = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1))
        return ce, {"ce_ntp": float(ce.detach())}

    checks = {}
    # (a) parent objective equivalence at lambda_ep = 1.0
    model.load_state_dict(base_sd)
    model.train()
    model.zero_grad(set_to_none=True)
    p_loss_t, p_info = p8.train_step_loss(model, mm, win_row, eps, 0, device)
    p_loss_t.backward()
    p_loss = float(p_loss_t.detach())
    p_grads = _grad_snapshot(model)
    o_loss, o_info, o_grads = run(arm="obj-ep-0.01", lam=1.0)
    checks["parent_equivalence_lam1"] = {
        "loss_parent": p_loss, "loss_obj": o_loss, "loss_abs_diff": abs(p_loss - o_loss),
        "ce_ntp_abs_diff": abs(p_info["ce_ntp"] - o_info["ce_ntp"]),
        "ce_ep_abs_diff": abs(p_info["ce_ep"] - o_info["ce_ep"]),
        "ep_n_scored_parent": p_info["ep_n_scored"], "ep_n_scored_obj": o_info["ep_n_scored"],
        "max_grad_abs_diff": _max_grad_diff(p_grads, o_grads),
    }
    ok_parent = (abs(p_loss - o_loss) < 1e-5 and abs(p_info["ce_ntp"] - o_info["ce_ntp"]) < 1e-5 and
                 abs(p_info["ce_ep"] - o_info["ce_ep"]) < 1e-5 and
                 p_info["ep_n_scored"] == o_info["ep_n_scored"] and
                 checks["parent_equivalence_lam1"]["max_grad_abs_diff"] < 1e-5)

    # (b) lambda linearity
    lin = {}
    for arm in ("obj-ep-0.0", "obj-ep-0.01", "obj-ep-0.1"):
        lam = ARM_SPECS[arm]["lam_ep"]
        l, inf, _g = run(arm=arm)
        expected = inf["ce_ntp"] + lam * inf["ce_ep"]
        lin[arm] = {"loss": l, "expected": expected, "abs_diff": abs(l - expected),
                    "lam_ep": lam, "ok": abs(l - expected) < 1e-5}
    checks["lambda_linearity"] = {"arms": lin, "ok": all(v["ok"] for v in lin.values())}

    # (c) zero episode gradient at lambda_ep = 0
    l0, i0, g0 = run(arm="obj-ep-0.0")
    lp, ip, gp = run(custom=ntp_only_custom)
    checks["zero_episode_grad_at_lam0"] = {
        "loss_obj_ep_0.0": l0, "loss_pure_ntp": lp, "loss_abs_diff": abs(l0 - lp),
        "max_grad_abs_diff_vs_pure_ntp": _max_grad_diff(g0, gp),
        "ok": abs(l0 - lp) < 1e-5 and _max_grad_diff(g0, gp) < 1e-5,
    }

    # (d) positive lambda changes gradients (episode CE gradient actually flows)
    _l1, _i1, g1 = run(arm="obj-ep-0.1")
    diff_pos = _max_grad_diff(g1, g0)
    checks["episode_gradient_flows_lam0.1"] = {"max_grad_abs_diff_vs_lam0": diff_pos,
                                               "ok": diff_pos > 1e-7}

    # (e) obj-ntp-only exactly equals manual 16-window NTP CE
    lo, io, go = run(arm="obj-ntp-only")
    lm, im, gm = run(custom=ntp16_custom)
    checks["ntp_only_16w_equivalence"] = {
        "loss_obj": lo, "loss_manual": lm, "loss_abs_diff": abs(lo - lm),
        "ntp_targets": io.get("ntp_targets"), "episode_stream_tokens": io.get("episode_stream_tokens"),
        "grad_abs_diff": _max_grad_diff(go, gm),
        "ok": abs(lo - lm) < 1e-5 and io.get("ntp_targets") == 4096 and
              io.get("episode_stream_tokens") == 0 and _max_grad_diff(go, gm) < 1e-5,
    }
    checks["all_ok"] = bool(ok_parent and checks["lambda_linearity"]["ok"] and
                            checks["zero_episode_grad_at_lam0"]["ok"] and
                            checks["episode_gradient_flows_lam0.1"]["ok"] and
                            checks["ntp_only_16w_equivalence"]["ok"])
    del model
    return checks


def sanity_cmd(args=None):
    ART.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu")
    win = p8.load_windows()
    eps = p8.load_episodes()
    mm = np.memmap(p8.TRAIN_BIN, dtype=np.uint16, mode="r")
    steps_data = win["steps_data"][:8]
    out = {"schema": "plastic_8k_obj_sanity_v1", "created_utc": now_utc(), "card": CARD,
           "device": "cpu", "tiny": True, "steps": 8, "arms": {}}
    for arm in ARMS:
        p8.seed_all(SEED)
        model, cfg = build_model(seed=SEED, tiny=True, device=device)
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, betas=(p8.BETA1, p8.BETA2),
                                weight_decay=0.0)
        losses = []
        infos = []
        for s in range(8):
            opt.zero_grad(set_to_none=True)
            loss, info = obj_step_loss(model, mm, steps_data[s], eps, s, device, arm=arm)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(float(info["loss"]))
            infos.append(info)
            if not math.isfinite(losses[-1]):
                raise RuntimeError(f"non-finite loss in sanity {arm}")
        rec = {"arm": arm, "params_tiny": model.num_params(),
               "losses": [round(x, 5) for x in losses],
               "loss_start": round(losses[0], 5), "loss_end": round(losses[-1], 5),
               "loss_last3_mean": round(float(np.mean(losses[-3:])), 5),
               "decreased": bool(losses[-1] < losses[0]),
               "tail": {k: infos[-1].get(k) for k in ("ce_ntp", "ce_ep", "ep_n_scored",
                                                       "ep_tok_acc", "ep_span_acc", "ntp_targets")}}
        out["arms"][arm] = rec
        print(f"[p8-obj-sanity] {arm}: loss {rec['loss_start']} -> {rec['loss_end']} "
              f"(decreased={rec['decreased']})", flush=True)
        del model, opt
    out["objective_checks"] = objective_checks(mm, steps_data[0], eps, device)
    SANITY_PATH.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    bad = [a for a, r in out["arms"].items() if not r["decreased"]]
    if bad:
        raise RuntimeError(f"sanity loss did not decrease for {bad}")
    if not out["objective_checks"]["all_ok"]:
        raise RuntimeError(f"objective checks failed: {json.dumps(out['objective_checks'])[:500]}")
    print("[p8-obj-sanity] objective checks ok (parent equivalence @lam1, lambda linearity, "
          "zero episode grad @lam0, episode grad flow @lam0.1, ntp16 equivalence)", flush=True)
    return out


def smoke_cmd(args=None):
    device = p8.device_of(getattr(args, "device", None) if args else None)
    steps = int(getattr(args, "steps", 60) or 60)
    SMOKE_DIR.mkdir(parents=True, exist_ok=True)
    win = p8.load_windows()
    eps = p8.load_episodes()
    mm = np.memmap(p8.TRAIN_BIN, dtype=np.uint16, mode="r")
    res = {
        "schema": "plastic_8k_obj_smoke_v1", "created_utc": now_utc(), "card": CARD,
        "evidence_label": "SMOKE_ONLY_NOT_EVIDENCE",
        "device": str(device),
        "cuda_device": (torch.cuda.get_device_name(0) if device.type == "cuda" else None),
        "steps": steps, "tokens_per_step": TOKENS_PER_STEP,
        "tokens_total": int(steps * TOKENS_PER_STEP),
        "note": "short local smoke (NON-evidential): full-size p0 skeleton, constant lr 5e-4 "
                "(parent smoke convention), validates code path, finiteness, loss decrease, "
                "step time and peak VRAM for every objective arm; not a result",
        "arms": {},
    }
    for arm in ARMS:
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        p8.seed_all(SEED)
        model, cfg = build_model(seed=SEED, device=device)
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=p8.LR, betas=(p8.BETA1, p8.BETA2),
                                weight_decay=p8.WD)
        t0 = time.time()
        losses, ce_ntps, ce_eps, step_times = [], [], [], []
        peak_mb = 0.0
        last_info = {}
        for s in range(steps):
            ts = time.time()
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                                enabled=device.type == "cuda"):
                loss, info = obj_step_loss(model, mm, win["steps_data"][s], eps, s, device, arm=arm)
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), p8.GRAD_CLIP))
            opt.step()
            if device.type == "cuda":
                peak_mb = max(peak_mb, torch.cuda.max_memory_allocated() / 1e6)
            if not math.isfinite(float(info["loss"])):
                raise RuntimeError(f"non-finite loss in smoke {arm} step {s}")
            losses.append(float(info["loss"]))
            ce_ntps.append(float(info["ce_ntp"]))
            if info.get("ce_ep") is not None:
                ce_eps.append(float(info["ce_ep"]))
            step_times.append(time.time() - ts)
            last_info = info
        elapsed = time.time() - t0
        first3 = float(np.mean(losses[:3])); last5 = float(np.mean(losses[-5:]))
        rec = {
            "arm": arm, "objective": objective_cfg(arm), "params": model.num_params(),
            "steps": steps, "tokens": int(steps * TOKENS_PER_STEP),
            "losses": [round(x, 5) for x in losses],
            "loss_start": round(losses[0], 5), "loss_end": round(losses[-1], 5),
            "loss_first3_mean": round(first3, 5), "loss_last5_mean": round(last5, 5),
            "loss_decreased": bool(last5 < first3),
            "ce_ntp_start": round(ce_ntps[0], 5), "ce_ntp_end": round(ce_ntps[-1], 5),
            "ce_ep_start": round(ce_eps[0], 5) if ce_eps else None,
            "ce_ep_end": round(ce_eps[-1], 5) if ce_eps else None,
            "ep_tok_acc_end": last_info.get("ep_tok_acc"),
            "ep_span_acc_end": last_info.get("ep_span_acc"),
            "ntp_targets_last": last_info.get("ntp_targets"),
            "episode_stream_tokens_last": last_info.get("episode_stream_tokens"),
            "step_seconds": [round(x, 4) for x in step_times],
            "step_seconds_mean": round(float(np.mean(step_times)), 4),
            "step_seconds_median": round(float(np.median(step_times)), 4),
            "elapsed_s": round(elapsed, 2),
            "tok_per_s": round(steps * TOKENS_PER_STEP / max(elapsed, 1e-9), 1),
            "peak_vram_mb": round(peak_mb, 1) if device.type == "cuda" else None,
            "device": str(device), "from_scratch": True,
        }
        res["arms"][arm] = rec
        (SMOKE_DIR / f"smoke_{arm}.json").write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")
        print(f"[p8-obj-smoke] {arm}: loss {rec['loss_start']} -> {rec['loss_end']} "
              f"(last5 {rec['loss_last5_mean']} < first3 {rec['loss_first3_mean']} = "
              f"{rec['loss_decreased']}) step {rec['step_seconds_median']}s "
              f"peak {rec['peak_vram_mb']}MB ({rec['elapsed_s']}s)", flush=True)
        del model, opt
        if device.type == "cuda":
            torch.cuda.empty_cache()
    SMOKE_JSON.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    SMOKE_MD.write_text(render_smoke_md(res), encoding="utf-8")
    print(f"[p8-obj-smoke] wrote {SMOKE_JSON.name} + {SMOKE_MD.name}", flush=True)
    return res


def render_smoke_md(res):
    L = []
    A = L.append
    A(f"# 6L/8k objective repair — local short smoke (card `{res['card']}`)")
    A("")
    A(f"_created {res['created_utc']} · **{res['evidence_label']}** · device `{res['device']}`"
      f" ({res.get('cuda_device')}) · {res['steps']} steps × {res['tokens_per_step']} tokens = "
      f"{res['tokens_total']:,} tokens/arm · constant lr 5e-4 (parent smoke convention)_")
    A("")
    A("Short local smoke only — **not a result**: verifies the full-size p0 code path, finiteness, "
      "loss decrease, step time and peak VRAM for the four pre-registered objective arms. The "
      "pre-registered 280M-token arms run on a rented RTX 4090 via `rental_obj_run.sh`.")
    A("")
    A("| arm | objective | loss start | loss end | first3 mean | last5 mean | decreased | "
      "step s (median) | tok/s | peak VRAM MB |")
    A("|---|---|---|---|---|---|---|---|---|---|")
    for arm, r in res["arms"].items():
        A(f"| {arm} | λ_ep={r['objective']['lam_ep']} · mix {r['objective']['mix']} | "
          f"{r['loss_start']:.4f} | {r['loss_end']:.4f} | {r['loss_first3_mean']:.4f} | "
          f"{r['loss_last5_mean']:.4f} | {r['loss_decreased']} | {r['step_seconds_median']:.3f} | "
          f"{r['tok_per_s']:.0f} | {r['peak_vram_mb'] if r['peak_vram_mb'] is not None else 'n/a'} |")
    A("")
    A("Objective mechanics (parent equivalence at λ=1, λ linearity, zero episode gradient at "
      "λ=0, episode gradient flow at λ=0.1, obj-ntp-only 16-window equivalence) are asserted by "
      "the CPU `sanity` command and `tests/test_plastic_8k_obj.py`.")
    return "\n".join(L) + "\n"


# ====================================================================== trainer
def _val_json_path(arm):
    return FULL_DIR / "val" / f"val_{arm}.json"


def _eval_json_path(arm):
    return FULL_DIR / "evals" / f"eval_{arm}.json"


def _probe_eval_path(arm):
    return FULL_DIR / "probes" / f"probe_{arm}.json"


def train_cmd(args):
    arm = args.arm
    if arm not in ARM_SPECS:
        raise ValueError(arm)
    budget = getattr(args, "budget", "full") or "full"
    if budget not in BUDGETS:
        raise ValueError(f"unknown budget {budget}")
    target_steps = int(args.max_steps) if args.max_steps else int(BUDGETS[budget]["steps"])
    out_dir = Path(args.out_dir) if args.out_dir else (FULL_DIR / arm)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = p8.device_of(args.device)
    p8.seed_all(SEED)
    win = p8.load_windows()
    eps = p8.load_episodes()
    mm = np.memmap(p8.TRAIN_BIN, dtype=np.uint16, mode="r")
    model, cfg = build_model(seed=SEED, tiny=bool(args.tiny), device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=p8.LR, betas=(p8.BETA1, p8.BETA2),
                            weight_decay=p8.WD)
    obj = objective_cfg(arm)
    prereg = bool(target_steps == STEPS)
    state = {
        "arm": arm, "objective": obj, "budget": budget, "step": 0,
        "target_steps": target_steps, "full_steps": STEPS, "preregistered": prereg,
        "completed": False, "history": [], "train_seconds": 0.0, "tokens_seen": 0,
        "tokens_per_step": TOKENS_PER_STEP, "seed": SEED,
        "n_params": model.num_params(), "n_added_params": model.n_added_params(),
        "from_scratch": True, "peak_vram_mb": 0.0,
        "init": "random (seed_all(SEED) before PlasticLM construction via parent build_model p0)",
    }
    ckpt_path = out_dir / "ckpt.pt"
    log_path = out_dir / "train_log.jsonl"
    if args.resume and ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if ck["state"].get("arm") != arm or ck["state"].get("objective") != obj:
            raise RuntimeError("checkpoint objective/arm mismatch on resume")
        model.load_state_dict(ck["model"])
        if ck.get("opt") is not None:
            opt.load_state_dict(ck["opt"])
        state = ck["state"]
        state["history"] = state.get("history", [])
        print(f"[p8-obj-train] resumed {arm} step={state['step']}/{state['target_steps']}", flush=True)
    if model.head.weight.data_ptr() != model.tok_emb.weight.data_ptr():
        raise RuntimeError("tied weights broken after load_state_dict")
    (out_dir / "run_meta.json").write_text(json.dumps({
        "arm": arm, "objective": obj, "config": cfg, "params": model.num_params(),
        "added_params": model.n_added_params(), "seed": SEED, "steps": target_steps,
        "full_steps": STEPS, "preregistered": prereg, "tokens_per_step": TOKENS_PER_STEP,
        "ntp_targets_per_step": obj["ntp_targets_per_step"],
        "episode_stream_tokens_per_step": obj["episode_stream_tokens_per_step"],
        "tokens_total": target_steps * TOKENS_PER_STEP, "lr": p8.LR, "lr_min": p8.LR_MIN,
        "warmup": p8.WARMUP, "wd": p8.WD, "lam_ep": obj["lam_ep"], "mix": obj["mix"],
        "loss_formula": obj["loss_formula"], "from_scratch": True, "device": str(device),
        "started": now_utc(),
        "train_bin_sha256": FROZEN["train_bin_sha256"], "windows_sha256": FROZEN["windows_sha256"],
        "episodes_sha256": FROZEN["episodes_sha256"],
        "dev_tasks_sha256": FROZEN["dev_tasks_sha256"],
    }, indent=1) + "\n", encoding="utf-8")
    print(f"[p8-obj-train] arm={arm} mix={obj['mix']} lam_ep={obj['lam_ep']} "
          f"params={model.num_params()} steps={target_steps} tokens/step={TOKENS_PER_STEP} "
          f"(ntp {obj['ntp_targets_per_step']} + ep-stream {obj['episode_stream_tokens_per_step']}) "
          f"device={device} max_seconds={args.max_seconds} tiny={bool(args.tiny)}", flush=True)
    val_mm = np.memmap(p8.VAL_BIN, dtype=np.uint16, mode="r")
    val_starts = p8.val_starts_grid(len(val_mm))
    steps_data = win["steps_data"]
    t0 = time.time()
    run_t0 = t0
    log_every = int(args.log_every)
    val_every = int(args.val_every)
    while state["step"] < state["target_steps"]:
        if args.max_seconds and (time.time() - run_t0) >= float(args.max_seconds):
            break
        s = int(state["step"])
        lr = p8.lr_at_step(s) if not args.tiny else p8.LR
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            loss, info = obj_step_loss(model, mm, steps_data[s % len(steps_data)], eps, s, device, arm=arm)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), p8.GRAD_CLIP)
        opt.step()
        state["step"] = s + 1
        state["tokens_seen"] = int(state["step"]) * TOKENS_PER_STEP
        if device.type == "cuda":
            state["peak_vram_mb"] = round(max(float(state.get("peak_vram_mb", 0.0)),
                                              torch.cuda.max_memory_allocated() / 1e6), 1)
        if not math.isfinite(float(info["loss"])):
            (out_dir / "train.json").write_text(json.dumps({**state, "diverged_at": state["step"]}),
                                                encoding="utf-8")
            raise RuntimeError(f"non-finite loss at step {state['step']}")
        if state["step"] % log_every == 0 or state["step"] == 1 or state["step"] == state["target_steps"]:
            rec = {"step": state["step"], "lr": round(lr, 7),
                   "elapsed_s": round(time.time() - t0, 1),
                   "tok_per_s": round(state["tokens_seen"] / max(time.time() - run_t0, 1e-6), 1),
                   **{k: v for k, v in info.items()}}
            state["history"].append(rec)
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            ep_s = (f" ep={info['ce_ep']:.4f} ep_acc={info['ep_tok_acc']} ep_span={info['ep_span_acc']}"
                    if info.get("ce_ep") is not None else "")
            print(f"[p8-obj-train] {arm} step={state['step']}/{state['target_steps']} "
                  f"loss={info['loss']:.4f} ntp={info['ce_ntp']:.4f}{ep_s} "
                  f"({rec['elapsed_s']}s)", flush=True)
        if val_every > 0 and state["step"] % val_every == 0 and state["step"] < state["target_steps"]:
            ev = p8.eval_val_nll(model, val_mm, val_starts, device)
            rec = {"type": "val", "step": state["step"], **ev,
                   "elapsed_s": round(time.time() - t0, 1)}
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"[p8-obj-val] {arm} step={state['step']} val_nll={ev['val_nll']:.4f} "
                  f"top1={ev['val_top1']:.4f}", flush=True)
        if state["step"] % CKPT_EVERY == 0 and state["step"] < state["target_steps"]:
            state["train_seconds"] = float(state.get("train_seconds", 0.0)) + (time.time() - t0)
            p8.save_ckpt(ckpt_path, model, opt, state)
            t0 = time.time()
            print(f"[p8-obj-train] saved resume checkpoint at step {state['step']}", flush=True)
    if state["step"] >= state["target_steps"]:
        state["completed"] = True
    state["train_seconds"] = float(state.get("train_seconds", 0.0)) + (time.time() - t0)
    final_state = state if not state["completed"] else {**state, "opt_saved": False}
    p8.save_ckpt(ckpt_path, model, opt, final_state)
    out = {
        "created_utc": now_utc(), "arm": arm, "objective": obj, "config": cfg,
        "completed": bool(state["completed"]), "preregistered": bool(prereg),
        "step": int(state["step"]), "target_steps": int(state["target_steps"]),
        "full_steps": STEPS, "tokens_seen": int(state["tokens_seen"]),
        "tokens_target": int(state["target_steps"]) * TOKENS_PER_STEP,
        "tokens_per_step": TOKENS_PER_STEP,
        "train_seconds": round(float(state["train_seconds"]), 2),
        "tok_per_s": round(float(state["tokens_seen"]) / max(float(state["train_seconds"]), 1e-9), 1),
        "peak_vram_mb": state.get("peak_vram_mb"),
        "n_params": model.num_params(), "n_added_params": model.n_added_params(),
        "seed": SEED, "lr": p8.LR, "lr_min": p8.LR_MIN, "warmup": p8.WARMUP,
        "lam_ep": obj["lam_ep"], "mix": obj["mix"], "from_scratch": True,
        "history": state["history"], "ckpt_sha256": sha_or_none(ckpt_path),
        "train_bin_sha256": FROZEN["train_bin_sha256"],
        "windows_sha256": FROZEN["windows_sha256"],
        "episodes_sha256": FROZEN["episodes_sha256"],
        "dev_tasks_sha256": FROZEN["dev_tasks_sha256"],
    }
    (out_dir / "train.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(f"[p8-obj-train] {arm} step={state['step']}/{state['target_steps']} "
          f"completed={out['completed']} tok/s={out['tok_per_s']} wrote {out_dir / 'train.json'}",
          flush=True)
    del model, opt
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


def _load_full_ckpt(ckpt_path):
    if not Path(ckpt_path).exists():
        raise FileNotFoundError(f"missing checkpoint {ckpt_path}")
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    st = ck["state"]
    if not st.get("completed", False):
        raise RuntimeError(f"training not completed at step {st.get('step')}")
    if int(st.get("target_steps", -1)) != STEPS or int(st.get("step", -1)) != STEPS:
        raise RuntimeError(f"checkpoint is not a full {STEPS}-step run "
                           f"(step {st.get('step')} / target {st.get('target_steps')})")
    model = p8.PlasticLM(ck["config"])
    model.load_state_dict(ck["model"])
    if model.head.weight.data_ptr() != model.tok_emb.weight.data_ptr():
        raise RuntimeError("tied weights broken after load_state_dict")
    return ck, model


def val_cmd(args):
    arm = args.arm
    if arm not in ARM_SPECS:
        raise ValueError(arm)
    VAL_DIR = FULL_DIR / "val"
    VAL_DIR.mkdir(parents=True, exist_ok=True)
    out_path = VAL_DIR / f"val_{arm}.json"
    if out_path.exists() and not args.force:
        print(f"[p8-obj-val] exists, skipping {out_path}", flush=True)
        return _read_json(out_path)
    ckpt_path = FULL_DIR / arm / "ckpt.pt"
    ck, model = _load_full_ckpt(ckpt_path)
    device = p8.device_of(args.device)
    model = model.to(device).eval()
    val_mm = np.memmap(p8.VAL_BIN, dtype=np.uint16, mode="r")
    starts = p8.val_starts_grid(len(val_mm))
    t0 = time.time()
    ev = p8.eval_val_nll(model, val_mm, starts, device)
    bpt = float(_read_json(p8.CORPUS_META).get("bytes_per_token", 3.705))
    out = {
        "schema": "plastic_8k_obj_val_v1", "created_utc": now_utc(), "arm": arm,
        "objective": objective_cfg(arm), "step": int(ck["state"].get("step", -1)),
        "checkpoint_sha256": sha_or_none(ckpt_path),
        "val_nll": round(ev["val_nll"], 6), "val_top1": round(ev["val_top1"], 5),
        "val_bpb": round(ev["val_nll"] / math.log(2) / bpt, 5), "n_tokens": ev["n_tokens"],
        "val_eval_batches": p8.VAL_EVAL_BATCHES, "val_batch": p8.VAL_BATCH, "val_ctx": CTX,
        "bytes_per_token": bpt, "val_bin_sha256": FROZEN["val_bin_sha256"],
        "dev_tasks_sha256": FROZEN["dev_tasks_sha256"],
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(f"[p8-obj-val] {arm} val_nll={out['val_nll']:.5f} bpb={out['val_bpb']:.4f} "
          f"({out['elapsed_s']}s)", flush=True)
    return out


def eval_cmd(args):
    arm = args.arm
    if arm not in ARM_SPECS:
        raise ValueError(arm)
    EVALS_DIR = FULL_DIR / "evals"
    EVALS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = EVALS_DIR / f"eval_{arm}.json"
    if out_path.exists() and not args.force:
        print(f"[p8-obj-eval] exists, skipping {out_path}", flush=True)
        return _read_json(out_path)
    ckpt_path = FULL_DIR / arm / "ckpt.pt"
    ck, model = _load_full_ckpt(ckpt_path)
    device = p8.device_of(args.device)
    model = model.to(device).eval()
    tasks, meta, by_fam, tsha = p8.load_dev_tasks()
    if tsha != FROZEN["dev_tasks_sha256"]:
        raise RuntimeError("frozen 8k dev ruler sha changed")
    scorer = p8.StreamScorer(model, device, plug=None, use_amp=not bool(args.no_amp))
    t0 = time.time()
    fams = {}
    for fam in p8.FAMILIES:
        fams[fam] = p8.eval_family(scorer, by_fam[fam], fam)
        print(f"[p8-obj-eval] {arm} {fam}: {fams[fam]['summary']} ({fams[fam]['elapsed_s']}s)",
              flush=True)
    out = {
        "schema": "plastic_8k_obj_eval_v1", "created_utc": now_utc(), "arm": arm,
        "objective": objective_cfg(arm), "plug": None,
        "config": ck["config"], "params": model.num_params(),
        "added_params": model.n_added_params(),
        "checkpoint": str(ckpt_path.relative_to(ROOT)).replace("\\", "/")
        if ckpt_path.is_relative_to(ROOT) else str(ckpt_path),
        "checkpoint_sha256": sha_or_none(ckpt_path),
        "train_step": int(ck["state"].get("step", -1)),
        "tasks_sha256": tsha, "dev_meta_schema": meta["schema"],
        "families": fams, "elapsed_s": round(time.time() - t0, 1),
        "device": str(device), "amp": not bool(args.no_amp) and device.type == "cuda",
    }
    out_path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(f"[p8-obj-eval] wrote {out_path} ({out['elapsed_s']}s)", flush=True)
    return out


def probe_eval_cmd(args):
    arm = args.arm
    if arm not in ARM_SPECS:
        raise ValueError(arm)
    PROBES_DIR = FULL_DIR / "probes"
    PROBES_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PROBES_DIR / f"probe_{arm}.json"
    if out_path.exists() and not args.force:
        print(f"[p8-obj-probe-eval] exists, skipping {out_path}", flush=True)
        return _read_json(out_path)
    ckpt_path = FULL_DIR / arm / "ckpt.pt"
    ck, model = _load_full_ckpt(ckpt_path)
    device = p8.device_of(args.device)
    model = model.to(device).eval()
    probe = load_probe()
    mm = np.memmap(p8.TRAIN_BIN, dtype=np.uint16, mode="r")
    t0 = time.time()
    res = eval_episode_probe(model, mm, probe, device, batch=32,
                             use_amp=not bool(args.no_amp))
    res.update({"arm": arm, "objective": objective_cfg(arm),
                "checkpoint_sha256": sha_or_none(ckpt_path),
                "train_step": int(ck["state"].get("step", -1)),
                "probe_sha256": sha_or_none(PROBE_PATH),
                "probe_meta_schema": probe["meta"].get("schema"),
                "elapsed_s": round(time.time() - t0, 1), "device": str(device)})
    out_path.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    print(f"[p8-obj-probe-eval] {arm} overall={res['overall']} long={res['long']} "
          f"short={res['short']} ({res['elapsed_s']}s)", flush=True)
    return res


# ====================================================================== summarize
def band_for_bpb(bpb):
    if bpb <= FULL_RECOVERY_MAX_BPB:
        return "FULL_RECOVERY"
    if bpb <= PARTIAL_RECOVERY_MAX_BPB:
        return "PARTIAL_RECOVERY"
    return "NO_RECOVERY"


def classify_episode_learning(probe_short_span_exact):
    if probe_short_span_exact >= EP_LEARNED_MIN_SHORT_SPAN_EXACT:
        return "EPISODES_LEARNED"
    if probe_short_span_exact >= EP_PARTIAL_MIN_SHORT_SPAN_EXACT:
        return "EPISODES_PARTIAL"
    return "EPISODES_KILLED"


def _read_train_log(path):
    recs = []
    p = Path(path)
    if not p.exists():
        return recs
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        recs.append(r)
    return recs


def _log_tail(log_recs, n=5):
    steps = [r for r in log_recs if r.get("type") != "val"]
    tail = steps[-n:]
    keys = ("loss", "ce_ntp", "ce_ep", "ce_long", "ce_short", "ep_tok_acc", "ep_span_acc")
    out = {"n_log_entries": len(steps), "tail_n": len(tail), "tail_steps": [r.get("step") for r in tail]}
    for k in keys:
        vals = [float(r[k]) for r in tail if r.get(k) is not None]
        out[k] = round(float(np.mean(vals)), 6) if vals else None
    return out


def _log_trajectory(log_recs):
    steps = [r for r in log_recs if r.get("type") != "val"]
    if not steps:
        return []
    traj = []
    for frac in (0.05, 0.25, 0.5, 0.75, 1.0):
        target = max(1, int(round(STEPS * frac)))
        rec = min(steps, key=lambda r: abs(int(r.get("step", 0)) - target))
        traj.append({"frac": frac, "step": rec.get("step"),
                     **{k: rec.get(k) for k in ("loss", "ce_ntp", "ce_ep", "ce_long", "ce_short",
                                                "ep_tok_acc", "ep_span_acc")}})
    return traj


def summarize_cmd(args=None):
    budget = getattr(args, "budget", None) or DEFAULT_BUDGET
    if budget not in BUDGETS:
        raise ValueError(f"unknown budget {budget} (only full is a pre-registered result)")
    skip_ref = bool(getattr(args, "skip_ref_verify", False))
    t0 = time.time()
    if not skip_ref:
        refs_check(write=False)
    meta = _read_json(p8.DEV_META)
    bpt = float(meta.get("bytes_per_token", 3.705))
    parent_eval = _read_json(PARENT_EVAL)
    parent_val = _read_json(PARENT_VAL)
    parent_results = _read_json(PARENT_RESULTS) if PARENT_RESULTS.exists() else None

    arms_out, evs, vals, probes, trains, logs = {}, {}, {}, {}, {}, {}
    for arm in ARMS:
        ep, vp, pp = _eval_json_path(arm), _val_json_path(arm), _probe_eval_path(arm)
        for p in (ep, vp, pp, FULL_DIR / arm / "train.json"):
            if not p.exists():
                raise FileNotFoundError(f"missing {p}")
        ev = _read_json(ep); val = _read_json(vp); pr = _read_json(pp)
        tr = _read_json(FULL_DIR / arm / "train.json")
        log = _read_train_log(FULL_DIR / arm / "train_log.jsonl")
        if ev["arm"] != arm or val["arm"] != arm or pr["arm"] != arm or tr["arm"] != arm:
            raise RuntimeError(f"arm mismatch in artifacts for {arm}")
        if not (ev.get("objective") == val.get("objective") == pr.get("objective") ==
                tr.get("objective") == objective_cfg(arm)):
            raise RuntimeError(f"{arm} objective config mismatch across artifacts")
        if ev["tasks_sha256"] != FROZEN["dev_tasks_sha256"]:
            raise RuntimeError(f"{arm} eval tasks sha mismatch")
        if val["val_bin_sha256"] != FROZEN["val_bin_sha256"]:
            raise RuntimeError(f"{arm} val bin sha mismatch")
        if not tr.get("completed") or int(tr.get("step", -1)) != STEPS or \
                int(tr.get("tokens_seen", -1)) != TOKENS_TOTAL or not tr.get("preregistered"):
            raise RuntimeError(f"{arm} train.json is not a completed pre-registered 280M run")
        if tr.get("objective") != objective_cfg(arm):
            raise RuntimeError(f"{arm} train objective config mismatch")
        if not (ev["checkpoint_sha256"] == val["checkpoint_sha256"] ==
                pr["checkpoint_sha256"] == tr["ckpt_sha256"]):
            raise RuntimeError(f"{arm} checkpoint sha mismatch across artifacts")
        evs[arm], vals[arm], probes[arm], trains[arm], logs[arm] = ev, val, pr, tr, log

    # ---- parent reference read-only block
    parent_ev = parent_eval["families"]
    parent_summaries = {fam: parent_ev[fam]["summary"] for fam in p8.FAMILIES}
    parent_block = {
        "arm": "p0", "lam_ep": PARENT_REF_LAM, "read_only": True,
        "source": "archived parent pilot (card t_b68d52d0) eval_p0.json + val_p0.json",
        "eval_sha256": sha_or_none(PARENT_EVAL), "val_sha256": sha_or_none(PARENT_VAL),
        "params": parent_eval.get("params"), "train_step": parent_eval.get("train_step"),
        "checkpoint_sha256": parent_eval.get("checkpoint_sha256"),
        "val": {"val_nll": parent_val.get("val_nll"), "val_bpb": parent_val.get("val_bpb"),
                "val_top1": parent_val.get("val_top1"), "n_tokens": parent_val.get("n_tokens")},
        "summaries": parent_summaries,
        "ppl": "50/50 mix (2,048 NTP + 2,048 episode-stream tokens/step); loss = CE_ntp + 1.0 * CE_ep",
    }
    if parent_results is not None:
        parent_block["parent_verdict"] = parent_results.get("bars", {}).get("verdict")

    # ---- per-arm blocks
    for arm in ARMS:
        ev, val, pr, tr, log = evs[arm], vals[arm], probes[arm], trains[arm], logs[arm]
        arms_out[arm] = {
            "objective": objective_cfg(arm),
            "params": tr["n_params"], "added_params": tr["n_added_params"],
            "checkpoint_sha256": tr["ckpt_sha256"],
            "train": {"completed": tr["completed"], "step": tr["step"],
                      "tokens_seen": tr["tokens_seen"], "tokens_per_step": tr["tokens_per_step"],
                      "train_seconds": tr["train_seconds"], "tok_per_s": tr["tok_per_s"],
                      "peak_vram_mb": tr.get("peak_vram_mb"),
                      "step_seconds_per_step": round(tr["train_seconds"] / max(tr["step"], 1), 5),
                      "log_tail": _log_tail(log)},
            "val": {"val_nll": val["val_nll"], "val_bpb": val["val_bpb"],
                    "val_top1": val["val_top1"], "n_tokens": val["n_tokens"],
                    "val_nll_diff_vs_parent": round(val["val_nll"] - parent_block["val"]["val_nll"], 6),
                    "val_bpb_diff_vs_parent": round(val["val_bpb"] - parent_block["val"]["val_bpb"], 5)},
            "summaries": {fam: ev["families"][fam]["summary"] for fam in p8.FAMILIES},
            "episode_probe": {k: pr[k] for k in ("overall", "long", "short", "unigram")},
            "train_trajectory": _log_trajectory(log),
            "eval_elapsed_s": ev.get("elapsed_s"), "probe_elapsed_s": pr.get("elapsed_s"),
        }

    # ---- (a) language health: lm_block BPB + val NLL/BPB, bands, paired diffs vs parent p0
    lh = {}
    for arm in ARMS:
        s = arms_out[arm]["summaries"]
        bpb = float(s["lm_block"]["bpb"])
        vbpb = float(arms_out[arm]["val"]["val_bpb"])
        fa = evs[arm]["families"]["lm_block"]["rows"]
        fp = parent_eval["families"]["lm_block"]["rows"]
        ct = p8.cont_pair_test(fa, fp, field="bpb", n_boot=4000, seed=1234)
        ma = {r["id"]: r for r in fa}; mp = {r["id"]: r for r in fp}
        ids = sorted(i for i in ma if i in mp)
        nt = sum(ma[i]["n_tokens"] for i in ids)
        pooled = sum(ma[i]["nll"] - mp[i]["nll"] for i in ids) / max(nt, 1)
        pooled_bpb = pooled / math.log(2) / bpt
        ci = ct["cluster_bootstrap_ci"] if ct.get("n") else [None, None]
        improved = bool(ct.get("n") and ct["mean_diff"] < 0 and ci[1] < 0)
        band = band_for_bpb(bpb)
        lh[arm] = {
            "lm_block_bpb": bpb, "lm_block_top1": s["lm_block"]["top1"],
            "lm_block_mean_nll_per_token": s["lm_block"]["mean_nll_per_token"],
            "val_nll": arms_out[arm]["val"]["val_nll"],
            "val_bpb": vbpb, "val_top1": arms_out[arm]["val"]["val_top1"],
            "band": band, "val_band": band_for_bpb(vbpb),
            "gap_to_target_range": {"vs_1_45": round(bpb - RECOVERY_TARGET_RANGE[1], 5),
                                    "vs_1_39": round(bpb - RECOVERY_TARGET_RANGE[0], 5)},
            "gap_val_bpb_to_rental_8k": round(vbpb - RENTAL_8K["val_bpb"], 5),
            "lm_block_vs_parent": {
                "bpb_diff_mean_block": ct.get("mean_diff"),
                "ci_block_bootstrap": ct.get("cluster_bootstrap_ci"),
                "ci_task_bootstrap": ct.get("task_bootstrap_ci"),
                "bpb_diff_pooled": round(pooled_bpb, 6),
                "n_blocks": ct.get("n"), "per_book": ct.get("per_book"),
                "improved_ci_excl_zero": improved,
                "harm": bool(ct.get("n") and ci[0] > 0),
            },
            "language_recovered": bool(band in ("FULL_RECOVERY", "PARTIAL_RECOVERY") and improved),
        }
    lh["parent_p0_read_only"] = {
        "lm_block_bpb": parent_summaries["lm_block"]["bpb"],
        "lm_block_top1": parent_summaries["lm_block"]["top1"],
        "val_nll": parent_block["val"]["val_nll"], "val_bpb": parent_block["val"]["val_bpb"],
        "val_top1": parent_block["val"]["val_top1"],
        "band": band_for_bpb(parent_summaries["lm_block"]["bpb"]),
        "target_range": list(RECOVERY_TARGET_RANGE),
        "rental_8k_reference": {k: RENTAL_8K[k] for k in ("val_bpb", "val_nll", "steps",
                                                           "tokens_per_step", "tokens_total")},
    }

    # ---- (b) frozen 8k ruler families vs parent p0 (Holm m=4 per family across arms)
    ruler = {}
    for fam in ("cloze_open", "cloze_mc", "recall_far", "recall_near"):
        fam_rec = {}
        for arm in ARMS:
            fa = evs[arm]["families"][fam]["rows"]
            fp = parent_eval["families"][fam]["rows"]
            pt = sc.paired_primary_test(fa, fp, field="correct", cluster_key="book",
                                        n_boot=4000, seed=1234)
            nt = p8.cont_pair_test(fa, fp, field="nll_per_token", n_boot=4000, seed=1234)
            fam_rec[arm] = {"vs_parent_p0": {"top1": pt, "nll": nt}}
        ps = [fam_rec[a]["vs_parent_p0"]["top1"]["mcnemar_exact_p"] for a in ARMS]
        adj = sc.holm(ps)
        for arm, pa in zip(ARMS, adj):
            rec = fam_rec[arm]["vs_parent_p0"]
            pt = rec["top1"]
            ci_cl = pt["cluster_bootstrap_pooled_ci_pp"]
            ci_task = pt["task_bootstrap_ci_pp"]
            improving = pt["diff_pp"] > 0
            ci_cl_excl = (ci_cl[0] > 0) if improving else (ci_cl[1] < 0)
            ci_task_excl = (ci_task[0] > 0) if improving else (ci_task[1] < 0)
            rec["holm_adjusted_p"] = round(float(pa), 6)
            rec["ci_cluster_excludes_zero"] = bool(ci_cl_excl)
            rec["ci_task_excludes_zero"] = bool(ci_task_excl)
            rec["harm"] = bool((not improving) and ci_cl_excl and pa < 0.05)
            rec["gain_ci_excl_zero"] = bool(improving and ci_cl_excl and pa < 0.05)
            rec["cleared_gain"] = bool(improving and ci_cl_excl and ci_task_excl and pa < 0.05)
            rec["direction"] = "gain" if improving else ("loss" if pt["diff_pp"] < 0 else "tie")
        pp0 = float(parent_summaries[fam].get("acc", 0.0))
        n_fam = int(parent_summaries[fam]["n"])
        ruler[fam] = {"arms": fam_rec, "holm_m": len(ARMS), "parent_acc": pp0, "n": n_fam,
                      "mde_at_parent_rate_pp": sc.mde_pp(pp0, n_fam),
                      "endpoint": f"{fam} span-exact/MC top-1 vs read-only parent p0 "
                                  f"(paired book-cluster + task bootstrap CIs, exact McNemar, "
                                  f"Holm m={len(ARMS)} per family)"}

    # ---- (c) episode learning diagnostics
    epi = {}
    for arm in ARMS:
        pr = probes[arm]
        short = pr["short"]; lng = pr["long"]; ov = pr["overall"]
        ep_class = classify_episode_learning(short["span_exact"])
        long_class = ("LONG_RANGE_LEARNED" if (lng["span_exact"] >= EP_LEARNED_MIN_SHORT_SPAN_EXACT
                                              or lng["ce_per_token"] <= LONG_RANGE_LOOSE_CE)
                      else "LONG_RANGE_NOT_LEARNED")
        epi[arm] = {
            "probe_overall": ov, "probe_long": lng, "probe_short": short,
            "probe_unigram_reference": pr["unigram"],
            "train_log_tail": arms_out[arm]["train"]["log_tail"],
            "train_trajectory": arms_out[arm]["train_trajectory"],
            "episode_learning": ep_class, "episode_learning_preserved": ep_class == "EPISODES_LEARNED",
            "long_range_state_use": long_class,
        }
    p1_ctx = None
    if PARENT_P1_TRAIN.exists():
        try:
            t1 = _read_json(PARENT_P1_TRAIN)
            h = t1.get("history", [])
            if h:
                last = h[-1]
                p1_ctx = {"arm": "p1", "lam_ep": 1.0, "read_only_context_only": True,
                          "note": "archived parent p1 (plastic pathway) training log tail; "
                                  "context only (parent p0 log/checkpoint was not archived)",
                          "final_step": last.get("step"),
                          "ce_ntp": last.get("ce_ntp"), "ce_ep": last.get("ce_ep"),
                          "ce_long": last.get("ce_long"), "ce_short": last.get("ce_short"),
                          "ep_n_scored": last.get("ep_n_scored")}
        except Exception:
            p1_ctx = None

    # ---- (d) efficiency + verdict / decision rule
    eff = {}
    for arm in ARMS:
        tr = arms_out[arm]["train"]
        eff[arm] = {"params": arms_out[arm]["params"],
                    "tokens_per_step": TOKENS_PER_STEP, "steps": STEPS,
                    "ntp_targets_per_step": arms_out[arm]["objective"]["ntp_targets_per_step"],
                    "episode_stream_tokens_per_step": arms_out[arm]["objective"]["episode_stream_tokens_per_step"],
                    "train_seconds": tr["train_seconds"], "tok_per_s": tr["tok_per_s"],
                    "step_seconds_per_step": tr["step_seconds_per_step"],
                    "peak_vram_mb": tr["peak_vram_mb"]}

    readings = {}
    for arm in ARMS:
        readings[arm] = {
            "language_band": lh[arm]["band"], "val_band": lh[arm]["val_band"],
            "language_recovered": lh[arm]["language_recovered"],
            "episode_learning": epi[arm]["episode_learning"],
            "episode_learning_preserved": epi[arm]["episode_learning_preserved"],
        }
    ntp_band = lh["obj-ntp-only"]["band"]
    recovered = [a for a in ARMS if readings[a]["language_recovered"]]
    recovered_learned = [a for a in recovered if readings[a]["episode_learning_preserved"]]
    if ntp_band == "NO_RECOVERY":
        reading = "NTP_ONLY_ALSO_NOT_RECOVERED_INVESTIGATE_IMPL_LR_BATCH"
        adoption_candidate = None
        note = ("obj-ntp-only is NO_RECOVERY (~2.09 like parent): the BPB gap cannot be "
                "attributed to episodes; investigate implementation / lr / batch before "
                "blaming the episode objective.")
    elif recovered_learned:
        reading = "OBJECTIVE_REPAIRED_ADOPT_CANDIDATE"
        adoption_candidate = None
        for a in PRIMARY_ADOPT_ORDER:
            if a in recovered_learned:
                adoption_candidate = a
                break
        note = (f"language health recovered and episode learning preserved for "
                f"{recovered_learned}; pre-registered adoption candidate "
                f"{adoption_candidate} (highest lambda_ep first in fixed order "
                f"{list(PRIMARY_ADOPT_ORDER)}; see lm_block BPB column for the trade-off).")
    elif recovered:
        reading = "LANGUAGE_RECOVERY_KILLS_EPISODE_LEARNING_TRADEOFF"
        adoption_candidate = None
        note = ("language health recovered but no recovered arm preserves episode learning "
                "(short-range probe span-exact < 25%); record the trade-off and propose a better "
                "normalization (sum-CE/token-count rather than per-episode mean).")
    else:
        reading = "NULL_NO_LANGUAGE_RECOVERY"
        adoption_candidate = None
        note = "no objective arm recovered language health vs parent p0; report honestly."

    res = {
        "schema": "plastic_8k_obj_results_v1", "created_utc": now_utc(), "card": CARD,
        "protocol": PROTOCOL, "budget": budget, "evidence_label": BUDGETS[budget]["label"],
        "single_seed": True, "seed": SEED, "arch_arm": ARCH_ARM, "params": PARAMS_EXPECTED,
        "dev_tasks_sha256": FROZEN["dev_tasks_sha256"], "dev_meta_schema": meta["schema"],
        "budget_spec": {"steps": STEPS, "tokens_per_step": TOKENS_PER_STEP,
                        "tokens_total": TOKENS_TOTAL, "objective_arms": list(ARMS),
                        "parent_ref": {"arm": PARENT_REF_ARM, "lam_ep": PARENT_REF_LAM,
                                       "read_only": True}},
        "arms": arms_out, "parent_p0_read_only": parent_block,
        "language_health": lh, "ruler_families_vs_parent_p0": ruler,
        "episode_diagnostics": epi, "parent_p1_train_tail_context": p1_ctx,
        "efficiency": eff,
        "language_health_bands": {"target_range": list(RECOVERY_TARGET_RANGE),
                                  "full_recovery_max_bpb": FULL_RECOVERY_MAX_BPB,
                                  "partial_recovery_max_bpb": PARTIAL_RECOVERY_MAX_BPB},
        "episode_learning_bands": {"learned_min_short_span_exact": EP_LEARNED_MIN_SHORT_SPAN_EXACT,
                                   "partial_min_short_span_exact": EP_PARTIAL_MIN_SHORT_SPAN_EXACT,
                                   "long_range_loose_ce": LONG_RANGE_LOOSE_CE},
        "decision_rule": DECISION_RULE_TEXT,
        "arm_readings": readings,
        "verdict": {"reading": reading, "adoption_candidate": adoption_candidate,
                    "recovered_arms": recovered, "recovered_and_episode_learned": recovered_learned,
                    "note": note},
        "caveats": [
            "single seed 20261224; 4 arms on the plain 6L p0 skeleton (13,870,848 params), no "
            "plastic layers",
            "target range 1.39-1.45 comes from rental_8k's val-grid BPB 1.388 (147.5M NTP-only "
            "tokens, batch 16,384 tok/step, different eval grid 122,880 tokens); its lm_block "
            "BPB was not measured; report the gap honestly",
            "parent p0 training log/checkpoint was not archived: parent lambda_ep=1.0 episode "
            "diagnostics are not directly measurable; the 4 arms are the direct contrast",
            "episode probe uses train.bin only (eval-only, never trained on); short-range "
            "episodes are attention-reachable by p0, long-range episodes need recurrent state",
        ],
    }
    # json-safe (bootstrap/per_book dicts are plain; cast any numpy scalars)
    res = _jsonable(res)
    OUT_JSON_FULL.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    OUT_MD_FULL.write_text(render_results_md(res), encoding="utf-8")
    print(f"[p8-obj-summarize] reading={reading} candidate={adoption_candidate} "
          f"wrote {OUT_JSON_FULL.name} + {OUT_MD_FULL.name} ({time.time()-t0:.1f}s)", flush=True)
    return res


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return o


def _fmt_ci(ci):
    if not ci:
        return "n/a"
    return f"[{ci[0]:+.3f}, {ci[1]:+.3f}]" if abs(ci[0]) < 1e4 and abs(ci[1]) < 1e4 else str(ci)


def render_results_md(res):
    L = []
    A = L.append
    A(f"# 6L/8k objective repair — NTP-only vs episode-loss-weight ablation (card `{res['card']}`)")
    A("")
    A(f"_created {res['created_utc']} · budget `{res['budget']}` · {res['evidence_label']} · "
      f"single seed {res['seed']} · plain 6L p0 skeleton {res['params']:,} params · "
      f"8k development ruler sha `{res['dev_tasks_sha256'][:16]}`_")
    A("")
    b = res["budget_spec"]
    A(f"All four arms: {b['steps']:,} steps × {b['tokens_per_step']:,} tokens = "
      f"{b['tokens_total']:,} tokens; parent `p0` (λ_ep = 1.0) read-only reference from the "
      f"archived 280M-token pilot.")
    A("")
    A("## Verdict")
    A("")
    v = res["verdict"]
    A(f"- reading: **{v['reading']}**")
    A(f"- adoption candidate: `{v['adoption_candidate']}`")
    A(f"- recovered arms: {v['recovered_arms']}; recovered & episode-learned: "
      f"{v['recovered_and_episode_learned']}")
    A(f"- {v['note']}")
    A("")
    A("## Objective arms")
    A("")
    A("| arm | mix | λ_ep | NTP targets/step | ep-stream tokens/step | loss |")
    A("|---|---|---|---|---|---|")
    for arm in ARMS:
        o = res["arms"][arm]["objective"]
        A(f"| {arm} | {o['mix']} | {o['lam_ep']} | {o['ntp_targets_per_step']:,} | "
          f"{o['episode_stream_tokens_per_step']:,} | `{o['loss_formula']}` |")
    pp = res["parent_p0_read_only"]
    A(f"| parent p0 (read-only) | parent_50_50 | 1.0 | 2,048 | 2,048 | `CE_ntp + 1.0 * CE_ep` |")
    A("")
    A("## (a) Language health")
    A("")
    A("| arm | lm_block BPB | lm_block top-1 | val NLL | val BPB | band (lm_block) | "
      "BPB−parent (block mean) | block-bootstrap CI | pooled BPB diff | vs target 1.45 |")
    A("|---|---|---|---|---|---|---|---|---|---|")
    for arm in ARMS:
        h = res["language_health"][arm]
        tot = h["lm_block_vs_parent"]
        A(f"| {arm} | {h['lm_block_bpb']:.4f} | {h['lm_block_top1']:.4f} | {h['val_nll']:.4f} | "
          f"{h['val_bpb']:.4f} | {h['band']} | {tot['bpb_diff_mean_block']:+.4f} | "
          f"{_fmt_ci(tot['ci_block_bootstrap'])} | {tot['bpb_diff_pooled']:+.5f} | "
          f"{h['gap_to_target_range']['vs_1_45']:+.4f} |")
    lp = res["language_health"]["parent_p0_read_only"]
    A(f"| parent p0 (read-only) | {lp['lm_block_bpb']:.4f} | {lp['lm_block_top1']:.4f} | "
      f"{lp['val_nll']:.4f} | {lp['val_bpb']:.4f} | {lp['band']} | — | — | — | "
      f"{lp['lm_block_bpb']-1.45:+.4f} |")
    A("")
    A(f"Bands: FULL_RECOVERY lm_block BPB ≤ {res['language_health_bands']['full_recovery_max_bpb']}, "
      f"PARTIAL_RECOVERY ≤ {res['language_health_bands']['partial_recovery_max_bpb']}, else "
      f"NO_RECOVERY; target range {res['language_health_bands']['target_range']} (earlier 8k "
      f"rental_8k val-grid BPB 1.388; not the same eval set — gap reported honestly).")
    A("")
    A("## (b) Frozen 8k ruler families vs parent p0 (Holm m=4 per family)")
    A("")
    A("| family | arm | arm acc | parent acc | diff pp | cluster CI pp | task CI pp | McNemar p | Holm p | harm | gain |")
    A("|---|---|---|---|---|---|---|---|---|---|---|")
    for fam in ("cloze_open", "cloze_mc", "recall_far", "recall_near"):
        for arm in ARMS:
            r = res["ruler_families_vs_parent_p0"][fam]["arms"][arm]["vs_parent_p0"]
            pt = r["top1"]
            A(f"| {fam} | {arm} | {pt['a_acc']*100:.1f}% | {pt['b_acc']*100:.1f}% | "
              f"{pt['diff_pp']:+.2f} | {pt['cluster_bootstrap_pooled_ci_pp']} | "
              f"{pt['task_bootstrap_ci_pp']} | {pt['mcnemar_exact_p']:.4g} | "
              f"{r['holm_adjusted_p']:.4g} | {r['harm']} | {r['gain_ci_excl_zero']} |")
    A("")
    A("## (c) Episode learning diagnostics")
    A("")
    A("| arm | train tail ce_ep | tail ep_tok_acc | tail ep_span_acc | probe short span-exact | "
      "probe short CE | probe short top-1 | probe long span-exact | probe long CE | episode learning | long-range |")
    A("|---|---|---|---|---|---|---|---|---|---|---|")
    for arm in ARMS:
        e = res["episode_diagnostics"][arm]
        tl = e["train_log_tail"]; sh = e["probe_short"]; lg = e["probe_long"]
        A(f"| {arm} | {tl['ce_ep'] if tl['ce_ep'] is not None else 'n/a'} | "
          f"{tl['ep_tok_acc'] if tl['ep_tok_acc'] is not None else 'n/a'} | "
          f"{tl['ep_span_acc'] if tl['ep_span_acc'] is not None else 'n/a'} | "
          f"{sh['span_exact']*100:.1f}% | {sh['ce_per_token']:.3f} | {sh['tok_top1']*100:.1f}% | "
          f"{lg['span_exact']*100:.1f}% | {lg['ce_per_token']:.3f} | {e['episode_learning']} | "
          f"{e['long_range_state_use']} |")
    u = res["episode_diagnostics"][ARMS[0]]["probe_unigram_reference"]
    A("")
    A(f"Episode probe (128 episodes: 64 long-range 300–1000 tokens, 64 short-range 8–186 tokens "
      f"inside the final 256-token chunk; train.bin only, eval-only, never trained on; "
      f"construction rules identical to parent episodes). Unigram reference: overall CE "
      f"{u['overall']['ce_per_token']:.3f} / top-1 {u['overall']['tok_top1']*100:.2f}%; short CE "
      f"{u['short']['ce_per_token']:.3f}; long CE {u['long']['ce_per_token']:.3f}. Classes: "
      f"EPISODES_LEARNED short span-exact ≥ {res['episode_learning_bands']['learned_min_short_span_exact']*100:.0f}%, "
      f"PARTIAL ≥ {res['episode_learning_bands']['partial_min_short_span_exact']*100:.0f}%, else KILLED.")
    if res.get("parent_p1_train_tail_context"):
        c = res["parent_p1_train_tail_context"]
        A("")
        A(f"Context only: archived parent `p1` (plastic; λ_ep=1.0) training tail at step "
          f"{c['final_step']}: ce_ntp {c['ce_ntp']:.3f}, ce_ep {c['ce_ep']:.3f}, ce_long "
          f"{c['ce_long']:.3f}, ce_short {c['ce_short']:.3f} (parent p0 log/checkpoint not archived).")
    A("")
    A("## (d) Efficiency")
    A("")
    A("| arm | params | tokens/step | train s | tok/s | step s | peak VRAM MB |")
    A("|---|---|---|---|---|---|---|")
    for arm in ARMS:
        ef = res["efficiency"][arm]
        A(f"| {arm} | {ef['params']:,} | {ef['tokens_per_step']:,} | {ef['train_seconds']} | "
          f"{ef['tok_per_s']:,} | {ef['step_seconds_per_step']:.4f} | "
          f"{ef['peak_vram_mb'] if ef['peak_vram_mb'] is not None else 'n/a'} |")
    A("")
    A("## Decision rule (pre-registered)")
    A("")
    A(res["decision_rule"])
    A("")
    A("## Caveats")
    A("")
    for c in res["caveats"]:
        A(f"- {c}")
    return "\n".join(L) + "\n"


# ====================================================================== CLI
def main():
    ap = argparse.ArgumentParser(description="6L/8k objective repair: NTP-only vs episode-weight ablation")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("config")
    sub.add_parser("refs")
    sub.add_parser("probe-build")
    sub.add_parser("audit")
    sub.add_parser("sanity")
    p = sub.add_parser("smoke")
    p.add_argument("--steps", type=int, default=60)
    p.add_argument("--device", default=None)
    p = sub.add_parser("train")
    p.add_argument("--arm", required=True, choices=ARMS)
    p.add_argument("--budget", default=DEFAULT_BUDGET, choices=sorted(BUDGETS))
    p.add_argument("--resume", action="store_true")
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--max-seconds", type=float, default=None)
    p.add_argument("--log-every", type=int, default=LOG_EVERY_DEFAULT)
    p.add_argument("--val-every", type=int, default=VAL_EVERY_DEFAULT)
    p.add_argument("--out-dir", default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--tiny", action="store_true")
    p = sub.add_parser("val")
    p.add_argument("--arm", required=True, choices=ARMS)
    p.add_argument("--force", action="store_true")
    p.add_argument("--device", default=None)
    p = sub.add_parser("eval")
    p.add_argument("--arm", required=True, choices=ARMS)
    p.add_argument("--force", action="store_true")
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--device", default=None)
    p = sub.add_parser("probe-eval")
    p.add_argument("--arm", required=True, choices=ARMS)
    p.add_argument("--force", action="store_true")
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--device", default=None)
    p = sub.add_parser("summarize")
    p.add_argument("--budget", default=DEFAULT_BUDGET, choices=sorted(BUDGETS))
    p.add_argument("--skip-ref-verify", action="store_true")
    args = ap.parse_args()
    if args.cmd == "config":
        config_cmd(args)
    elif args.cmd == "refs":
        refs_cmd(args)
    elif args.cmd == "probe-build":
        probe_build_cmd(args)
    elif args.cmd == "audit":
        audit_cmd(args)
    elif args.cmd == "sanity":
        sanity_cmd(args)
    elif args.cmd == "smoke":
        smoke_cmd(args)
    elif args.cmd == "train":
        train_cmd(args)
    elif args.cmd == "val":
        val_cmd(args)
    elif args.cmd == "eval":
        eval_cmd(args)
    elif args.cmd == "probe-eval":
        probe_eval_cmd(args)
    elif args.cmd == "summarize":
        summarize_cmd(args)


if __name__ == "__main__":
    main()
