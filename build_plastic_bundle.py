#!/usr/bin/env python3
"""build_plastic_bundle.py — assemble dist/plastic_8k.tgz + manifest (card t_b68d52d0).

Bundles the 8k from-scratch plastic-pathway pilot for a rented 24 GB GPU: code, protocol,
runbook, one-shot runner, tests, the frozen 8k development ruler, precomputed deterministic
training assets (train-book boundaries, window stream, episode plan, leakage audit), the
29 held-out book token arrays (eval/leakage only), tokenized v2_8k train/val data, the 8k
tokenizer and local smoke/sanity results. No 16k frozen-suite files and no book text are
bundled. Writes `dist/plastic_8k_manifest.json` (sha256 of every file) and
`runs/gs8k_dev/bundle_manifest.json` inside the bundle.

Usage: python3.13 build_plastic_bundle.py [--out dist/plastic_8k.tgz]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tarfile
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import plastic_8k as p8  # noqa: E402


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


CODE_FILES = ["rental_plastic_run.sh", "PLASTIC_RUNBOOK.md", "plastic_8k_protocol.md",
              "plastic_8k.py", "build_gs_8k_dev.py", "train_cortex.py", "general_semantics.py",
              "stats_conventions.py", "corpus_v2.py", "requirements-rental.txt",
              "configs/plastic_8k.json", "configs/gs8k_dev.json", "tests/test_plastic_8k.py"]
ART_FILES = ["runs/gs8k_dev/train_boundaries.json", "runs/gs8k_dev/windows.json",
             "runs/gs8k_dev/episodes.npz", "runs/gs8k_dev/leakage.json",
             "runs/gs8k_dev/heldout_books.npz"]
DATA_FILES = ["corpus_v2/v2_8k/train.bin", "corpus_v2/v2_8k/val.bin", "corpus_v2/v2_8k/meta.json",
              "corpus_v2/bpe_8k.json", "corpus_v2/meta.json",
              "general_semantics_8k_dev_tasks.jsonl", "general_semantics_8k_dev_tasks.meta.json"]
SMOKE_FILES = [f"runs/plastic_8k/smoke/smoke_{a}.json" for a in p8.ARMS] + ["runs/plastic_8k/sanity.json"]


def write_config_json():
    """Documentation copy of the pre-registered run constants (tests assert equality)."""
    dev_meta = json.loads(p8.DEV_META.read_text(encoding="utf-8"))
    cfg = {
        "schema": "plastic_8k_config_v1",
        "note": "documentation mirror of the module constants in plastic_8k.py; code constants are authoritative",
        "card": "t_b68d52d0",
        "model": {
            "arch": "CortexLM 8k (d384/6 layers/6 heads/d_ff 1536/ctx 256/vocab 8192/learned pos/LayerNorm/GELU/tied emb)",
            "params": {"p0": p8.P0_PARAMS_EXPECTED, "p0b": p8.P0B_PARAMS_EXPECTED,
                       "p1": p8.P1_PARAMS_EXPECTED, "p2": p8.P1_PARAMS_EXPECTED},
            "added_params_p1_p2": p8.PLASTIC_ADDED_EXPECTED,
            "d_ff_plain": p8.D_FF, "d_ff_match": p8.D_FF_MATCH,
            "from_scratch": True, "no_checkpoint_init": True,
        },
        "plastic": {"layers": list(p8.PLASTIC_LAYERS), "heads": p8.PLASTIC_H, "dk": p8.DK, "dv": p8.DV,
                    "kwta": p8.KWTA, "lam_f": p8.LAM_F, "lam_s": p8.LAM_S, "lam_tag": p8.LAM_TAG,
                    "gate_a_init": p8.GATE_A_INIT, "gate_b_init": p8.GATE_B_INIT,
                    "generic_lam_init": p8.GENERIC_LAM_INIT, "generic_beta_init": p8.GENERIC_BETA_INIT,
                    "norm_eps": p8.NORM_EPS},
        "dose": {"steps": p8.STEPS, "ntp_slots": p8.NTP_SLOTS, "ep_slots": p8.EP_SLOTS,
                 "tokens_per_step": p8.TOKENS_PER_STEP, "tokens_total": p8.TOKENS_TOTAL,
                 "ep_len": p8.EP_LEN, "ep_chunks": p8.EP_CHUNKS, "ctx": p8.CTX,
                 "seed": p8.SEED, "data_seed": p8.DATA_SEED},
        "optim": {"lr": p8.LR, "lr_min": p8.LR_MIN, "warmup": p8.WARMUP, "weight_decay": p8.WD,
                  "betas": [p8.BETA1, p8.BETA2], "grad_clip": p8.GRAD_CLIP, "ckpt_every": p8.CKPT_EVERY,
                  "val_every": p8.VAL_EVERY_DEFAULT, "val_eval_batches": p8.VAL_EVAL_BATCHES,
                  "val_batch": p8.VAL_BATCH},
        "episodes": {"sentinel_id": p8.SENTINEL_ID, "sep_id": p8.SEP_ID,
                     "long_dist": list(p8.LONG_DIST), "short_dist": list(p8.SHORT_DIST),
                     "q_min": p8.EP_Q_MIN, "ep_beta": p8.EP_BETA,
                     "fallback_max_tries": p8.EP_FALLBACK_MAX_TRIES, "shingle_k": p8.SHINGLE_K},
        "arms": {a: p8.ARM_SPECS[a] for a in p8.ARMS},
        "run_order": list(p8.RUN_ORDER),
        "primary_comparisons": [list(x) for x in p8.PRIMARY_COMPARISONS],
        "plugs": {k: list(v) for k, v in p8.PLUGS.items()},
        "dev_ruler": {"schema": dev_meta["schema"], "tasks_sha256": dev_meta["tasks_sha256"],
                      "n_tasks": dev_meta["n_tasks"], "families": dev_meta["families"],
                      "primary_family": dev_meta["primary_family"], "held_out_ids": dev_meta["split"]["held_out_ids"],
                      "mde": dev_meta["mde"]},
    }
    p = ROOT / "configs" / "plastic_8k.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(cfg, indent=1) + "\n", encoding="utf-8")
    return p


def build(out_path: Path):
    t0 = time.time()
    write_config_json()
    rel_files = CODE_FILES + ART_FILES + DATA_FILES + SMOKE_FILES
    missing = [f for f in rel_files if not (ROOT / f).exists()]
    if missing:
        raise SystemExit(f"missing bundle inputs: {missing}")
    inputs = {}
    for f in rel_files:
        p = ROOT / f
        inputs[f] = {"sha256": sha256_file(p), "bytes": p.stat().st_size}
    dev_meta = json.loads(p8.DEV_META.read_text(encoding="utf-8"))
    inner = {
        "schema": "plastic_8k_input_manifest_v1",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "card": "t_b68d52d0",
        "constants": {"steps": p8.STEPS, "tokens_per_step": p8.TOKENS_PER_STEP,
                      "tokens_total": p8.TOKENS_TOTAL, "seed": p8.SEED, "lr": p8.LR,
                      "ep_beta": p8.EP_BETA, "sentinel_id": p8.SENTINEL_ID,
                      "plastic_layers": list(p8.PLASTIC_LAYERS), "plastic_heads": p8.PLASTIC_H,
                      "dk": p8.DK, "dv": p8.DV, "kwta": p8.KWTA,
                      "lam_f": p8.LAM_F, "lam_s": p8.LAM_S, "lam_tag": p8.LAM_TAG},
        "dev_tasks_sha256": dev_meta["tasks_sha256"],
        "dev_ruler_schema": dev_meta["schema"],
        "frozen_16k_suite_included": False,
        "files": inputs,
        "note": "from-scratch training only; no existing checkpoint is bundled or loaded; "
                "the 8k development ruler is eval-only (never in training windows/episodes; "
                "16-token shingle leakage audit in leakage.json); data are train/val v2_8k only",
    }
    inner_path = p8.DEV_ART / "bundle_manifest.json"
    inner_path.write_text(json.dumps(inner, indent=1) + "\n", encoding="utf-8")
    rel_all = rel_files + ["runs/gs8k_dev/bundle_manifest.json"]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    with tarfile.open(tmp, "w:gz", compresslevel=5) as tf:
        for f in rel_all:
            tf.add(ROOT / f, arcname=f"plastic_8k/{f}")
    tmp.replace(out_path)
    files_manifest = [{"path": f, "sha256": sha256_file(ROOT / f), "bytes": (ROOT / f).stat().st_size}
                      for f in rel_all]
    outer = {
        "schema": "plastic_8k_bundle_manifest_v1",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "card": "t_b68d52d0",
        "bundle": str(out_path.relative_to(ROOT)).replace("\\", "/"),
        "bundle_bytes": out_path.stat().st_size,
        "bundle_sha256": sha256_file(out_path),
        "n_files": len(files_manifest),
        "files": files_manifest,
        "dev_tasks_sha256": dev_meta["tasks_sha256"],
        "note": "unpack at the instance root -> plastic_8k/ ; cd plastic_8k && bash rental_plastic_run.sh",
    }
    (ROOT / "dist" / "plastic_8k_manifest.json").write_text(json.dumps(outer, indent=1) + "\n", encoding="utf-8")
    print(f"[bundle] wrote {out_path} ({outer['bundle_bytes']/1e6:.1f} MB, {len(files_manifest)} files, "
          f"sha {outer['bundle_sha256'][:12]}) in {time.time()-t0:.1f}s", flush=True)
    return outer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "dist" / "plastic_8k.tgz"))
    args = ap.parse_args()
    build(Path(args.out))


if __name__ == "__main__":
    main()
