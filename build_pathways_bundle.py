#!/usr/bin/env python3
"""build_pathways_bundle.py — assemble dist/pathways_16k.tgz + manifest (card t_d4b2ea2b).

Bundles the integrated-pathways pilot for a rented 24 GB GPU: code, configs, merged base
checkpoint, precomputed train-only windows/episode plan, tokenized v2_16k train/val, frozen v1
eval assets and the one-shot `rental_pathways_run.sh`. Suite v2 tasks and book text are NOT
included (v2 stays blind). Writes `dist/pathways_16k_manifest.json` (sha256 of every file) and
`runs/pathways_16k/manifest.json` inside the bundle.

Usage: python3.13 build_pathways_bundle.py [--out dist/pathways_16k.tgz]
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
import pathways_16k as pw  # noqa: E402


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


CODE_FILES = ["rental_pathways_run.sh", "PATHWAYS_RUNBOOK.md", "pathways_16k_protocol.md",
              "pathways_16k.py", "arch_v2.py", "train_cortex.py", "sleep_cortex.py",
              "general_semantics.py", "stats_conventions.py", "requirements-rental.txt",
              "configs/pathways_16k.json", "tests/test_pathways_16k.py"]


def write_config_json():
    """Documentation copy of the pre-registered run constants (code constants are authoritative;
    tests assert this file matches them)."""
    cfg = {
        "schema": "pathways_16k_config_v1",
        "note": "documentation mirror of the module constants in pathways_16k.py; the code constants are authoritative (tests assert equality)",
        "model": {"base_checkpoint": "runs/abl_16k_fullkv_gelu_full/best.pt",
                  "base_checkpoint_sha256": pw.CKPT_SHA_EXPECTED,
                  "sleep_lora": "runs/abl_16k_fullkv_gelu_full/sleep_lora.pt",
                  "merged_base": "runs/pathways_16k/merged_base.pt",
                  "params": 33694208, "vocab_size": pw.VOCAB, "ctx": pw.CTX, "d_model": pw.D_MODEL},
        "dose": {"steps": pw.STEPS, "batch": pw.BATCH, "ctx": pw.CTX,
                 "tokens_per_step": pw.TOKENS_PER_STEP, "tokens_total": pw.TOKENS_TOTAL,
                 "base_budget_tokens": pw.BASE_BUDGET_TOKENS, "seed": pw.SEED, "data_seed": pw.DATA_SEED},
        "optim": {"lr": pw.LR, "lr_min_frac": pw.LR_MIN_FRAC, "warmup": pw.WARMUP, "weight_decay": pw.WD,
                  "betas": [pw.BETA1, pw.BETA2], "grad_clip": pw.GRAD_CLIP, "anchor": pw.ANCHOR,
                  "bf16": True, "ckpt_every": pw.CKPT_EVERY},
        "guard": {"tolerance_val_nll": pw.GUARD_TOL, "val_ctx": pw.VAL_CTX,
                  "val_eval_batches": pw.VAL_EVAL_BATCHES, "val_batch": pw.VAL_BATCH,
                  "val_chunk": pw.VAL_EVAL_CHUNK},
        "episodes": {"slots_per_step": pw.EPISODE_SLOTS, "beta": pw.EPISODE_BETA,
                     "sentinel_id": pw.SENTINEL_ID, "sep_id": pw.SEP_ID, "span_min": pw.SPAN_MIN,
                     "span_max": pw.SPAN_MAX, "min_pos": pw.EPISODE_MIN_POS,
                     "incopy_frac": pw.INC_COPY_FRAC, "ctx_passage": pw.CTX_PASSAGE,
                     "margin": pw.EPISODE_MARGIN, "tries": pw.EPISODE_TRIES, "occ_sample_n": pw.OCC_SAMPLE_N},
        "copy": {"rank": pw.COPY_RANK, "gate_init_bias": pw.COPY_GATE_INIT_BIAS,
                 "gate_clamp": pw.COPY_GATE_CLAMP, "params": 66561},
        "retro": {"chunk": pw.RETRO_CHUNK, "neighbours": pw.RETRO_NB, "dim": pw.RETRO_DIM,
                  "heads": pw.RETRO_HEADS, "layers": list(pw.RETRO_LAYERS),
                  "store_stride": pw.STORE_STRIDE, "hash_dim": pw.HASH_DIM,
                  "bigram_weight": pw.HASH_BIGRAM_W, "exclude_tokens": pw.RETRIEVE_EXCLUDE,
                  "wrongbook_frac": pw.WRONGBOOK_FRAC, "params": 578562},
        "conditions": {c: pw.CONDITION_SPECS[c] for c in pw.CONDITIONS},
        "run_order": list(pw.RUN_ORDER), "arms": list(pw.ARMS),
        "arm_controls": {k: list(v) for k, v in pw.ARM_CONTROLS.items()},
        "eval_plugs": {k: list(v) for k, v in pw.EVAL_PLUGS.items()},
        "frozen_suite_v1_sha256": pw.SUITE_SHA_EXPECTED, "frozen_suite_v2_sha256": pw.V2_SHA_EXPECTED,
        "base_reference": pw.BASE_REFERENCE,
    }
    p = ROOT / "configs" / "pathways_16k.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(cfg, indent=1) + "\n", encoding="utf-8")
    return p
ART_FILES = ["runs/pathways_16k/merged_base.pt", "runs/pathways_16k/windows.json",
             "runs/pathways_16k/episodes.npz", "runs/pathways_16k/leakage.json",
             "runs/pathways_16k/merge_verify.json", "runs/pathways_16k/store_meta.json"]
DATA_FILES = ["runs/metal_16k/meta_learning/train_boundaries.json",
              "corpus_v2/v2_16k/train.bin", "corpus_v2/v2_16k/val.bin", "corpus_v2/v2_16k/meta.json",
              "corpus_v2/bpe_16k.json", "corpus_v2/meta.json",
              "general_semantics_tasks.jsonl", "general_semantics_tasks.meta.json"]
SMOKE_FILES = [f"runs/pathways_16k/smoke/smoke_{c}.json" for c in pw.CONDITIONS] + \
              ["runs/pathways_16k/smoke/sanity.json"]


def v1_book_ids_files():
    return [f"data/general_semantics_books/pg{b}.ids.npy" for b in pw.V1_BOOK_IDS]


def build(out_path: Path):
    t0 = time.time()
    write_config_json()
    rel_files = CODE_FILES + ART_FILES + DATA_FILES + SMOKE_FILES + v1_book_ids_files()
    missing = [f for f in rel_files if not (ROOT / f).exists()]
    if missing:
        raise SystemExit(f"missing bundle inputs: {missing}")
    # manifest of inputs
    inputs = {}
    for f in rel_files:
        p = ROOT / f
        inputs[f] = {"sha256": sha256_file(p), "bytes": p.stat().st_size}
    inner = {
        "schema": "pathways_16k_input_manifest_v1",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "card": "t_d4b2ea2b",
        "base_reference": pw.BASE_REFERENCE,
        "constants": {"steps": pw.STEPS, "batch": pw.BATCH, "ctx": pw.CTX,
                      "tokens_total": pw.TOKENS_TOTAL, "lr": pw.LR, "anchor": pw.ANCHOR,
                      "seed": pw.SEED, "guard_tol": pw.GUARD_TOL, "sentinel_id": pw.SENTINEL_ID,
                      "episode_beta": pw.EPISODE_BETA, "retro_chunk": pw.RETRO_CHUNK,
                      "retro_nb": pw.RETRO_NB, "store_stride": pw.STORE_STRIDE,
                      "hash_dim": pw.HASH_DIM, "copy_rank": pw.COPY_RANK,
                      "copy_gate_init_bias": pw.COPY_GATE_INIT_BIAS},
        "suite_v1_sha256": pw.SUITE_SHA_EXPECTED,
        "suite_v2_included": False,
        "files": inputs,
        "note": "merged_base.pt = best.pt + sleep_lora.pt merged exactly (state sha in merge_verify.json); "
                "retrieval store and per-condition checkpoints are rebuilt on the instance",
    }
    inner_path = ROOT / "runs" / "pathways_16k" / "manifest.json"
    inner_path.write_text(json.dumps(inner, indent=1), encoding="utf-8")
    rel_files_all = rel_files + ["runs/pathways_16k/manifest.json"]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    with tarfile.open(tmp, "w:gz", compresslevel=5) as tf:
        for f in rel_files_all:
            tf.add(ROOT / f, arcname=f"pathways_16k/{f}")
    tmp.replace(out_path)
    files_manifest = []
    for f in rel_files_all:
        p = ROOT / f
        files_manifest.append({"path": f, "sha256": sha256_file(p), "bytes": p.stat().st_size})
    outer = {
        "schema": "pathways_16k_bundle_manifest_v1",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "card": "t_d4b2ea2b",
        "bundle": str(out_path.relative_to(ROOT)).replace("\\", "/"),
        "bundle_bytes": out_path.stat().st_size,
        "bundle_sha256": sha256_file(out_path),
        "n_files": len(files_manifest),
        "files": files_manifest,
        "note": "unpack at the instance root -> pathways_16k/ ; run `bash rental_pathways_run.sh`",
    }
    (ROOT / "dist" / "pathways_16k_manifest.json").write_text(json.dumps(outer, indent=1), encoding="utf-8")
    print(f"[bundle] wrote {out_path} ({outer['bundle_bytes']/1e6:.1f} MB, {len(files_manifest)} files, "
          f"sha {outer['bundle_sha256'][:12]}) in {time.time()-t0:.1f}s", flush=True)
    return outer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "dist" / "pathways_16k.tgz"))
    args = ap.parse_args()
    return build(Path(args.out))


if __name__ == "__main__":
    main()
