#!/usr/bin/env python3
"""build_plastic_async_bundle.py — assemble dist/plastic_8k_async.tgz + manifest
(card t_cd6b1204; extension of the parent plastic_8k bundle, which stays untouched).

Bundles everything needed to run the async/delayed-plasticity comparison on a rented 24 GB
GPU: the parent pilot code/data/assets (same frozen 8k development ruler, deterministic
training assets, tokenized v2_8k train/val, tokenizer), the async extension
(`plastic_8k_async.py`, `plastic_8k_audit.py`, tests, protocol addendum, async runbook,
one-shot runner, config mirror) and local smoke / sanity / audit / benchmark evidence.
No 16k frozen-suite files, no book text, no checkpoints.

Usage: python3.13 build_plastic_async_bundle.py [--out dist/plastic_8k_async.tgz]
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
import plastic_8k_async as a8  # noqa: E402


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


PARENT_CODE = ["PLASTIC_RUNBOOK.md", "plastic_8k_protocol.md", "plastic_8k.py", "build_gs_8k_dev.py",
               "train_cortex.py", "general_semantics.py", "stats_conventions.py", "corpus_v2.py",
               "requirements-rental.txt", "configs/plastic_8k.json", "configs/gs8k_dev.json",
               "tests/test_plastic_8k.py"]
ASYNC_CODE = ["rental_plastic_async_run.sh", "PLASTIC_ASYNC_RUNBOOK.md", "plastic_8k_async_protocol.md",
              "plastic_8k_async.py", "plastic_8k_audit.py", "configs/plastic_8k_async.json",
              "tests/test_plastic_8k_async.py"]
ART_FILES = ["runs/gs8k_dev/train_boundaries.json", "runs/gs8k_dev/windows.json",
             "runs/gs8k_dev/episodes.npz", "runs/gs8k_dev/leakage.json",
             "runs/gs8k_dev/heldout_books.npz"]
DATA_FILES = ["corpus_v2/v2_8k/train.bin", "corpus_v2/v2_8k/val.bin", "corpus_v2/v2_8k/meta.json",
              "corpus_v2/bpe_8k.json", "corpus_v2/meta.json",
              "general_semantics_8k_dev_tasks.jsonl", "general_semantics_8k_dev_tasks.meta.json"]
SMOKE_FILES = ([f"runs/plastic_8k/smoke/smoke_{a}.json" for a in p8.ARMS] + ["runs/plastic_8k/sanity.json"]
               + [f"runs/plastic_8k_async/smoke/smoke_{a}.json" for a in a8.ASYNC_ARMS]
               + ["runs/plastic_8k_async/sanity.json", "runs/plastic_8k_async/audit.json",
                  "runs/plastic_8k_async/bench.json"])


def write_config_json():
    """Documentation mirror of the pre-registered async constants (tests assert equality)."""
    dev_meta = json.loads(p8.DEV_META.read_text(encoding="utf-8"))
    cfg = {
        "schema": "plastic_8k_async_config_v1",
        "note": "documentation mirror of the module constants in plastic_8k_async.py / plastic_8k.py; "
                "code constants are authoritative",
        "card": "t_cd6b1204", "parent_card": "t_b68d52d0",
        "parent_config_mirror": "configs/plastic_8k.json",
        "async": {
            "chunk": a8.ASYNC_C,
            "chunk_meaning": "sub-chunk (commit granularity) in tokens: reads at every token use the state "
                             "committed at the previous sub-chunk boundary; writes commit at each boundary "
                             "with the same lambda-decay recurrence as sync",
            "arms": list(a8.ASYNC_ARMS),
            "arm_modes": dict(a8.ASYNC_MODES),
            "sync_control": "p1_sync = parent p1 (immediate per-token writes; bit-identical to PlasticLM)",
            "read_staleness_tokens": {"mean_full_subchunk": 0.5 * (a8.ASYNC_C + 1), "max": a8.ASYNC_C,
                                      "formula": "t % chunk + 1"},
            "margins": {"top1_pp": a8.ASYNC_MARGIN_TOP1_PP, "nll_per_token": a8.ASYNC_MARGIN_NLL},
            "primary_comparisons": [list(x) for x in a8.ASYNC_PRIMARY_COMPARISONS],
            "holm_m": len(a8.ASYNC_PRIMARY_COMPARISONS),
            "plugs": {k: list(v) for k, v in a8.ASYNC_PLUGS.items()},
            "stats_per_layer_per_chunk_sync": 11, "stats_per_layer_per_chunk_async": 13,
            "stats_free_training_loop": True,
        },
        "plastic": {"layers": list(p8.PLASTIC_LAYERS), "heads": p8.PLASTIC_H, "dk": p8.DK, "dv": p8.DV,
                    "kwta": p8.KWTA, "lam_f": p8.LAM_F, "lam_s": p8.LAM_S, "lam_tag": p8.LAM_TAG,
                    "norm_eps": p8.NORM_EPS},
        "params": {"p1_sync": p8.P1_PARAMS_EXPECTED, "p1_async": p8.P1_PARAMS_EXPECTED,
                   "added": p8.PLASTIC_ADDED_EXPECTED},
        "dose": {"steps": p8.STEPS, "ntp_slots": p8.NTP_SLOTS, "ep_slots": p8.EP_SLOTS,
                 "tokens_per_step": p8.TOKENS_PER_STEP, "tokens_total": p8.TOKENS_TOTAL,
                 "ep_len": p8.EP_LEN, "ep_chunks": p8.EP_CHUNKS, "ctx": p8.CTX,
                 "seed": p8.SEED, "data_seed": p8.DATA_SEED, "lr": p8.LR, "warmup": p8.WARMUP,
                 "ep_beta": p8.EP_BETA},
        "dev_ruler": {"schema": dev_meta["schema"], "tasks_sha256": dev_meta["tasks_sha256"],
                      "n_tasks": dev_meta["n_tasks"], "families": dev_meta["families"],
                      "primary_family": dev_meta["primary_family"]},
        "rental_plan": {"expected_hours_parent_reused": "1.3-2", "expected_hours_standalone": "2.5-3.5",
                        "expected_usd_parent_reused": "0.7-1.8", "expected_usd_standalone": "1.3-3.2",
                        "suggested_cap_hours_parent_reused": 2.25, "suggested_cap_hours_standalone": 4.0,
                        "resumable": True, "runs_executed_locally": False, "rental_spent": False},
    }
    p = ROOT / "configs" / "plastic_8k_async.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(cfg, indent=1) + "\n", encoding="utf-8")
    return p


def build(out_path: Path):
    t0 = time.time()
    write_config_json()
    rel_files = PARENT_CODE + ASYNC_CODE + ART_FILES + DATA_FILES + SMOKE_FILES
    missing = [f for f in rel_files if not (ROOT / f).exists()]
    if missing:
        raise SystemExit(f"missing bundle inputs: {missing}")
    inputs = {}
    for f in rel_files:
        p = ROOT / f
        inputs[f] = {"sha256": sha256_file(p), "bytes": p.stat().st_size}
    dev_meta = json.loads(p8.DEV_META.read_text(encoding="utf-8"))
    inner = {
        "schema": "plastic_8k_async_input_manifest_v1",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "card": "t_cd6b1204", "parent_card": "t_b68d52d0",
        "constants": {"steps": p8.STEPS, "tokens_per_step": p8.TOKENS_PER_STEP,
                      "tokens_total": p8.TOKENS_TOTAL, "seed": p8.SEED, "lr": p8.LR,
                      "ep_beta": p8.EP_BETA, "async_chunk": a8.ASYNC_C,
                      "async_arms": list(a8.ASYNC_ARMS),
                      "plastic_layers": list(p8.PLASTIC_LAYERS), "plastic_heads": p8.PLASTIC_H,
                      "dk": p8.DK, "dv": p8.DV, "kwta": p8.KWTA,
                      "lam_f": p8.LAM_F, "lam_s": p8.LAM_S, "lam_tag": p8.LAM_TAG},
        "dev_tasks_sha256": dev_meta["tasks_sha256"],
        "dev_ruler_schema": dev_meta["schema"],
        "frozen_16k_suite_included": False,
        "parent_bundle_untouched": "dist/plastic_8k.tgz",
        "files": inputs,
        "note": "from-scratch training only; no checkpoint bundled or loaded; 8k development ruler is "
                "eval-only (0/546,872 NTP + 0/136,718 episode 16-token shingle hits in leakage.json); "
                "data are train/val v2_8k only; dev books never in training; suite v2 never opened",
    }
    inner_path = p8.DEV_ART / "bundle_manifest_async.json"
    inner_path.write_text(json.dumps(inner, indent=1) + "\n", encoding="utf-8")
    rel_all = rel_files + ["runs/gs8k_dev/bundle_manifest_async.json"]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    with tarfile.open(tmp, "w:gz", compresslevel=5) as tf:
        for f in rel_all:
            tf.add(ROOT / f, arcname=f"plastic_8k_async/{f}")
    tmp.replace(out_path)
    files_manifest = [{"path": f, "sha256": sha256_file(ROOT / f), "bytes": (ROOT / f).stat().st_size}
                      for f in rel_all]
    outer = {
        "schema": "plastic_8k_async_bundle_manifest_v1",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "card": "t_cd6b1204", "parent_card": "t_b68d52d0",
        "bundle": str(out_path.relative_to(ROOT)).replace("\\", "/"),
        "bundle_bytes": out_path.stat().st_size,
        "bundle_sha256": sha256_file(out_path),
        "n_files": len(files_manifest),
        "files": files_manifest,
        "dev_tasks_sha256": dev_meta["tasks_sha256"],
        "parent_bundle": "dist/plastic_8k.tgz",
        "note": "unpack at the instance root -> plastic_8k_async/ ; cd plastic_8k_async && "
                "bash rental_plastic_async_run.sh",
    }
    (ROOT / "dist" / "plastic_8k_async_manifest.json").write_text(json.dumps(outer, indent=1) + "\n",
                                                                   encoding="utf-8")
    print(f"[bundle-async] wrote {out_path} ({outer['bundle_bytes']/1e6:.1f} MB, {len(files_manifest)} files, "
          f"sha {outer['bundle_sha256'][:12]}) in {time.time()-t0:.1f}s", flush=True)
    return outer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "dist" / "plastic_8k_async.tgz"))
    args = ap.parse_args()
    build(Path(args.out))


if __name__ == "__main__":
    main()
