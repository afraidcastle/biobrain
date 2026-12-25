#!/usr/bin/env python3
"""build_obj_rental_bundle.py — pack dist/obj_rental_bundle.tgz + sha256 manifest
(card t_14581379).

Self-contained rental bundle for `rental_obj_run.sh`: objective module + frozen parent
module + deps, protocol + config mirror, tests, rental runner, the frozen 8k dev ruler and
frozen training assets (windows/episodes/boundaries/leakage/heldout books), the frozen 1,024-
token tokenized train/val bins + tokenizer, the eval-only episode probe, and the read-only
archived parent p0 reference (eval_p0 + val_p0 + results + p1 train-log context). Writes
`dist/obj_rental_bundle_manifest.json` (sha256 of the bundle and of every file) and verifies
the generated archive by extracting it and re-checking every hash.

Usage: python3.13 build_obj_rental_bundle.py [--out dist/obj_rental_bundle.tgz]
                                              [--verify] [--verify-dir DIR]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tarfile
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import plastic_8k as p8  # noqa: E402
import plastic_8k_obj as obj  # noqa: E402

CODE_FILES = [
    "plastic_8k.py", "plastic_8k_obj.py", "train_cortex.py", "general_semantics.py",
    "stats_conventions.py", "configs/plastic_8k_obj.json", "plastic_8k_obj_protocol.md",
    "tests/test_plastic_8k_obj.py", "rental_obj_run.sh", "requirements-rental.txt",
]
DATA_FILES = [
    "corpus_v2/v2_8k/train.bin", "corpus_v2/v2_8k/val.bin", "corpus_v2/v2_8k/meta.json",
    "corpus_v2/bpe_8k.json", "corpus_v2/meta.json",
    "general_semantics_8k_dev_tasks.jsonl", "general_semantics_8k_dev_tasks.meta.json",
]
ASSET_FILES = [
    "runs/gs8k_dev/train_boundaries.json", "runs/gs8k_dev/windows.json",
    "runs/gs8k_dev/episodes.npz", "runs/gs8k_dev/leakage.json",
    "runs/gs8k_dev/heldout_books.npz", "runs/plastic_8k_obj/episode_probe.npz",
]
PARENT_REF_FILES = [
    "_archive/remote_plastic_8k_20261225/plastic_8k_results.json",
    "_archive/remote_plastic_8k_20261225/plastic_8k_results.md",
    "_archive/remote_plastic_8k_20261225/runs/plastic_8k/evals/eval_p0.json",
    "_archive/remote_plastic_8k_20261225/runs/plastic_8k/val/val_p0.json",
    "_archive/remote_plastic_8k_20261225/runs/plastic_8k/p1/train.json",
]
ALL_FILES = CODE_FILES + DATA_FILES + ASSET_FILES + PARENT_REF_FILES


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def build(out_path: Path, verify: bool = True, verify_dir: str | None = None):
    t0 = time.time()
    missing = [f for f in ALL_FILES if not (ROOT / f).exists()]
    if missing:
        raise SystemExit(f"missing bundle inputs: {missing}")
    inputs = {}
    for f in ALL_FILES:
        p = ROOT / f
        inputs[f] = {"sha256": sha256_file(p), "bytes": p.stat().st_size}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    with tarfile.open(tmp, "w:gz", compresslevel=5) as tf:
        for f in ALL_FILES:
            tf.add(ROOT / f, arcname=f)
    tmp.replace(out_path)
    bundle_sha = sha256_file(out_path)
    dev_meta = json.loads(p8.DEV_META.read_text(encoding="utf-8"))
    man = {
        "schema": "plastic_8k_obj_rental_bundle_manifest_v1",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "card": obj.CARD,
        "bundle": str(out_path.relative_to(ROOT)).replace("\\", "/"),
        "bundle_bytes": out_path.stat().st_size,
        "bundle_sha256": bundle_sha,
        "n_files": len(inputs),
        "files": [{"path": f, **inputs[f]} for f in ALL_FILES],
        "module_sha256": inputs["plastic_8k_obj.py"]["sha256"],
        "protocol_sha256": inputs["plastic_8k_obj_protocol.md"]["sha256"],
        "config_sha256": inputs["configs/plastic_8k_obj.json"]["sha256"],
        "runner_sha256": inputs["rental_obj_run.sh"]["sha256"],
        "tests_sha256": inputs["tests/test_plastic_8k_obj.py"]["sha256"],
        "parent_module_sha256": inputs["plastic_8k.py"]["sha256"],
        "parent_eval_sha256": inputs["_archive/remote_plastic_8k_20261225/runs/plastic_8k/evals/eval_p0.json"]["sha256"],
        "parent_val_sha256": inputs["_archive/remote_plastic_8k_20261225/runs/plastic_8k/val/val_p0.json"]["sha256"],
        "probe_sha256": inputs["runs/plastic_8k_obj/episode_probe.npz"]["sha256"],
        "local_evidence": {
            k: sha256_file(ROOT / f) for k, f in (
                ("smoke_json", "plastic_8k_obj_smoke.json"),
                ("smoke_md", "plastic_8k_obj_smoke.md"),
                ("audit_json", "runs/plastic_8k_obj/audit_obj.json"),
                ("leakage_json", "runs/plastic_8k_obj/leakage_obj.json"),
                ("refs_json", "runs/plastic_8k_obj/refs_obj.json"),
                ("sanity_json", "runs/plastic_8k_obj/sanity_obj.json"),
            ) if (ROOT / f).exists()
        },
        "dev_tasks_sha256": dev_meta["tasks_sha256"],
        "frozen_assets": obj.FROZEN,
        "expected_parent_p0": obj.PARENT_EXPECT,
        "arms": list(obj.ARMS),
        "objectives": {a: obj.objective_cfg(a) for a in obj.ARMS},
        "frozen_16k_suite_included": False,
        "verify": {},
        "note": "unpack into an empty dir and run: bash rental_obj_run.sh  (refs -> audit -> "
                "train+val x4 -> eval x4 -> probe-eval x4 -> summarize --budget full); "
                "resumable every 1,000 steps; local non-evidential smoke is NOT a result",
    }
    man_path = ROOT / "dist" / "obj_rental_bundle_manifest.json"
    man_path.write_text(json.dumps(man, indent=1) + "\n", encoding="utf-8")
    if verify:
        vdir = Path(verify_dir) if verify_dir else Path(tempfile.mkdtemp(prefix="obj_bundle_verify_"))
        vdir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(out_path, "r:gz") as tf:
            tf.extractall(vdir)
        bad = []
        for f in ALL_FILES:
            p = vdir / f
            if not p.exists():
                bad.append(f"missing extracted {f}")
                continue
            if sha256_file(p) != inputs[f]["sha256"]:
                bad.append(f"sha mismatch extracted {f}")
        # validate the frozen dev ruler + parent reference + probe inside the extracted bundle
        meta = json.loads((vdir / "general_semantics_8k_dev_tasks.meta.json").read_text(encoding="utf-8"))
        if meta["tasks_sha256"] != obj.FROZEN["dev_tasks_sha256"]:
            bad.append("extracted frozen ruler sha mismatch")
        if sha256_file(vdir / "general_semantics_8k_dev_tasks.jsonl") != obj.FROZEN["dev_tasks_sha256"]:
            bad.append("extracted tasks file sha mismatch")
        if sha256_file(vdir / "_archive/remote_plastic_8k_20261225/runs/plastic_8k/evals/eval_p0.json") != obj.PARENT_EVAL_SHA:
            bad.append("extracted parent eval sha mismatch")
        if sha256_file(vdir / "_archive/remote_plastic_8k_20261225/runs/plastic_8k/val/val_p0.json") != obj.PARENT_VAL_SHA:
            bad.append("extracted parent val sha mismatch")
        if bad:
            raise SystemExit(f"bundle verification FAILED: {bad}")
        man["verify"] = {"extracted_files_checked": len(ALL_FILES), "hashes_ok": True,
                         "frozen_ruler_sha_ok": True, "parent_ref_sha_ok": True}
        man_path.write_text(json.dumps(man, indent=1) + "\n", encoding="utf-8")
        if not verify_dir:
            shutil.rmtree(vdir, ignore_errors=True)
        print(f"[obj-bundle] verified {len(ALL_FILES)} files in extracted bundle", flush=True)
    print(f"[obj-bundle] wrote {out_path} ({man['bundle_bytes']/1e6:.1f} MB, {len(ALL_FILES)} files, "
          f"sha {bundle_sha[:12]}) in {time.time()-t0:.1f}s", flush=True)
    return man


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "dist" / "obj_rental_bundle.tgz"))
    ap.add_argument("--no-verify", action="store_true")
    ap.add_argument("--verify-dir", default=None)
    args = ap.parse_args()
    build(Path(args.out), verify=not args.no_verify, verify_dir=args.verify_dir)


if __name__ == "__main__":
    main()
