#!/usr/bin/env python3
"""build_plastic_2l_bundle.py — assemble dist/plastic_8k_2l.tgz (card t_247094ac).

Self-contained rental bundle for the 2-layer minimal-cortex 8k plastic pilot: code, protocol
addendum, runbook, one-shot resumable runner, tests, frozen 8k development ruler v1 (unchanged),
parent deterministic training assets (boundaries/windows/episodes/leakage), 2L prefix leakage
audit, held-out book token arrays (eval/leakage only), tokenized v2_8k train/val data, 8k
tokenizer, local smoke/sanity evidence and the local fast-budget (2-min mode) results/evidence.
Parent bundle dist/plastic_8k.tgz is untouched. No 16k frozen-suite files and no book text.

Writes `configs/plastic_8k_2l.json`, `dist/plastic_8k_2l_manifest.json` and
`runs/plastic_8k_2l/bundle_manifest.json` (inside the bundle).

Usage: python3.13 build_plastic_2l_bundle.py [--out dist/plastic_8k_2l.tgz] [--config-only]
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
import plastic_8k_2l as p2  # noqa: E402


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


CODE_FILES = [
    "rental_plastic_2l_run.sh", "PLASTIC_2L_RUNBOOK.md", "plastic_8k_2l_protocol.md",
    "PLASTIC_RUNBOOK.md", "plastic_8k_protocol.md",
    "plastic_8k_2l.py", "plastic_8k.py",
    "build_gs_8k_dev.py", "train_cortex.py", "general_semantics.py", "stats_conventions.py",
    "corpus_v2.py", "requirements-rental.txt",
    "configs/plastic_8k_2l.json", "configs/plastic_8k.json", "configs/gs8k_dev.json",
    "tests/test_plastic_8k_2l.py", "tests/test_plastic_8k.py",
]
ART_FILES = [
    "runs/gs8k_dev/train_boundaries.json", "runs/gs8k_dev/windows.json",
    "runs/gs8k_dev/episodes.npz", "runs/gs8k_dev/leakage.json",
    "runs/gs8k_dev/heldout_books.npz",
    "runs/plastic_8k_2l/leakage_2l.json",
]
DATA_FILES = [
    "corpus_v2/v2_8k/train.bin", "corpus_v2/v2_8k/val.bin", "corpus_v2/v2_8k/meta.json",
    "corpus_v2/bpe_8k.json", "corpus_v2/meta.json",
    "general_semantics_8k_dev_tasks.jsonl", "general_semantics_8k_dev_tasks.meta.json",
]


def smoke_and_evidence_files():
    rel = [f"runs/plastic_8k_2l/smoke/smoke_{a}.json" for a in p2.ARMS]
    rel += ["runs/plastic_8k_2l/sanity.json"]
    for f in ("plastic_8k_2l_results_fast.json", "plastic_8k_2l_results_fast.md"):
        rel.append(f)
    rel += [f"runs/plastic_8k_2l/fast/{a}/train.json" for a in p2.ARMS]
    rel += [f"runs/plastic_8k_2l/fast/val/val_{a}.json" for a in p2.ARMS]
    return [f for f in rel if (ROOT / f).exists()]


def write_config_json():
    """Documentation copy of the 2L constants (tests / reviewers); code is authoritative."""
    smoke = {}
    for arm in p2.ARMS:
        sp = p2.SMOKE2 / f"smoke_{arm}.json"
        if sp.exists():
            s = json.loads(sp.read_text(encoding="utf-8"))
            smoke[arm] = {"steady_step_s": s.get("steady_step_s"),
                          "peak_vram_mb": s.get("peak_vram_mb"),
                          "tokens_per_s": s.get("tokens_per_s"),
                          "estimated_fast_train_s": s.get("estimated_fast_train_s")}
    cfg = {
        "schema": "plastic_8k_2l_config_v1",
        "note": "documentation mirror of the constants in plastic_8k_2l.py; code is authoritative",
        "card": p2.CARD_2L, "parent_card": "t_b68d52d0",
        "model": {
            "arch": "2-layer 8k CortexLM (d384/2 layers/6 heads/ctx 256/vocab 8192/learned pos/"
                    "LayerNorm/GELU/tied emb); exact CortexLM init skeleton",
            "n_layers": p2.N_LAYERS, "d_model": p2.D_MODEL, "n_heads": p2.N_HEADS,
            "d_ff_plain": p2.D_FF, "d_ff_match": p2.D_FF_MATCH,
            "params": {a: p2.ARM_SPECS[a]["params"] for a in p2.ARMS},
            "from_scratch": True, "no_checkpoint_init": True,
        },
        "layouts": {
            "fill": {"plastic_layers": list(p2.PLASTIC_LAYERS_FILL),
                     "desc": "attn->plastic->attn->plastic (side-path after both blocks)"},
            "replace": {"replace_blocks": list(p2.REPLACE_BLOCKS),
                        "desc": "block 1 attention sublayer replaced by the plastic block (attn->plastic)"},
        },
        "arms": {a: {"layout": p2.ARM_SPECS[a]["layout"], "kind": p2.ARM_SPECS[a]["kind"],
                     "d_ff": p2.ARM_SPECS[a]["d_ff"],
                     "plastic_layers": p2.ARM_SPECS[a]["plastic_layers"],
                     "replace_blocks": p2.ARM_SPECS[a]["replace_blocks"],
                     "params": p2.ARM_SPECS[a]["params"],
                     "flops_per_token": p2.flops_per_token(a)["total"],
                     "desc": p2.ARM_SPECS[a]["desc"]} for a in p2.ARMS},
        "flops_per_token": {a: p2.flops_per_token(a)["total"] for a in p2.ARMS},
        "plastic": {"heads": p2.PLASTIC_H, "dk": p2.DK, "dv": p2.DV, "kwta": p2.KWTA,
                    "math": "unchanged plastic_8k.FastWeightLayer (bio) / generic (p2)"},
        "default_budget": p2.DEFAULT_BUDGET,
        "budgets": {b: {**p2.budget_spec(b), "evidence_label": p2.EVIDENCE_LABEL[b]}
                    for b in ("fast", "full")},
        "fast_train_limit_s": p2.FAST_TRAIN_LIMIT_S,
        "data": {"plan": "frozen parent literal masked-recall episodes (episodes.npz) — 100% literal; "
                         "no paraphrase/abstract mixture",
                 "ep_beta": p8.EP_BETA, "sentinel_id": p8.SENTINEL_ID,
                 "ntp_slots": p8.NTP_SLOTS, "ep_slots": p8.EP_SLOTS, "ep_len": p8.EP_LEN,
                 "windows_episodes_prefix_of_parent_plan": True,
                 "leakage": "runs/plastic_8k_2l/leakage_2l.json (0 hits both budget prefixes)"},
        "primary_comparisons": [list(x) for x in p2.PRIMARY_COMPARISONS],
        "harm_families": list(p2.HARM_FAMILIES),
        "plugs": {a: list(pl) for a, pl in p2.PLUGS.items()},
        "gate_diagnostics": {"open_min": p2.GATE_OPEN_MIN, "saturated_max": p2.GATE_SAT_MAX,
                             "p0_near_floor": p2.P0_NEAR_FLOOR,
                             "classes": ["ENGAGED_WITH_STATE_USE", "NOT_ENGAGED_GATES_CLOSED",
                                         "GATES_SATURATED_NO_SELECTIVITY",
                                         "ENGAGED_NO_GAIN_CAPACITY_OR_UNDERPOWERED",
                                         "INSUFFICIENT_EVIDENCE_NO_PLUGS", "GENERIC_ABLATION_NO_BIOLOGICAL_GATE"]},
        "dev_ruler": {"schema": json.loads(p8.DEV_META.read_text(encoding="utf-8"))["schema"],
                      "tasks_sha256": json.loads(p8.DEV_META.read_text(encoding="utf-8"))["tasks_sha256"],
                      "n_tasks": 696,
                      "families": json.loads(p8.DEV_META.read_text(encoding="utf-8"))["families"],
                      "primary_family": "recall_far", "v2_task_file_opened": False},
        "local_smoke_step_times": smoke,
        "seed": p2.SEED,
    }
    path = p2.CONFIG_MIRROR
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cfg, indent=1) + "\n", encoding="utf-8")
    return path


def build(out_path: Path):
    t0 = time.time()
    write_config_json()
    smoke_files = smoke_and_evidence_files()
    rel_files = CODE_FILES + ART_FILES + DATA_FILES + smoke_files
    missing = [f for f in rel_files if not (ROOT / f).exists()]
    if missing:
        raise SystemExit(f"missing bundle inputs: {missing}")
    inputs = {f: {"sha256": sha256_file(ROOT / f), "bytes": (ROOT / f).stat().st_size} for f in rel_files}
    meta = json.loads((ROOT / "general_semantics_8k_dev_tasks.meta.json").read_text(encoding="utf-8"))
    leak = json.loads((ROOT / "runs/plastic_8k_2l/leakage_2l.json").read_text(encoding="utf-8"))
    inner = {
        "schema": "plastic_8k_2l_input_manifest_v1",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "card": p2.CARD_2L, "parent_card": "t_b68d52d0",
        "budgets": {b: p2.budget_spec(b) for b in ("fast", "full")},
        "dev_tasks_sha256": meta["tasks_sha256"], "dev_ruler_schema": meta["schema"],
        "leakage_2l": leak["budgets"],
        "frozen_16k_suite_included": False,
        "v2_task_file_included": False,
        "files": inputs,
        "note": "2-layer minimal-cortex 8k plastic pilot: parent deterministic assets + frozen 8k "
                "dev ruler v1; literal parent episode plan; 16-token shingle audit 0 hits for both "
                "budget prefixes; no frozen v1/v2 task file is bundled or opened",
    }
    inner_path = p2.ART2 / "bundle_manifest.json"
    inner_path.write_text(json.dumps(inner, indent=1) + "\n", encoding="utf-8")
    rel_all = rel_files + ["runs/plastic_8k_2l/bundle_manifest.json"]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    with tarfile.open(tmp, "w:gz", compresslevel=5) as tf:
        for f in rel_all:
            tf.add(ROOT / f, arcname=f"plastic_8k_2l/{f}")
    tmp.replace(out_path)
    files_manifest = [{"path": f, "sha256": sha256_file(ROOT / f), "bytes": (ROOT / f).stat().st_size}
                      for f in rel_all]
    outer = {
        "schema": "plastic_8k_2l_bundle_manifest_v1",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "card": p2.CARD_2L,
        "bundle": str(out_path.relative_to(ROOT)).replace("\\", "/"),
        "bundle_bytes": out_path.stat().st_size, "bundle_sha256": sha256_file(out_path),
        "n_files": len(files_manifest), "files": files_manifest,
        "dev_tasks_v1_sha256": meta["tasks_sha256"],
        "parent_bundle": "dist/plastic_8k.tgz (untouched, self-contained 2L bundle)",
        "note": "unpack at the instance root -> plastic_8k_2l/ ; cd plastic_8k_2l && "
                "bash rental_plastic_2l_run.sh [--budget full]",
    }
    (ROOT / "dist" / "plastic_8k_2l_manifest.json").write_text(json.dumps(outer, indent=1) + "\n",
                                                               encoding="utf-8")
    print(f"[bundle-2l] wrote {out_path} ({outer['bundle_bytes']/1e6:.1f} MB, {len(files_manifest)} files, "
          f"sha {outer['bundle_sha256'][:12]}) in {time.time()-t0:.1f}s", flush=True)
    return outer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "dist" / "plastic_8k_2l.tgz"))
    ap.add_argument("--config-only", action="store_true")
    args = ap.parse_args()
    if args.config_only:
        p = write_config_json()
        print(f"[bundle-2l] wrote {p}")
        return
    build(Path(args.out))


if __name__ == "__main__":
    main()
