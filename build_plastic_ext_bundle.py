#!/usr/bin/env python3
"""build_plastic_ext_bundle.py — assemble dist/plastic_8k_ext_episodes.tgz (card t_b6002d79).

Bundles the extension of the 8k plastic pilot for a rented 24 GB GPU: code, protocol
addendum, runbook, one-shot runner, tests, the frozen 8k development ruler v1 (unchanged) and
v2 (recall_para + recall_role), the precomputed extension episode plans + leakage audit, the
parent deterministic training assets, the 29 held-out book token arrays (eval/leakage only),
tokenized v2_8k train/val data, the 8k tokenizer and local smoke/sanity results. The parent
bundle dist/plastic_8k.tgz is left intact; this bundle is meant to be unpacked into the same
instance/directory as an already-run parent bundle (it needs runs/plastic_8k/p1/ckpt.pt, which
is p1_literal_only). No 16k frozen-suite task files and no book text are bundled.

Writes `dist/plastic_8k_ext_manifest.json` and `runs/gs8k_dev/ext/bundle_ext_manifest.json`
inside the bundle.

Usage: python3.13 build_plastic_ext_bundle.py [--out dist/plastic_8k_ext_episodes.tgz]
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
import episodes_8k_ext as E  # noqa: E402
import plastic_8k as p8  # noqa: E402
import plastic_8k_ext as PX  # noqa: E402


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
    "rental_plastic_ext_run.sh", "PLASTIC_EXT_RUNBOOK.md", "plastic_8k_ext_protocol.md",
    "PLASTIC_RUNBOOK.md", "plastic_8k_protocol.md",
    "plastic_8k.py", "plastic_8k_ext.py", "episodes_8k_ext.py",
    "build_gs_8k_dev.py", "build_gs_8k_dev_v2.py", "train_cortex.py",
    "general_semantics.py", "general_semantics_v2.py", "stats_conventions.py", "corpus_v2.py",
    "requirements-rental.txt",
    "configs/plastic_8k.json", "configs/gs8k_dev.json", "configs/gs8k_dev_v2.json",
    "configs/plastic_8k_ext.json",
    "tests/test_plastic_8k.py", "tests/test_plastic_8k_episodes.py",
]
ART_FILES = [
    "runs/gs8k_dev/train_boundaries.json", "runs/gs8k_dev/windows.json",
    "runs/gs8k_dev/episodes.npz", "runs/gs8k_dev/leakage.json",
    "runs/gs8k_dev/heldout_books.npz",
    "runs/gs8k_dev/ext/episodes_ext.npz", "runs/gs8k_dev/ext/episodes_ext_random.npz",
    "runs/gs8k_dev/ext/leakage_ext.json",
]
DATA_FILES = [
    "corpus_v2/v2_8k/train.bin", "corpus_v2/v2_8k/val.bin", "corpus_v2/v2_8k/meta.json",
    "corpus_v2/bpe_8k.json", "corpus_v2/meta.json",
    "general_semantics_8k_dev_tasks.jsonl", "general_semantics_8k_dev_tasks.meta.json",
    "general_semantics_8k_dev_v2_tasks.jsonl", "general_semantics_8k_dev_v2_tasks.meta.json",
]
SMOKE_FILES = ([f"runs/plastic_8k/smoke/smoke_{a}.json" for a in p8.ARMS]
               + ["runs/plastic_8k/sanity.json"]
               + [f"runs/plastic_8k_ext/smoke/smoke_ext_{a}.json" for a in PX.EXT_ARMS]
               + ["runs/plastic_8k_ext/sanity.json"])


def write_config_json():
    """Documentation copy of the extension constants (tests / reviewers); code is authoritative."""
    eng = json.loads((ROOT / "general_semantics_8k_dev_v2_tasks.meta.json").read_text(encoding="utf-8"))
    plan_meta = E.load_plan(E.PLAN_MIXED)["meta"]
    rnd_meta = E.load_plan(E.PLAN_RANDOM)["meta"]
    cfg = {
        "schema": "plastic_8k_ext_config_v1",
        "note": "documentation mirror of the extension constants in episodes_8k_ext.py / plastic_8k_ext.py",
        "card": "t_b6002d79", "parent_card": "t_b68d52d0",
        "arms": {
            "p1_literal_only": "parent p1 run (parent episodes.npz, 100% literal) — reused, not retrained",
            "p1_mixed": {"model_arm": "p1", "ep_plan": "mixed",
                         "desc": PX.EXT_ARMS["p1_mixed"]["desc"]},
            "p1_random_episodes": {"model_arm": "p1", "ep_plan": "random",
                                   "desc": PX.EXT_ARMS["p1_random_episodes"]["desc"]},
            "p2_mixed": {"model_arm": "p2", "ep_plan": "mixed", "optional": True,
                         "desc": PX.EXT_ARMS["p2_mixed"]["desc"]},
        },
        "dose": {"steps": p8.STEPS, "tokens_per_step": p8.TOKENS_PER_STEP,
                 "tokens_total": p8.TOKENS_TOTAL, "seed": p8.SEED, "ep_beta": p8.EP_BETA,
                 "ntp_slots": p8.NTP_SLOTS, "ep_slots": p8.EP_SLOTS, "ep_len": p8.EP_LEN},
        "episodes_ext": {
            "schema": E.SCHEMA, "data_seed_ext": E.DATA_SEED_EXT,
            "variants": list(E.VARIANT_NAMES),
            "mix_keep": list(E.MIX_KEEP), "mix_probs_doc": E.MIX_PROBS_DOC,
            "role_ids": list(E.ROLE_IDS), "role_strs": list(E.ROLE_STRS), "k_roles": E.K_ROLES,
            "sep_id": E.SEP_ID, "sentinel_id": E.SENTINEL_ID,
            "para_short_band": list(E.PARA_SHORT_BAND),
            "ab_long_back": E.AB_LONG_BACK, "ab_bind_gap": E.AB_BIND_GAP,
            "ab_short_back": E.AB_SHORT_BACK,
            "n_irregular_families": len(E.IRREGULAR_FAMILIES),
            "n_synonym_groups": len(E.SYN_GROUPS),
            "mixed_plan": {k: plan_meta[k] for k in ("variant_counts", "n_fallback", "n_fallback_by_variant",
                                                     "n_wide_region_abstract", "kind_counts")},
            "random_plan": {k: rnd_meta[k] for k in ("variant_counts", "n_fallback")},
        },
        "dev_ruler_v2": {"schema": eng["schema"], "tasks_sha256": eng["tasks_sha256"],
                         "v1_tasks_sha256": eng["v1_tasks_sha256"], "n_tasks": eng["n_tasks"],
                         "families": eng["families"], "primary_family": eng["primary_family"],
                         "extension_primary_family": eng["extension_primary_family"],
                         "para_relation_counts": eng["para_relation_counts"],
                         "constants": eng["constants"], "mde": eng["mde"]},
        "confirmatory_comparisons": [list(x) for x in PX.CONFIRM_COMPARISONS],
        "ext_primary_family": PX.EXT_PRIMARY_FAMILY, "abstract_family": PX.ABSTRACT_FAMILY,
    }
    p = ROOT / "configs" / "plastic_8k_ext.json"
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
    inputs = {f: {"sha256": sha256_file(ROOT / f), "bytes": (ROOT / f).stat().st_size} for f in rel_files}
    eng = json.loads((ROOT / "general_semantics_8k_dev_v2_tasks.meta.json").read_text(encoding="utf-8"))
    eng_v1 = json.loads((ROOT / "general_semantics_8k_dev_tasks.meta.json").read_text(encoding="utf-8"))
    leak = json.loads((ROOT / "runs/gs8k_dev/ext/leakage_ext.json").read_text(encoding="utf-8"))
    inner = {
        "schema": "plastic_8k_ext_input_manifest_v1",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "card": "t_b6002d79", "parent_card": "t_b68d52d0",
        "constants": {"steps": p8.STEPS, "tokens_per_step": p8.TOKENS_PER_STEP,
                      "tokens_total": p8.TOKENS_TOTAL, "seed": p8.SEED, "ep_beta": p8.EP_BETA,
                      "data_seed_ext": E.DATA_SEED_EXT, "role_ids": list(E.ROLE_IDS),
                      "mix_probs_doc": E.MIX_PROBS_DOC, "sentinel_id": p8.SENTINEL_ID},
        "dev_tasks_sha256": eng["tasks_sha256"], "dev_ruler_schema": eng["schema"],
        "dev_v1_tasks_sha256": eng_v1["tasks_sha256"],
        "episodes_ext_sha256": p8.sha_or_none(E.PLAN_MIXED),
        "episodes_ext_random_sha256": p8.sha_or_none(E.PLAN_RANDOM),
        "leakage_ext": {k: leak["plans"][k] for k in ("mixed", "random")},
        "frozen_16k_suite_included": False,
        "parent_bundle_required": "dist/plastic_8k.tgz (parent p1 checkpoint = p1_literal_only)",
        "files": inputs,
        "note": "extension episodes built only from corpus_v2/v2_8k/train.bin tokens + pre-registered "
                "role glyphs; 16-token shingle audit vs the 29 dev books = 0 hits; 8k dev ruler v2 is "
                "eval-only; frozen v1 ruler unchanged",
    }
    inner_path = E.EXT_ART / "bundle_ext_manifest.json"
    inner_path.write_text(json.dumps(inner, indent=1) + "\n", encoding="utf-8")
    rel_all = rel_files + ["runs/gs8k_dev/ext/bundle_ext_manifest.json"]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    with tarfile.open(tmp, "w:gz", compresslevel=5) as tf:
        for f in rel_all:
            tf.add(ROOT / f, arcname=f"plastic_8k_ext/{f}")
    tmp.replace(out_path)
    files_manifest = [{"path": f, "sha256": sha256_file(ROOT / f), "bytes": (ROOT / f).stat().st_size}
                      for f in rel_all]
    outer = {
        "schema": "plastic_8k_ext_bundle_manifest_v1",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "card": "t_b6002d79",
        "bundle": str(out_path.relative_to(ROOT)).replace("\\", "/"),
        "bundle_bytes": out_path.stat().st_size, "bundle_sha256": sha256_file(out_path),
        "n_files": len(files_manifest), "files": files_manifest,
        "dev_tasks_v1_sha256": eng_v1["tasks_sha256"], "dev_tasks_v2_sha256": eng["tasks_sha256"],
        "note": "unpack at the instance root alongside an already-run parent plastic_8k bundle -> "
                "plastic_8k_ext/ ; cd plastic_8k_ext && bash rental_plastic_ext_run.sh",
    }
    (ROOT / "dist" / "plastic_8k_ext_manifest.json").write_text(json.dumps(outer, indent=1) + "\n", encoding="utf-8")
    print(f"[bundle-ext] wrote {out_path} ({outer['bundle_bytes']/1e6:.1f} MB, {len(files_manifest)} files, "
          f"sha {outer['bundle_sha256'][:12]}) in {time.time()-t0:.1f}s", flush=True)
    return outer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "dist" / "plastic_8k_ext_episodes.tgz"))
    args = ap.parse_args()
    build(Path(args.out))


if __name__ == "__main__":
    main()
