#!/usr/bin/env python3
"""build_plastic_8k_arch_bundle.py — assemble dist/plastic_8k_arch.tgz + manifest (card t_aba6bdfd).

Self-contained rental bundle for the architecture-reform extension: the parent pilot bundle
contents (code, frozen 8k dev ruler, deterministic training assets, tokenized v2_8k data,
parent smoke/sanity evidence) PLUS the arch module, protocol addendum, runbook, one-shot
runner, configs and tests. The parent bundle dist/plastic_8k.tgz and its manifest are NOT
rebuilt or modified. No 16k frozen-suite files and no book text are bundled.

Usage: python3.13 build_plastic_8k_arch_bundle.py [--out dist/plastic_8k_arch.tgz]
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import tarfile
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import plastic_8k as p8  # noqa: E402
import plastic_8k_arch as pa  # noqa: E402


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


CODE_FILES = ["rental_plastic_arch_run.sh", "PLASTIC_ARCH_RUNBOOK.md", "plastic_8k_arch_protocol.md",
              "plastic_8k_protocol.md", "plastic_8k_arch.py", "plastic_8k.py", "build_gs_8k_dev.py",
              "train_cortex.py", "general_semantics.py", "stats_conventions.py", "corpus_v2.py",
              "requirements-rental.txt", "PLASTIC_RUNBOOK.md", "rental_plastic_run.sh",
              "configs/plastic_8k_arch.json", "configs/plastic_8k.json", "configs/gs8k_dev.json",
              "tests/test_plastic_8k_arch.py", "tests/test_plastic_8k.py"]
ART_FILES = ["runs/gs8k_dev/train_boundaries.json", "runs/gs8k_dev/windows.json",
             "runs/gs8k_dev/episodes.npz", "runs/gs8k_dev/leakage.json",
             "runs/gs8k_dev/heldout_books.npz"]
DATA_FILES = ["corpus_v2/v2_8k/train.bin", "corpus_v2/v2_8k/val.bin", "corpus_v2/v2_8k/meta.json",
              "corpus_v2/bpe_8k.json", "corpus_v2/meta.json",
              "general_semantics_8k_dev_tasks.jsonl", "general_semantics_8k_dev_tasks.meta.json"]
SMOKE_FILES = ([f"runs/plastic_8k/smoke/smoke_{a}.json" for a in p8.ARMS] + ["runs/plastic_8k/sanity.json"]
               + [f"runs/plastic_8k_arch/smoke/smoke_{a}.json" for a in pa.ARCH_ARMS]
               + ["runs/plastic_8k_arch/sanity.json"])
PREFIX = "plastic_8k_arch"
INNER_MANIFEST = "runs/gs8k_dev/arch_bundle_manifest.json"


def write_config_json():
    """Documentation mirror of the pre-registered arch constants (tests assert equality)."""
    dev_meta = json.loads(p8.DEV_META.read_text(encoding="utf-8"))
    cfg = {
        "schema": "plastic_8k_arch_config_v1",
        "note": "documentation mirror of the module constants in plastic_8k_arch.py (and the frozen "
                "parent constants in plastic_8k.py); code constants are authoritative",
        "card": pa.ARCH_CARD,
        "parent_card": "t_b68d52d0",
        "param_budget": pa.PARAM_BUDGET,
        "layouts": {
            "hybrid_replace": {
                "variant": "V1/V3",
                "replace_blocks": list(pa.HYB_REPLACE_BLOCKS),
                "d_ff": pa.HYB_D_FF,
                "note": "attention sublayer (ln1/qkv/proj) of blocks 1 & 4 replaced by the parent "
                        "FastWeightLayer (bio or generic) in the attention slot; MLPs+residuals kept; "
                        "blocks 0,2,3,5 exact CortexBlock; d_ff solved for the 14,658,832 envelope",
            },
            "attn_min": {
                "variant": "V2/V3",
                "window": pa.AMIN_WINDOW,
                "d_ff": pa.AMIN_D_FF,
                "plastic_layers": list(pa.AMIN_PLASTIC_LAYERS),
                "note": "causal local-window-32 attention in all 6 blocks (identical params) + "
                        "FastWeightLayer side-path after every block (only long-range channel); "
                        "d_ff solved for the 14,658,832 envelope",
            },
        },
        "arms": {a: {k: v for k, v in pa.ARCH_SPECS[a].items()} for a in pa.ARCH_ARMS},
        "params": {a: pa.analytic_param_breakdown(a) for a in pa.ALL_ARMS},
        "flops_per_token": {a: pa.flops_per_token(a)["total"] for a in pa.ALL_ARMS},
        "flops_per_token_detail": {a: pa.flops_per_token(a) for a in pa.ALL_ARMS},
        "parent_arms": list(pa.PARENT_ARMS),
        "arch_arms": list(pa.ARCH_ARMS),
        "bio_arms": list(pa.BIO_ARMS),
        "generic_counterpart": dict(pa.COUNTERPART),
        "primary_comparisons": [list(x) for x in pa.PRIMARY_COMPARISONS],
        "secondary_opponents": list(pa.SECONDARY_OPPONENTS),
        "harm_families": list(pa.HARM_FAMILIES),
        "plugs": {a: list(pa.ARCH_PLUGS[a]) for a in pa.ARCH_ARMS},
        "dose": {"steps": p8.STEPS, "ntp_slots": p8.NTP_SLOTS, "ep_slots": p8.EP_SLOTS,
                 "tokens_per_step": p8.TOKENS_PER_STEP, "tokens_total": p8.TOKENS_TOTAL,
                 "ep_len": p8.EP_LEN, "ep_chunks": p8.EP_CHUNKS, "ctx": p8.CTX,
                 "seed": p8.SEED, "data_seed": p8.DATA_SEED, "ep_beta": p8.EP_BETA},
        "optim": {"lr": p8.LR, "lr_min": p8.LR_MIN, "warmup": p8.WARMUP, "weight_decay": p8.WD,
                  "betas": [p8.BETA1, p8.BETA2], "grad_clip": p8.GRAD_CLIP, "ckpt_every": p8.CKPT_EVERY,
                  "val_every": p8.VAL_EVERY_DEFAULT, "val_eval_batches": p8.VAL_EVAL_BATCHES,
                  "val_batch": p8.VAL_BATCH},
        "episodes": {"sentinel_id": p8.SENTINEL_ID, "long_dist": list(p8.LONG_DIST),
                     "short_dist": list(p8.SHORT_DIST), "q_min": p8.EP_Q_MIN},
        "plastic_core_unchanged": {"heads": p8.PLASTIC_H, "dk": p8.DK, "dv": p8.DV, "kwta": p8.KWTA,
                                   "lam_f": p8.LAM_F, "lam_s": p8.LAM_S, "lam_tag": p8.LAM_TAG,
                                   "gate_a_init": p8.GATE_A_INIT, "gate_b_init": p8.GATE_B_INIT,
                                   "generic_lam_init": p8.GENERIC_LAM_INIT,
                                   "generic_beta_init": p8.GENERIC_BETA_INIT, "norm_eps": p8.NORM_EPS},
        "dev_ruler": {"schema": dev_meta["schema"], "tasks_sha256": dev_meta["tasks_sha256"],
                      "n_tasks": dev_meta["n_tasks"], "families": dev_meta["families"],
                      "primary_family": dev_meta["primary_family"],
                      "held_out_ids": dev_meta["split"]["held_out_ids"]},
    }
    p = ROOT / "configs" / "plastic_8k_arch.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(cfg, indent=1) + "\n", encoding="utf-8")
    return p


def _frozen_git_bytes(relpath: str):
    """Bytes of a parent file that another card may have uncommitted edits to in the worktree.

    The arch bundle must carry the FROZEN parent module (parent bundle manifest sha). If a
    sibling card has uncommitted worktree edits to a parent file, the bundle takes the frozen
    bytes from the parent bundle dist/plastic_8k.tgz (verified against
    dist/plastic_8k_manifest.json), falling back to `git show HEAD:<path>`; otherwise the
    worktree file is used. Returns (bytes, source) or (None, None) to use the worktree.
    """
    p = ROOT / relpath
    man = ROOT / "dist" / "plastic_8k_manifest.json"
    parent_tgz = ROOT / "dist" / "plastic_8k.tgz"
    if not man.exists() or not p.exists():
        return None, None
    entries = {f["path"]: f for f in json.loads(man.read_text(encoding="utf-8"))["files"]}
    if relpath not in entries:
        return None, None
    want = entries[relpath]["sha256"]
    work = p.read_bytes()
    if hashlib.sha256(work).hexdigest() == want:
        return None, None                          # worktree already is the frozen file
    b = None
    src = None
    if parent_tgz.exists():
        try:
            with tarfile.open(parent_tgz, "r:gz") as tf:
                for cand in (f"plastic_8k/{relpath}", relpath):
                    try:
                        b = tf.extractfile(cand).read()
                        src = f"parent bundle {parent_tgz.name}"
                        break
                    except KeyError:
                        continue
        except Exception:
            b = None
    if b is None or hashlib.sha256(b).hexdigest() != want:
        import subprocess
        out = subprocess.run(["git", "show", f"HEAD:{relpath}"], cwd=str(ROOT), capture_output=True)
        if out.returncode != 0:
            raise SystemExit(f"cannot recover frozen version of {relpath}; refusing to bundle an "
                             f"uncommitted sibling edit")
        b = out.stdout
        src = "git HEAD"
    if hashlib.sha256(b).hexdigest() != want:
        raise SystemExit(f"frozen {relpath} sha != parent manifest sha; refusing to bundle")
    return b, f"{src} (matches parent bundle manifest)"


def build(out_path: Path):
    t0 = time.time()
    write_config_json()
    rel_files = CODE_FILES + ART_FILES + DATA_FILES + SMOKE_FILES
    missing = [f for f in rel_files if not (ROOT / f).exists()]
    if missing:
        raise SystemExit(f"missing bundle inputs: {missing}")
    frozen = {}
    frozen_src = {}
    for f in rel_files:
        b, src = _frozen_git_bytes(f)
        if b is not None:
            frozen[f] = b
            frozen_src[f] = src
    inputs = {}
    for f in rel_files:
        if f in frozen:
            inputs[f] = {"sha256": hashlib.sha256(frozen[f]).hexdigest(), "bytes": len(frozen[f]),
                         "source": frozen_src[f] + " (worktree has sibling-card edits)"}
        else:
            p = ROOT / f
            inputs[f] = {"sha256": sha256_file(p), "bytes": p.stat().st_size}
    dev_meta = json.loads(p8.DEV_META.read_text(encoding="utf-8"))
    created = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    inner = {
        "schema": "plastic_8k_arch_input_manifest_v1",
        "created_utc": created,
        "card": pa.ARCH_CARD,
        "parent_card": "t_b68d52d0",
        "constants": {"steps": p8.STEPS, "tokens_per_step": p8.TOKENS_PER_STEP,
                      "tokens_total": p8.TOKENS_TOTAL, "seed": p8.SEED, "lr": p8.LR,
                      "ep_beta": p8.EP_BETA, "sentinel_id": p8.SENTINEL_ID,
                      "param_budget": pa.PARAM_BUDGET, "hyb_d_ff": pa.HYB_D_FF,
                      "hyb_replace_blocks": list(pa.HYB_REPLACE_BLOCKS),
                      "amin_d_ff": pa.AMIN_D_FF, "amin_window": pa.AMIN_WINDOW,
                      "arch_arms": list(pa.ARCH_ARMS), "parent_arms": list(pa.PARENT_ARMS)},
        "dev_tasks_sha256": dev_meta["tasks_sha256"],
        "dev_ruler_schema": dev_meta["schema"],
        "frozen_16k_suite_included": False,
        "files": inputs,
        "note": "from-scratch training only; no existing checkpoint is bundled or loaded; frozen 8k "
                "development ruler is eval-only; data are train/val v2_8k only; parent bundle "
                "dist/plastic_8k.tgz is separate and untouched",
    }
    inner_bytes = (json.dumps(inner, indent=1) + "\n").encode("utf-8")
    rel_all = rel_files + [INNER_MANIFEST]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    with tarfile.open(tmp, "w:gz", compresslevel=5) as tf:
        for f in rel_files:
            arc = f"{PREFIX}/{f}"
            if f in frozen:
                ti = tarfile.TarInfo(name=arc)
                ti.size = len(frozen[f])
                ti.mtime = int(time.time())
                ti.mode = 0o644
                tf.addfile(ti, io.BytesIO(frozen[f]))
            else:
                tf.add(ROOT / f, arcname=arc)
        ti = tarfile.TarInfo(name=f"{PREFIX}/{INNER_MANIFEST}")
        ti.size = len(inner_bytes)
        ti.mtime = int(time.time())
        tf.addfile(ti, io.BytesIO(inner_bytes))
    tmp.replace(out_path)
    files_manifest = []
    for f in rel_files:
        if f in frozen:
            files_manifest.append({"path": f, "sha256": hashlib.sha256(frozen[f]).hexdigest(),
                                   "bytes": len(frozen[f]), "source": frozen_src[f]})
        else:
            files_manifest.append({"path": f, "sha256": sha256_file(ROOT / f),
                                   "bytes": (ROOT / f).stat().st_size})
    files_manifest.append({"path": INNER_MANIFEST,
                           "sha256": hashlib.sha256(inner_bytes).hexdigest(), "bytes": len(inner_bytes)})
    outer = {
        "schema": "plastic_8k_arch_bundle_manifest_v1",
        "created_utc": created,
        "card": pa.ARCH_CARD,
        "bundle": str(out_path.relative_to(ROOT)).replace("\\", "/"),
        "bundle_bytes": out_path.stat().st_size,
        "bundle_sha256": sha256_file(out_path),
        "n_files": len(files_manifest),
        "files": files_manifest,
        "dev_tasks_sha256": dev_meta["tasks_sha256"],
        "note": f"unpack at the instance root -> {PREFIX}/ ; cd {PREFIX} && bash rental_plastic_arch_run.sh "
                "(self-contained: includes the parent pilot files/assets; parent bundle untouched)",
    }
    (ROOT / "dist" / "plastic_8k_arch_manifest.json").write_text(json.dumps(outer, indent=1) + "\n",
                                                                 encoding="utf-8")
    print(f"[arch-bundle] wrote {out_path} ({outer['bundle_bytes']/1e6:.1f} MB, {len(files_manifest)} files, "
          f"sha {outer['bundle_sha256'][:12]}) in {time.time()-t0:.1f}s", flush=True)
    return outer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "dist" / "plastic_8k_arch.tgz"))
    args = ap.parse_args()
    build(Path(args.out))


if __name__ == "__main__":
    main()
