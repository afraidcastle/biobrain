#!/usr/bin/env python3
"""E8b — E8 language-integration autopsy (card t_25452719).

Read-only autopsy of E8 (`plastic_8k_2l_e8.py`, card t_9baf70e6): why did the active
engram bank readout harm language (+0.053 BPB vs plain) while gateoff/stateoff restored
plain?  Three outputs:
  1. decompose  — offline full-artifact decomposition (full eval JSONs + train_log.jsonl)
  2. alpha      — local fast-checkpoint forward autopsy (read-only alpha sweep of the
                  engram readout + activation/logit/weight diagnostics)
  3. summarize  — hypothesis ranking + intervention decision -> results.{json,md}

E8b never trains, never edits E8 files/checkpoints/frozen data, never rents/pushes.
Fast-checkpoint numbers are labelled FAST_DIAGNOSTIC_NOT_SEMANTIC_EVIDENCE.
See plastic_8k_2l_e8b_protocol.md (pre-registered) and configs/plastic_8k_2l_e8b.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
CARD = "t_25452719"
PARENT_CARD = "t_9baf70e6"
PROTOCOL = "plastic_8k_2l_e8b_protocol.md"
ART = ROOT / "runs" / "plastic_8k_2l_e8b"
E8_ART = ROOT / "runs" / "plastic_8k_2l_e8"
ARCH = ROOT / "_archive" / "remote_e8_20261226"
FULL_RUNS = ARCH / "runs" / "plastic_8k_2l_e8" / "full"
CFG_PATH = ROOT / "configs" / "plastic_8k_2l_e8b.json"
BPT = 3.705
LN2 = math.log(2.0)
SEED = 20261224
FAST_LABEL = ("FAST_DIAGNOSTIC_NOT_SEMANTIC_EVIDENCE — local 300-step fast checkpoints "
              "(1,228,800 tokens, far below Chinchilla); read-only forward autopsy only")
FULL_LABEL = ("SINGLE-SEED PILOT at the pre-registered ~140M-token budget (E8 full, "
              "retrospective decomposition; not new confirmatory evidence)")

ARMS = ["e8-capture", "e8-capture-off", "e8-p0-obj001", "e8-p1-obj001"]
PLUGS = {
    "e8-capture": ["slow_off", "fast_off", "gateoff", "stateoff"],
    "e8-capture-off": ["fast_off", "gateoff", "stateoff"],
    "e8-p1-obj001": ["gateoff", "gate1", "stateoff", "randomwrite"],
    "e8-p0-obj001": [],
}


# ------------------------------------------------------------------ small utilities
def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha_or_none(p):
    p = Path(p)
    return sha256_file(p) if p.exists() else None


def read_json(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def write_json(p, obj):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(_jsonable(obj), indent=1), encoding="utf-8")


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return o


def load_cfg():
    return read_json(CFG_PATH)


def exact_mcnemar_p(n10: int, n01: int) -> float:
    n = n10 + n01
    if n == 0:
        return 1.0
    k = min(n10, n01)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / (2.0 ** n)
    return float(min(1.0, 2.0 * tail))


def sign_test_two_sided(n_pos: int, n_neg: int) -> float:
    n = n_pos + n_neg
    if n == 0:
        return 1.0
    k = min(n_pos, n_neg)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / (2.0 ** n)
    return float(min(1.0, 2.0 * tail))


def block_bootstrap_ci(deltas, n_boot: int = 4000, seed: int = 1234, alpha: float = 0.05):
    d = np.asarray(deltas, dtype=float)
    n = len(d)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = d[idx].mean(axis=1)
    lo = float(np.quantile(means, alpha / 2))
    hi = float(np.quantile(means, 1 - alpha / 2))
    return [lo, hi]


def lm_block_summary_from_rows(rows):
    nt = sum(int(r["n_tokens"]) for r in rows)
    nll = float(sum(float(r["nll"]) for r in rows))
    top1 = float(sum(float(r["top1"]) * int(r["n_tokens"]) for r in rows) / max(nt, 1))
    return {"n_blocks": len(rows), "n_tokens": int(nt), "nll": nll,
            "mean_nll_per_token": nll / max(nt, 1),
            "bpb": nll / max(nt, 1) / LN2 / BPT, "top1": top1}


def family_from_rows(ev, fam):
    rows = ev["families"][fam]["rows"]
    if fam == "lm_block":
        return lm_block_summary_from_rows(rows)
    if fam == "cloze_mc":
        n = len(rows)
        cor = int(sum(int(r["correct"]) for r in rows))
        return {"n": n, "correct": cor, "acc": cor / max(n, 1),
                "mean_gold_nll_per_token": float(np.mean([r["nll_per_token"] for r in rows]))}
    if fam == "cloze_open":
        n = len(rows)
        cor = int(sum(int(r["correct"]) for r in rows))
        return {"n": n, "correct": cor, "acc": cor / max(n, 1),
                "first_token_top1": int(sum(int(r["first_token_top1"]) for r in rows)),
                "mean_nll_per_token": float(np.mean([r["nll_per_token"] for r in rows]))}
    if fam.startswith("recall_"):
        n = len(rows)
        cor = int(sum(int(r["correct"]) for r in rows))
        return {"n": n, "correct": cor, "acc": cor / max(n, 1),
                "first_token_top1": int(sum(int(r["first_token_top1"]) for r in rows)),
                "mean_nll_per_token": float(np.mean([r["nll_per_token"] for r in rows]))}
    raise ValueError(fam)


def block_delta_stats(rows_a, rows_b):
    by = {r["id"]: r for r in rows_b}
    deltas, rec = [], []
    for r in rows_a:
        rb = by[r["id"]]
        d = float(r["bpb"]) - float(rb["bpb"])
        deltas.append(d)
        rec.append({"id": r["id"], "book": r.get("book"), "n_tokens": int(r["n_tokens"]),
                    "bpb_a": float(r["bpb"]), "bpb_b": float(rb["bpb"]), "delta": d})
    nt = sum(x["n_tokens"] for x in rec)
    mean_d = float(sum(x["delta"] * x["n_tokens"] for x in rec) / max(nt, 1))
    pos = int(sum(1 for d in deltas if d > 0))
    neg = int(sum(1 for d in deltas if d < 0))
    return {
        "mean_delta_bpb": mean_d,
        "median_delta_bpb": float(np.median(deltas)),
        "min_delta_bpb": float(np.min(deltas)),
        "max_delta_bpb": float(np.max(deltas)),
        "n_blocks": len(deltas),
        "n_blocks_worse": pos,
        "n_blocks_better": neg,
        "sign_test_p": sign_test_two_sided(pos, neg),
        "n_blocks_delta_gt_0.02": int(sum(1 for d in deltas if d > 0.02)),
        "n_blocks_delta_lt_-0.02": int(sum(1 for d in deltas if d < -0.02)),
        "boot_ci": block_bootstrap_ci(deltas),
        "deltas": deltas,
        "rows": rec,
    }


def recall_compare(rows_a, rows_b):
    ba = {r["id"]: int(r["correct"]) for r in rows_a}
    bb = {r["id"]: int(r["correct"]) for r in rows_b}
    ids = sorted(set(ba) & set(bb))
    n = len(ids)
    a_cor = sum(ba[i] for i in ids)
    b_cor = sum(bb[i] for i in ids)
    n10 = sum(1 for i in ids if ba[i] == 1 and bb[i] == 0)
    n01 = sum(1 for i in ids if ba[i] == 0 and bb[i] == 1)
    return {"n": n, "a_correct": int(a_cor), "b_correct": int(b_cor),
            "a_acc": a_cor / max(n, 1), "b_acc": b_cor / max(n, 1),
            "diff_pp": 100.0 * (a_cor - b_cor) / max(n, 1),
            "n10": int(n10), "n01": int(n01),
            "mcnemar_exact_p": exact_mcnemar_p(n10, n01)}


# ------------------------------------------------------------------ step 1: decompose
def load_full_evals():
    ed = FULL_RUNS / "evals"
    out = {}
    for p in sorted(ed.glob("eval_*.json")):
        d = read_json(p)
        key = d["arm"] if d.get("plug") is None else f'{d["arm"]}@{d["plug"]}'
        out[key] = d
    return out


def decompose_cmd(args=None):
    ART.mkdir(parents=True, exist_ok=True)
    cfg = load_cfg()
    evs = load_full_evals()
    res_full = read_json(ROOT / "plastic_8k_2l_e8_results_full.json")
    plain = evs["e8-p0-obj001"]

    # anchor: saved eval rows vs saved results_full summaries vs results json arms
    anchor_problems = []
    for key, ev in evs.items():
        arm = ev["arm"]
        plug = ev.get("plug")
        for fam in ["cloze_open", "cloze_mc", "recall_far", "recall_near", "lm_block"]:
            comp = family_from_rows(ev, fam)
            summ = ev["families"][fam]["summary"]
            if fam == "lm_block":
                if abs(round(comp["bpb"], 5) - float(summ["bpb"])) > 1e-4:
                    anchor_problems.append(f"{key} lm_block bpb rows {comp['bpb']:.6f} vs summary {summ['bpb']}")
            else:
                if comp["correct"] != int(summ["correct"]):
                    anchor_problems.append(f"{key} {fam} correct rows {comp['correct']} vs summary {summ['correct']}")
        if plug is None:
            s = res_full["arms"][arm]["summaries"][fam] if "summaries" in res_full["arms"][arm] and fam in res_full["arms"][arm]["summaries"] else None
            # results_full arms summaries may be under 'summaries'
    # compare results_full arm summaries
    rf_arms = res_full["arms"]
    for arm in ARMS:
        ev = evs[arm]
        comp = family_from_rows(ev, "lm_block")
        arm_block = rf_arms[arm].get("summaries", {})
        if "lm_block" in arm_block:
            sb = arm_block["lm_block"].get("bpb")
            if sb is not None and abs(round(comp["bpb"], 5) - float(sb)) > 1e-4:
                anchor_problems.append(f"results_full {arm} lm_block bpb {sb} vs eval rows {comp['bpb']:.5f}")
        # plugs in results_full
        for plug in PLUGS[arm]:
            key = f"{arm}@{plug}"
            if key in res_full.get("plugs", {}):
                pb = res_full["plugs"][key]["summaries"]["lm_block"]["bpb"]
                comp_p = family_from_rows(evs[key], "lm_block")
                if abs(round(comp_p["bpb"], 5) - float(pb)) > 1e-4:
                    anchor_problems.append(f"results_full plug {key} bpb {pb} vs eval rows {comp_p['bpb']:.5f}")

    # tables
    families = ["cloze_open", "cloze_mc", "recall_far", "recall_near", "lm_block"]
    arms_table = {}
    for arm in ARMS:
        ev = evs[arm]
        row = {"params": ev["params"], "added_params": ev["added_params"],
               "checkpoint_sha256": ev["checkpoint_sha256"], "train_step": ev["train_step"],
               "summaries": {f: family_from_rows(ev, f) for f in families}}
        tr = read_json(FULL_RUNS / arm / "train.json")
        row["train"] = {k: tr.get(k) for k in ["train_seconds", "tok_per_s", "peak_vram_mib",
                                               "tokens_seen", "step", "lam_ep"]}
        vp = FULL_RUNS / "val" / f"val_{arm}.json"
        if vp.exists():
            v = read_json(vp)
            row["val"] = {k: v.get(k) for k in ["val_nll", "val_top1", "val_bpb", "n_tokens",
                                                "step", "checkpoint_sha256"]}
        arms_table[arm] = row

    # per-arm/plug tables + deltas vs plain
    entries = {}
    for key, ev in evs.items():
        s = {f: family_from_rows(ev, f) for f in families}
        s_plain = {f: family_from_rows(plain, f) for f in families}
        deltas = {"lm_block_bpb": s["lm_block"]["bpb"] - s_plain["lm_block"]["bpb"]}
        for f in ["cloze_open", "cloze_mc", "recall_far", "recall_near"]:
            deltas[f + "_pp"] = 100.0 * (s[f]["acc"] - s_plain[f]["acc"])
        lm_d = block_delta_stats(ev["families"]["lm_block"]["rows"],
                                 plain["families"]["lm_block"]["rows"])
        entries[key] = {"arm": ev["arm"], "plug": ev.get("plug"),
                        "plug_description": ev.get("plug_description"),
                        "summaries": s, "delta_vs_plain": deltas,
                        "lm_block_block_delta_vs_plain": lm_d,
                        "plugs": ({"recall_far_vs_learned": recall_compare(evs[key]["families"]["recall_far"]["rows"],
                                                                          evs[ev["arm"]]["families"]["recall_far"]["rows"])}
                                  if ev.get("plug") is not None else None)}

    # capture decomposition
    def _bpb(ev):
        return family_from_rows(ev, "lm_block")["bpb"]

    def _decomp(arm, learned_key, slow_off_key, fast_off_key, gateoff_key, stateoff_key):
        p_bpb = _bpb(plain)
        B = {"learned": _bpb(evs[learned_key])}
        for nm, k in [("slow_off", slow_off_key), ("fast_off", fast_off_key),
                      ("gateoff", gateoff_key), ("stateoff", stateoff_key)]:
            B[nm] = _bpb(evs[k]) if k else None
        H_total = B["learned"] - p_bpb
        out = {
            "arm": arm, "bpb_plain": p_bpb, "bpb": B,
            "H_total": H_total,
            "H_fast_only": (B["slow_off"] - p_bpb) if B["slow_off"] is not None else None,
            "H_slow_only": (B["fast_off"] - p_bpb) if B["fast_off"] is not None else None,
            "H_alloff_gateoff": B["gateoff"] - p_bpb,
            "H_alloff_stateoff": (B["stateoff"] - p_bpb) if B["stateoff"] is not None else None,
            "D_fast": (B["learned"] - B["slow_off"]) if B["slow_off"] is not None else None,
            "D_slow": (B["learned"] - B["fast_off"]) if B["fast_off"] is not None else None,
            "D_all": B["learned"] - B["gateoff"],
        }
        if B["slow_off"] is not None and B["fast_off"] is not None:
            out["interaction_I"] = out["D_fast"] + out["D_slow"] - out["D_all"]
        if abs(H_total) > 1e-12:
            out["shares_of_H_total"] = {k: (v / H_total if v is not None else None)
                                        for k, v in [("D_fast", out.get("D_fast")),
                                                     ("D_slow", out.get("D_slow")),
                                                     ("interaction_I", out.get("interaction_I")),
                                                     ("H_alloff_gateoff", out["H_alloff_gateoff"])]}
        return out

    capture_decomp = _decomp("e8-capture", "e8-capture", "e8-capture@slow_off",
                             "e8-capture@fast_off", "e8-capture@gateoff", "e8-capture@stateoff")
    capture_off_decomp = _decomp("e8-capture-off", "e8-capture-off", None,
                                 None, "e8-capture-off@gateoff", "e8-capture-off@stateoff")
    capture_off_decomp["off_plug_consistency"] = {
        k: entries[k]["summaries"]["lm_block"]["bpb"]
        for k in ["e8-capture-off@fast_off", "e8-capture-off@gateoff",
                  "e8-capture-off@stateoff"]}
    capture_decomp["off_plug_consistency"] = {
        k: entries[k]["summaries"]["lm_block"]["bpb"]
        for k in ["e8-capture@gateoff", "e8-capture@stateoff"]}

    # trunk integrity: readout-off vs plain, block paired stats
    def _trunk(arm_key, plain_key="e8-p0-obj001"):
        a = evs[arm_key]["families"]["lm_block"]["rows"]
        b = evs[plain_key]["families"]["lm_block"]["rows"]
        st = block_delta_stats(a, b)
        st.pop("rows", None)
        return st

    trunk = {
        "capture@gateoff_vs_plain": _trunk("e8-capture@gateoff"),
        "capture@stateoff_vs_plain": _trunk("e8-capture@stateoff"),
        "capture-off@gateoff_vs_plain": _trunk("e8-capture-off@gateoff"),
        "capture-off@stateoff_vs_plain": _trunk("e8-capture-off@stateoff"),
        "capture@slow_off_vs_plain": _trunk("e8-capture@slow_off"),
        "capture@fast_off_vs_plain": _trunk("e8-capture@fast_off"),
        "capture@gateoff_vs_capture-off@gateoff": _trunk("e8-capture@gateoff", "e8-capture-off@gateoff"),
        "learned_capture_vs_plain": _trunk("e8-capture"),
        "learned_capture-off_vs_plain": _trunk("e8-capture-off"),
    }

    # recall plugs decomposition (counts + discordance vs learned)
    recall_decomp = {}
    for key, ev in evs.items():
        if ev.get("plug") is None:
            continue
        arm = ev["arm"]
        cmp_learned = recall_compare(ev["families"]["recall_far"]["rows"],
                                     evs[arm]["families"]["recall_far"]["rows"])
        cmp_plain = recall_compare(ev["families"]["recall_far"]["rows"],
                                   plain["families"]["recall_far"]["rows"])
        recall_decomp[key] = {
            "arm": arm, "plug": ev["plug"],
            "recall_far_plug_vs_learned": cmp_learned,
            "recall_far_plug_vs_plain": cmp_plain,
            "recall_far_plug_acc": family_from_rows(ev, "recall_far")["acc"],
            "recall_near_plug_vs_learned": recall_compare(
                ev["families"]["recall_near"]["rows"], evs[arm]["families"]["recall_near"]["rows"]),
        }

    # val table
    val_table = {}
    for arm in ARMS:
        vp = FULL_RUNS / "val" / f"val_{arm}.json"
        if vp.exists():
            v = read_json(vp)
            val_table[arm] = {k: v.get(k) for k in ["val_nll", "val_top1", "val_bpb", "step",
                                                    "checkpoint_sha256", "n_tokens"]}
    # fast eval anchor (saved fast checkpoints sha vs saved fast eval json)
    fast_eval_anchor = {}
    for arm in ["e8-capture", "e8-capture-off", "e8-p0-obj001"]:
        ck = E8_ART / "fast" / arm / "ckpt.pt"
        evp = E8_ART / "fast" / "evals" / f"eval_{arm}.json"
        ev = read_json(evp)
        fast_eval_anchor[arm] = {
            "ckpt_sha256": sha_or_none(ck),
            "eval_checkpoint_sha256": ev.get("checkpoint_sha256"),
            "match": sha_or_none(ck) == ev.get("checkpoint_sha256"),
            "lm_block_bpb_29_saved": ev["families"]["lm_block"]["summary"]["bpb"],
            "recall_far_correct_saved": ev["families"]["recall_far"]["summary"]["correct"],
            "cloze_mc_correct_saved": ev["families"]["cloze_mc"]["summary"]["correct"],
        }

    # fast checkpoints vs E8 fast results json arm summaries
    res_fast = read_json(ROOT / "plastic_8k_2l_e8_results_fast.json")
    fast_anchor_vs_results = {}
    for arm in ["e8-capture", "e8-capture-off", "e8-p0-obj001", "e8-p1-obj001"]:
        ev = read_json(E8_ART / "fast" / "evals" / f"eval_{arm}.json")
        rs = res_fast["arms"][arm]["summaries"]["lm_block"]["bpb"]
        fast_anchor_vs_results[arm] = {
            "lm_block_bpb_eval": ev["families"]["lm_block"]["summary"]["bpb"],
            "lm_block_bpb_results_fast": rs,
            "match": abs(float(ev["families"]["lm_block"]["summary"]["bpb"]) - float(rs)) < 1e-5,
            "recall_far_eval": ev["families"]["recall_far"]["summary"]["correct"],
            "recall_far_results_fast": res_fast["arms"][arm]["summaries"]["recall_far"]["correct"],
        }

    out = {
        "schema": "plastic_8k_2l_e8b_decomposition_v1",
        "created_utc": now_utc(),
        "card": CARD,
        "protocol": PROTOCOL,
        "evidence_label": FULL_LABEL,
        "anchor_ok": len(anchor_problems) == 0,
        "anchor_problems": anchor_problems,
        "granularity": {
            "note": cfg["decomposition"]["granularity_note"],
            "lm_block_rows_per_eval": 29,
            "lm_block_tokens_per_row": 8192,
            "per_token_or_position_nll_available": False,
            "position_dependence_testable": False,
        },
        "arms": arms_table,
        "entries": entries,
        "capture_decomposition": capture_decomp,
        "capture_off_decomposition": capture_off_decomp,
        "trunk_integrity": trunk,
        "recall_decomposition": recall_decomp,
        "val_table": val_table,
        "fast_eval_anchor": fast_eval_anchor,
        "fast_anchor_vs_results": fast_anchor_vs_results,
        "reading_chain": {
            "plain_bpb": _bpb(plain),
            "capture_bpb": _bpb(evs["e8-capture"]),
            "capture_off_bpb": _bpb(evs["e8-capture-off"]),
            "capture_gateoff_bpb": _bpb(evs["e8-capture@gateoff"]),
            "capture_off_gateoff_bpb": _bpb(evs["e8-capture-off@gateoff"]),
            "capture_slow_off_bpb": _bpb(evs["e8-capture@slow_off"]),
            "capture_fast_off_bpb": _bpb(evs["e8-capture@fast_off"]),
        },
    }
    write_json(ART / "decompose.json", out)
    print(f"[e8b-decompose] wrote {ART / 'decompose.json'} anchor_ok={out['anchor_ok']} "
          f"problems={len(anchor_problems)}")
    print(f"[e8b-decompose] capture H_total={capture_decomp['H_total']:+.5f} "
          f"D_fast={capture_decomp['D_fast']:+.5f} D_slow={capture_decomp['D_slow']:+.5f} "
          f"H_alloff={capture_decomp['H_alloff_gateoff']:+.5f} "
          f"capture-off H_total={capture_off_decomp['H_total']:+.5f} "
          f"H_alloff={capture_off_decomp['H_alloff_gateoff']:+.5f}")
    return out


# ------------------------------------------------------------------ step 1b: train logs
def _parse_train_log(path):
    recs, vals = [], []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if "ce_ntp" not in r:
            vals.append({"step": int(r["step"]), "val_nll": float(r["val_nll"]),
                         "val_top1": float(r["val_top1"])})
            continue
        flat = {}
        for k, v in (r.get("stats") or {}).items():
            kk = k[len("Lengram."):] if k.startswith("Lengram.") else k
            flat["s." + kk] = float(v)
        for k, v in (r.get("weight_norms") or {}).items():
            if isinstance(v, (int, float)):
                flat["w." + k] = float(v)
            elif isinstance(v, list) and all(isinstance(x, (int, float)) for x in v):
                flat["w." + k + ".sum"] = float(sum(v))
        rec = {"step": int(r["step"]), "lr": float(r.get("lr", 0.0)),
               "elapsed_s": float(r.get("elapsed_s", 0.0)),
               "tok_per_s": float(r.get("tok_per_s", 0.0))}
        for k in ["ce_ntp", "ce_ep", "ce_long", "ce_short", "loss", "lam_ep"]:
            if k in r and r[k] is not None:
                rec[k] = float(r[k])
        rec.update(flat)
        recs.append(rec)
    return recs, vals


def _lin_slope_per_1k(steps, vals):
    x = (np.asarray(steps, dtype=float) - float(steps[0])) / 1000.0
    y = np.asarray(vals, dtype=float)
    if len(x) < 2 or np.allclose(x, x[0]):
        return 0.0
    return float(np.polyfit(x, y, 1)[0])


def trainlogs_cmd(args=None):
    ART.mkdir(parents=True, exist_ok=True)
    cfg = load_cfg()
    anchors_steps = cfg["decomposition"]["train_log_anchor_steps"]
    tail_frac = float(cfg["decomposition"]["tail_frac"])
    gap_thr = float(cfg["decomposition"]["gap_onset_threshold_bpb"])
    recs = {}
    vhist = {}
    for arm in ARMS:
        recs[arm], vhist[arm] = _parse_train_log(FULL_RUNS / arm / "train_log.jsonl")
    steps0 = [r["step"] for r in recs["e8-p0-obj001"]]
    steps_ok = all([r["step"] for r in recs[a]] == steps0 for a in ARMS)
    fields = sorted(set().union(*[set(r.keys()) for r in recs["e8-capture"]]))
    metric_fields = [k for k in fields if k.startswith("s.") or k.startswith("w.")]

    def ce(arm, step):
        return {r["step"]: r for r in recs[arm]}.get(step, {}).get("ce_ntp")

    p0_by = {r["step"]: r for r in recs["e8-p0-obj001"]}
    out = {"schema": "plastic_8k_2l_e8b_trainlogs_v1", "created_utc": now_utc(),
           "card": CARD, "steps_aligned_all_arms": bool(steps_ok),
           "anchors_requested": anchors_steps, "arms": {}}

    for arm in ARMS:
        rs = recs[arm]
        steps = [r["step"] for r in rs]
        n = len(rs)
        i0 = int(math.floor((1.0 - tail_frac) * n))
        tail = rs[i0:]
        tail_mean = {}
        for k in metric_fields + ["ce_ntp", "ce_ep", "ce_long", "ce_short", "loss", "lr"]:
            vals = [r[k] for r in tail if k in r]
            if vals:
                tail_mean[k] = float(np.mean(vals))
        # also final record values
        final = {k: rs[-1].get(k) for k in ["step", "ce_ntp", "ce_ep", "ce_long", "ce_short", "loss"]}
        first = {k: rs[0].get(k) for k in ["step", "ce_ntp", "ce_ep", "ce_long", "ce_short", "loss"]}
        # anchors nearest logged step
        anchors = []
        for target in anchors_steps:
            best_i = min(range(n), key=lambda i: abs(steps[i] - target))
            r = rs[best_i]
            entry = {"target_step": int(target), "step": int(r["step"])}
            for k in ["ce_ntp", "ce_ep", "ce_long", "ce_short", "loss"]:
                entry[k] = r.get(k)
            for k in metric_fields:
                if k in r:
                    entry[k] = r[k]
            anchors.append(entry)
        # slopes last 25%
        slopes = {}
        ranges = {}
        for k in metric_fields:
            vals = [r[k] for r in tail if k in r]
            tsteps = [r["step"] for r in tail if k in r]
            if len(vals) >= 2:
                slopes[k] = _lin_slope_per_1k(tsteps, vals)
                ranges[k] = {"first": float(vals[0]), "last": float(vals[-1]),
                             "min": float(min(vals)), "max": float(max(vals)),
                             "mean": float(np.mean(vals))}
        # weight norms init vs final
        wn_growth = {}
        for k in sorted([x for x in metric_fields if x.startswith("w.")]):
            v0 = next((r[k] for r in rs if k in r), None)
            v1 = rs[-1].get(k)
            if v0 is not None and v1 is not None:
                wn_growth[k] = {"first": float(v0), "last": float(v1),
                                "ratio": float(v1 / v0) if abs(v0) > 1e-12 else None}
        # gap vs plain
        gap = None
        if arm in ("e8-capture", "e8-capture-off", "e8-p1-obj001"):
            gaps = []
            for r in rs:
                p = p0_by.get(r["step"])
                if p is None or r.get("ce_ntp") is None or p.get("ce_ntp") is None:
                    continue
                g = (r["ce_ntp"] - p["ce_ntp"]) / LN2 / BPT
                gaps.append((r["step"], g))
            onset = None
            for idx, (st, g) in enumerate(gaps):
                if g >= gap_thr and all(g2 >= gap_thr for _, g2 in gaps[idx:]):
                    onset = int(st)
                    break
            tail_g = [g for st, g in gaps if st >= steps[i0]]
            gap = {"final_gap_bpb": float(gaps[-1][1]) if gaps else None,
                   "tail_mean_gap_bpb": float(np.mean(tail_g)) if tail_g else None,
                   "min_gap_bpb": float(min(g for _, g in gaps)) if gaps else None,
                   "max_gap_bpb": float(max(g for _, g in gaps)) if gaps else None,
                   "onset_step_gap_ge_thr_persistent": onset,
                   "threshold_bpb": gap_thr,
                   "n_points": len(gaps)}
        # correlation of gap with engram metrics (capture/capture-off)
        corr = {}
        if gap is not None:
            gaps = []
            for r in rs:
                p = p0_by.get(r["step"])
                if p is not None and r.get("ce_ntp") is not None and p.get("ce_ntp") is not None:
                    gaps.append(((r["ce_ntp"] - p["ce_ntp"]) / LN2 / BPT, r))
            gv = np.array([g for g, _ in gaps], dtype=float)
            for k in metric_fields:
                if not k.startswith("s."):
                    continue
                xv = np.array([r.get(k, np.nan) for _, r in gaps], dtype=float)
                m = np.isfinite(xv)
                if m.sum() > 3 and np.std(xv[m]) > 1e-12 and np.std(gv[m]) > 1e-12:
                    corr[k] = float(np.corrcoef(xv[m], gv[m])[0, 1])
        out["arms"][arm] = {
            "n_records": n, "first_step": int(steps[0]), "last_step": int(steps[-1]),
            "first_record": first, "final_record": final,
            "tail_n_records": len(tail), "tail_mean": tail_mean,
            "anchors": anchors, "slopes_last25_per_1k_steps": slopes,
            "ranges_last25": ranges, "weight_norm_growth": wn_growth,
            "gap_vs_plain": gap, "gap_metric_pearson_r": corr,
        }
    # capture vs capture-off gap
    cap = {r["step"]: r for r in recs["e8-capture"]}
    off = {r["step"]: r for r in recs["e8-capture-off"]}
    gaps_co = []
    for st in steps0:
        if st in cap and st in off and cap[st].get("ce_ntp") is not None and off[st].get("ce_ntp") is not None:
            gaps_co.append((st, (cap[st]["ce_ntp"] - off[st]["ce_ntp"]) / LN2 / BPT))
    i0 = int(math.floor((1 - tail_frac) * len(gaps_co)))
    out["gap_capture_minus_capture_off"] = {
        "final_gap_bpb": float(gaps_co[-1][1]),
        "tail_mean_gap_bpb": float(np.mean([g for _, g in gaps_co[i0:]])),
        "min_gap_bpb": float(min(g for _, g in gaps_co)),
        "max_gap_bpb": float(max(g for _, g in gaps_co)),
        "points_at_selected_steps": [
            {"step": st, "gap_bpb": g} for st, g in gaps_co
            if st in (anchors_steps + [steps0[-1]])],
    }
    # val trajectory (every 2000 steps) per arm and vs plain
    p0_val = {v["step"]: v["val_nll"] for v in vhist["e8-p0-obj001"]}
    out["val_trajectory"] = {}
    for arm in ARMS:
        pts = []
        for v in vhist[arm]:
            pv = p0_val.get(v["step"])
            pts.append({"step": v["step"], "val_nll": v["val_nll"], "val_top1": v["val_top1"],
                        "delta_val_nll_vs_plain": (v["val_nll"] - pv) if pv is not None else None})
        out["val_trajectory"][arm] = pts
    write_json(ART / "trainlogs.json", out)
    print(f"[e8b-trainlogs] wrote {ART / 'trainlogs.json'} aligned={steps_ok}")
    for arm in ARMS:
        a = out["arms"][arm]
        g = a["gap_vs_plain"]
        print(f"  {arm}: final ce_ntp={a['final_record']['ce_ntp']:.4f} "
              f"gap={None if g is None else round(g['final_gap_bpb'], 4)} "
              f"onset={None if g is None else g['onset_step_gap_ge_thr_persistent']}")
    return out


# ------------------------------------------------------------------ CLI (step 1 first)
def _cmd_dump_config(args=None):
    print(json.dumps(load_cfg(), indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser(description="E8b — E8 language-integration autopsy")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ["dump-config", "decompose", "trainlogs", "alpha", "summarize", "audit", "sanity"]:
        p = sub.add_parser(name)
        if name == "alpha":
            p.add_argument("--arm", default=None, help="single arm (default: all)")
            p.add_argument("--stage", default="all", choices=["all", "sweep", "diag"])
            p.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    if args.cmd == "dump-config":
        _cmd_dump_config(args)
    elif args.cmd == "decompose":
        decompose_cmd(args)
    elif args.cmd == "trainlogs":
        trainlogs_cmd(args)
    elif args.cmd == "alpha":
        alpha_cmd(args)
    elif args.cmd == "summarize":
        summarize_cmd(args)
    elif args.cmd == "audit":
        audit_cmd(args)
    elif args.cmd == "sanity":
        sanity_cmd(args)
    return 0


# ------------------------------------------------------------------ step 2: fast alpha autopsy
DIAG_FIELDS = [
    "gate", "r_fast_norm", "r_slow_norm", "total_r_norm", "x_norm",
    "out_total_norm", "out_fast_norm", "out_slow_norm", "ratio",
    "cos_out_x", "cos_slow_x", "cos_slow_fast", "cos_fast_slow_out",
]


def _load_fast_ckpt(arm):
    import torch
    import plastic_8k_2l_e8 as e8m
    ck_path = E8_ART / "fast" / arm / "ckpt.pt"
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    model = e8m.build_model_from_cfg(cfg)
    model.load_state_dict(ck["model"])
    if model.head.weight.data_ptr() != model.tok_emb.weight.data_ptr():
        raise RuntimeError("tied weights broken after load_state_dict")
    model.eval()
    return model, cfg, ck, ck_path


class _CaptureRunner:
    """Read-only chunk forward that returns pre-engram hidden and the exact engram
    output split into fast (`w_out(gate*r)`) and slow (`w_out.detach()(gate*r_slow)`)
    components (their sum equals the original output bit-for-bit up to float rounding).
    """

    def __init__(self, model):
        self.model = model
        self.eng = getattr(model, "engram", None)
        self.has_eng = self.eng is not None

    def forward_chunk(self, xc, state=None):
        import torch
        import torch.nn.functional as F
        model = self.model
        B, T = xc.shape
        if not self.has_eng:
            pos = torch.arange(T, device=xc.device)
            x = model.drop(model.tok_emb(xc) + model.pos_emb(pos)[None, :, :])
            for blk in model.blocks:
                x = blk(x)
            xf = x.float() if x.dtype != torch.float32 else x
            h = model.ln_f(xf)
            logits = model.head(h)
            dv = 64
            return {"logits": logits, "x_pre": xf, "x_out": xf,
                    "out_fast": torch.zeros_like(xf), "out_slow": torch.zeros_like(xf),
                    "gate": torch.zeros(B, T), "r_ref": torch.zeros(B, T, dv),
                    "r_slow": torch.zeros(B, T, dv), "new_state": None,
                    "layer_stats": {}}
        eng = self.eng
        recs = []
        orig_sr = eng.slow_readout
        def sr(q, gate, w2, r_ref=None, flags=None):
            rs, raw = orig_sr(q, gate, w2, r_ref=r_ref, flags=flags)
            recs.append((gate.detach(), None if r_ref is None else r_ref.detach(), rs.detach()))
            return rs, raw
        eng.slow_readout = sr
        cap = {}
        def fhook(mod, args, output):
            cap["x_pre"] = args[0].detach()
            cap["x_out"] = output[0].detach()
        hh = eng.register_forward_hook(fhook)
        try:
            logits, h, new_state, layer_stats = model.forward_chunk(xc, state=state, flags=None)
        finally:
            hh.remove()
            del eng.slow_readout
        x_pre = cap["x_pre"].float()
        x_out = cap["x_out"].float()
        out_total = x_out - x_pre
        gate = torch.cat([r[0] for r in recs], dim=0).view(B, T)
        r_ref = torch.cat([r[1] for r in recs], dim=0).view(B, T, -1).float()
        r_slow = torch.cat([r[2] for r in recs], dim=0).view(B, T, -1).float()
        out_slow = F.linear(r_slow, eng.w_out.weight.detach().float())
        out_fast = out_total - out_slow
        return {"logits": logits, "x_pre": x_pre, "x_out": x_out,
                "out_fast": out_fast, "out_slow": out_slow, "gate": gate,
                "r_ref": r_ref, "r_slow": r_slow, "new_state": new_state,
                "layer_stats": layer_stats}


def _token_diag(rec):
    import torch.nn.functional as F
    xp = rec["x_pre"].float()
    ot = rec["x_out"].float() - xp
    of = rec["out_fast"].float()
    os_ = rec["out_slow"].float()
    g = rec["gate"].float()
    rref = rec["r_ref"].float()
    rsl = rec["r_slow"].float()
    B, T, d = xp.shape
    dv = rref.shape[-1]
    rn = rref.norm(dim=-1)
    rsn = rsl.norm(dim=-1)
    out = {
        "gate": g.reshape(-1),
        "r_fast_norm": (g * rn).reshape(-1),
        "r_slow_norm": rsn.reshape(-1),
        "total_r_norm": (g.unsqueeze(-1) * rref + rsl).norm(dim=-1).reshape(-1),
        "x_norm": xp.norm(dim=-1).reshape(-1),
        "out_total_norm": ot.norm(dim=-1).reshape(-1),
        "out_fast_norm": of.norm(dim=-1).reshape(-1),
        "out_slow_norm": os_.norm(dim=-1).reshape(-1),
        "ratio": (ot.norm(dim=-1) / xp.norm(dim=-1).clamp(min=1e-6)).reshape(-1),
        "cos_out_x": F.cosine_similarity(ot.reshape(-1, d), xp.reshape(-1, d), dim=-1),
        "cos_slow_x": F.cosine_similarity(os_.reshape(-1, d), xp.reshape(-1, d), dim=-1),
        "cos_slow_fast": F.cosine_similarity(rsl.reshape(-1, dv), rref.reshape(-1, dv), dim=-1),
        "cos_fast_slow_out": F.cosine_similarity(of.reshape(-1, d), os_.reshape(-1, d), dim=-1),
    }
    return {k: v.detach().cpu().numpy().astype(np.float64) for k, v in out.items()}


class _DiagAcc:
    def __init__(self):
        self.all = {k: [] for k in DIAG_FIELDS}
        self.active = {k: [] for k in DIAG_FIELDS}

    def add(self, arrs, active_mask):
        for k in DIAG_FIELDS:
            self.all[k].append(arrs[k])
            m = active_mask
            if m is not None and bool(m.any()):
                self.active[k].append(arrs[k][m])

    def add_points(self, arrs, idxs):
        for k in DIAG_FIELDS:
            if idxs:
                self.all[k].append(arrs[k][np.asarray(idxs, dtype=int)])


def _dist_summary(arrs, thresholds):
    x = np.concatenate(arrs) if arrs else np.array([], dtype=float)
    if x.size == 0:
        return {"n": 0}
    q = np.quantile(x, [0.1, 0.5, 0.9])
    d = {"n": int(x.size), "mean": float(x.mean()), "sd": float(x.std()),
         "q10": float(q[0]), "q50": float(q[1]), "q90": float(q[2]),
         "min": float(x.min()), "max": float(x.max())}
    if thresholds:
        d["frac_gt"] = {str(t): float((x > t).mean()) for t in thresholds}
    return d


def _diag_summary(acc, cfg):
    rt = cfg["fast_autopsy"]["ratio_thresholds"]
    gt = cfg["fast_autopsy"]["gate_thresholds"]
    out = {}
    for scope, store in [("all_tokens", acc.all), ("active_chunks_chunkidx_ge_1", acc.active)]:
        out[scope] = {}
        for k in DIAG_FIELDS:
            th = gt if k == "gate" else (rt if k in ("ratio", "gate_x_ratio_unused") else None)
            out[scope][k] = _dist_summary(store[k], th)
    return out


def _add_layer_stats(store, stats):
    for k, v in (stats or {}).items():
        if isinstance(v, (int, float)):
            store.setdefault(k, []).append(float(v))


def _layer_stats_summary(store):
    out = {}
    for k, vals in store.items():
        a = np.asarray(vals, dtype=float)
        out[k] = {"mean": float(a.mean()), "sd": float(a.std()), "n_chunks": int(a.size)}
    return out


class _LogitAcc:
    def __init__(self):
        self.n = 0
        self.sum_dlog = 0.0
        self.sum_logit_off = 0.0
        self.sum_logit_on = 0.0
        self.sum_dnll = 0.0
        self.sum_kl = 0.0
        self.top1_agree = 0
        self.gold_on = 0
        self.gold_off = 0
        self.dnll = []

    def add_batch(self, lon, loff, y):
        import torch
        lon = lon.float()
        loff = loff.float()
        lp_on = torch.log_softmax(lon, dim=-1)
        lp_off = torch.log_softmax(loff, dim=-1)
        nll_on = -lp_on.gather(-1, y[:, None]).squeeze(-1)
        nll_off = -lp_off.gather(-1, y[:, None]).squeeze(-1)
        dnll = nll_on - nll_off
        dlog = lon - loff
        kl = (lp_off.exp() * (lp_off - lp_on)).sum(-1)
        N = int(lon.shape[0])
        self.n += N
        self.sum_dlog += float(dlog.norm(dim=-1).sum())
        self.sum_logit_off += float(loff.norm(dim=-1).sum())
        self.sum_logit_on += float(lon.norm(dim=-1).sum())
        self.sum_dnll += float(dnll.sum())
        self.sum_kl += float(kl.sum())
        self.top1_agree += int((lon.argmax(-1) == loff.argmax(-1)).sum())
        self.gold_on += int((lon.argmax(-1) == y).sum())
        self.gold_off += int((loff.argmax(-1) == y).sum())
        self.dnll.extend([float(x) for x in dnll.tolist()])

    def summary(self):
        if self.n == 0:
            return {"n_tokens": 0}
        dn = np.asarray(self.dnll, dtype=float)
        n = self.n
        return {
            "n_tokens": int(n),
            "mean_dlogit_norm": self.sum_dlog / n,
            "mean_logit_norm_off": self.sum_logit_off / n,
            "mean_logit_norm_on": self.sum_logit_on / n,
            "dlogit_to_logit_norm_ratio": (self.sum_dlog / max(self.sum_logit_off, 1e-12)),
            "top1_agreement_rate_on_vs_off": self.top1_agree / n,
            "mean_dnll_on_minus_off": self.sum_dnll / n,
            "median_dnll_on_minus_off": float(np.median(dn)),
            "frac_tokens_dnll_gt_0_readout_hurts": float((dn > 0).mean()),
            "frac_tokens_dnll_lt_0_readout_helps": float((dn < 0).mean()),
            "mean_kl_off_to_on": self.sum_kl / n,
            "gold_top1_on": int(self.gold_on),
            "gold_top1_off": int(self.gold_off),
        }


def _weight_diag(model, mcfg):
    import torch
    import plastic_8k as p8
    import plastic_8k_2l_e8 as e8m
    keys_keep = ("tok_emb.weight", "pos_emb.weight", "blocks.0.qkv.weight",
                 "blocks.0.fc1.weight", "blocks.0.proj.weight", "blocks.1.qkv.weight",
                 "ln_f.weight", "head.weight")

    def collect(m):
        sd = m.state_dict()
        out = {}
        for k, v in sd.items():
            if k.startswith("engram.") or k in keys_keep:
                t = v.detach().float()
                if t.numel() <= 1:
                    out[k] = {"norm": float(t.abs().reshape(-1)[0]),
                              "value": float(t.reshape(-1)[0]), "numel": int(t.numel())}
                else:
                    out[k] = {"norm": float(t.norm()), "numel": int(t.numel())}
        return out

    fin = collect(model)
    p8.seed_all(int(mcfg.get("seed", SEED)))
    fresh = e8m.build_model_from_cfg(mcfg)
    ini = collect(fresh)
    rep = {}
    for k in sorted(fin):
        b = fin[k]
        a = ini.get(k)
        e = {"numel": b.get("numel"), "init_norm": (a["norm"] if a else None),
             "final_norm": b["norm"],
             "ratio_final_over_init": (b["norm"] / a["norm"]) if a and abs(a["norm"]) > 1e-12 else None,
             "abs_growth": (b["norm"] - a["norm"]) if a else None}
        if "value" in b:
            e["init_value"] = a.get("value") if a else None
            e["final_value"] = b["value"]
        rep[k] = e
    return rep


def _pairs_for_arm(arm, cfg):
    fa = cfg["fast_autopsy"]
    conds = []
    if arm == "e8-p0-obj001":
        conds = [("total:1.0", "total", 1.0), ("total:0.0", "total", 0.0)]
    else:
        for a in fa["alpha_total_grid"]:
            conds.append((f"total:{a}", "total", float(a)))
        if arm in fa["alpha_slow_arms"]:
            for a in fa["alpha_slow_grid"]:
                conds.append((f"slow:{a}", "slow", float(a)))
        if arm in fa["alpha_fast_arms"]:
            for a in fa["alpha_fast_grid"]:
                conds.append((f"fast:{a}", "fast", float(a)))
    pair_of = {}
    for label, kind, a in conds:
        if kind == "total":
            af = as_ = a
        elif kind == "fast":
            af, as_ = a, 1.0
        elif kind == "slow":
            af, as_ = 1.0, a
        else:
            raise ValueError(kind)
        pair_of[label] = (round(float(af), 6), round(float(as_), 6))
    return conds, pair_of


def _rows_lm_summary(rows, n_tokens_key="n_tokens"):
    nt = sum(int(r[n_tokens_key]) for r in rows)
    nll = float(sum(float(r["nll"]) for r in rows))
    top1 = float(sum(float(r.get("top1", 0)) * int(r[n_tokens_key]) for r in rows) / max(nt, 1))
    return {"n_blocks": len(rows), "n_tokens": int(nt), "nll": nll,
            "mean_nll_per_token": nll / max(nt, 1),
            "bpb": nll / max(nt, 1) / LN2 / BPT, "top1": top1}


def _rows_recall_summary(rows):
    n = len(rows)
    cor = int(sum(int(r["correct"]) for r in rows))
    ft = int(sum(int(r["first_token_top1"]) for r in rows))
    mean_nll = float(np.mean([float(r["nll_per_token"]) for r in rows])) if n else None
    return {"n": n, "correct": cor, "acc": cor / max(n, 1),
            "first_token_top1": ft, "mean_nll_per_token": mean_nll}


def _alpha_arm(arm, cfg):
    import torch
    torch.set_num_threads(int(os.environ.get("E8B_THREADS", max(1, min(8, os.cpu_count() or 4)))))
    import torch.nn.functional as F
    import plastic_8k as p8
    import plastic_8k_2l_e8 as e8m
    fa = cfg["fast_autopsy"]
    t0 = time.time()
    model, mcfg, ck, ck_path = _load_fast_ckpt(arm)
    has_eng = getattr(model, "engram", None) is not None
    tasks, meta, by_fam, tsha = p8.load_dev_tasks()
    runner = _CaptureRunner(model)
    conds, pair_of = _pairs_for_arm(arm, cfg)
    labels = [c[0] for c in conds]
    pairs_all = sorted(set(pair_of.values()))
    anchor_labels = ["total:1.0", "total:0.0"]
    anchor_pairs = sorted(set(pair_of[l] for l in anchor_labels))
    plain = torch.device("cpu")

    # ---------------- lm_block (subset first N blocks for all pairs; anchors all 29)
    n_sub = int(fa["lm_block_subset_blocks"])
    lm_tasks = by_fam["lm_block"]
    rows_by_label = {l: [] for l in labels}
    anchor_rows = {l: [] for l in anchor_labels}
    diag_lm = _DiagAcc()
    stats_lm = {}
    logit_lm = _LogitAcc()
    t_lm = time.time()
    for bi, task in enumerate(lm_tasks):
        ids = [int(x) for x in task["ids"]]
        n_chunks = (len(ids) - 1) // p8.CTX
        state = None
        XL, OFL, OSL, YL = [], [], [], []
        for ci in range(n_chunks):
            a = ci * p8.CTX
            xc = torch.tensor([ids[a:a + p8.CTX]], dtype=torch.long)
            yc = torch.tensor([ids[a + 1:a + p8.CTX + 1]], dtype=torch.long)
            rec = runner.forward_chunk(xc, state)
            state = rec["new_state"]
            XL.append(rec["x_pre"][0].float())
            OFL.append(rec["out_fast"][0].float())
            OSL.append(rec["out_slow"][0].float())
            YL.append(yc[0])
            if bi < 2 and has_eng:
                arrs = _token_diag(rec)
                mask = np.full(arrs["gate"].shape[0], ci > 0, dtype=bool)
                diag_lm.add(arrs, mask)
                _add_layer_stats(stats_lm, rec["layer_stats"].get("engram", {}))
        X = torch.cat(XL, 0)
        OF = torch.cat(OFL, 0)
        OS = torch.cat(OSL, 0)
        Y = torch.cat(YL, 0)
        pairs_needed = pairs_all if bi < n_sub else anchor_pairs
        res_pairs = {}
        for pair in pairs_needed:
            af, as_ = pair
            out = af * OF + as_ * OS
            h = model.ln_f(X + out)
            logits = model.head(h).float()
            nll = float(F.cross_entropy(logits, Y, reduction="sum"))
            top1 = int((logits.argmax(-1) == Y).sum())
            res_pairs[pair] = {"nll": nll, "n_tokens": int(Y.numel()), "top1": top1}
        # logit decomposition on block 0 (learned vs readout-off), in 1024-token slices
        if bi == 0 and has_eng:
            for s in range(0, X.shape[0], 1024):
                xs = X[s:s + 1024]
                ys = Y[s:s + 1024]
                lon = model.head(model.ln_f(xs + OF[s:s + 1024] + OS[s:s + 1024])).float()
                loff = model.head(model.ln_f(xs)).float()
                logit_lm.add_batch(lon, loff, ys)
        for label, kind, a in conds:
            pair = pair_of[label]
            r = res_pairs.get(pair)
            if r is None:
                continue
            row = {"id": task["id"], "book": task["book"], **r}
            if bi < n_sub:
                rows_by_label[label].append(row)
            if label in anchor_labels:
                anchor_rows[label].append(row)
        if (bi + 1) % 5 == 0:
            print(f"[e8b-alpha] {arm} lm_block {bi + 1}/{len(lm_tasks)} "
                  f"({time.time() - t_lm:.1f}s)", flush=True)
    lm_elapsed = time.time() - t_lm

    # ---------------- recall_far (all 232 tasks, all conditions)
    t_rec = time.time()
    rec_rows = {l: [] for l in labels}
    diag_rec = _DiagAcc()
    diag_rec_ans = {k: [] for k in DIAG_FIELDS}
    stats_rec = {}
    logit_rec = _LogitAcc()
    n_logit_rec = int(fa["logit_decomp_recall_far_tasks"])
    for ti, task in enumerate(by_fam["recall_far"]):
        ids = [int(x) for x in task["ids"]]
        ans = [int(x) for x in task["answer_ids"]]
        seq = ids + ans[:-1]
        positions = [len(ids) - 1 + i for i in range(len(ans))]
        pos_map = {p: i for i, p in enumerate(positions)}
        vecs = [None] * len(ans)
        state = None
        for ci, (a, b) in enumerate(p8.end_aligned_chunks(len(seq), p8.CTX)):
            xc = torch.tensor([seq[a:b]], dtype=torch.long)
            rec = runner.forward_chunk(xc, state)
            state = rec["new_state"]
            T = b - a
            if has_eng:
                arrs = _token_diag(rec)
                mask = np.full(arrs["gate"].shape[0], ci > 0, dtype=bool)
                diag_rec.add(arrs, mask)
                _add_layer_stats(stats_rec, rec["layer_stats"].get("engram", {}))
                for p_local in range(T):
                    p = a + p_local
                    if p in pos_map:
                        for k in DIAG_FIELDS:
                            diag_rec_ans[k].append(arrs[k][p_local:p_local + 1])
            for p_local in range(T):
                p = a + p_local
                if p in pos_map:
                    vecs[pos_map[p]] = (rec["x_pre"][0, p_local].float(),
                                        rec["out_fast"][0, p_local].float(),
                                        rec["out_slow"][0, p_local].float())
        for label, kind, a_ in conds:
            af, as_ = pair_of[label]
            nll = 0.0
            preds = []
            for i in range(len(ans)):
                xp, ofv, osv = vecs[i]
                out = af * ofv + as_ * osv
                lg = model.head(model.ln_f(xp + out)).float()
                lp = torch.log_softmax(lg, dim=-1)
                nll += -float(lp[ans[i]])
                preds.append(int(lg.argmax()))
            exact = int(all(preds[i] == ans[i] for i in range(len(ans))))
            first = int(preds[0] == ans[0])
            rec_rows[label].append({"id": task["id"], "book": task["book"], "correct": exact,
                                    "first_token_top1": first, "nll": nll,
                                    "n_tokens": len(ans), "nll_per_token": nll / max(len(ans), 1),
                                    "pred_id": preds[0]})
        if ti < n_logit_rec and has_eng:
            lons, loffs, ys = [], [], []
            for i in range(len(ans)):
                xp, ofv, osv = vecs[i]
                lons.append(model.head(model.ln_f(xp + ofv + osv)).float())
                loffs.append(model.head(model.ln_f(xp)).float())
                ys.append(int(ans[i]))
            logit_rec.add_batch(torch.stack(lons, 0), torch.stack(loffs, 0),
                                torch.tensor(ys, dtype=torch.long))
        if (ti + 1) % 50 == 0:
            print(f"[e8b-alpha] {arm} recall_far {ti + 1}/232 ({time.time() - t_rec:.1f}s)",
                  flush=True)
    rec_elapsed = time.time() - t_rec

    # ---------------- recall_near diagnostics (all 87; single-chunk < 256 -> empty bank)
    diag_near = _DiagAcc()
    stats_near = {}
    if has_eng:
        for task in by_fam["recall_near"]:
            ids = [int(x) for x in task["ids"]]
            ans = [int(x) for x in task["answer_ids"]]
            seq = ids + ans[:-1]
            state = None
            for ci, (a, b) in enumerate(p8.end_aligned_chunks(len(seq), p8.CTX)):
                xc = torch.tensor([seq[a:b]], dtype=torch.long)
                rec = runner.forward_chunk(xc, state)
                state = rec["new_state"]
                arrs = _token_diag(rec)
                mask = np.full(arrs["gate"].shape[0], ci > 0, dtype=bool)
                diag_near.add(arrs, mask)
                _add_layer_stats(stats_near, rec["layer_stats"].get("engram", {}))

    # ---------------- cloze_mc (alpha-invariant: max seq len < ctx; fresh_no_read fast path)
    max_cloze_len = max(len(t["prompt_ids"]) + len(c) - 1
                        for t in by_fam["cloze_mc"] for c in t["candidate_ids"])
    if max_cloze_len >= p8.CTX:
        raise RuntimeError(f"cloze seq len {max_cloze_len} >= CTX; alpha-invariance assumption broken")

    class _Fresh(p8.StreamScorer):
        def _flags(self, ci):
            return {"fresh_no_read": True}

    t_cl = time.time()
    sc = _Fresh(model, plain, plug=None, use_amp=False)
    cl = p8.eval_family(sc, by_fam["cloze_mc"], "cloze_mc")
    cloze_summary = {"n": int(cl["summary"]["n"]), "correct": int(cl["summary"]["correct"]),
                     "acc": float(cl["summary"]["acc"]),
                     "mean_gold_nll_per_token": float(cl["summary"]["mean_gold_nll_per_token"]),
                     "alpha_invariant": True, "max_seq_len": int(max_cloze_len),
                     "elapsed_s": round(time.time() - t_cl, 1)}

    # ---------------- sweep summaries
    sweep = {}
    for label, kind, a in conds:
        rl = rows_by_label[label]
        rrec = rec_rows[label]
        entry = {
            "kind": kind, "alpha": float(a), "pair_af_as": list(pair_of[label]),
            "lm_block_subset": {**_rows_lm_summary(rl), "rows": rl},
            "recall_far": {**_rows_recall_summary(rrec), "rows": rrec},
            "cloze_mc": cloze_summary,
        }
        if label in anchor_labels:
            entry["lm_block_anchor_29"] = {**_rows_lm_summary(anchor_rows[label]),
                                            "rows": anchor_rows[label]}
        sweep[label] = entry

    # ---------------- diagnostics + weights
    diag = {
        "has_engram": has_eng,
        "lm_block_blocks_0_1": _diag_summary(diag_lm, cfg) if has_eng else None,
        "lm_block_layer_stats": _layer_stats_summary(stats_lm) if has_eng else None,
        "recall_far_all_tokens": _diag_summary(diag_rec, cfg) if has_eng else None,
        "recall_far_answer_positions": {
            k: _dist_summary(diag_rec_ans[k],
                             cfg["fast_autopsy"]["gate_thresholds"] if k == "gate"
                             else (cfg["fast_autopsy"]["ratio_thresholds"] if k == "ratio" else None))
            for k in DIAG_FIELDS
        } if has_eng else None,
        "recall_far_layer_stats": _layer_stats_summary(stats_rec) if has_eng else None,
        "recall_near_all_tokens": _diag_summary(diag_near, cfg) if has_eng else None,
        "recall_near_layer_stats": _layer_stats_summary(stats_near) if has_eng else None,
        "logit_decomp_lm_block0": logit_lm.summary() if has_eng else None,
        "logit_decomp_recall_far_first20": logit_rec.summary() if has_eng else None,
        "weights": _weight_diag(model, mcfg),
    }

    out = {
        "schema": "plastic_8k_2l_e8b_alpha_arm_v1",
        "created_utc": now_utc(),
        "card": CARD,
        "evidence_label": FAST_LABEL,
        "arm": arm,
        "checkpoint": str(ck_path.relative_to(ROOT)).replace("\\", "/"),
        "checkpoint_sha256": sha_or_none(ck_path),
        "train_step": int(ck["state"].get("step", -1)),
        "device": "cpu", "precision": "fp32",
        "tasks_sha256": tsha,
        "conditions": {"labels": labels, "pair_of": pair_of,
                       "total_grid": fa["alpha_total_grid"],
                       "slow_grid": fa["alpha_slow_grid"] if arm in fa["alpha_slow_arms"] else None,
                       "fast_grid": fa["alpha_fast_grid"] if arm in fa["alpha_fast_arms"] else None},
        "lm_block_subset_blocks": [t["id"] for t in lm_tasks[:n_sub]],
        "lm_block_anchor_labels": anchor_labels,
        "sweep": sweep,
        "diagnostics": diag,
        "elapsed_s": {"lm_block": round(lm_elapsed, 1), "recall_far": round(rec_elapsed, 1),
                      "cloze_mc": round(time.time() - t_cl, 1),
                      "total": round(time.time() - t0, 1)},
    }
    return out


def _merge_alpha(cfg):
    outdir = ART / "alpha"
    arm_files = {a: read_json(outdir / f"{a}.json") for a in cfg["fast_autopsy"]["arms"]
                 if (outdir / f"{a}.json").exists()}
    if len(arm_files) == 0:
        return None
    merged = {"schema": "plastic_8k_2l_e8b_alpha_sweep_v1", "created_utc": now_utc(),
              "card": CARD, "evidence_label": FAST_LABEL,
              "arms_present": sorted(arm_files.keys()),
              "pre_registered_subset": cfg["fast_autopsy"]["lm_block_subset_rule"],
              "arms": {}}
    for arm, d in arm_files.items():
        merged["arms"][arm] = {"sweep": d["sweep"], "checkpoint_sha256": d["checkpoint_sha256"],
                               "train_step": d["train_step"],
                               "elapsed_s": d["elapsed_s"]}
    # diagnostics separate file
    diag_all = {"schema": "plastic_8k_2l_e8b_diagnostics_v1", "created_utc": now_utc(),
                "card": CARD, "evidence_label": FAST_LABEL,
                "arms": {arm: d["diagnostics"] for arm, d in arm_files.items()}}
    write_json(ART / "diagnostics.json", diag_all)

    # derived reading vs plain
    if "e8-p0-obj001" in arm_files:
        p0s = arm_files["e8-p0-obj001"]["sweep"]
        plain_bpb_sub = p0s["total:1.0"]["lm_block_subset"]["bpb"]
        plain_bpb_29 = p0s["total:1.0"]["lm_block_anchor_29"]["bpb"]
        merged["plain_reference"] = {"lm_block_subset_bpb": plain_bpb_sub,
                                      "lm_block_anchor_29_bpb": plain_bpb_29,
                                      "recall_far": p0s["total:1.0"]["recall_far"]["correct"],
                                      "cloze_mc": p0s["total:1.0"]["cloze_mc"]["correct"]}
        margin = float(cfg["decomposition"]["ni_margin_bpb"])
        for arm, d in arm_files.items():
            sw = d["sweep"]
            learned = sw.get("total:1.0")
            if learned is None:
                continue
            lb = learned["lm_block_subset"]["bpb"]
            la = learned["lm_block_anchor_29"]["bpb"]
            rc = learned["recall_far"]["correct"]
            rows = []
            for label, e in sw.items():
                b = e["lm_block_subset"]["bpb"]
                b29 = e["lm_block_anchor_29"]["bpb"] if "lm_block_anchor_29" in e else None
                rows.append({
                    "label": label, "kind": e["kind"], "alpha": e["alpha"],
                    "pair_af_as": e["pair_af_as"],
                    "lm_block_subset_bpb": b,
                    "delta_bpb_subset_vs_plain": b - plain_bpb_sub,
                    "lm_block_anchor_29_bpb": b29,
                    "delta_bpb_29_vs_plain": (b29 - plain_bpb_29) if b29 is not None else None,
                    "harm_removed_at_plus_0.02_margin_subset": bool((b - plain_bpb_sub) <= margin),
                    "recall_far_correct": e["recall_far"]["correct"],
                    "recall_far_delta_vs_learned": e["recall_far"]["correct"] - rc,
                    "cloze_mc_correct": e["cloze_mc"]["correct"],
                })
            merged["arms"][arm]["derived"] = {
                "plain_bpb_subset": plain_bpb_sub, "plain_bpb_29": plain_bpb_29,
                "learned_bpb_subset": lb, "learned_bpb_29": la,
                "learned_harm_subset": lb - plain_bpb_sub,
                "learned_harm_29": la - plain_bpb_29,
                "learned_recall_far_correct": rc,
                "learned_cloze_mc_correct": learned["cloze_mc"]["correct"],
                "rows": rows,
            }
        # anchor checks vs saved fast eval JSONs
        anchors = {}
        saved = {}
        for arm in arm_files:
            evp = E8_ART / "fast" / "evals" / f"eval_{arm}.json"
            if evp.exists():
                ev = read_json(evp)
                saved[arm] = {
                    "learned_lm_block_bpb_29": ev["families"]["lm_block"]["summary"]["bpb"],
                    "learned_recall_far_correct": ev["families"]["recall_far"]["summary"]["correct"],
                    "learned_cloze_mc_correct": ev["families"]["cloze_mc"]["summary"]["correct"],
                }
                if arm != "e8-p0-obj001":
                    gp = E8_ART / "fast" / "evals" / f"eval_{arm}_plug_gateoff.json"
                    if gp.exists():
                        gev = read_json(gp)
                        saved[arm]["gateoff_lm_block_bpb_29"] = gev["families"]["lm_block"]["summary"]["bpb"]
                        saved[arm]["gateoff_recall_far_correct"] = gev["families"]["recall_far"]["summary"]["correct"]
        for arm in arm_files:
            if arm not in saved:
                continue
            d = arm_files[arm]["sweep"]
            a = {"saved": saved[arm]}
            if "total:1.0" in d and "lm_block_anchor_29" in d["total:1.0"]:
                a["cpu_fp32_learned_lm_block_bpb_29"] = d["total:1.0"]["lm_block_anchor_29"]["bpb"]
                a["learned_bpb_diff_vs_saved_gpu_bf16"] = (
                    a["cpu_fp32_learned_lm_block_bpb_29"] - saved[arm]["learned_lm_block_bpb_29"])
                a["cpu_fp32_learned_recall_far_correct"] = d["total:1.0"]["recall_far"]["correct"]
            if "total:0.0" in d and "lm_block_anchor_29" in d["total:0.0"]:
                a["cpu_fp32_total0_lm_block_bpb_29"] = d["total:0.0"]["lm_block_anchor_29"]["bpb"]
                if "gateoff_lm_block_bpb_29" in saved[arm]:
                    a["total0_bpb_diff_vs_saved_gateoff"] = (
                        a["cpu_fp32_total0_lm_block_bpb_29"] - saved[arm]["gateoff_lm_block_bpb_29"])
                a["cpu_fp32_total0_recall_far_correct"] = d["total:0.0"]["recall_far"]["correct"]
            anchors[arm] = a
        merged["anchor_checks_vs_saved_fast_eval"] = anchors
    write_json(ART / "alpha_sweep.json", merged)
    return merged


def alpha_cmd(args):
    ART.mkdir(parents=True, exist_ok=True)
    cfg = load_cfg()
    outdir = ART / "alpha"
    outdir.mkdir(parents=True, exist_ok=True)
    arms = [args.arm] if getattr(args, "arm", None) else list(cfg["fast_autopsy"]["arms"])
    for arm in arms:
        out_path = outdir / f"{arm}.json"
        if out_path.exists() and not getattr(args, "force", False):
            print(f"[e8b-alpha] exists, skipping {out_path}", flush=True)
            continue
        t0 = time.time()
        res = _alpha_arm(arm, cfg)
        write_json(out_path, res)
        print(f"[e8b-alpha] wrote {out_path} ({time.time() - t0:.1f}s)", flush=True)
    merged = _merge_alpha(cfg)
    if merged is not None:
        print(f"[e8b-alpha] merged alpha_sweep.json arms={merged['arms_present']}", flush=True)
    return merged


# ------------------------------------------------------------------ step 3: summarize / audit / sanity
def _alpha_curve(alpha, arm, kind=None):
    """Return list of derived rows for an arm, optionally filtered by kind."""
    a = alpha.get("arms", {}).get(arm, {}) if alpha else {}
    rows = a.get("derived", {}).get("rows", [])
    if kind:
        rows = [r for r in rows if r["kind"] == kind]
    return rows


def _rank_hypotheses(d, t, alpha, diag, cfg):
    cd = d["capture_decomposition"]
    co = d["capture_off_decomposition"]
    trunk = d["trunk_integrity"]
    rec = d["recall_decomposition"]
    val = d["val_table"]
    h = []

    # H1: inference-time readout amplitude / interference
    h1_support = (abs(cd["H_alloff_gateoff"]) < 0.01 and abs(co["H_alloff_gateoff"]) < 0.01
                  and cd["H_total"] > 0.02 and co["H_total"] > 0.02)
    cap_tot = sorted([r for r in _alpha_curve(alpha, "e8-capture", "total")],
                     key=lambda r: r["alpha"]) if alpha else []
    off_tot = sorted([r for r in _alpha_curve(alpha, "e8-capture-off", "total")],
                     key=lambda r: r["alpha"]) if alpha else []
    fast_mono = None
    if cap_tot:
        harms = [r["delta_bpb_subset_vs_plain"] for r in cap_tot]
        fast_mono = all(harms[i + 1] >= harms[i] - 1e-4 for i in range(len(harms) - 1))
    h1_status = "SUPPORTED" if h1_support else "PARTIAL"
    ev_for = (f"full: capture H_total={cd['H_total']:+.5f}, capture-off H_total={co['H_total']:+.5f}; "
              f"all readout off restores plain-level BPB: capture@gateoff {cd['H_alloff_gateoff']:+.5f} "
              f"(block CI {trunk['capture@gateoff_vs_plain']['boot_ci'][0]:+.5f}..{trunk['capture@gateoff_vs_plain']['boot_ci'][1]:+.5f}), "
              f"capture-off@gateoff {co['H_alloff_gateoff']:+.5f}.")
    if cap_tot:
        row0 = cap_tot[0]
        row1 = cap_tot[-1]
        ev_for += (f" fast: capture total-alpha subset BPB {row0['lm_block_subset_bpb']:.5f} at alpha={row0['alpha']} -> "
                   f"{row1['lm_block_subset_bpb']:.5f} at alpha={row1['alpha']} vs plain {row0['lm_block_subset_bpb']-row0['delta_bpb_subset_vs_plain']:.5f}; "
                   f"harm nondecreasing in alpha={fast_mono}.")
    ev_against = ("H1 alone is incomplete: fast diagnostics show the content gate is effectively a constant "
                  "(~0.507 on active chunks, sd 0.001) and the readout direction is only mildly aligned with the LM residual, "
                  f"so direction/gate properties matter (H2); removal contributions overlap superadditively "
                  f"(interaction {cd.get('interaction_I', float('nan')):+.5f}). Fast evidence is diagnostic only.")
    h.append({"id": "H1", "name": "inference-time readout amplitude / interference",
              "status": h1_status, "evidence_for": ev_for, "evidence_against": ev_against})

    # H2: gate/readout misalignment
    h2_for = []
    h2_status = "PARTIAL"
    if diag:
        cap_diag = diag.get("arms", {}).get("e8-capture", {})
        lm_act = cap_diag.get("lm_block_blocks_0_1")
        ld = cap_diag.get("logit_decomp_lm_block0")
        if lm_act:
            ru = lm_act["all_tokens"]["ratio"]
            cox = lm_act["all_tokens"]["cos_out_x"]
            gate_all = lm_act["all_tokens"]["gate"]
            gate_act = lm_act.get("active_chunks_chunkidx_ge_1", {}).get("gate", {})
            h2_for.append(f"fast lm_block ||out||/||x|| mean={ru.get('mean', float('nan')):.4f}, "
                          f"q90={ru.get('q90', float('nan')):.4f}; cos(out,x) mean on active chunks="
                          f"{lm_act.get('active_chunks_chunkidx_ge_1', {}).get('cos_out_x', {}).get('mean', float('nan')):.4f}; "
                          f"gate all-token mean={gate_all.get('mean', float('nan')):.4f}, sd={gate_all.get('sd', float('nan')):.4f}; "
                          f"gate on active chunks mean={gate_act.get('mean', float('nan')):.4f}, sd={gate_act.get('sd', float('nan')):.4f}, "
                          f"q10/q50/q90={gate_act.get('q10', float('nan')):.3f}/{gate_act.get('q50', float('nan')):.3f}/{gate_act.get('q90', float('nan')):.3f} - "
                          "the content gate is near-constant (~0.507), i.e. not content-selective")
        if ld:
            h2_for.append(f"fast lm_block logit decomp: mean dNLL(on-off)={ld.get('mean_dnll_on_minus_off', float('nan')):+.5f}, "
                          f"frac tokens hurt={ld.get('frac_tokens_dnll_gt_0_readout_hurts', float('nan')):.3f}, "
                          f"top1 agreement on/off={ld.get('top1_agreement_rate_on_vs_off', float('nan')):.3f}, "
                          f"||dlogit||/||logit||={ld.get('dlogit_to_logit_norm_ratio', float('nan')):.3f}")
        tr_anchor = next((a for a in t["arms"]["e8-capture"]["anchors"] if a["step"] == 34179), {})
        h2_for.append(f"full train slow_dir_r_cos: step-1 {t['arms']['e8-capture']['anchors'][0].get('s.slow_dir_r_cos', float('nan')):.3f} -> "
                      f"step-34179 {tr_anchor.get('s.slow_dir_r_cos', float('nan')):.3f} (slow direction aligns with the fast bank read direction, not with the LM residual)")
        cox_mean = lm_act["all_tokens"]["cos_out_x"].get("mean") if lm_act else None
        hurt = ld.get("frac_tokens_dnll_gt_0_readout_hurts") if ld else None
        if (cox_mean is not None and cox_mean <= 0.1) or (hurt is not None and hurt > 0.5):
            h2_status = "SUPPORTED"
    h2_against = ("cos(out,x)/directions are measured on 300-step fast checkpoints only (**FAST_DIAGNOSTIC_NOT_SEMANTIC_EVIDENCE**) "
                  "and the full model has no activation data; a high/large alignment metric would need the full checkpoint.")
    h.append({"id": "H2", "name": "gate/readout misalignment (direction not aligned with LM residual)",
              "status": h2_status, "evidence_for": "; ".join(h2_for) if h2_for else "no fast diagnostics available",
              "evidence_against": h2_against})

    # H3: training-time co-adaptation / trunk drift
    tr_cap = trunk["capture@gateoff_vs_plain"]
    tr_off = trunk["capture-off@gateoff_vs_plain"]
    val_cap = val["e8-capture"]["val_nll"] - val["e8-p0-obj001"]["val_nll"]
    val_off = val["e8-capture-off"]["val_nll"] - val["e8-p0-obj001"]["val_nll"]
    tr_ok = (abs(tr_cap["mean_delta_bpb"]) < 0.01 and abs(tr_off["mean_delta_bpb"]) < 0.01)
    h3_status = "CONTRADICTED" if tr_ok else "PARTIAL"
    gap_cap = t["arms"]["e8-capture"]["gap_vs_plain"]
    gap_off = t["arms"]["e8-capture-off"]["gap_vs_plain"]
    h3_for = (f"full readout-off trunk vs plain: capture@gateoff {tr_cap['mean_delta_bpb']:+.5f} BPB "
              f"(CI {tr_cap['boot_ci'][0]:+.5f}..{tr_cap['boot_ci'][1]:+.5f}), capture-off@gateoff {tr_off['mean_delta_bpb']:+.5f} BPB "
              f"(CI {tr_off['boot_ci'][0]:+.5f}..{tr_off['boot_ci'][1]:+.5f}); val NLL (fresh single chunk = trunk only) capture {val_cap:+.5f}, "
              f"capture-off {val_off:+.5f} vs plain; training NTP gap (measure NTP windows with fresh_no_read=True = trunk only) "
              f"capture final {gap_cap['final_gap_bpb']:+.4f} BPB tail-mean {gap_cap['tail_mean_gap_bpb']:+.4f}, "
              f"capture-off final {gap_off['final_gap_bpb']:+.4f} tail-mean {gap_off['tail_mean_gap_bpb']:+.4f}")
    h3_against = ("Trunk-language learning is intact (|trunk diff| < 0.01 BPB, val NLL within +/-0.008 of plain); the harm is "
                  "only present when the learned readout is active at inference. The same fast-only readout is more harmful in "
                  "capture-off (" + f"{co['H_total']:+.5f}" + ") than in capture (" + f"{cd['H_fast_only']:+.5f}" + "), which is a "
                  "readout co-adaptation difference, not a collapsed trunk.")
    h.append({"id": "H3", "name": "training-time co-adaptation / trunk drift",
              "status": h3_status, "evidence_for": h3_for, "evidence_against": h3_against})

    # H4: optimization/init
    cap_tr = t["arms"]["e8-capture"]
    a0 = cap_tr["anchors"][0]
    a1 = cap_tr["anchors"][-1]
    wg = cap_tr["weight_norm_growth"]
    w_out_g = wg.get("w.engram.w_out", {})
    d_cap = (diag or {}).get("arms", {}).get("e8-capture", {}) if diag else {}
    wdiag = d_cap.get("weights", {})
    wout_init = wdiag.get("engram.w_out.weight", {}).get("init_norm") if wdiag else None
    wout_fast = wdiag.get("engram.w_out.weight", {}).get("final_norm") if wdiag else None
    wout_zero = (wout_init is not None and abs(wout_init) < 1e-9) if wout_init is not None else None
    h4_for = (f"full train step-1: read_gate={a0.get('s.read_gate', float('nan')):.4f}, "
              f"slow_w2_norm={a0.get('s.slow_w2_norm', float('nan')):.3f}, read_r_norm={a0.get('s.read_r_norm', float('nan')):.4f}, "
              f"n_captures={a0.get('s.n_captures', float('nan'))} (readout active from the first logged step, gate already ~0.5); "
              f"w_out norm {w_out_g.get('first', float('nan')):.4f} -> {w_out_g.get('last', float('nan')):.4f} "
              f"(growth {w_out_g.get('ratio', float('nan')):.2f}x); gate_mlp.2 growth "
              f"{wg.get('w.engram.gate_mlp.2', {}).get('ratio', float('nan')):.2f}x; slow_scale constant at "
              f"{a0.get('s.slow_scale', float('nan'))} (unused scalar in forward).")
    if wout_init is not None:
        h4_for += (f" fast ckpt weights: w_out init norm={wout_init:.4f} (zero-init={wout_zero}), "
                   f"final at 300 steps={wout_fast:.4f}.")
    h4_status = "SUPPORTED" if (wout_zero is False or (w_out_g.get("ratio") or 0) > 2.0 or a0.get("s.read_gate", 0) > 0.1) else "PARTIAL"
    h.append({"id": "H4", "name": "optimization/init (readout active from step 0, no zero-init/warmup)",
              "status": h4_status, "evidence_for": h4_for,
              "evidence_against": "w_out growth is moderate (~3x) and the readout is still the same object that has zero recall utility (H5); "
                                  "init alone is a contributor, not the source of the task-signal failure."})

    # H5: task/signal mismatch
    r_cap = d["entries"]["e8-capture"]["summaries"]["recall_far"]
    r_off = d["entries"]["e8-capture-off"]["summaries"]["recall_far"]
    r_plain = d["entries"]["e8-p0-obj001"]["summaries"]["recall_far"]
    plug_cap_gate = rec["e8-capture@gateoff"]["recall_far_plug_vs_learned"]
    plug_off_gate = rec["e8-capture-off@gateoff"]["recall_far_plug_vs_learned"]
    h5_support = True
    h5_for = (f"full recall_far: capture {r_cap['correct']}/232, capture-off {r_off['correct']}/232, plain {r_plain['correct']}/232; "
              f"readout-off plugs: capture@gateoff {plug_cap_gate['a_correct']}/232 (learned {plug_cap_gate['b_correct']}, "
              f"n10={plug_cap_gate['n10']}, n01={plug_cap_gate['n01']}, p={plug_cap_gate['mcnemar_exact_p']:.3f}), "
              f"capture-off@gateoff {plug_off_gate['a_correct']}/232 (learned {plug_off_gate['b_correct']}, "
              f"n10={plug_off_gate['n10']}, n01={plug_off_gate['n01']}, p={plug_off_gate['mcnemar_exact_p']:.4f}) - "
              "turning the readout OFF increases recall_far in both arms (no recall utility of the readout).")
    tr_a = next((a for a in t["arms"]["e8-capture"]["anchors"] if a["step"] == 34179), {})
    h5_for += (f" bank content: n_captures constant at {tr_a.get('s.n_captures', float('nan'))}/step all run; "
               f"bank_active {tr_a.get('s.bank_active', float('nan')):.1f}/32; 306 writes/step with "
               f"{tr_a.get('s.n_overwrite', 0):.1f} overwrites and {tr_a.get('s.n_dropped', 0):.0f} drops; "
               f"write_novelty {tr_a.get('s.write_novelty', float('nan')):.3f}; bank_key_pair_cos {tr_a.get('s.bank_key_pair_cos', float('nan')):.3f} - "
               "a dense local bigram store overwriting its 32 slots, not a long-range recall store.")
    h5_for += (" full recall family R-A capture vs capture-off: +0.86 pp, CI [-1.29, +3.02], McNemar p=0.6875, not cleared; "
               "capture vs plain -0.86 pp, not cleared.")
    h5_against = ("Recall_far is near floor for all arms (15-21/232); the task may simply be too hard at this scale/budget, so "
                  "'no utility' is a statement about the E8 testbed, not proof that no engram of this family can ever help recall.")
    h.append({"id": "H5", "name": "task/signal mismatch (bank captures carry no language/recall utility)",
              "status": "SUPPORTED" if h5_support else "PARTIAL",
              "evidence_for": h5_for, "evidence_against": h5_against})

    order = {"SUPPORTED": 0, "PARTIAL": 1, "CONTRADICTED": 2}
    h.sort(key=lambda x: (order.get(x["status"], 9), x["id"]))
    return h


def _decision(d, t, alpha, diag, cfg, hyps):
    """Pre-registered intervention decision from the evidence."""
    cd = d["capture_decomposition"]
    rec = d["recall_decomposition"]
    r_p = d["entries"]["e8-p0-obj001"]["summaries"]["recall_far"]["correct"]
    r_c = d["entries"]["e8-capture"]["summaries"]["recall_far"]["correct"]
    r_o = d["entries"]["e8-capture-off"]["summaries"]["recall_far"]["correct"]
    pg_c = rec["e8-capture@gateoff"]["recall_far_plug_vs_learned"]
    pg_o = rec["e8-capture-off@gateoff"]["recall_far_plug_vs_learned"]
    # A candidate integration-only fix must have (a) evidence it can remove the language harm and
    # (b) a credible path to a capture-vs-capture-off recall_far gain under the pre-registered rule.
    harm_removable = abs(cd["H_alloff_gateoff"]) < 0.02 or (co := d["capture_off_decomposition"])["H_alloff_gateoff"] < 0.02
    # recall-utility path: E8 full R-A not cleared and readout-off recall >= readout-on recall
    no_recall_signal = (r_c <= pg_c["a_correct"] and r_o <= pg_o["a_correct"] and r_c <= r_p)
    if harm_removable and no_recall_signal:
        reading = "INTEGRATION_HARM_NO_CHEAP_FIX"
        recommendation = (
            "Recommend closing the E3c-language branch. The +0.053 BPB harm is an inference-time additive readout "
            "perturbation (gateoff/stateoff restore plain-level BPB; trunk NLL is intact), caused jointly by the fast "
            "content-gated bank readout and the stop-grad slow readout (both individually harmful, superadditive when "
            "combined) and NOT by a collapsed LM trunk. Turning the readout off raises recall_far (capture 17 -> 21/232, "
            "capture-off 15 -> 21/232): the active readout has negative utility on both language and recall. The fast "
            "checkpoint alpha sweep confirms the mechanism is amplitude-additive (harm monotone in alpha, removed at "
            "alpha<=0.3) but the fast model's harm is only +0.002 BPB and its recall is 8/232 for every alpha, so it "
            "cannot test a fix; the full harm is 27x larger and no full checkpoint exists for weight surgery. Candidate "
            "integration-only factors considered from the closed pre-registered list (I-a constant readout scale, I-b readout "
            "warmup schedule, I-c zero-init w_out, I-d write/capture boundary gating) all act on the amplitude/timing of "
            "the same readout (or bank write content) that has no recall utility: the pre-registered success criterion "
            "requires BOTH language non-inferiority AND a capture-vs-capture-off recall_far gain, and the full 140M run "
            "already failed to show any capture-vs-capture-off gain (R-A +0.86 pp, p=0.6875; readout-off recall 21 >= "
            "readout-on 15-17). Scaling the readout down trivially reduces to the readout-off condition whose recall ties "
            "plain/off plugs (expected reading INTEGRATION_HARM_REMOVED_NO_UTILITY, not a success). No new arm or rental "
            "bundle is justified; the worker does not rent or train locally.")
        new_arms = []
        rental_prepared = False
    else:
        reading = "INTEGRATION_CANDIDATE_PRECONDITION"
        recommendation = ("A candidate integration-only arm set is pre-registered below for operator execution.")
        new_arms = []
        rental_prepared = False
    return {
        "reading": reading,
        "intervention_decision": reading,
        "justified_new_arms": new_arms,
        "rental_bundle_prepared": rental_prepared,
        "recommendation": recommendation,
        "criterion_observed": {
            "capture_recall_far": r_c, "capture_off_recall_far": r_o,
            "plain_recall_far": r_p,
            "capture_learned_harm_bpb": cd["H_total"],
            "capture_off_learned_harm_bpb": d["capture_off_decomposition"]["H_total"],
            "capture_alloff_harm_bpb": cd["H_alloff_gateoff"],
            "capture_off_alloff_harm_bpb": d["capture_off_decomposition"]["H_alloff_gateoff"],
            "readout_off_recall_capture": pg_c["a_correct"],
            "readout_off_recall_capture_off": pg_o["a_correct"],
            "fast_alpha_language_harm_removal_only_diagnostic": (
                "see fast_alpha_sweep.derived rows; FAST_DIAGNOSTIC_NOT_SEMANTIC_EVIDENCE and cannot satisfy the recall criterion"),
        },
        "pre_registered_success_falsification": cfg["decision"],
    }


def _f(x, n=5):
    if x is None:
        return "n/a"
    if isinstance(x, bool):
        return str(x)
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    return f"{float(x):.{n}f}"


def _render_md(res):
    d = res["full_decomposition"]
    t = res["train_diagnostics"]
    al = res["fast_alpha_sweep"]
    diag = res["fast_diagnostics"]
    dec = res["decision"]
    L = []
    A = L.append
    A("# E8b — E8 language-integration autopsy (card `t_25452719`) — results")
    A("")
    A("Evidence labels: **full-artifact decomposition** = " + FULL_LABEL + ". "
      "**Fast-checkpoint alpha/diagnostic findings** = " + FAST_LABEL + ".")
    A("")
    A(f"- decision: **`{dec['reading']}`**")
    A(f"- justified new arms: {dec['justified_new_arms']} · rental bundle prepared: {dec['rental_bundle_prepared']}")
    A(f"- recommendation: {dec['recommendation']}")
    A(f"- protocol: `{PROTOCOL}` · module: `plastic_8k_2l_e8b.py` · config: `configs/plastic_8k_2l_e8b.json`")
    A("")
    A("## 1. Offline full-artifact decomposition (E8 full 140M arms; read-only)")
    A("")
    A("### 1.1 Arms and frozen 8k ruler families")
    A("")
    A("| arm | params (+added) | cloze_open | cloze_mc | recall_far | recall_near | lm_block BPB | lm_block top1 | val NLL |")
    A("|---|---|---|---|---|---|---|---|---|")
    for arm in ARMS:
        a = d["arms"][arm]
        s = a["summaries"]
        A(f"| `{arm}` | {a['params']:,} (+{a['added_params']:,}) | {s['cloze_open']['correct']}/{s['cloze_open']['n']} ({s['cloze_open']['acc']:.4f}) | "
          f"{s['cloze_mc']['correct']}/{s['cloze_mc']['n']} ({s['cloze_mc']['acc']:.4f}) | {s['recall_far']['correct']}/{s['recall_far']['n']} ({s['recall_far']['acc']:.4f}) | "
          f"{s['recall_near']['correct']}/{s['recall_near']['n']} ({s['recall_near']['acc']:.4f}) | **{s['lm_block']['bpb']:.5f}** | {s['lm_block']['top1']:.4f} | {a['val']['val_nll']:.4f} |")
    A("")
    A("Per-arm deltas vs plain `e8-p0-obj001` (Δpp for accuracy families, ΔBPB for `lm_block`; descriptive):")
    A("")
    A("| arm | Δcloze_open pp | Δcloze_mc pp | Δrecall_far pp | Δrecall_near pp | Δlm_block BPB | Δval NLL |")
    A("|---|---|---|---|---|---|---|")
    pv0 = d["val_table"]["e8-p0-obj001"]["val_nll"]
    for arm in ARMS:
        e = d["entries"][arm]["delta_vs_plain"]
        dv = d["val_table"][arm]["val_nll"] - pv0
        A(f"| `{arm}` | {e['cloze_open_pp']:+.2f} | {e['cloze_mc_pp']:+.2f} | {e['recall_far_pp']:+.2f} | {e['recall_near_pp']:+.2f} | "
          f"{e['lm_block_bpb']:+.5f} | {dv:+.5f} |")
    A("")
    A("Granularity: " + d["granularity"]["note"] + " **No per-token or per-position NLL exists** in the saved full evals, so `lm_block` harm is tested at the per-block (29-book) level only; no within-block/position claim is made.")
    A("")
    A("### 1.2 Per-block `lm_block` BPB deltas vs plain `e8-p0-obj001` (29 blocks)")
    A("")
    A("| comparison | mean ΔBPB | median | min..max | blocks worse/better | sign-test p | blocks Δ>+0.02 | block-boot 95% CI |")
    A("|---|---|---|---|---|---|---|---|")
    rows_for = [
        ("e8-capture vs plain", "learned_capture_vs_plain"),
        ("e8-capture-off vs plain", "learned_capture-off_vs_plain"),
        ("e8-capture@gateoff vs plain", "capture@gateoff_vs_plain"),
        ("e8-capture@stateoff vs plain", "capture@stateoff_vs_plain"),
        ("e8-capture-off@gateoff vs plain", "capture-off@gateoff_vs_plain"),
        ("e8-capture-off@stateoff vs plain", "capture-off@stateoff_vs_plain"),
        ("e8-capture@slow_off vs plain", "capture@slow_off_vs_plain"),
        ("e8-capture@fast_off vs plain", "capture@fast_off_vs_plain"),
        ("e8-capture@gateoff vs capture-off@gateoff", "capture@gateoff_vs_capture-off@gateoff"),
    ]
    for nm, key in rows_for:
        s = d["trunk_integrity"][key]
        A(f"| {nm} | {s['mean_delta_bpb']:+.5f} | {s['median_delta_bpb']:+.5f} | {s['min_delta_bpb']:+.5f} .. {s['max_delta_bpb']:+.5f} | "
          f"{s['n_blocks_worse']}/{s['n_blocks_better']} | {s['sign_test_p']:.4g} | {s['n_blocks_delta_gt_0.02']} | "
          f"[{s['boot_ci'][0]:+.5f}, {s['boot_ci'][1]:+.5f}] |")
    A("")
    A("### 1.3 Read-path decomposition from the full eval plugs (`lm_block` BPB)")
    A("")
    cd = d["capture_decomposition"]
    co = d["capture_off_decomposition"]
    A("`e8-capture`:")
    A("")
    A("| quantity | BPB / Δ | share of H_total |")
    A("|---|---|---|")
    A(f"| plain `e8-p0-obj001` | {cd['bpb_plain']:.5f} | - |")
    A(f"| learned `e8-capture` | {cd['bpb']['learned']:.5f} (H_total **{cd['H_total']:+.5f}**) | 1.000 |")
    A(f"| `@slow_off` (fast readout only) | {cd['bpb']['slow_off']:.5f} (H_fast_only {cd['H_fast_only']:+.5f}) | - |")
    A(f"| `@fast_off` (slow readout only) | {cd['bpb']['fast_off']:.5f} (H_slow_only {cd['H_slow_only']:+.5f}) | - |")
    A(f"| `@gateoff` (all readout off) | {cd['bpb']['gateoff']:.5f} (H_alloff {cd['H_alloff_gateoff']:+.5f}) | {cd['shares_of_H_total']['H_alloff_gateoff']:+.3f} |")
    A(f"| `@stateoff` (all readout off) | {cd['bpb']['stateoff']:.5f} (H_alloff {cd['H_alloff_stateoff']:+.5f}) | - |")
    A(f"| marginal removal D_fast = learned − slow_off | {cd['D_fast']:+.5f} | {cd['shares_of_H_total']['D_fast']:.3f} |")
    A(f"| marginal removal D_slow = learned − fast_off | {cd['D_slow']:+.5f} | {cd['shares_of_H_total']['D_slow']:.3f} |")
    A(f"| interaction I = D_fast + D_slow − D_all | {cd['interaction_I']:+.5f} | {cd['shares_of_H_total']['interaction_I']:.3f} |")
    A("")
    A("`e8-capture-off` (slow path bitwise zero):")
    A("")
    A("| quantity | BPB / Δ |")
    A("|---|---|")
    A(f"| learned `e8-capture-off` | {co['bpb']['learned']:.5f} (H_total **{co['H_total']:+.5f}**) |")
    A(f"| `@fast_off` / `@gateoff` / `@stateoff` (identical) | {co['bpb']['gateoff']:.5f} (H_alloff {co['H_alloff_gateoff']:+.5f}) |")
    A(f"| D_all = learned − gateoff | {co['D_all']:+.5f} |")
    A("")
    A(f"Reading: the full +0.0534 BPB harm of `e8-capture` is entirely an **inference-time additive readout** effect — all readout off "
      f"(gateoff/stateoff) gives {cd['bpb']['gateoff']:.5f} vs plain {cd['bpb_plain']:.5f} ({cd['H_alloff_gateoff']:+.5f} BPB, 29-block CI "
      f"[{d['trunk_integrity']['capture@gateoff_vs_plain']['boot_ci'][0]:+.5f}, {d['trunk_integrity']['capture@gateoff_vs_plain']['boot_ci'][1]:+.5f}]), "
      f"and the trunk with readout off is plain-level. Both readout subpaths are individually harmful (fast-only {cd['H_fast_only']:+.5f}; "
      f"slow-only {cd['H_slow_only']:+.5f}; 29/29 blocks worse in both) and their joint removal overlap is superadditive "
      f"({cd['interaction_I']:+.5f}); `e8-capture-off`'s {co['H_total']:+.5f} is 100% the fast content-gated readout "
      f"(readout-off Δ {co['H_alloff_gateoff']:+.5f} BPB). Training-time trunk drift is excluded (H3): with readout off both arms' BPB is plain-level "
      "and trunk-only val NLL differs from plain by <0.008. The harm is **global, not concentrated**: every one of the 29 blocks is worse "
      f"than plain for both engram arms (capture min block Δ {d['trunk_integrity']['learned_capture_vs_plain']['min_delta_bpb']:+.5f} > +0.02 margin; "
      f"capture-off min {d['trunk_integrity']['learned_capture-off_vs_plain']['min_delta_bpb']:+.5f}).")
    A("")
    A("All 11 full eval plugs (`lm_block` BPB and `recall_far`, descriptive; includes the dense-parent plugs `gate1`/`randomwrite` and capture-off equivalents):")
    A("")
    A("| arm@plug | lm_block BPB | ΔBPB vs plain | recall_far | Δrecall_far vs learned | plug description |")
    A("|---|---|---|---|---|---|")
    for k, e in d["entries"].items():
        if e["plug"] is None:
            continue
        r = e["summaries"]["recall_far"]["correct"]
        rl = d["entries"][e["arm"]]["summaries"]["recall_far"]["correct"]
        A(f"| `{k}` | {e['summaries']['lm_block']['bpb']:.5f} | {e['delta_vs_plain']['lm_block_bpb']:+.5f} | {r}/232 | {r - rl:+d} | {e['plug_description']} |")
    A("")
    A("(`e8-capture@gateoff` and `@stateoff` are identical to 6 decimals; so are `e8-capture-off@fast_off/gateoff/stateoff`. "
      "Dense-parent `e8-p1-obj001@gateoff` (1.94388) and `@randomwrite` (3.41364) are catastrophic for language and recall, as expected for the "
      "dense plastic parent; `@gate1` (1.69478) and `@stateoff` (1.60131) are closer to its learned 1.66497. None of these are the engram recipe.)")
    A("")
    A("### 1.4 Recall-family plug decomposition (full `recall_far`, 232 tasks, descriptive)")
    A("")
    A("| arm@plug | plug recall_far | learned recall_far | discordant (plug-only/learned-only) | exact McNemar p | plug vs plain |")
    A("|---|---|---|---|---|---|")
    for k, v in d["recall_decomposition"].items():
        a = v["recall_far_plug_vs_learned"]
        b = v["recall_far_plug_vs_plain"]
        A(f"| `{k}` | {a['a_correct']}/232 | {a['b_correct']}/232 | {a['n10']}/{a['n01']} | {a['mcnemar_exact_p']:.4g} | {b['a_correct']} vs {b['b_correct']} (p={b['mcnemar_exact_p']:.4g}) |")
    A("")
    A("The readout-off plugs have **higher** `recall_far` than learned in both engram arms (capture 21 vs 17; capture-off 21 vs 15, p=0.031): "
      "the active bank readout reduces recall_far as well as language BPB. No plug shows the learned readout helps recall.")
    A("")
    A("### 1.5 Trunk-only language checks (val NLL is computed fresh single-chunk = empty bank = zero engram output, so it measures the trunk only)")
    A("")
    A("| arm | val NLL | val BPB | Δval NLL vs plain |")
    A("|---|---|---|---|")
    pv = d["val_table"]["e8-p0-obj001"]["val_nll"]
    for arm in ARMS:
        v = d["val_table"][arm]
        A(f"| `{arm}` | {v['val_nll']:.5f} | {v['val_bpb']:.5f} | {v['val_nll'] - pv:+.5f} |")
    A("")
    A("## 2. Full training-log diagnostics (all 4 arms, 1,369 logged train steps, log_every=25)")
    A("")
    A("| arm | final step | ce_ntp | ce_ep | final gap vs plain BPB | tail-mean gap | gap onset (persistent ≥ +0.01 BPB) |")
    A("|---|---|---|---|---|---|---|")
    for arm in ARMS:
        a = t["arms"][arm]
        g = a["gap_vs_plain"]
        A(f"| `{arm}` | {a['final_record']['step']} | {a['final_record']['ce_ntp']:.5f} | {a['final_record']['ce_ep']:.5f} | "
          f"{_f(g['final_gap_bpb']) if g else 'n/a'} | {_f(g['tail_mean_gap_bpb']) if g else 'n/a'} | {g['onset_step_gap_ge_thr_persistent'] if g else 'n/a'} |")
    A("")
    A("Note: training NTP windows pass `fresh_no_read=True` (empty bank → engram output identically zero), so `ce_ntp` is a **trunk-only** loss; "
      "the readout only enters training through the λ_ep=0.01 episode loss. The trunk NTP gap therefore never shows the +0.05 readout harm; "
      "the full-eval harm lives entirely in the active readout path. `e8-capture` tail-mean gap is +0.0003 BPB (noise) and only the final logged "
      "record happens to reach +0.0108 BPB; `e8-capture-off` never crosses +0.01; the dense parent `e8-p1-obj001` diverges from ~step 8000-12000 to +0.106 val NLL. "
      f"Capture minus capture-off training gap: final {t['gap_capture_minus_capture_off']['final_gap_bpb']:+.4f} BPB, tail-mean "
      f"{t['gap_capture_minus_capture_off']['tail_mean_gap_bpb']:+.4f}, range [{t['gap_capture_minus_capture_off']['min_gap_bpb']:+.4f}, "
      f"{t['gap_capture_minus_capture_off']['max_gap_bpb']:+.4f}] - no sustained divergence of the capture trunk.")
    A("")
    A("### 2.1 Selected trajectory anchors, `e8-capture` (step: ce_ntp | read_gate | read_r_norm | slow_r_norm | total_r_norm | slow_dir_r_cos | slow_w2_norm | bank_active | n_captures | writes/drops)")
    A("")
    A("| step | ce_ntp | read_gate | read_r_norm | slow_r_norm | total_r_norm | slow_dir_r_cos | slow_w2_norm | bank_active | n_captures | writes/drops |")
    A("|---|---|---|---|---|---|---|---|---|---|---|")
    for e in t["arms"]["e8-capture"]["anchors"]:
        A(f"| {e['step']} | {e['ce_ntp']:.5f} | {e.get('s.read_gate', float('nan')):.4f} | {e.get('s.read_r_norm', float('nan')):.4f} | "
          f"{e.get('s.slow_r_norm', float('nan')):.4f} | {e.get('s.total_r_norm', float('nan')):.4f} | {e.get('s.slow_dir_r_cos', float('nan')):.4f} | "
          f"{e.get('s.slow_w2_norm', float('nan')):.3f} | {e.get('s.bank_active', float('nan')):.1f} | {e.get('s.n_captures', float('nan')):.2f} | "
          f"{e.get('s.n_writes', 0):.0f}/{e.get('s.n_dropped', 0):.1f} |")
    A("")
    A("### 2.2 Tail (last 25%) diagnostics and drift")
    A("")
    A("| metric | capture tail mean | capture-off tail mean | capture drift slope /1k steps (last 25%) |")
    A("|---|---|---|---|")
    keys = ["s.read_gate", "s.read_s_max", "s.read_r_norm", "s.slow_r_norm", "s.total_r_norm", "s.slow_dir_r_cos",
            "s.slow_w2_norm", "s.cap_w2_norm", "s.cap_tag_norm", "s.bank_active", "s.bank_occ_max", "s.n_captures",
            "s.n_writes", "s.n_dropped", "s.n_overwrite", "s.write_novelty", "s.write_alloc_frac", "s.tau_norm",
            "s.e_norm", "s.bank_key_pair_cos", "s.slow_scale"]
    for k in keys:
        tc = t["arms"]["e8-capture"]["tail_mean"].get(k)
        to = t["arms"]["e8-capture-off"]["tail_mean"].get(k)
        sl = t["arms"]["e8-capture"]["slopes_last25_per_1k_steps"].get(k)
        A(f"| `{k[2:]}` | {_f(tc, 4)} | {_f(to, 4)} | {_f(sl, 5)} |")
    A("")
    A("Saturation/drift: `n_captures` is **constant 2.4/step** (slope 0) across the whole run; `n_writes` saturates at 306/step with 0 drops after ~step 5000; "
      "`bank_active` declines from 25.6/32 to ~15.8/32; `read_gate` ~0.50 → 0.473 (slow, small drift); `slow_w2_norm` grows 1.17 → saturates ~9-12 (tail 9.97, "
      "small negative slope over last 25%); `slow_dir_r_cos` rises 0.07 → 0.6-0.85 and stays high (tail 0.835): the slow direction is aligned with the fast bank "
      "read direction. Weight norms: `w_out` grows from 1.560 (init, **not zero-init**) to 4.459 (2.86×), `gate_mlp.2` ×2.74, `w_v` ×1.89, `cleanup` ×1.52; "
      "`ln_k`/`ln_v` shrink to 0.40× and `w_k` to 0.70×; `slow_scale` stays 0.1 (and is not used in the forward path — unit-amplitude slow readout).")
    A("")
    A("### 2.3 Trunk-only val NLL trajectory (every 2,000 steps, Δ vs plain; val uses fresh single-chunk = readout off)")
    A("")
    A("| step | capture Δ | capture-off Δ | p1 Δ |")
    A("|---|---|---|---|")
    vc = {x["step"]: x["delta_val_nll_vs_plain"] for x in t["val_trajectory"]["e8-capture"]}
    vo = {x["step"]: x["delta_val_nll_vs_plain"] for x in t["val_trajectory"]["e8-capture-off"]}
    vp = {x["step"]: x["delta_val_nll_vs_plain"] for x in t["val_trajectory"]["e8-p1-obj001"]}
    for st in sorted(vc):
        A(f"| {st} | {vc[st]:+.4f} | {vo[st]:+.4f} | {vp[st]:+.4f} |")
    A("")
    A("Trunk language learning is intact in both engram arms (capture and capture-off val NLL stay within ±0.008 of plain for the whole run; capture-off is slightly better); "
      "the dense parent diverges from ~step 8000 onward (+0.106 NLL), confirming the trunk-time language failure is specific to p1, not the engram arms.")
    A("")
    A("## 3. Local fast-checkpoint forward autopsy — **" + FAST_LABEL + "**")
    A("")
    if not al:
        A("(fast alpha sweep not yet present)")
    else:
        A("Checkpoints: 300-step local fast checkpoints `runs/plastic_8k_2l_e8/fast/{e8-capture,e8-capture-off,e8-p0-obj001}/ckpt.pt` (sha256 verified against the saved fast eval JSONs). "
          "CPU fp32 read-only forward; frozen tasks unchanged; no training.")
        A("")
        A("### 3.1 Anchor checks vs saved fast eval JSONs (GPU bf16)")
        A("")
        A("| arm | saved learned 29-block BPB | CPU fp32 learned 29-block BPB | diff | CPU recall_far | saved recall_far | saved gateoff 29-block BPB | CPU total-alpha=0 29-block BPB | diff vs saved gateoff |")
        A("|---|---|---|---|---|---|---|---|---|")
        for arm in ["e8-capture", "e8-capture-off", "e8-p0-obj001"]:
            ac = al.get("anchor_checks_vs_saved_fast_eval", {}).get(arm)
            if not ac:
                continue
            s = ac["saved"]
            A(f"| `{arm}` | {s['learned_lm_block_bpb_29']:.5f} | {_f(ac.get('cpu_fp32_learned_lm_block_bpb_29'))} | "
              f"{ac.get('learned_bpb_diff_vs_saved_gpu_bf16', float('nan')):+.2e} | {ac.get('cpu_fp32_learned_recall_far_correct')} | "
              f"{s['learned_recall_far_correct']} | {_f(s.get('gateoff_lm_block_bpb_29'))} | {_f(ac.get('cpu_fp32_total0_lm_block_bpb_29'))} | "
              f"{ac.get('total0_bpb_diff_vs_saved_gateoff', float('nan')):+.2e} |")
        A("")
        plain_bpb = al.get("plain_reference", {}).get("lm_block_subset_bpb")
        A(f"Plain fast reference: subset BPB {_f(plain_bpb)} (first 10 frozen `lm_block` blocks), full 29-block anchor {_f(al.get('plain_reference', {}).get('lm_block_anchor_29_bpb'))}, "
          f"recall_far {al.get('plain_reference', {}).get('recall_far')}/232, cloze_mc {al.get('plain_reference', {}).get('cloze_mc')}/174.")
        A("")
        A("### 3.2 Alpha sweep (readout output scaling; 10-block lm_block subset primary; recall_far all 232; cloze_mc all 174)")
        A("")
        for arm in ["e8-capture", "e8-capture-off"]:
            rows = _alpha_curve(al, arm)
            if not rows:
                continue
            A(f"`{arm}`:")
            A("")
            A("| condition | α | (α_fast, α_slow) | lm_block subset BPB | Δ vs plain | 29-block BPB | Δ vs plain | recall_far | Δ vs learned | cloze_mc | harm ≤ +0.02 |")
            A("|---|---|---|---|---|---|---|---|---|---|---|")
            for r in sorted(rows, key=lambda r: (r["kind"], r["alpha"])):
                A(f"| {r['label']} | {r['alpha']} | {tuple(r['pair_af_as'])} | {r['lm_block_subset_bpb']:.5f} | {r['delta_bpb_subset_vs_plain']:+.5f} | "
                  f"{_f(r['lm_block_anchor_29_bpb'])} | {(format(r['delta_bpb_29_vs_plain'], '+.5f')) if r['delta_bpb_29_vs_plain'] is not None else 'n/a'} | "
                  f"{r['recall_far_correct']}/232 | {r['recall_far_delta_vs_learned']:+d} | {r['cloze_mc_correct']}/174 | {r['harm_removed_at_plus_0.02_margin_subset']} |")
            A("")
        A("Notes: `cloze_mc` is alpha-invariant because every prompt+candidate sequence is < 256 tokens (single chunk → empty bank → zero engram readout; max seq len 170); "
          "`recall_near` is likewise single-chunk (zero readout). At the fast budget all arms have recall_far 8/232, so recall differences are zero/chance-level and **cannot** test intervention recall utility — this sweep is a diagnostic of language sensitivity to the readout amplitude only.")
        A("")
        A("Fast alpha-sweep synthesis (diagnostic only): at 300 steps the learned readout costs only +0.0020 BPB on the 10-block subset "
          "(+0.00234 on 29 blocks) - ~27x smaller than the full 140M harm (+0.0534) - and the harm grows monotonically with the total readout scale "
          "(alpha 0.0: +0.00010 BPB vs plain; 0.01-0.1: +0.00008..+0.00010; 0.3: +0.00019; 1.0: +0.00200). The slow-only and fast-only grids are each "
          "monotone in their own alpha (slow 0→1: +0.00035→+0.00200; fast 0→1: +0.00126→+0.00200), i.e. both readout subpaths are additive perturbations "
          "at fast too. Because there is no recall signal at 300 steps, the alpha sweep cannot show whether an amplitude fix would trade recall utility "
          "(there is none to preserve at fast, and none at full - see H5).")
        A("")
        A("### 3.3 Activation / readout decomposition (fast checkpoints)")
        A("")
        for arm in ["e8-capture", "e8-capture-off"]:
            cdg = diag.get("arms", {}).get(arm) if diag else None
            if not cdg:
                continue
            A(f"**`{arm}`** — per-token distributions (active chunks = chunk index ≥ 1; all tokens include chunk 0 where gate=0):")
            A("")
            A("| probe | scope | field | mean | sd | q10/q50/q90 | frac > threshold |")
            A("|---|---|---|---|---|---|---|")
            for pname, pdata in [("lm_block blocks 0-1", cdg.get("lm_block_blocks_0_1")),
                                 ("recall_far answers", {"all_tokens": cdg.get("recall_far_answer_positions")}),
                                 ("recall_far all tokens", cdg.get("recall_far_all_tokens"))]:
                if not pdata:
                    continue
                for scope in ["all_tokens", "active_chunks_chunkidx_ge_1"]:
                    dd = pdata.get(scope) if isinstance(pdata.get(scope), dict) else None
                    if not dd:
                        continue
                    for fld in ["gate", "r_fast_norm", "r_slow_norm", "total_r_norm", "ratio", "x_norm", "out_total_norm",
                                "out_fast_norm", "out_slow_norm", "cos_out_x", "cos_slow_x", "cos_slow_fast", "cos_fast_slow_out"]:
                        if fld not in dd:
                            continue
                        s = dd[fld]
                        if not s or s.get("n", 0) == 0:
                            continue
                        th = s.get("frac_gt")
                        ths = ", ".join(f"{k}:{v:.3f}" for k, v in th.items()) if th else ""
                        A(f"| {pname} | {scope} | {fld} | {s['mean']:.4f} | {s['sd']:.4f} | {s['q10']:.3f}/{s['q50']:.3f}/{s['q90']:.3f} | {ths} |")
            A("")
            ld = cdg.get("logit_decomp_lm_block0")
            ldr = cdg.get("logit_decomp_recall_far_first20")
            if ld:
                A(f"Logit decomposition (lm_block block 0, 8,192 tokens; learned α=1 vs readout-off α=0, same state): "
                  f"mean |Δlogit|={ld['mean_dlogit_norm']:.4f} vs mean |logit_off|={ld['mean_logit_norm_off']:.4f} (ratio {ld['dlogit_to_logit_norm_ratio']:.4f}); "
                  f"top-1 agreement on/off={ld['top1_agreement_rate_on_vs_off']:.4f}; mean ΔNLL(on−off)={ld['mean_dnll_on_minus_off']:+.5f}, "
                  f"median {ld['median_dnll_on_minus_off']:+.5f}; frac tokens hurt={ld['frac_tokens_dnll_gt_0_readout_hurts']:.4f}, "
                  f"helps={ld['frac_tokens_dnll_lt_0_readout_helps']:.4f}; mean KL(off→on)={ld['mean_kl_off_to_on']:.5f}; "
                  f"gold top-1 on/off {ld['gold_top1_on']}/{ld['gold_top1_off']}.")
            if ldr:
                A(f"Recall logit decomposition (first 20 recall_far tasks, scored answer tokens): n={ldr['n_tokens']}, "
                  f"mean ΔNLL(on−off)={ldr['mean_dnll_on_minus_off']:+.5f}, frac hurt={ldr['frac_tokens_dnll_gt_0_readout_hurts']:.3f}, "
                  f"frac helps={ldr['frac_tokens_dnll_lt_0_readout_helps']:.3f}, gold top-1 on/off {ldr['gold_top1_on']}/{ldr['gold_top1_off']}.")
            A("")
        A("Fast activation synthesis (diagnostic only): on active chunks (chunk index ≥ 1) the content gate is effectively a **constant** "
          "at fast (capture mean/sd 0.5079/0.0010, capture-off 0.5070/0.0010; q10–q90 0.507–0.510) — the gate MLP does not content-select at 300 steps. "
          "The capture readout is a sizeable fraction of the hidden norm at fast (‖out‖/‖x‖ mean 0.0356, q90 0.060; capture-off 0.0143, q90 0.025) and is only "
          "weakly aligned with the residual (cos(out,x) mean 0.214; slow component cos(slow,x) 0.196; cos slow-vs-fast read directions 0.24, vs 0.83 tail in the "
          "full 140M training log). On `recall_far` answer tokens the capture readout ratio is 0.029 (q90 0.052) and the first-20-task logit decomposition is "
          "negative on 71% of scored tokens (ΔNLL +0.031 mean, gold top-1 0/0 on/off). `recall_near` (all 87 tasks) and `cloze_mc` are single-chunk (<256) so the "
          "bank is empty and every readout statistic is identically 0 — the fast no-harm families cannot see the readout at all.")
        A("")
        A("### 3.4 Weight / init inspection (fast checkpoints; init = fresh model at seed 20261224)")
        A("")
        A("| arm | key | init norm | final norm | ratio | slow_scale init→final |")
        A("|---|---|---|---|---|---|")
        for arm in ["e8-capture", "e8-capture-off", "e8-p0-obj001"]:
            cdg = diag.get("arms", {}).get(arm) if diag else None
            if not cdg:
                continue
            w = cdg.get("weights", {})
            for k in ["engram.w_out.weight", "engram.gate_mlp.0.weight", "engram.gate_mlp.2.weight",
                      "engram.cleanup.weight", "engram.w_k.weight", "engram.w_v.weight",
                      "engram.ln_k.weight", "engram.ln_v.weight", "engram.slow_w1", "engram.slow_scale"]:
                if k not in w:
                    continue
                e = w[k]
                extra = ""
                if "init_value" in e:
                    extra = f"{e['init_value']:.4f} → {e['final_value']:.4f}"
                A(f"| `{arm}` | `{k}` | {_f(e['init_norm'], 4)} | {_f(e['final_norm'], 4)} | {_f(e['ratio_final_over_init'], 3)} | {extra} |")
        A("")
    A("## 4. Hypothesis ranking (pre-registered rubric)")
    A("")
    A("| rank | hypothesis | status | evidence for | evidence against |")
    A("|---|---|---|---|---|")
    for i, hh in enumerate(res["hypotheses"], 1):
        A(f"| {i} | **{hh['id']}** {hh['name']} | **{hh['status']}** | {hh['evidence_for']} | {hh['evidence_against']} |")
    A("")
    A("## 5. Intervention decision (pre-registered)")
    A("")
    A(f"- reading: **`{dec['reading']}`**")
    A(f"- justified new arms: {dec['justified_new_arms']}; rental bundle prepared: {dec['rental_bundle_prepared']}")
    A(f"- rationale: {dec['recommendation']}")
    A("")
    A("Success/falsification rule (registered in advance): a fix must, at the full 140M budget, remove language harm "
      "(`lm_block` BPB non-inferior to plain at +0.02 margin, no cloze/recall_near harm) AND show a capture-vs-capture-off "
      "`recall_far` gain (CIs exclude 0, Holm McNemar p<.05, ≥5% floor). At fast (300 steps) all arms tie at 8/232 recall_far "
      "and language harm is +0.0023 BPB, so the local fast gate is not meaningful for intervention efficacy; no local training was run. "
      "Honest negative accepted.")
    A("")
    A("## 6. Artifacts, audit, commands")
    A("")
    A("- `plastic_8k_2l_e8b.py` — `decompose`, `trainlogs`, `alpha`, `summarize`, `audit`, `sanity`")
    A("- `configs/plastic_8k_2l_e8b.json` — pre-registered hashes/grids/subset/rules")
    A("- `runs/plastic_8k_2l_e8b/{decompose.json, trainlogs.json, alpha_sweep.json, diagnostics.json, alpha/<arm>.json, audit.json, sanity.json}`")
    A(f"- tests: `tests/test_plastic_8k_2l_e8b.py`; audit all_ok: {res.get('audit', {}).get('all_ok')}")
    A("")
    return "\n".join(L) + "\n"


def summarize_cmd(args=None):
    cfg = load_cfg()
    dp = ART / "decompose.json"
    tp = ART / "trainlogs.json"
    ap = ART / "alpha_sweep.json"
    gp = ART / "diagnostics.json"
    if not dp.exists() or not tp.exists():
        raise FileNotFoundError("run decompose and trainlogs first")
    d = read_json(dp)
    t = read_json(tp)
    al = read_json(ap) if ap.exists() else None
    diag = read_json(gp) if gp.exists() else None
    hyps = _rank_hypotheses(d, t, al, diag, cfg)
    dec = _decision(d, t, al, diag, cfg, hyps)
    audit_p = ART / "audit.json"
    audit = read_json(audit_p) if audit_p.exists() else {}
    res = {
        "schema": "plastic_8k_2l_e8b_results_v1",
        "created_utc": now_utc(),
        "card": CARD,
        "protocol": PROTOCOL,
        "evidence_labels": {"full": FULL_LABEL, "fast": FAST_LABEL},
        "decision": dec,
        "hypotheses": hyps,
        "full_decomposition": d,
        "train_diagnostics": t,
        "fast_alpha_sweep": al,
        "fast_diagnostics": diag,
        "audit": audit,
    }
    write_json(ROOT / "plastic_8k_2l_e8b_results.json", res)
    md = _render_md(res)
    (ROOT / "plastic_8k_2l_e8b_results.md").write_text(md, encoding="utf-8")
    print(f"[e8b-summarize] wrote plastic_8k_2l_e8b_results.json/.md decision={dec['reading']}")
    return res


def audit_cmd(args=None):
    ART.mkdir(parents=True, exist_ok=True)
    cfg = load_cfg()
    checks = {"frozen_hashes": {}, "fast_ckpt_vs_eval": {}, "problems": []}
    for rel, sha in cfg["frozen_inputs_sha256"].items():
        p = ROOT / rel
        ok = p.exists() and sha256_file(p) == sha
        checks["frozen_hashes"][rel] = {"ok": bool(ok), "sha256": sha_or_none(p)}
        if not ok:
            checks["problems"].append(f"frozen hash mismatch: {rel}")
    for arm in ["e8-capture", "e8-capture-off", "e8-p0-obj001"]:
        ck = E8_ART / "fast" / arm / "ckpt.pt"
        ev = E8_ART / "fast" / "evals" / f"eval_{arm}.json"
        evd = read_json(ev)
        ok = sha_or_none(ck) == evd.get("checkpoint_sha256")
        checks["fast_ckpt_vs_eval"][arm] = {"ok": bool(ok), "ckpt_sha256": sha_or_none(ck),
                                            "eval_ckpt_sha256": evd.get("checkpoint_sha256")}
        if not ok:
            checks["problems"].append(f"fast ckpt/eval sha mismatch: {arm}")
    dp = ART / "decompose.json"
    if dp.exists():
        d = read_json(dp)
        checks["decompose_anchor_ok"] = bool(d.get("anchor_ok"))
        if not d.get("anchor_ok"):
            checks["problems"].append("decompose anchor_ok false")
    else:
        checks["problems"].append("decompose.json missing")
    tp = ART / "trainlogs.json"
    if tp.exists():
        t = read_json(tp)
        checks["trainlogs_steps_aligned"] = bool(t.get("steps_aligned_all_arms"))
        if not t.get("steps_aligned_all_arms"):
            checks["problems"].append("train logs steps not aligned")
    else:
        checks["problems"].append("trainlogs.json missing")
    ap = ART / "alpha_sweep.json"
    if ap.exists():
        al = read_json(ap)
        checks["alpha_arms_present"] = al.get("arms_present")
        ac = al.get("anchor_checks_vs_saved_fast_eval", {})
        diffs = {}
        for arm, a in ac.items():
            diffs[arm] = {
                "learned_bpb_diff_vs_saved_gpu_bf16": a.get("learned_bpb_diff_vs_saved_gpu_bf16"),
                "total0_bpb_diff_vs_saved_gateoff": a.get("total0_bpb_diff_vs_saved_gateoff"),
                "learned_recall_matches": (a.get("cpu_fp32_learned_recall_far_correct") ==
                                           a.get("saved", {}).get("learned_recall_far_correct")),
            }
            if abs(a.get("learned_bpb_diff_vs_saved_gpu_bf16", 0.0)) > 0.02:
                checks["problems"].append(f"alpha anchor learned bpb diff too large: {arm}")
            if a.get("total0_bpb_diff_vs_saved_gateoff") is not None and abs(a["total0_bpb_diff_vs_saved_gateoff"]) > 0.02:
                checks["problems"].append(f"alpha anchor total0 bpb diff too large: {arm}")
        checks["alpha_anchor_diffs"] = diffs
    else:
        checks["alpha_sweep_present"] = False
    checks["all_ok"] = len(checks["problems"]) == 0
    out = {"schema": "plastic_8k_2l_e8b_audit_v1", "created_utc": now_utc(), "card": CARD, **checks}
    write_json(ART / "audit.json", out)
    print(f"[e8b-audit] all_ok={out['all_ok']} problems={out['problems']}")
    return out


def sanity_cmd(args=None):
    """Tiny CPU self-check of the read-only capture runner and decomposition helpers."""
    import torch
    import plastic_8k as p8
    ART.mkdir(parents=True, exist_ok=True)
    cfg = load_cfg()
    p8.seed_all(SEED)
    import plastic_8k_2l_e8 as _e8
    m, mcfg = _e8.build_model("e8-capture", tiny=True, seed=SEED, device="cpu")
    m.eval()
    r = _CaptureRunner(m)
    g = torch.Generator().manual_seed(5)
    xc = torch.randint(0, _e8.VOCAB, (1, min(32, m.ctx)), generator=g)
    rec = r.forward_chunk(xc, None)
    logits_o, _h, _st, _ls = m.forward_chunk(xc, state=None, flags=None)
    res = {
        "schema": "plastic_8k_2l_e8b_sanity_v1", "created_utc": now_utc(), "card": CARD,
        "logits_diff_vs_original": float((rec["logits"] - logits_o).abs().max()),
        "out_split_diff": float(((rec["out_fast"] + rec["out_slow"]) - (rec["x_out"] - rec["x_pre"])).abs().max()),
        "frozen_hashes_ok": all((ROOT / rel).exists() and sha256_file(ROOT / rel) == sha
                                for rel, sha in cfg["frozen_inputs_sha256"].items()),
    }
    # alpha endpoint equivalence: alpha total=0 == gateoff; slow_off == fast-only; fast_off == slow-only
    lg, _h, _st, _ = m.forward_chunk(xc, state=None, flags={"gate": "off"})
    res["alpha0_vs_gateoff_diff"] = float((m.head(m.ln_f(rec["x_pre"])) - lg).abs().max())
    ls, _h, _st, _ = m.forward_chunk(xc, state=None, flags={"slow": "off"})
    res["slow_off_vs_fast_component_diff"] = float((m.head(m.ln_f(rec["x_pre"] + rec["out_fast"])) - ls).abs().max())
    lf, _h, _st, _ = m.forward_chunk(xc, state=None, flags={"fast": "off"})
    res["fast_off_vs_slow_component_diff"] = float((m.head(m.ln_f(rec["x_pre"] + rec["out_slow"])) - lf).abs().max())
    res["all_ok"] = bool(res["frozen_hashes_ok"]
                         and res["logits_diff_vs_original"] < 1e-5
                         and res["out_split_diff"] < 1e-5
                         and res["alpha0_vs_gateoff_diff"] < 1e-5
                         and res["slow_off_vs_fast_component_diff"] < 1e-5
                         and res["fast_off_vs_slow_component_diff"] < 1e-5)
    write_json(ART / "sanity.json", res)
    print(f"[e8b-sanity] all_ok={res['all_ok']} logits_diff={res['logits_diff_vs_original']:.1e} "
          f"out_split_diff={res['out_split_diff']:.1e}")
    return res


if __name__ == "__main__":
    sys.exit(main())