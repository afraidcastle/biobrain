"""hypnagogic_eval.py — heldout diagnostic for subject pivot + daydream state machine.

Uses contextual hidden states (last-layer) as subject/token representations.
For each heldout doc: subject vector from a subject window; stream = tokens from
the same doc (subject-associated) mixed with distractor-doc tokens.  Low tonic
dopamine + tiny novelty drive focus low; an associated token (cos >= .22) snaps
back to focused and pivots the subject vector.
"""
from __future__ import annotations

import gc
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(r"C:\Users\User\OneDrive\Desktop\Experiment")
sys.path.insert(0, str(ROOT))

from span_store import SpanStore
from train_cortex import load_checkpoint
from dopamine import DopamineSystem
from hypnagogic import HypnagogicPivot

OUT = ROOT / "council/runs/2026-12-22_root_x10/hypnagogic_eval_results.json"
SPAN = ROOT / "cortex_v2/span_memory_16k_x10.pt"


def main():
    t0 = time.time()
    span = SpanStore.load(SPAN)
    rng = random.Random(20261227)
    docs = list(span.doc_ids)
    rng.shuffle(docs)
    heldout = docs[32:]
    print(f"[hypno] heldout docs={heldout}", flush=True)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ck = load_checkpoint(str(ROOT / "runs/abl_16k_fullkv_gelu_full/best.pt"), device=dev)
    ck.pop("optimizer", None); ck.pop("eval", None); ck.clear(); gc.collect()
    model.eval()
    print(f"[hypno] model loaded elapsed={time.time()-t0:.1f}s", flush=True)

    results = []
    all_assoc_sub, all_assoc_dist = [], []
    snap_hits = snap_total = daydream_steps = total_steps = 0
    daydream_entries = pivots = 0
    for d in heldout:
        arr = [int(x) for x in span.tokens[d]]
        s0 = rng.randrange(0, max(1, len(arr) - 40))
        sw = [int(x) for x in arr[s0:s0 + 32]]
        s1 = rng.randrange(0, max(1, len(arr) - 140))
        subject_toks = [int(x) for x in arr[s1:s1 + 120]]
        other = rng.choice([x for x in docs if x != d])
        oarr = [int(x) for x in span.tokens[other]]
        o0 = rng.randrange(0, max(1, len(oarr) - 140))
        dist_toks = [int(x) for x in oarr[o0:o0 + 120]]

        with torch.inference_mode():
            hs, _ = model.hidden_logits(sw)
            hsub, _ = model.hidden_logits(subject_toks)
            hdist, _ = model.hidden_logits(dist_toks)
        hs_n = F.normalize(hs.float().cpu(), dim=-1)
        subj_vec = F.normalize(hs_n.mean(0), dim=-1)
        hsub_n = F.normalize(hsub.float().cpu(), dim=-1)
        hdist_n = F.normalize(hdist.float().cpu(), dim=-1)

        stream = [(subject_toks[i], 1, hsub_n[i]) for i in range(len(subject_toks))]
        stream += [(dist_toks[i], 0, hdist_n[i]) for i in range(len(dist_toks))]
        rng.shuffle(stream)

        hp = HypnagogicPivot(subj_vec.tolist(), low_focus=0.30, snap_threshold=0.22,
                             max_daydream=10, daydream_relax=0.55,
                             snap_focus_gain=1.6, min_focus_steps=3)
        dop = DopamineSystem(tonic=0.18, novelty_gain=0.01, reward_gain=0.10)
        prev = None
        local_snaps = local_hits = local_dd = 0
        local_sub, local_dist = [], []
        for tok, is_subj, hvec in stream:
            nov = 0.0
            if prev is not None:
                nov = dop.observe_tokens([[prev, tok]])
            dop.observe(novelty=nov)
            rec = hp.step(dop.level(), hvec.tolist())
            a = rec["association"]
            (local_sub if is_subj else local_dist).append(a)
            if rec["state"] == "daydream" or rec["entered_daydream"]:
                local_dd += 1
            if rec["snap"]:
                local_snaps += 1
                if is_subj:
                    local_hits += 1
                dop.observe(accuracy=1.0 if is_subj else 0.0)
            prev = tok
        all_assoc_sub.extend(local_sub); all_assoc_dist.extend(local_dist)
        snap_total += local_snaps; snap_hits += local_hits
        daydream_steps += local_dd; total_steps += len(stream)
        daydream_entries += hp.daydreams; pivots += hp.pivots
        results.append({
            "doc": int(d), "n_stream": len(stream),
            "daydream_entries": hp.daydreams, "daydream_steps": local_dd,
            "snaps": local_snaps, "snap_hits_subject": local_hits,
            "snap_precision": round(local_hits / max(local_snaps, 1), 4),
            "pivots": hp.pivots,
            "mean_assoc_subject": round(float(np.mean(local_sub)), 4),
            "mean_assoc_distractor": round(float(np.mean(local_dist)), 4),
        })
        print(f"[hypno] doc={d} snaps={local_snaps} hits={local_hits} dd_entries={hp.daydreams} "
              f"pivots={hp.pivots} assoc_sub={results[-1]['mean_assoc_subject']} "
              f"assoc_dist={results[-1]['mean_assoc_distractor']}", flush=True)

    res = {
        "heldout_docs": [int(x) for x in heldout],
        "total_steps": total_steps, "daydream_steps": daydream_steps,
        "daydream_frac": round(daydream_steps / max(total_steps, 1), 4),
        "daydream_entries": daydream_entries, "pivots": pivots,
        "snaps": snap_total, "snap_hits_subject": snap_hits,
        "snap_precision": round(snap_hits / max(snap_total, 1), 4),
        "mean_assoc_subject": round(float(np.mean(all_assoc_sub)), 4),
        "mean_assoc_distractor": round(float(np.mean(all_assoc_dist)), 4),
        "subject_share": round(len(all_assoc_sub) / max(len(all_assoc_sub) + len(all_assoc_dist), 1), 4),
        "per_doc": results,
        "elapsed_s": round(time.time() - t0, 1),
        "note": "heldout diagnostic of controller mechanics; not an end-to-end task accuracy",
    }
    OUT.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("[hypno] final", json.dumps({k: res[k] for k in (
        "daydream_frac", "snaps", "snap_precision", "pivots",
        "mean_assoc_subject", "mean_assoc_distractor", "elapsed_s")}), flush=True)


if __name__ == "__main__":
    main()
