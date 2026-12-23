"""working_memory_reward_eval.py — mechanism checks for reward+neuromod × buffer.

No model weights are trained or loaded. Three checks:

1. Ambiguous-retrieval feedback loop (synthetic, deterministic):
   five archive notes have identical BM25 relevance to the query; the hidden
   correct note is fixed at order 2.  Static ranking always picks order 0.
   The reward-coupled buffer receives oracle feedback (+1 correct, -1 wrong)
   on its last retrieved note; negative feedback demotes wrong notes until the
   target is tried, then utility keeps it selected.  An inverted-feedback
   control gets the opposite sign as a sanity check.

2. Neuromod schedule:
   repeated low-accuracy feedback raises cortisol / lowers effective dopamine,
   tightening the active-buffer cutoff and reducing max active notes; a
   high-accuracy recovery schedule should calm cortisol and loosen control.

3. No-harm check:
   without any feedback, a buffer constructed with a neuromodulator returns the
   exact same notes as a plain static buffer (sort/dict equality).

This is a mechanism benchmark, not a language-model or general reasoning result.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from working_memory import WorkingMemoryBuffer
from mixed_neuromod import MixedNeuromod
from dopamine import DopamineSystem
from cortisol import CortisolSystem

TOK_PATH = ROOT / "corpus_v2/bpe_16k.json"
OUT_PATH = ROOT / "working_memory_reward_results.json"


def sha256_file(path):
    p = Path(path)
    if not p.exists():
        return None
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def make_mixed():
    return MixedNeuromod(
        dopamine=DopamineSystem(tonic=0.55),
        cortisol=CortisolSystem(baseline=0.15, accuracy_threshold=0.60, window=5))


def make_buffer(tok, neuromod=None, reward_weight=0.5, utility_lr=0.5,
                max_notes=1, budget=64):
    return WorkingMemoryBuffer(
        lambda s: tok.encode(s, add_special_tokens=False).ids,
        lambda ids: tok.decode([int(x) for x in ids]),
        budget_tokens=budget, max_notes=max_notes, min_relative_score=0.8,
        reward_weight=reward_weight, utility_lr=utility_lr, neuromod=neuromod)


def build_ambiguous_archive(tok):
    places = ["chest", "box", "drawer", "bag", "room"]
    notes = [f"The red key is kept in the {p}." for p in places]
    query = "Where is the red key kept?"
    return notes, query


def run_ambiguous(tok, episodes=20, mode="reward", target_order=2,
                  reward_weight=0.5, utility_lr=0.5):
    notes, query = build_ambiguous_archive(tok)
    buf = make_buffer(tok, neuromod=make_mixed(),
                      reward_weight=reward_weight, utility_lr=utility_lr,
                      max_notes=1).observe(" ".join(notes))
    recs = []
    first_success = None
    for ep in range(1, int(episodes) + 1):
        det = buf.retrieve_details(query, policy="bm25")
        selected = [int(r["order"]) for r in det["selected"]]
        correct = int(target_order in selected)
        if correct and first_success is None:
            first_success = ep
        recs.append({"episode": ep, "selected": selected, "correct": correct})
        if mode != "static":
            sign = 1.0 if mode == "reward" else -1.0
            reward = sign * (1.0 if correct else -1.0)
            accuracy = 1.0 if (correct if mode == "reward" else not correct) else 0.0
            buf.feedback(reward=reward, accuracy=accuracy)
    n = len(recs)
    half = n // 2
    st = buf.state()
    return {
        "mode": mode,
        "episodes": n,
        "accuracy": round(sum(r["correct"] for r in recs) / n, 4),
        "accuracy_first_half": round(sum(r["correct"] for r in recs[:half]) / max(half, 1), 4),
        "accuracy_second_half": round(sum(r["correct"] for r in recs[half:]) / max(n - half, 1), 4),
        "first_success_episode": first_success,
        "selected_sequence": [r["selected"][0] if r["selected"] else None for r in recs],
        "correct_sequence": [r["correct"] for r in recs],
        "final_utilities": {str(r["order"]): round(float(r.get("utility", 0.0)), 4)
                            for r in buf.archive},
        "final_state": st,
    }


def run_neuromod_schedule(tok):
    notes, query = build_ambiguous_archive(tok)
    buf = make_buffer(tok, neuromod=make_mixed(), max_notes=3,
                      budget=128).observe(" ".join(notes))
    before = buf.state()
    low_events = 12
    for _ in range(low_events):
        buf.feedback(reward=-0.5, accuracy=0.1, note_orders=[])
    low = buf.state()
    rec_events = 30
    for _ in range(rec_events):
        buf.feedback(reward=0.5, accuracy=0.95, novelty=0.5, note_orders=[])
    rec = buf.state()
    # Retrieve under current state to exercise effective controls end-to-end.
    filt = buf.retrieve_details(query, policy="bm25")
    return {
        "before": before,
        "low_accuracy_events": low_events,
        "low_accuracy": low,
        "recovery_events": rec_events,
        "recovery": rec,
        "retrieve_after_recovery": {
            "selected_orders": [int(r["order"]) for r in filt["selected"]],
            "effective_cutoff": filt["effective_cutoff"],
            "effective_max_notes": filt["effective_max_notes"],
            "note_tokens": filt["used_tokens"],
        },
    }


def run_no_harm_check(tok):
    notes, query = build_ambiguous_archive(tok)
    plain = make_buffer(tok, neuromod=None, max_notes=3, budget=128).observe(" ".join(notes))
    neuro = make_buffer(tok, neuromod=make_mixed(), max_notes=3, budget=128).observe(" ".join(notes))
    checks = []
    for policy in ("bm25", "salient", "recent"):
        a = plain.retrieve_details(query, policy=policy)
        b = neuro.retrieve_details(query, policy=policy)
        checks.append({
            "policy": policy,
            "same_note": a["note"] == b["note"],
            "plain_note": a["note"],
            "neuromod_note": b["note"],
            "neuromod_active": bool(neuro.neuromod_active),
        })
    return {"all_equal": all(c["same_note"] for c in checks),
            "neuromod_active_before_feedback": bool(neuro.neuromod_active),
            "checks": checks}


def main():
    t0 = time.time()
    tok = Tokenizer.from_file(str(TOK_PATH))
    static = run_ambiguous(tok, episodes=20, mode="static")
    reward = run_ambiguous(tok, episodes=20, mode="reward")
    inverted = run_ambiguous(tok, episodes=20, mode="inverted")
    neuro = run_neuromod_schedule(tok)
    no_harm = run_no_harm_check(tok)
    elapsed = round(time.time() - t0, 3)
    res = {
        "schema": "working_memory_reward_eval_v1",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "elapsed_seconds": elapsed,
        "tokenizer": "corpus_v2/bpe_16k.json",
        "ambiguous_retrieval": {
            "n_notes": 5,
            "hidden_target_order": 2,
            "query": "Where is the red key kept?",
            "reward_weight": 0.5,
            "utility_lr": 0.5,
            "static": static,
            "reward": reward,
            "inverted_control": inverted,
        },
        "neuromod_schedule": neuro,
        "no_harm_check": no_harm,
        "checks": {
            "reward_beats_static": reward["accuracy"] > static["accuracy"],
            "inverted_not_better_than_static": inverted["accuracy"] <= static["accuracy"] + 1e-9,
            "reward_second_half_ge_first_half": reward["accuracy_second_half"] >= reward["accuracy_first_half"],
            "low_accuracy_raises_cortisol": neuro["low_accuracy"]["neuromod"]["cortisol"] > neuro["before"]["neuromod"]["cortisol"],
            "low_accuracy_tightens_cutoff": neuro["low_accuracy"]["effective_cutoff"] > neuro["before"]["effective_cutoff"],
            "recovery_lowers_cortisol": neuro["recovery"]["neuromod"]["cortisol"] < neuro["low_accuracy"]["neuromod"]["cortisol"],
            "no_feedback_no_harm": bool(no_harm["all_equal"]),
        },
        "notes": [
            "Synthetic ambiguous-retrieval feedback mechanism test; not an LM or general reasoning result.",
            "Oracle feedback is simulation-only; no model weights are changed.",
            "Utility trace is an eligibility trace per note, clipped [-1, 1]; utility only affects ranking after feedback.",
            "Neuromod narrows cutoff and active notes after low-accuracy feedback; binary on/off and recovery dynamics are controller diagnostics.",
            "Static buffer behavior is unchanged before any feedback event (no-harm check).",
        ],
        "code_sha256": {
            "working_memory.py": sha256_file(ROOT / "working_memory.py"),
            "working_memory_reward_eval.py": sha256_file(ROOT / "working_memory_reward_eval.py"),
        },
    }
    OUT_PATH.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[wm-reward] wrote {OUT_PATH} in {elapsed}s")
    print("[wm-reward] ambiguous retrieval:")
    for name in ("static", "reward", "inverted_control"):
        r = res["ambiguous_retrieval"][name]
        print(f"  {name:18s} acc={r['accuracy']:.2f} (1st half {r['accuracy_first_half']:.2f}, "
              f"2nd half {r['accuracy_second_half']:.2f}) first_success={r['first_success_episode']} "
              f"selected={r['selected_sequence']}")
    print("[wm-reward] neuromod:",
          "cortisol", res["neuromod_schedule"]["before"]["neuromod"]["cortisol"], "->",
          res["neuromod_schedule"]["low_accuracy"]["neuromod"]["cortisol"], "->",
          res["neuromod_schedule"]["recovery"]["neuromod"]["cortisol"],
          "| cutoff", res["neuromod_schedule"]["before"]["effective_cutoff"], "->",
          res["neuromod_schedule"]["low_accuracy"]["effective_cutoff"], "->",
          res["neuromod_schedule"]["recovery"]["effective_cutoff"])
    print("[wm-reward] no_harm:", res["no_harm_check"]["all_equal"],
          "checks:", json.dumps(res["checks"]))


if __name__ == "__main__":
    main()
