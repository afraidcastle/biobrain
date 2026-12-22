"""cortisol_eval.py — controlled low-accuracy -> recovery diagnostic."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(r"C:\Users\User\OneDrive\Desktop\Experiment")
sys.path.insert(0, str(ROOT))

from cortisol import CortisolSystem
from hypnagogic import HypnagogicPivot

OUT = ROOT / "council/runs/2026-12-22_root_x10/cortisol_eval_results.json"


def run(use_stress, phase_low=150, phase_recover=150, focus=0.32):
    c = CortisolSystem(baseline=0.15, accuracy_threshold=0.60, window=20)
    hp = HypnagogicPivot([1.0, 0.0, 0.0], low_focus=0.30, max_daydream=5)
    daydream = {"low": 0, "recover": 0}
    stress_low, stress_recover = [], []
    for step in range(phase_low + phase_recover):
        phase = "low" if step < phase_low else "recover"
        acc = 0.25 if phase == "low" else 0.90
        if use_stress:
            c.observe(acc)
        rec = hp.step(focus, [0.0, 1.0, 0.0], stress=c.level if use_stress else 0.0)
        if rec["state"] == "daydream" or rec["entered_daydream"]:
            daydream[phase] += 1
        (stress_low if phase == "low" else stress_recover).append(round(c.level, 4))
    return {
        "use_stress": use_stress,
        "daydream_low": daydream["low"], "daydream_recover": daydream["recover"],
        "daydream_low_frac": round(daydream["low"] / phase_low, 4),
        "daydream_recover_frac": round(daydream["recover"] / phase_recover, 4),
        "stress_end_low": stress_low[-1], "stress_peak": max(stress_low),
        "stress_end_recover": stress_recover[-1],
        "final_state": hp.state_dict(),
    }


def main():
    t0 = time.time()
    res = {
        "no_stress": run(False),
        "with_stress": run(True),
        "elapsed_s": round(time.time() - t0, 1),
        "note": "controlled accuracy schedule (0.25 low -> 0.90 recovery); controller diagnostic",
    }
    OUT.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
