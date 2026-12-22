"""mixed_neuromod_eval.py — controlled low-accuracy -> recovery diagnostic."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(r"C:\Users\User\OneDrive\Desktop\Experiment")
sys.path.insert(0, str(ROOT))

from dopamine import DopamineSystem
from cortisol import CortisolSystem
from mixed_neuromod import MixedNeuromod
from hypnagogic import HypnagogicPivot

OUT = ROOT / "council/runs/2026-12-22_root_x10/mixed_neuromod_eval_results.json"


def run_schedule(phase_low=150, phase_recover=150, use_mixed=True):
    mm = MixedNeuromod(dopamine=DopamineSystem(tonic=0.55),
                       cortisol=CortisolSystem(baseline=0.15, accuracy_threshold=0.60, window=20))
    hp = HypnagogicPivot([1.0] + [0.0] * 31, low_focus=0.30, max_daydream=8)
    daydream = {"low": 0, "recover": 0}
    state = mm.state()
    eff_low, eff_rec, stress_low, stress_rec = [], [], [], []
    for step in range(phase_low + phase_recover):
        low = step < phase_low
        acc = 0.25 if low else 0.90
        if step > 0:
            state = mm.observe(accuracy=acc, novelty=0.15 if low else 0.8)
        focus = state["effective_dopamine"]
        stress = state["daydream_stress"]
        rec = hp.step(focus, [0.2] * 32, stress=stress)
        if rec["state"] == "daydream" or rec["entered_daydream"]:
            daydream["low" if low else "recover"] += 1
        (eff_low if low else eff_rec).append(focus)
        (stress_low if low else stress_rec).append(stress)
    return {
        "daydream_low_frac": round(daydream["low"] / phase_low, 4),
        "daydream_recover_frac": round(daydream["recover"] / phase_recover, 4),
        "eff_dop_end_low": round(eff_low[-1], 4),
        "eff_dop_end_recover": round(eff_rec[-1], 4),
        "stress_end_low": round(stress_low[-1], 4),
        "stress_end_recover": round(stress_rec[-1], 4),
        "final": mm.state(),
        "hp": hp.state_dict(),
    }


def main():
    t0 = time.time()
    res = {
        "mixed_schedule": run_schedule(),
        "elapsed_s": round(time.time() - t0, 1),
        "note": "controlled low-accuracy (0.25) -> recovery (0.90) diagnostic; pure controller",
    }
    OUT.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
