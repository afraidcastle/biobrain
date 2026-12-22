"""mixed_neuromod.py — coupled cortisol + dopamine controller.

Two-way interaction:
  * cortisol suppresses effective dopamine (stress narrows/exploration shift to daydream)
  * phasic dopamine bursts (novelty/accuracy RPE) buffer/calm cortisol
Outputs effective dopamine level, cortisol/stress, and suppressor focus gain.
"""
from __future__ import annotations

from dopamine import DopamineSystem
from cortisol import CortisolSystem


def _clamp(x, lo, hi):
    return max(lo, min(hi, x))


class MixedNeuromod:
    def __init__(self, dopamine=None, cortisol=None,
                 stress_tonic_suppression=0.6, dop_phasic_calm=0.5):
        self.dop = dopamine or DopamineSystem(tonic=0.55)
        self.cort = cortisol or CortisolSystem(baseline=0.15, accuracy_threshold=0.60, window=20)
        self.stress_tonic_suppression = float(stress_tonic_suppression)
        self.dop_phasic_calm = float(dop_phasic_calm)

    def observe(self, accuracy=None, novelty=0.0, reward=0.0):
        c_state = self.cort.observe(accuracy if accuracy is not None else 0.0) \
            if accuracy is not None else self.cort.state()
        d_state = self.dop.observe(novelty=novelty, accuracy=accuracy, reward=reward)
        # phasic dopamine buffers cortisol mainly via positive reward-prediction error
        # (novelty gives a smaller calming contribution)
        calm = self.dop_phasic_calm * (max(0.0, float(d_state.get("rpe", 0.0)))
                                       + 0.25 * float(d_state.get("novelty", 0.0)))
        if calm > 0.0:
            self.cort.level = float(_clamp(self.cort.level - calm, 0.0, 1.0))
        c_level = float(self.cort.level)
        eff_dop = float(_clamp(d_state["level"] - self.stress_tonic_suppression * c_level,
                               0.0, 1.5))
        focus_gain = float(_clamp(1.0 + 1.6 * (0.5 - eff_dop), 0.6, 2.2))
        return {
            "cortisol": c_level,
            "dopamine_level": d_state["level"],
            "dopamine_phasic": d_state["phasic"],
            "dopamine_reward_trace": d_state["reward_trace"],
            "effective_dopamine": round(eff_dop, 4),
            "focus_gain": round(focus_gain, 4),
            "daydream_stress": round(c_level, 4),
            "rpe": d_state["rpe"],
            "novelty": d_state["novelty"],
        }

    def state(self):
        return {
            "cortisol": round(self.cort.level, 4),
            "dopamine_tonic": round(self.dop.tonic, 4),
            "dopamine_phasic": round(self.dop.phasic, 4),
            "dopamine_level": round(self.dop.level(), 4),
            "effective_dopamine": round(_clamp(
                self.dop.level() - self.stress_tonic_suppression * self.cort.level, 0, 1.5), 4),
            "reward_trace": round(self.dop.reward_trace, 4),
            "daydream_stress": round(self.cort.level, 4),
            "focus_gain": round(float(_clamp(
                1.0 + 1.6 * (0.5 - (self.dop.level() - self.stress_tonic_suppression * self.cort.level)),
                0.6, 2.2)), 4),
        }
