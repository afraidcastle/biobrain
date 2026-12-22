"""Tests for reorienting-cost hysteresis in HypnagogicPivot."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from hypnagogic import HypnagogicPivot


class TestHysteresis(unittest.TestCase):
    def test_repeated_cues_required_after_daydream(self):
        hp = HypnagogicPivot([1.0, 0.0, 0.0], low_focus=0.30, snap_threshold=0.65,
                             reorient_cost=0.5, reorient_required=2)
        r = hp.step(0.1, [0.0, 1.0, 0.0])          # enter daydream
        self.assertEqual(r["state"], "daydream")
        r1 = hp.step(0.1, [1.0, 0.0, 0.0])          # assoc 1.0: streak=1, no snap yet
        self.assertFalse(r1["snap"])
        self.assertEqual(r1["cue_streak"], 1)
        r2 = hp.step(0.1, [1.0, 0.0, 0.0])          # second strong cue snaps
        self.assertTrue(r2["snap"])
        self.assertEqual(r2["state"], "focused")

    def test_hysteresis_raises_effective_threshold(self):
        hp = HypnagogicPivot([1.0, 0.0, 0.0], low_focus=0.30, snap_threshold=0.65,
                             reorient_cost=0.9, reorient_required=1)
        hp.step(0.1, [0.0, 1.0, 0.0])               # daydream, debt=1, eff_snap=.965
        r = hp.step(0.1, [0.8, 0.6, 0.0])           # assoc .8 < .965 -> no snap
        self.assertFalse(r["snap"])
        self.assertEqual(r["state"], "daydream")

    def test_reorient_debt_decays_while_focused(self):
        hp = HypnagogicPivot([1.0, 0.0, 0.0], low_focus=0.30, snap_threshold=0.65,
                             reorient_required=1)
        hp.step(0.1, [0.0, 1.0, 0.0])               # enter daydream
        hp.step(0.1, [1.0, 0.0, 0.0])               # snap
        d0 = hp.reorient_debt
        for _ in range(10):
            hp.step(0.8, [0.0, 1.0, 0.0])           # focused, no daydream
        self.assertLess(hp.reorient_debt, d0)

    def test_gate_requires_cortisol_and_dopamine_thresholds(self):
        # low stress: hysteresis off, single cue snaps immediately despite required=2
        hp_off = HypnagogicPivot([1.0, 0.0, 0.0], low_focus=0.30, snap_threshold=0.65,
                                 reorient_cost=0.5, reorient_required=2,
                                 hysteresis_stress_threshold=0.6,
                                 hysteresis_dopamine_threshold=0.35)
        r0 = hp_off.step(0.1, [0.0, 1.0, 0.0], stress=0.2)
        self.assertTrue(r0["entered_daydream"])
        self.assertFalse(r0["hysteresis_active"])
        self.assertFalse(hp_off.hysteresis_active)
        r1 = hp_off.step(0.1, [1.0, 0.0, 0.0], stress=0.2)
        self.assertTrue(r1["snap"])

        # high stress + low dopamine: hysteresis on, requires consecutive cues
        hp_on = HypnagogicPivot([1.0, 0.0, 0.0], low_focus=0.30, snap_threshold=0.65,
                                reorient_cost=0.5, reorient_required=2,
                                hysteresis_stress_threshold=0.6,
                                hysteresis_dopamine_threshold=0.35)
        r0 = hp_on.step(0.2, [0.0, 1.0, 0.0], stress=0.8)
        self.assertTrue(r0["entered_daydream"])
        self.assertTrue(r0["hysteresis_active"])
        r1 = hp_on.step(0.2, [1.0, 0.0, 0.0], stress=0.8)
        self.assertFalse(r1["snap"])
        r2 = hp_on.step(0.2, [1.0, 0.0, 0.0], stress=0.8)
        self.assertTrue(r2["snap"])

        # high stress but high dopamine: hysteresis off
        hp_hi = HypnagogicPivot([1.0, 0.0, 0.0], low_focus=0.30, snap_threshold=0.65,
                                reorient_cost=0.5, reorient_required=2,
                                hysteresis_stress_threshold=0.6,
                                hysteresis_dopamine_threshold=0.35)
        r0 = hp_hi.step(0.8, [0.0, 1.0, 0.0], stress=0.9)
        self.assertFalse(r0["entered_daydream"])
        self.assertFalse(hp_hi.hysteresis_active)


if __name__ == "__main__":
    unittest.main()
