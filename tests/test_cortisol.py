"""Tests for cortisol/stress drive and stress-boosted daydreaming."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from cortisol import CortisolSystem
from hypnagogic import HypnagogicPivot


class TestCortisol(unittest.TestCase):
    def test_low_accuracy_raises_and_recovery_decays(self):
        c = CortisolSystem(baseline=0.15, accuracy_threshold=0.6, window=10)
        for _ in range(10):
            c.observe(0.2)
        high = c.level
        self.assertGreater(high, 0.2)
        for _ in range(100):
            c.observe(0.95)
        self.assertLess(c.level, high)

    def test_stress_boost_parameters(self):
        c = CortisolSystem()
        c.level = 0.8
        b = c.boost()
        self.assertGreater(b["threshold_shift"], 0.0)
        self.assertGreater(b["duration_bonus"], 0)
        self.assertGreater(b["relax_drop"], 0.0)

    def test_stress_triggers_and_extends_daydream(self):
        hp0 = HypnagogicPivot([1.0, 0.0, 0.0], low_focus=0.30, max_daydream=5)
        hp1 = HypnagogicPivot([1.0, 0.0, 0.0], low_focus=0.30, max_daydream=5)
        # focus 0.32 is above low_focus .30: no daydream without stress
        r0 = hp0.step(0.32, [0.0, 1.0, 0.0], stress=0.0)
        r1 = hp1.step(0.32, [0.0, 1.0, 0.0], stress=0.8)
        self.assertEqual(r0["state"], "focused")
        self.assertTrue(r1["entered_daydream"])
        self.assertEqual(r1["state"], "daydream")
        self.assertGreater(hp1.daydream_left, hp0.daydream_left)

    def test_stress_lowers_relaxed_focus_gain(self):
        hp = HypnagogicPivot([1.0, 0.0, 0.0], low_focus=0.30)
        r_low = hp.step(0.1, [0.0, 1.0, 0.0], stress=0.0)
        hp2 = HypnagogicPivot([1.0, 0.0, 0.0], low_focus=0.30)
        r_high = hp2.step(0.1, [0.0, 1.0, 0.0], stress=0.8)
        self.assertLess(r_high["focus_gain"], r_low["focus_gain"])


if __name__ == "__main__":
    unittest.main()
