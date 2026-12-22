"""Tests for coupled cortisol+dopamine controller and mixed daydreaming."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mixed_neuromod import MixedNeuromod
from dopamine import DopamineSystem
from cortisol import CortisolSystem
from hypnagogic import HypnagogicPivot


class TestMixedNeuromod(unittest.TestCase):
    def test_stress_suppresses_effective_dopamine(self):
        mm = MixedNeuromod(dopamine=DopamineSystem(tonic=0.55),
                           cortisol=CortisolSystem(baseline=0.15))
        a = mm.observe(accuracy=0.9)
        mm.cort.level = 0.9
        b = mm.observe(accuracy=0.9, novelty=0.0, reward=0.0)
        self.assertLess(b["effective_dopamine"], a["effective_dopamine"])

    def test_dopamine_burst_calms_cortisol(self):
        c = CortisolSystem(baseline=0.15, accuracy_threshold=0.6)
        mm = MixedNeuromod(dopamine=DopamineSystem(tonic=0.55), cortisol=c)
        for _ in range(10):
            mm.observe(accuracy=0.2)
        high = mm.cort.level
        # accuracy high + novelty burst should reduce stress
        for _ in range(5):
            mm.observe(accuracy=0.95, novelty=0.9, reward=0.5)
        self.assertLess(mm.cort.level, high)

    def test_mixed_schedule_daydreams_low_accuracy_and_recovers(self):
        mm = MixedNeuromod(dopamine=DopamineSystem(tonic=0.55),
                           cortisol=CortisolSystem(baseline=0.15, accuracy_threshold=0.60, window=20))
        hp = HypnagogicPivot([1.0] + [0.0] * 15, low_focus=0.30, max_daydream=8)
        st = mm.state()
        day_low = day_rec = n_low = n_rec = 0
        for step in range(120):
            low = step < 60
            acc = 0.25 if low else 0.90
            if step > 0:
                st = mm.observe(accuracy=acc, novelty=0.2 if low else 0.8)
            rec = hp.step(st["effective_dopamine"], [0.2] * 16,
                          stress=st["daydream_stress"])
            if rec["state"] == "daydream" or rec["entered_daydream"]:
                if low: day_low += 1
                else: day_rec += 1
            if low: n_low += 1
            else: n_rec += 1
        self.assertGreater(day_low / n_low, 0.3)
        self.assertLess(mm.cort.level, 0.6)


if __name__ == "__main__":
    unittest.main()
