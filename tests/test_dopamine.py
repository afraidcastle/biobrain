"""Tests for dopamine-modulated selective attention."""
import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dopamine import DopamineSystem
from distractor_suppressor import DistractorSuppressor


class TestDopamine(unittest.TestCase):
    def test_low_tonic_high_focus_and_novelty_relaxes(self):
        d = DopamineSystem(tonic=0.2)
        low_focus = d.focus_gain()
        self.assertGreater(low_focus, 1.2)
        d.observe(novelty=0.9)
        self.assertLess(d.focus_gain(), low_focus)
        self.assertGreater(d.phasic, 0.0)

    def test_reward_burst_and_plasticity_gate(self):
        d = DopamineSystem(tonic=0.25)
        before = d.plasticity_gain()
        st = d.observe(accuracy=1.0)
        self.assertGreater(st["rpe"], 0.0)
        self.assertGreater(d.phasic, 0.0)
        self.assertGreater(d.plasticity_gain(), before)
        decayed = d.plasticity_gain()
        d.decay()
        self.assertLess(d.plasticity_gain(), decayed)

    def test_token_novelty_and_decay(self):
        d = DopamineSystem()
        n1 = d.observe_tokens([[1, 2, 3, 4, 5]])
        n2 = d.observe_tokens([[1, 2, 3, 4, 5]])
        self.assertAlmostEqual(n1, 1.0)
        self.assertAlmostEqual(n2, 0.0)
        d.observe(novelty=1.0)
        p = d.phasic
        d.decay()
        self.assertLess(d.phasic, p)

    def test_focus_gain_modulates_suppressor_gate(self):
        torch.manual_seed(0)
        sup = DistractorSuppressor(32, kernel=5)
        x = torch.randn(1, 12, 32)
        nm = torch.zeros(1, 12, dtype=torch.bool)
        nm[:, 2:8] = True
        g1 = sup(x, nm, focus_gain=1.0)
        g2 = sup(x, nm, focus_gain=1.8)
        self.assertTrue(torch.all(g2[~nm] == 1.0))
        self.assertTrue(torch.all(g2[nm] <= g1[nm] + 1e-6))


if __name__ == "__main__":
    unittest.main()
