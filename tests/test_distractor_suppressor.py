"""Unit tests for arch_v2 token_gate plumbing and DistractorSuppressor."""
import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from arch_v2 import CortexLMv2
from distractor_suppressor import DistractorSuppressor


class TestDistractorSuppressor(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.cfg = {"vocab_size": 128, "d_model": 32, "n_layers": 2,
                    "n_heads": 4, "n_kv_heads": 2, "d_ff": 64, "ctx": 64,
                    "mlp": "gelu", "dropout": 0.0}
        self.model = CortexLMv2(self.cfg)
        self.sup = DistractorSuppressor(32, hidden=16)

    def test_gate_only_affects_note_tokens(self):
        x = torch.randn(2, 10, 32)
        nm = torch.zeros(2, 10, dtype=torch.bool)
        nm[:, 2:5] = True
        gate = self.sup(x, nm)
        self.assertEqual(tuple(gate.shape), (2, 10))
        self.assertTrue(torch.all(gate[~nm] == 1.0))
        self.assertTrue(torch.all((gate[nm] >= 0.0) & (gate[nm] <= 1.0)))

    def test_model_forward_with_and_without_gate(self):
        ids = torch.randint(0, 128, (2, 12))
        nm = torch.zeros(2, 12, dtype=torch.bool)
        nm[:, 1:6] = True
        lg0, _, _ = self.model(ids)
        self.model.suppressor = self.sup
        lg1, _, _ = self.model(ids, note_mask=nm)
        self.assertEqual(tuple(lg1.shape), tuple(lg0.shape))
        self.assertFalse(torch.allclose(lg0, lg1))
        # inference without note_mask is unchanged
        lg2, _, _ = self.model(ids)
        self.assertTrue(torch.allclose(lg0, lg2, atol=1e-5))

    def test_gate_stats(self):
        nm = torch.zeros(2, 10, dtype=torch.bool)
        nm[:, 2:5] = True
        st = self.sup.gate_stats(torch.randn(2, 10, 32), nm)
        self.assertGreaterEqual(st["mean_gate_note"], 0.0)
        self.assertLessEqual(st["mean_gate_note"], 1.0)


if __name__ == "__main__":
    unittest.main()
