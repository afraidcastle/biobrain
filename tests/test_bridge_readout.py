"""Bridge readout unit tests: gate fit/persist/decide, mixing and NLL helpers."""
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from bridge_readout import BridgeGate, FEATURE_NAMES, mix_probs, nll_of


class TestBridgeReadout(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="bb_bridge_"))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_feature_names(self):
        self.assertEqual(len(FEATURE_NAMES), 18)
        self.assertIn("gate_score", FEATURE_NAMES)
        self.assertIn("span_hit", FEATURE_NAMES)
        self.assertIn("agree_top1", FEATURE_NAMES)

    def test_bridge_gate_fit_save_load_decide(self):
        rng = np.random.default_rng(1)
        d = len(FEATURE_NAMES)
        X0 = rng.normal(0, 1, size=(60, d)).astype(np.float32)
        X1 = rng.normal(1.8, 1, size=(60, d)).astype(np.float32)
        X = np.concatenate([X0, X1])
        y = np.array([0.0] * 60 + [1.0] * 60, dtype=np.float32)
        g = BridgeGate(input_dim=d, hidden=16, threshold=0.5, alpha_max=0.8)
        g.fit(X, y, steps=250, lr=5e-3, seed=0)
        pred = (g.predict_proba(X) >= 0.5).astype(int)
        self.assertGreater(float(np.mean(pred == (y >= 0.5))), 0.95)
        p = self.tmp / "bridge.pt"
        g.save(p)
        g2 = BridgeGate.load(p)
        np.testing.assert_allclose(g.predict_proba(X[:5]), g2.predict_proba(X[:5]), atol=1e-5)
        d0 = g2.decide(X[0])
        d1 = g2.decide(X[-1])
        self.assertFalse(d0["use"])
        self.assertEqual(d0["alpha"], 0.0)
        self.assertTrue(d1["use"])
        self.assertGreater(d1["alpha"], 0.0)
        self.assertLessEqual(d1["alpha"], g2.alpha_max)

    def test_mix_probs_and_nll(self):
        base = torch.tensor([0.9, 0.1, 0.0])
        mem = torch.tensor([0.1, 0.8, 0.1])
        m = mix_probs(base, mem, 0.5)
        self.assertAlmostEqual(float(m[0]), 0.5, places=6)
        self.assertAlmostEqual(float(m[1]), 0.45, places=6)
        n0 = nll_of(base, 0)
        n1 = nll_of(base, 1)
        self.assertLess(n0, n1)
        self.assertGreaterEqual(n0, 0.0)


if __name__ == "__main__":
    unittest.main()
