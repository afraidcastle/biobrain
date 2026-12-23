"""Tests for semantic_memory_v2: contextual keys, probability-space readout,
calibrated gate, and saved frozen-suite result artifact."""
import json
import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import semantic_memory_v2 as smv2
import general_semantics as gs


class TestReadoutPrimitives(unittest.TestCase):
    def test_knn_distribution_temp_and_sum(self):
        vals = torch.tensor([[0.9, 0.1]])
        idx = torch.tensor([[1, 2]])
        store_vals = torch.tensor([10, 3, 7, 9])
        p = smv2.knn_distribution(vals, idx, store_vals, V=12, temp=0.1)
        self.assertEqual(tuple(p.shape), (1, 12))
        self.assertAlmostEqual(float(p.sum()), 1.0, places=5)
        self.assertGreater(float(p[0, 3]), float(p[0, 7]))
        # lower temperature sharpens the top-1 memory value
        p2 = smv2.knn_distribution(vals, idx, store_vals, V=12, temp=0.5)
        self.assertGreaterEqual(float(p[0, 3]), float(p2[0, 3]))
        self.assertAlmostEqual(float(p2[0, 3] + p2[0, 7]), 1.0, places=5)

    def test_knn_distribution_device_safe(self):
        p = smv2.knn_distribution(torch.tensor([[1.0, 0.0]]),
                                  torch.tensor([[0, 1]]),
                                  torch.tensor([5, 6], dtype=torch.int64),
                                  V=8, temp=1.0)
        self.assertAlmostEqual(float(p[0, 5]), float(torch.softmax(torch.tensor([1.0, 0.0]), 0)[0]), places=5)

    def test_mixture_endpoints_and_broadcast(self):
        base = torch.tensor([[0.2, 0.5, 0.3]])
        knn = torch.tensor([[0.0, 0.1, 0.9]])
        self.assertTrue(torch.allclose(smv2.mixture_probs(base, knn, 0.0), base))
        self.assertTrue(torch.allclose(smv2.mixture_probs(base, knn, 1.0), knn))
        lam = torch.tensor([0.5])
        out = smv2.mixture_probs(base, knn, lam)
        self.assertTrue(torch.allclose(out, 0.5 * base + 0.5 * knn))

    def test_span_pool_trailing_mean(self):
        h = torch.arange(12, dtype=torch.float32).view(4, 3)
        pooled = smv2.span_pool(h, w=2)
        self.assertEqual(tuple(pooled.shape), (4, 3))
        self.assertTrue(torch.allclose(pooled[0], h[0]))
        self.assertTrue(torch.allclose(pooled[1], 0.5 * (h[0] + h[1])))
        self.assertTrue(torch.allclose(pooled[3], 0.5 * (h[2] + h[3])))
        self.assertTrue(torch.allclose(smv2.l2norm(torch.tensor([[3.0, 4.0]])),
                                       torch.tensor([[0.6, 0.8]])))

    def test_gate_features_shape_and_agreement(self):
        p_knn = torch.tensor([[0.0, 0.9, 0.1]])
        p_base = torch.tensor([[0.0, 0.2, 0.8]])
        sims = torch.tensor([[0.9, 0.5, 0.4]])
        f = smv2.gate_features(sims, p_knn, p_base)
        self.assertEqual(tuple(f.shape), (1, 9))
        self.assertTrue(torch.isfinite(f).all())
        self.assertEqual(float(f[0, 8]), 0.0)  # argmax disagreement
        self.assertAlmostEqual(float(f[0, 0]), 0.9)

    def test_calibrated_gate_bounds(self):
        gate = smv2.CalibratedGate(9)
        x = torch.randn(5, 9)
        gate.set_norm(x)
        lam = gate(x)
        self.assertEqual(tuple(lam.shape), (5,))
        self.assertTrue((lam >= 0).all() and (lam <= 0.9).all())


class TestResultArtifact(unittest.TestCase):
    path = ROOT / "semantic_memory_v2_results.json"

    def setUp(self):
        if not self.path.exists():
            self.skipTest("semantic_memory_v2_results.json not generated yet")
        self.res = json.loads(self.path.read_text(encoding="utf-8"))

    def test_schema_and_frozen_protocol(self):
        res = self.res
        self.assertEqual(res["schema"], "semantic_memory_v2_gs_v1")
        self.assertTrue(res["frozen_protocol"]["tasks_unchanged"])
        self.assertTrue(res["frozen_protocol"]["cortex_unchanged"])
        self.assertIn("calibration", res)
        self.assertIn("instore_readout_interface", res)
        self.assertIn("verdict", res)

    def test_base_recompute_matches_frozen_baseline(self):
        for fam in ("cloze_open", "cloze_mc", "paraphrase"):
            chk = self.res["results"][fam]["base_recompute_vs_frozen"]
            self.assertEqual(chk["acc_mismatches"], 0, fam)
            self.assertLess(chk["max_abs_nll_per_token_diff"], 1e-4, fam)
            self.assertAlmostEqual(
                self.res["results"][fam]["base_no_memory"]["acc"],
                0.7222 if fam == "cloze_mc" else (0.0278 if fam == "cloze_open" else 0.0),
                places=3)

    def test_required_conditions_and_controls(self):
        for fam in ("cloze_open", "cloze_mc", "paraphrase"):
            fo = self.res["results"][fam]
            for name in ("base_no_memory", "static_mix_tok", "static_mix_span",
                         "static_mix_rel", "calibrated_gate_rel",
                         "shuffled_memory_rel", "null_memory_uniform"):
                self.assertIn(name, fo)
                self.assertIn("acc", fo[name])
                self.assertIsNotNone(fo[name].get("nll_per_token_mean"))
        self.assertIn("acc", self.res["frozen_bm25_baseline"]["cloze_open"])

    def test_verdict_requires_content_specific_controls(self):
        v = self.res["verdict"]
        self.assertIn(v["verdict"], ("positive_content_specific",
                                     "null_or_negative_no_content_specific_gain"))
        for k in ("cloze_open:static_mix_rel", "cloze_mc:static_mix_rel",
                  "cloze_open:calibrated_gate_rel", "cloze_mc:calibrated_gate_rel"):
            self.assertIn(k, v)
            for f in ("acc_improved_ci", "nll_improved_ci",
                      "content_specific_acc", "content_specific_nll"):
                self.assertIn(f, v[k])

    def test_instore_readout_interface_reported(self):
        inst = self.res["instore_readout_interface"]
        self.assertIsNotNone(inst)
        self.assertIn("in_store", inst["conditions"])
        self.assertIn("unseen_context_lobo", inst["conditions"])
        self.assertIn("shuffled_targets", inst["conditions"])
        ins = inst["conditions"]["in_store"]["per_lam"]
        self.assertIn("lam0.5", ins)
        self.assertIn("mc_acc", ins["lam0.5"])
        self.assertGreater(ins["lam0.5"]["mc_acc"], 0.7222)
        lobo = inst["conditions"]["unseen_context_lobo"]["per_lam"]["lam0.5"]
        self.assertLess(lobo["mc_acc"] - 0.7222, 0.05)
        self.assertLess(inst["conditions"]["unseen_context_lobo"]["per_lam"]["copy_top1"]["first_tok_acc"], 0.05)

    def test_gate_calibration_on_val_not_suite(self):
        for mode in ("tok", "span", "rel"):
            cal = self.res["calibration"]["gates"][mode]
            self.assertGreater(cal["n_calib"], 0)
            self.assertGreater(cal["n_check"], 0)
            self.assertIn("val_nll_gate_check", cal)

    def test_tasks_file_still_matches_frozen_meta(self):
        meta = json.loads(gs.TASKS_META_PATH.read_text(encoding="utf-8"))
        self.assertEqual(gs.sha256_file(gs.TASKS_PATH), meta["tasks_sha256"])


if __name__ == "__main__":
    unittest.main()
