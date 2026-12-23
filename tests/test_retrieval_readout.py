"""Tests for retrieval_readout.py: datastore metadata, probability-space kNN readout
primitives, learned gate, frozen-suite result artifact, and ceiling conditions."""
import json
import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import retrieval_readout as rr
import general_semantics as gs


class TestReadoutPrimitives(unittest.TestCase):
    def test_l2norm_rows_unit(self):
        x = torch.tensor([[3.0, 4.0], [0.0, 5.0]])
        n = rr.l2norm(x)
        self.assertTrue(torch.allclose(n.norm(dim=-1), torch.ones(2), atol=1e-5))
        self.assertTrue(torch.allclose(n[0], torch.tensor([0.6, 0.8])))

    def test_softmax_weights_sums_and_sharpens(self):
        sims = torch.tensor([[0.9, 0.8, 0.2]])
        w_hot = rr.softmax_weights(sims, 0.02)
        w_cold = rr.softmax_weights(sims, 0.5)
        self.assertAlmostEqual(float(w_hot.sum()), 1.0, places=5)
        self.assertAlmostEqual(float(w_cold.sum()), 1.0, places=5)
        self.assertGreater(float(w_hot[0, 0]), float(w_cold[0, 0]))
        self.assertGreaterEqual(float(w_hot[0, 0]), float(w_hot[0, 1]))

    def test_sparse_knn_probs_aggregates_duplicate_values(self):
        vals = torch.tensor([[5, 5, 7], [3, 3, 3]])
        w = torch.tensor([[0.5, 0.3, 0.2], [0.4, 0.4, 0.2]])
        p = rr.sparse_knn_probs(vals, w, V=9)
        self.assertEqual(tuple(p.shape), (2, 9))
        self.assertAlmostEqual(float(p[0, 5]), 0.8, places=5)
        self.assertAlmostEqual(float(p[0, 7]), 0.2, places=5)
        self.assertAlmostEqual(float(p[1, 3]), 1.0, places=5)
        self.assertAlmostEqual(float(p.sum()), 2.0, places=5)
        self.assertEqual(float(p[0, 0]), 0.0)

    def test_mixture_endpoints_and_broadcast(self):
        base = torch.tensor([[0.2, 0.5, 0.3]])
        knn = torch.tensor([[0.0, 0.1, 0.9]])
        self.assertTrue(torch.allclose(rr.mixture_probs(base, knn, 0.0), base))
        self.assertTrue(torch.allclose(rr.mixture_probs(base, knn, 1.0), knn))
        lam = torch.tensor([0.5])
        out = rr.mixture_probs(base, knn, lam)
        self.assertTrue(torch.allclose(out, 0.5 * base + 0.5 * knn))

    def test_entropy_norm_bounds(self):
        uniform = torch.full((1, 8), 1.0 / 8)
        point = torch.tensor([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
        self.assertAlmostEqual(float(rr.entropy_norm(uniform)[0]), 1.0, places=5)
        self.assertAlmostEqual(float(rr.entropy_norm(point)[0]), 0.0, places=5)

    def test_key_modes_shapes_and_unit_norm(self):
        raw = torch.randn(6, 8) * torch.tensor([1, 10, 0.1, 2, 3, 0.5, 4, 7]).repeat(6, 1)
        mu, sd = raw.mean(0), raw.std(0).clamp_min(1e-6)
        for mode in ("cos", "white"):
            k = rr.store_keys_for_mode(raw, mu, sd, mode)
            self.assertEqual(k.dtype, torch.float16)
            self.assertEqual(tuple(k.shape), (6, 8))
            self.assertTrue(torch.allclose(k.float().norm(dim=-1), torch.ones(6), atol=2e-2))
            q = rr.query_keys_for_mode(raw[:2], mu, sd, mode)
            self.assertEqual(tuple(q.shape), (2, 8))
        with self.assertRaises(ValueError):
            rr.store_keys_for_mode(raw, mu, sd, "bogus")

    def test_gate_features_shape_and_bounds(self):
        Q, k, V = 2, 4, 12
        sims = torch.rand(Q, k)
        w = rr.softmax_weights(sims, 0.1)
        idx = torch.tensor([[0, 1, 2, 3], [3, 2, 1, 0]])
        nxt = torch.arange(V, dtype=torch.long)
        prev = torch.arange(V, dtype=torch.long)
        p_knn = rr.sparse_knn_probs(nxt[idx], w, V)
        p_base = torch.softmax(torch.randn(Q, V), -1)
        last = torch.tensor([2, 3])
        feats = rr.gate_features(sims, w, idx, p_knn, p_base, nxt, prev, last)
        self.assertEqual(tuple(feats.shape), (Q, len(rr.GATE_FEATURES)))
        self.assertTrue(torch.isfinite(feats).all())
        # frame_mass: only neighbour whose prev == last token counts
        last0 = last[0]
        expect = sum(float(w[0, j]) for j in range(k) if int(prev[int(idx[0, j])]) == int(last0))
        self.assertAlmostEqual(float(feats[0, rr.GATE_FEATURES.index("frame_mass")]), expect, places=5)

    def test_lambda_gate_bounds_and_calib_roundtrip(self):
        g = rr.LambdaGate(len(rr.GATE_FEATURES))
        x = torch.randn(7, len(rr.GATE_FEATURES))
        g.set_norm(x)
        lam = g(x)
        self.assertEqual(tuple(lam.shape), (7,))
        self.assertTrue((lam >= 0).all() and (lam <= 0.9).all())
        entry = {"gate_weights": {n: float(v) for n, v in
                                  zip(rr.GATE_FEATURES, g.lin.weight.detach().flatten())},
                 "gate_bias": float(g.lin.bias.detach()),
                 "gate_mu": [float(v) for v in g.mu],
                 "gate_sd": [float(v) for v in g.sd]}
        g2 = rr.gate_from_calib(entry, "cpu")
        self.assertTrue(torch.allclose(g2(x), g(x), atol=1e-5))

    def test_select_temperature_lambda_picks_best_nonzero(self):
        grid = {"T=0.1": {"grid": {"0": {"nll": 4.0}, "0.05": {"nll": 3.99}, "0.2": {"nll": 3.95}}},
                "T=0.5": {"grid": {"0": {"nll": 4.0}, "0.05": {"nll": 3.999}}}}
        sel = rr.select_temperature_lambda(grid)
        self.assertEqual(sel["best_T"], 0.1)
        self.assertAlmostEqual(sel["best_lambda"], 0.2)
        self.assertAlmostEqual(sel["best_nll"], 3.95)
        self.assertIsNone(rr.select_temperature_lambda({"T=0.1": {"grid": {"0": {"nll": 1.0}}}}))

    def test_cluster_bootstrap_ci_deterministic_and_brackets_mean(self):
        blk = torch.arange(40).numpy() // 5
        deltas = torch.linspace(-0.1, 0.1, 40).numpy()
        ci = rr.cluster_bootstrap_ci(blk, deltas, n_boot=200, seed=7)
        self.assertEqual(len(ci), 2)
        self.assertLessEqual(ci[0], float(deltas.mean()) + 1e-6)
        self.assertGreaterEqual(ci[1], float(deltas.mean()) - 1e-6)
        self.assertEqual(ci, rr.cluster_bootstrap_ci(blk, deltas, n_boot=200, seed=7))

    def test_train_store_offsets_unique_and_in_range(self):
        offs = rr.train_store_offsets(32, 10_000)
        self.assertEqual(len(offs), 32)
        self.assertEqual(len(set(offs.tolist())), 32)
        self.assertTrue((offs >= rr.BLOCK).all() and (offs <= 10_000 - rr.BLOCK - 1).all())


class TestTrainStoreArtifact(unittest.TestCase):
    path = rr.STORE_PATH

    def setUp(self):
        if not self.path.exists():
            self.skipTest("retrieval_store_16k.pt not built (run --stage store)")

    def test_store_is_train_only_and_well_formed(self):
        st = rr.load_train_store(self.path)
        meta = st["meta"]
        self.assertEqual(meta["schema"], "retrieval_store_16k_v1")
        self.assertEqual(meta["train_bin"], "corpus_v2/v2_16k/train.bin")
        self.assertEqual(meta["train_bin_sha256"], gs.sha256_file(gs.TRAIN_BIN))
        self.assertEqual(meta["cortex_sha256"], gs.sha256_file(gs.CHECKPOINT))
        self.assertEqual(meta["rows"], int(st["keys"].shape[0]))
        self.assertEqual(meta["d"], 512)
        self.assertEqual(meta["rows_per_block"], rr.ROWS_PER_BLOCK)
        self.assertGreaterEqual(meta["n_blocks"], 1024)
        self.assertEqual(int(st["nxt"].max()) < gs.VOCAB_SIZE, True)
        self.assertEqual(int(st["prev"].max()) < gs.VOCAB_SIZE, True)


class TestResultArtifact(unittest.TestCase):
    path = rr.OUT_PATH

    def setUp(self):
        if not self.path.exists():
            self.skipTest("retrieval_readout_results.json not generated yet")
        self.res = json.loads(self.path.read_text(encoding="utf-8"))

    def test_schema_and_frozen_protocol(self):
        res = self.res
        self.assertEqual(res["schema"], "retrieval_readout_gs_v1")
        for sec in ("suite", "val_diagnostic", "instore_ceiling", "report"):
            self.assertIn(sec, res)
        fp = res["suite"]["frozen_protocol"]
        self.assertTrue(fp["tasks_unchanged"])
        self.assertTrue(fp["cortex_unchanged"])
        self.assertEqual(fp["tasks_sha256"], json.loads(
            gs.TASKS_META_PATH.read_text(encoding="utf-8"))["tasks_sha256"])
        self.assertEqual(gs.sha256_file(gs.TASKS_PATH), fp["tasks_sha256"])

    def test_base_recompute_matches_frozen_baseline(self):
        for fam in ("cloze_open", "cloze_mc", "paraphrase"):
            chk = self.res["suite"]["results"][fam]["base_recompute_vs_frozen"]
            self.assertEqual(chk["acc_mismatches"], 0, fam)
            self.assertLess(chk["max_abs_nll_per_token_diff"], 1e-4, fam)

    def test_required_conditions_and_controls(self):
        for fam in ("cloze_open", "cloze_mc", "paraphrase"):
            fo = self.res["suite"]["results"][fam]
            for name in ("base_no_memory", "knn_static_white", "knn_gate_white",
                         "knn_static_cos", "knn_gate_cos", "shuffled_targets_static",
                         "shuffled_targets_gate", "null_uniform_static", "null_uniform_gate"):
                self.assertIn(name, fo, f"{fam}:{name}")
                e = fo[name]
                self.assertIn("acc", e)
                self.assertIn("nll_per_token_mean", e)
                self.assertIn("acc_wilson", e)
                self.assertIn("vs_base", e)
                self.assertIn("nll_delta_ci", e["vs_base"])
                self.assertIn("paired_diff_ci", e["vs_base"])
                self.assertIn("mde_pp_approx", e)
                for bk in ("by_answer_tokens", "by_train_freq_quartile", "per_book", "per_task_nll_vs_base"):
                    self.assertIn(bk, e)

    def test_gate_beats_base_or_matches_on_nll_but_no_content_specific_top1(self):
        """Regression / honesty guard: the recorded outcome is the honest negative."""
        fo = self.res["suite"]["results"]["cloze_mc"]
        self.assertEqual(fo["base_no_memory"]["acc"], 0.7222)
        self.assertLessEqual(fo["knn_gate_white"]["acc"], 0.75)
        rep = self.res["report"]
        sc = rep["success_criteria"]
        self.assertFalse(sc["unseen_context_top1_gain_ci"]["pass"])
        self.assertFalse(sc["content_specific_nll"]["pass"])
        self.assertTrue(sc["retention"]["pass"])
        self.assertFalse(rep["all_success_criteria_pass"])
        self.assertIn("NEGATIVE", rep["overall_verdict"])

    def test_memory_is_train_only_in_suite_provenance(self):
        ms = self.res["suite"]["memory_store"]
        self.assertEqual(ms["source"], "corpus_v2/v2_16k/train.bin ONLY (train-only; eval books never enter)")
        self.assertEqual(ms["train_bin"], "corpus_v2/v2_16k/train.bin")
        self.assertGreaterEqual(ms["rows"], 1_000_000)
        self.assertEqual(ms["rows_per_block"], rr.ROWS_PER_BLOCK)

    def test_gate_fit_on_val_not_suite(self):
        cal = self.res["suite"]["calibration"]
        self.assertIn(cal["primary_mode"], rr.KEY_MODES)
        for mode in rr.KEY_MODES:
            e = cal["key_modes"][mode]
            self.assertGreater(cal["calib_positions"], 0)
            self.assertGreater(cal["check_positions"], 0)
            self.assertIn("check", e)
            for k in ("base", "static_mix", "gate"):
                self.assertIn(k, e["check"])
            self.assertEqual(len(e["gate_mu"]), len(rr.GATE_FEATURES))

    def test_val_diagnostic_reports_controls_and_slices(self):
        v = self.res["val_diagnostic"]
        self.assertGreaterEqual(v["n_positions"], 2000)
        self.assertIn(v["primary_mode"], rr.KEY_MODES)
        for k in ("shuffled_targets_check", "null_uniform_check",
                  "shuffled_targets_content_word", "null_uniform_content_word"):
            self.assertIn(k, v["controls"])
            for cond in ("base", "static", "gate"):
                self.assertIn(cond, v["controls"][k])
        mr = v["mode_results"][v["primary_mode"]]
        self.assertIn("check_content_word", mr)
        # both controls are worse than base on val (content-specific memory signal in-distribution)
        base_nll = mr["check"]["base"]["nll"]
        self.assertGreater(v["controls"]["shuffled_targets_check"]["static"]["nll"], base_nll)
        self.assertGreater(v["controls"]["null_uniform_check"]["static"]["nll"], base_nll)

    def test_instore_ceiling_and_lobo(self):
        ins = self.res["instore_ceiling"]
        co = ins["conditions"]
        self.assertGreater(co["in_store"]["cloze_mc:lam0.5"]["acc"], 0.98)
        self.assertLess(co["lobo"]["cloze_mc:lam0.5"]["acc"], 0.80)
        self.assertAlmostEqual(co["shuffled_targets"]["cloze_mc:lam0.5"]["acc"], 0.7222, places=3)
        self.assertGreater(co["in_store"]["cloze_open:lam0.5"]["first_token_acc"], 0.5)
        self.assertLessEqual(co["lobo"]["cloze_open:lam0.5"]["first_token_acc"], 0.10)
        self.assertAlmostEqual(co["in_store"]["cloze_mc:lam0.5"]["acc"], 0.9931, places=3)

    def test_breakdown_groups_cover_all_tasks(self):
        for fam in ("cloze_open", "cloze_mc"):
            e = self.res["suite"]["results"][fam]["knn_gate_white"]
            self.assertEqual(sum(v["n"] for v in e["by_answer_tokens"].values()), 144)
            self.assertEqual(sum(v["n"] for v in e["by_train_freq_quartile"].values()), 144)
            self.assertEqual(sum(v["n"] for v in e["per_book"].values()), 144)


if __name__ == "__main__":
    unittest.main()
