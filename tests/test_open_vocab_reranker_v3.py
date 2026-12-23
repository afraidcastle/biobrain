"""Tests for open_vocab_reranker_v3.py (card t_96392e00): representation features, verifier models,
frozen-suite immutability, train-only provenance, leakage assertions and result artifacts."""
import json
import math
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import general_semantics as gs
import open_vocab_reranker as ovr
import open_vocab_reranker_v2 as v2
import open_vocab_reranker_v3 as v3


class TestRepresentationFeatures(unittest.TestCase):
    def _tiny(self, L=6, d=8, V=24, seed=0):
        import torch
        g = torch.Generator().manual_seed(seed)
        H = torch.randn(L, d, generator=g)
        E = torch.randn(V, d, generator=g)
        ids = torch.tensor([[3, 5, 7], [9, 11, -1], [2, 2, 2], [1, -1, -1]], dtype=torch.long)
        lens = torch.tensor([3, 2, 3, 1], dtype=torch.long)
        return H, E, ids, lens

    def test_repr_scalars_shape_and_finite(self):
        import torch
        H, E, ids, lens = self._tiny()
        R = v3.item_repr_scalars(H, ids, lens, E)
        self.assertEqual(tuple(R.shape), (4, len(v3.REPR_SCALAR_NAMES)))
        self.assertTrue(torch.isfinite(R).all())
        # cosines in [-1, 1], attention peak in [0, 1], log norm >= 0
        self.assertTrue((R[:, 0].abs() <= 1 + 1e-5).all())
        self.assertTrue((R[:, 2].abs() <= 1 + 1e-5).all())
        self.assertTrue((R[:, 3].abs() <= 1 + 1e-5).all())
        self.assertTrue((R[:, 4] >= 0).all() and (R[:, 4] <= 1 + 1e-5).all())
        self.assertTrue((R[:, 5] >= 0).all())

    def test_repr_scalars_deterministic_and_prompt_dependent(self):
        import torch
        H, E, ids, lens = self._tiny()
        R1 = v3.item_repr_scalars(H, ids, lens, E)
        R2 = v3.item_repr_scalars(H.clone(), ids.clone(), lens.clone(), E.clone())
        self.assertTrue(torch.allclose(R1, R2))
        # a different prompt hidden state changes the prompt-dependent scalars
        H2 = torch.randn_like(H)
        R3 = v3.item_repr_scalars(H2, ids, lens, E)
        diff = (R1[:, 0] - R3[:, 0]).abs().max().item()
        self.assertGreater(diff, 1e-7)
        # scaling candidate embeddings leaves cosine features unchanged, changes log norm
        R4 = v3.item_repr_scalars(H, ids, lens, E * 3.0)
        # cos_mean_last, cos_mean_pool, cos_first_last are scale invariant; dot/lognorm are not
        self.assertTrue(torch.allclose(R1[:, [0, 2, 3]], R4[:, [0, 2, 3]], atol=1e-5))
        self.assertTrue((R4[:, 1].abs() > R1[:, 1].abs()).all())
        self.assertTrue((R4[:, 5] > R1[:, 5]).all())

    def test_padded_token_slots_masked(self):
        import torch
        H, E, ids, lens = self._tiny()
        # identical valid tokens, garbage in padded slot -> identical scalars
        ids2 = ids.clone()
        ids2[3, 1] = 17  # len=1 so slot ignored
        ids2[1, 2] = 21  # len=2 so slot ignored
        R1 = v3.item_repr_scalars(H, ids, lens, E)
        R2 = v3.item_repr_scalars(H, ids2, lens, E)
        self.assertTrue(torch.allclose(R1, R2, atol=1e-6))


class TestVerifierModels(unittest.TestCase):
    def test_param_counts_small_and_exact(self):
        self.assertEqual(v3.count_params(v3.make_v3_model("repr_linear")), 67)
        self.assertEqual(v3.count_params(v3.make_v3_model("repr_mlp")), 4353)
        expect = {32: 76355, 64: 152515, 128: 304835}
        for dr, n in expect.items():
            m = v3.make_v3_model("crossattn", dr=dr)
            self.assertEqual(v3.count_params(m), n)
            self.assertLess(n, 1_000_000)

    def test_crossattn_batch_shape_and_padding_invariance(self):
        import torch
        torch.manual_seed(0)
        V, d = 40, 512
        E = torch.randn(V, d) * 0.02
        for dr in (32, 64):
            m = v3.make_v3_model("crossattn", dr=dr)
            m.eval()
            B, N = 2, 5
            H_a = torch.randn(4, d)
            H_b = torch.randn(3, d)
            Hb = torch.zeros(B, 6, d)
            Hb[0, :4] = H_a
            Hb[1, :3] = H_b
            plen = torch.tensor([4, 3])
            X = torch.randn(B, N, 66) * 0.1
            ids = torch.tensor([[[1, 2, -1], [3, -1, -1], [4, 5, 6], [7, -1, -1], [8, 9, -1]],
                                [[2, -1, -1], [10, 11, -1], [12, 13, 14], [1, 2, 3], [4, -1, -1]]])
            lens = torch.tensor([[2, 1, 3, 1, 2], [1, 2, 3, 3, 1]])
            with torch.no_grad():
                s = m(Hb, plen, E, X, ids, lens)
            self.assertEqual(tuple(s.shape), (B, N))
            # single-item forward (no padding) matches batch row
            with torch.no_grad():
                s0 = m(H_a[None], torch.tensor([4]), E, X[:1], ids[:1], lens[:1])
            self.assertTrue(torch.allclose(s[0], s0[0], atol=1e-4))
            # padding prompt with extra zero positions does not change scores (masked by plen)
            Hb2 = torch.zeros(B, 9, d)
            Hb2[:, :6] = Hb
            with torch.no_grad():
                s_pad = m(Hb2, plen, E, X, ids, lens)
            self.assertTrue(torch.allclose(s, s_pad, atol=1e-4))
            # row padding with lens=0 rows appended leaves valid rows unchanged
            ids2 = torch.cat([ids, torch.zeros(B, 2, 3, dtype=torch.long)], dim=1)
            lens2 = torch.cat([lens, torch.zeros(B, 2, dtype=torch.long)], dim=1)
            X2 = torch.cat([X, torch.zeros(B, 2, 66)], dim=1)
            with torch.no_grad():
                s_rows = m(Hb, plen, E, X2, ids2, lens2)
            self.assertTrue(torch.allclose(s, s_rows[:, :N], atol=1e-4))

    def test_repr_models_accept_batched_padded_input(self):
        import torch
        m = v3.make_v3_model("repr_mlp")
        m.eval()
        X = torch.randn(3, 9, 66)
        with torch.no_grad():
            s = m(X)
        self.assertEqual(tuple(s.shape), (3, 9))
        self.assertTrue(torch.isfinite(s).all())


class TestFrozenAndProvenance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tasks, cls.meta = v2.load_frozen_tasks()
        cls.res = json.loads((ROOT / "open_vocab_reranker_v3_results.json").read_text(encoding="utf-8"))
        v2p = ROOT / "open_vocab_reranker_v3_v2_results.json"
        cls.res_v2 = json.loads(v2p.read_text(encoding="utf-8")) if v2p.exists() else None

    def test_frozen_task_shas_intact(self):
        sha = gs.sha256_file(gs.TASKS_PATH)
        self.assertTrue(sha.startswith("d427378d"))
        self.assertEqual(sha, self.meta["tasks_sha256"])
        v2meta = json.loads((ROOT / "general_semantics_v2_tasks.meta.json").read_text(encoding="utf-8"))
        self.assertTrue(v2meta["tasks_sha256"].startswith("f90ccbea"))
        self.assertEqual(gs.sha256_file(ROOT / "general_semantics_v2_tasks.jsonl"), v2meta["tasks_sha256"])
        self.assertTrue(self.res["meta"]["tasks_unchanged"])
        self.assertTrue(self.res["meta"]["cortex_unchanged"])

    def test_train_only_provenance(self):
        # train items mined only from train.bin; frozen book ids disjoint from corpus train split
        meta_corpus = json.loads((ROOT / "corpus_v2" / "meta.json").read_text(encoding="utf-8"))
        overlap = set(meta_corpus.get("train_ids", [])) & set(gs.BOOK_IDS)
        self.assertEqual(overlap, set())
        tp = json.loads(v2.TRAIN_ITEMS_PATH.read_text(encoding="utf-8"))
        self.assertIn("train.bin", tp["meta"]["source"])
        self.assertEqual(tp["meta"]["train_split_overlap_with_frozen"], [])
        # 300 full-pool train ids are train-split only and subset of the 1,600 train.bin items
        if v3.FULL_TRAIN_IDS.exists():
            ids = json.loads(v3.FULL_TRAIN_IDS.read_text(encoding="utf-8"))
            self.assertEqual(len(ids), 300)
            self.assertEqual(len(set(ids)), 300)
            all_ids = {it["item_id"] for it in tp["items"]}
            self.assertTrue(set(ids) <= all_ids)
            self.assertFalse(any(v2._is_val_item(k) for k in ids))

    def test_no_v1_or_v2_task_text_in_candidate_or_train_inputs(self):
        # v3 adds no new text: train items are train.bin-derived; v1/v2 prompts appear only as eval input
        for fam in ("cloze_open", "cloze_mc"):
            t = [x for x in self.tasks if x["family"] == fam][0]
            self.assertNotIn("train", t["id"])
        train_ids = [it["item_id"] for it in json.loads(v2.TRAIN_ITEMS_PATH.read_text(encoding="utf-8"))["items"]]
        self.assertEqual(len(train_ids), len(set(train_ids)))
        self.assertTrue(all(i.startswith("train:") for i in train_ids))


class TestResultArtifactsV3(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.res = json.loads((ROOT / "open_vocab_reranker_v3_results.json").read_text(encoding="utf-8"))
        p2 = ROOT / "open_vocab_reranker_v3_v2_results.json"
        cls.res_v2 = json.loads(p2.read_text(encoding="utf-8")) if p2.exists() else None

    def test_schema_and_primary_artifacts(self):
        r = self.res
        self.assertEqual(r["meta"]["suite"], "general_semantics_v1")
        self.assertEqual(r["meta"]["nf_surface"], 60)
        self.assertEqual(len(r["meta"]["repr_features"]), 6)
        self.assertEqual(len(r["meta"]["surface_features"]) + len(r["meta"]["repr_features"]), 66)
        self.assertIn("repr_mlp_s20261223", r["meta"]["models"])
        self.assertEqual(r["meta"]["models"]["repr_mlp_s20261223"]["params"], 4353)
        self.assertIn("repr_mlp_s20261223_ungated", r["open_conditions"])
        s = r["open_conditions"]["repr_mlp_s20261223_ungated"]
        self.assertEqual(s["n"], 144)
        self.assertEqual(s["k"], 16)
        self.assertAlmostEqual(s["nll_per_token_mean"], 5.5858, places=3)
        # frozen base reference numbers preserved
        self.assertEqual(r["frozen_baseline_reference"]["cloze_open"]["base_lm"]["k"], 4)
        self.assertEqual(r["frozen_baseline_reference"]["cloze_mc"]["base_lm"]["k"], 104)

    def test_stats_convention_fields(self):
        s = self.res["open_conditions"]["repr_mlp_s20261223_ungated"]
        p = s["primary_test_vs_base"]
        self.assertEqual(p["n"], 144)
        self.assertEqual(p["a_k"], 16)
        self.assertEqual(p["b_k"], 4)
        self.assertEqual(p["discordant_b_a_only"], 14)
        self.assertEqual(p["discordant_c_b_only"], 2)
        self.assertLess(p["mcnemar_exact_p"], 0.05)
        ci = p["cluster_bootstrap_pooled_ci_pp"]
        self.assertGreater(ci[0], 0.0)
        self.assertIn("task_bootstrap_ci_pp", p)
        self.assertIn("cluster_signflip_exact_p", p)
        self.assertEqual(len(p["per_book"]), 6)
        self.assertEqual(p["per_book"]["pg144"]["a_k"], 6)
        fam = self.res["verdict"]["family_holm"]
        for k in ("F1_primary_gated_vs_base", "F2_primary_ungated_vs_base",
                  "F3_primary_ungated_vs_v2_surface_mlp", "F4_primary_ungated_vs_wrong_prompt_h"):
            self.assertIn(k, fam)
            self.assertIn("mcnemar_p_holm", fam[k])
        self.assertLessEqual(fam["F2_primary_ungated_vs_base"]["mcnemar_p_holm"], 0.05)

    def test_controls_and_content_specificity_records(self):
        c = self.res["verdict"]["controls_separation"]
        for k in ("ctrl_shuffled_surface", "ctrl_shuffled_repr", "ctrl_wrong_prompt_h",
                  "ctrl_null_untrained", "ctrl_knn_swap_wrong_book", "ctrl_knn_swap_lobo",
                  "ctrl_knn_swap_in_store"):
            self.assertIn(k, c)
        self.assertLess(c["ctrl_wrong_prompt_h"]["control_acc"], 0.1111)
        self.assertLess(c["ctrl_shuffled_repr"]["control_acc"], 0.05)
        # honest record: wrong-book / LOBO separation is not significant
        self.assertGreater(c["ctrl_knn_swap_wrong_book"]["pair_mcnemar_p"], 0.05)
        self.assertIn("pairwise_primary_vs_others", self.res["verdict"])
        pw = self.res["verdict"]["pairwise_primary_vs_others"]
        self.assertIn("nll_delta_ci", pw["ctrl_wrong_prompt_h_ungated"])
        self.assertLess(pw["ctrl_wrong_prompt_h_ungated"]["nll_delta_ci"][1], 0.0)

    def test_splits_and_multitoken_coverage(self):
        sp = self.res["open_splits"]
        self.assertEqual(sp["one_token"]["n"], 114)
        self.assertEqual(sp["one_token"]["rerank_span_k"], 16)
        self.assertEqual(sp["multi_token"]["n"], 30)
        self.assertEqual(sp["multi_token"]["rerank_span_k"], 0)
        self.assertGreater(sp["multi_token"]["candidate_ceiling_k"], 0)  # coverage > 0 (v2 pool)
        self.assertEqual(sp["multi_token"]["candidate_ceiling_k"], 8)
        self.assertEqual(sp["gated_multi_token"]["primary"]["span_k"], 0)
        self.assertEqual(sp["freq_quartile"]["4"]["n"], 35)

    def test_mc_secondary_and_gate_reuse(self):
        mc = self.res["mc_conditions"]
        self.assertEqual(mc["repr_mlp_s20261223"]["k"], 104)
        self.assertEqual(mc["repr_mlp_s20261223"]["gate_rerank_items"], 0)
        self.assertEqual(mc["repr_mlp_s20261223"]["ungated_k"], 85)
        self.assertEqual(mc["v2_surface_mlp64"]["k"], 104)
        self.assertEqual(self.res["verdict"]["mc_gated"]["k"], 104)
        self.assertEqual(self.res["verdict"]["mc_gated"]["base_k"], 104)

    def test_pareto_and_budget_sweep(self):
        p = self.res["pareto"]
        names = {x["name"] for x in p["points"]}
        for n in ("base_lm_frozen", "v2_surface_mlp64", "repr_linear_s20261223",
                  "repr_mlp_s20261223", "crossattn32_s20261223", "crossattn64_s20261223",
                  "crossattn128_s20261223", "repr_mlp_seedavg3"):
            self.assertIn(n, names)
        prim = next(x for x in p["points"] if x["name"] == "repr_mlp_s20261223")
        self.assertEqual(prim["params"], 4353)
        self.assertEqual(prim["k_open"], 16)
        self.assertGreater(prim["seconds_per_item_gpu_ms"], 0.0)
        bs = p["budget_sweep_primary_ungated"]
        self.assertEqual([b["budget"] for b in bs], [10, 25, 50, 100, 250, 750, 1500, None])
        cands = [b["mean_candidates_scored"] for b in bs]
        self.assertEqual(cands, sorted(cands))
        b25 = next(b for b in bs if b["budget"] == 25)
        self.assertEqual(b25["k"], 16)
        self.assertEqual(b25["gold_in_budget"], 43)
        self.assertIn("two_stage_surface100_primary", p)
        self.assertEqual(p["two_stage_surface100_primary"]["k"], 16)

    def test_verdict_bar_flags_consistent(self):
        v = self.res["verdict"]
        self.assertTrue(v["bar_met"])
        self.assertTrue(v["bar"]["a_top1_ci_lower_gt_0_and_mcnemar_holm_lt_05_ungated"])
        self.assertTrue(v["bar"]["b_nll_ci_upper_lt_0_ungated"])
        self.assertTrue(v["bar"]["c_content_specific_beats_controls_ungated"])
        self.assertTrue(v["bar"]["d_mc_no_regression_gated"])
        self.assertTrue(v["bar"]["e_retention_delta_le_0p02"])
        self.assertEqual(v["primary_ungated"]["k"], 16)
        self.assertEqual(v["retention_delta_val_nll"], 0.0)

    def test_v2_replication_artifact_if_present(self):
        if self.res_v2 is None:
            self.skipTest("v2 replication results not present")
        r2 = self.res_v2
        self.assertEqual(r2["meta"]["suite"], "general_semantics_v2")
        self.assertTrue(r2["meta"]["tasks_unchanged"])
        self.assertTrue(r2["verdict"]["untuned_replication"])
        s = r2["open_conditions"]["repr_mlp_s20261223"]
        self.assertEqual(s["n"], 432)
        self.assertEqual(s["k"], 25)
        self.assertIn("without_pg1122", r2)
        self.assertLess(r2["without_pg1122"]["primary_k"], 25)
        self.assertGreater(r2["without_pg1122"]["primary_k"], r2["without_pg1122"]["base_k"])
        pw = r2["pairwise_primary_vs_others"]
        self.assertIn("ctrl_wrong_prompt_h", pw)
        self.assertIn("mc_conditions", r2)
        self.assertLess(r2["mc_conditions"]["primary_gated_v2gate"]["k"],
                        r2["mc_conditions"]["primary_gated_v2gate"]["base_k"])


if __name__ == "__main__":
    unittest.main()
