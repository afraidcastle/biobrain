"""Tests for open_vocab_reranker.py (card t_193af5d9): candidate-generation/feature primitives,
n-gram vectorisation, frozen-suite immutability, train-item provenance, and result artifacts."""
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


class TestPrimitives(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.piece = ovr.PieceInfo()
        cls.tasks, cls.meta = ovr.load_frozen_tasks()
        cls.open_tasks = [t for t in cls.tasks if t["family"] == "cloze_open"]
        cls.mc_tasks = [t for t in cls.tasks if t["family"] == "cloze_mc"]

    # ---------------------------------------------------------------- piece rules
    def test_all_frozen_open_gold_spans_are_valid_word_spans(self):
        n_multi = 0
        for t in self.open_tasks:
            aid = tuple(gs.encode(t["answer"]))
            self.assertTrue(self.piece.is_valid_word_span(aid), (t["id"], t["answer"]))
            if len(aid) > 1:
                n_multi += 1
        self.assertEqual(len(self.open_tasks), 144)
        self.assertEqual(n_multi, 30)

    def test_word_span_validity_rejects_junk(self):
        p = self.piece
        self.assertFalse(p.is_valid_word_span((0,)))
        bad = []
        for i in range(min(gs.VOCAB_SIZE, 4000)):
            s = p.pieces[i]
            if s.strip() and not (s.startswith(" ") and s[1:].isalpha() and s[1:].islower()):
                bad.append((i,))
                if len(bad) >= 5:
                    break
        for sp in bad:
            self.assertFalse(p.is_valid_word_span(sp), sp)

    def test_type_table_matches_span_type_features(self):
        p = self.piece
        for tok in [int(t) for t in p.word_start_ids[:20]]:
            a = p.type_table[tok]
            b = p.span_type_features((tok,))
            self.assertTrue(np.allclose(a, b), tok)

    def test_feature_schema_fixed(self):
        self.assertEqual(ovr.NF, len(ovr.FEATURES))
        self.assertEqual(len(set(ovr.FEATURES)), ovr.NF)
        self.assertEqual(ovr.NF, 55)
        for n in ovr.KNN_FEATURE_NAMES:
            self.assertIn(n, ovr.FIDX)

    # ---------------------------------------------------------------- ngram view
    def test_ngram_view_matches_tokengram_rows(self):
        rng = np.random.default_rng(0)
        ids = rng.integers(0, 40, size=3000)
        ng = gs.TokenNGram(order=3, V=40).fit(ids)
        nv = ovr.NGramView(ng)
        ctx = [3, 7, 11]
        row = ng.row(ctx)
        for t in [1, 5, 9, 39]:
            p, c = nv.tri_prob_arr(np.array([7]), np.array([11]), np.array([t]))
            self.assertAlmostEqual(float(p[0]), float(row[t]), places=12)
        rb = ng.row([11])
        for t in [1, 5, 9, 39]:
            p, c = nv.bi_prob_arr(np.array([11]), np.array([t]))
            self.assertAlmostEqual(float(p[0]), float(rb[t]), places=12)
        # span_probs chaining over a 3-token span
        t0 = np.array([1]); t1 = np.array([2]); t2 = np.array([3]); lens = np.array([3])
        uni, bi, tri, bic, tric = nv.span_probs(ctx, t0, t1, t2, lens)
        self.assertAlmostEqual(float(tri[0, 0]), float(row[1]), places=12)
        self.assertAlmostEqual(float(tri[0, 1]), float(ng.row([7, 11, 1])[2]), places=12)
        self.assertAlmostEqual(float(tri[0, 2]), float(ng.row([1, 2])[3]), places=12)
        # short-context fallback: trigram == bigram when context length < 2
        u2, b2, tr2, bc2, tc2 = nv.span_probs([11], t0, t1, t2, lens)
        self.assertAlmostEqual(float(tr2[0, 0]), float(rb[1]), places=12)

    # ---------------------------------------------------------------- knn aggregation
    def test_knn_precompute_aggregation(self):
        V = 32
        rng = np.random.default_rng(4)
        Nrow = 50
        src = ovr.KnnSource(rng.integers(0, V, size=Nrow), rng.integers(0, V, size=Nrow),
                            rng.integers(0, V, size=Nrow), rng.integers(0, V, size=Nrow), V)
        kidx = rng.integers(0, Nrow, size=10)
        sims = np.sort(rng.random(10))[::-1].astype(np.float32)
        kst = ovr.knn_precompute(sims, kidx, src)
        self.assertAlmostEqual(float(kst["mass"].sum()), 1.0, places=4)
        self.assertEqual(int(kst["count"].sum()), 10)
        self.assertEqual(float(kst["top1_sim"]), float(sims[0]))
        # rank[token] ordering matches descending mass
        top_tok = int(np.argmax(kst["mass"]))
        self.assertEqual(int(kst["rank"][top_tok]), 0)
        # every non-1-token span lookup is bounded and finite
        vals = ovr.knn_features_for_span(kst, (2, 3, 1))
        self.assertEqual(len(vals), len(ovr.KNN_FEATURE_NAMES))
        self.assertTrue(all(math.isfinite(x) for x in vals))
        ovr.make_knn_stats_with_frame(kst, [1, 2, 3])
        self.assertIn("frame_mass", kst)

    # ---------------------------------------------------------------- feature matrix
    def test_candidate_plan_and_feature_matrix_deterministic(self):
        V = gs.VOCAB_SIZE
        rng = np.random.default_rng(5)
        ids_big = rng.integers(0, V, size=4000)
        ng_big = gs.TokenNGram(order=3, V=V).fit(ids_big)
        nv = ovr.NGramView(ng_big)
        Nrow = 300
        src = ovr.KnnSource(rng.integers(0, V, size=Nrow), rng.integers(0, V, size=Nrow),
                            rng.integers(0, V, size=Nrow), rng.integers(0, V, size=Nrow), V)
        kidx = rng.integers(0, Nrow, size=16)
        sims = np.sort(rng.random(16))[::-1].astype(np.float32)
        kst = ovr.knn_precompute(sims, kidx, src)
        pid = [256 + i % 100 for i in range(25)]
        ovr.make_knn_stats_with_frame(kst, pid)
        logp0 = -rng.random(V).astype(np.float32) * 6.0
        # make two known word tokens plausible
        ws = [int(x) for x in self.piece.word_start_ids[:2]]
        cont = [int(x) for x in self.piece.cont_ids[:2]]
        logp0[ws[0]] = -0.4
        logp0[cont[0]] = -0.2
        cfg = {"lm_top": 60, "seed1": 6, "cont_top": 2}
        plan = ovr.plan_candidates(pid, logp0, nv, kst, self.piece, cfg)
        rows1 = {}
        for s in plan["seeds"]:
            r = logp0.copy(); r[cont[0]] = -0.1
            rows1[int(s)] = r
        plan = ovr.extend_stage1(plan, rows1, self.piece, cfg)
        rows2 = {(int(a), int(b)): logp0.copy() for (a, b) in plan["stage2"]}
        plan = ovr.extend_stage2(plan, rows2, self.piece, cfg)
        cands = plan["cand_list"]
        self.assertGreater(len(cands), 10)
        self.assertTrue(all(1 <= len(sp) <= 3 for sp in cands))
        cfeat = ovr.ctx_feature_cache(pid)
        X1 = ovr.build_feature_matrix(plan, cands, rows1, rows2, nv, self.piece, kst, cfeat)
        X2 = ovr.build_feature_matrix(plan, cands, rows1, rows2, nv, self.piece, kst, cfeat)
        self.assertEqual(X1.shape, (len(cands), ovr.NF))
        self.assertTrue(np.isfinite(X1).all())
        self.assertTrue(np.array_equal(X1, X2))

    # ---------------------------------------------------------------- models
    def test_model_param_counts_and_determinism(self):
        import torch
        m = ovr.make_model("mlp")
        lg = ovr.make_model("logistic")
        self.assertEqual(ovr.count_params(m), 3649)
        self.assertEqual(ovr.count_params(lg), 56)
        self.assertLess(ovr.count_params(m), 1_000_000)
        torch.manual_seed(1)
        x = torch.randn(7, ovr.NF)
        y = m(x).detach().numpy()
        self.assertTrue(np.isfinite(y).all())
        self.assertEqual(y.shape, (7,))

    def test_softmax_and_compare_conditions(self):
        p = ovr.softmax1(np.array([1.0, 2.0, 3.0]))
        self.assertAlmostEqual(float(p.sum()), 1.0, places=6)
        self.assertAlmostEqual(float(p[2]), float(np.exp(1.0) / (np.exp(-1.0) + 1.0 + np.exp(1.0))), places=6)
        rows_a = [{"id": f"x{i}", "book": "pg1", "span_exact": 1, "nll_token_fallback": 1.0} for i in range(4)]
        rows_b = [{"id": f"x{i}", "book": "pg1", "span_exact": 0, "nll_token_fallback": 2.0} for i in range(4)]
        cmp_ = ovr.compare_conditions(rows_a, rows_b, n_boot=50)
        self.assertEqual(cmp_["flips_up"], 4)
        self.assertEqual(cmp_["flips_down"], 0)
        self.assertAlmostEqual(cmp_["nll_delta"], -1.0, places=4)
        self.assertLess(cmp_["nll_delta_ci"][1], 0)

    # ---------------------------------------------------------------- frozen suite
    def test_frozen_suite_tasks_sha_intact(self):
        sha = gs.sha256_file(gs.TASKS_PATH)
        self.assertEqual(sha, self.meta["tasks_sha256"])
        self.assertTrue(sha.startswith("d427378d"))
        v2_sha = gs.sha256_file(ovr.V2_TASKS_PATH)
        v2_meta = json.loads(ovr.V2_META_PATH.read_text(encoding="utf-8"))
        self.assertEqual(v2_sha, v2_meta["tasks_sha256"])
        self.assertTrue(v2_sha.startswith("f90ccbea"))


class TestArtifacts(unittest.TestCase):
    def test_train_items_provenance(self):
        if not ovr.TRAIN_ITEMS_PATH.exists():
            self.skipTest("train_items.json not built")
        p = json.loads(ovr.TRAIN_ITEMS_PATH.read_text(encoding="utf-8"))
        meta = p["meta"]
        self.assertEqual(meta["source"], "corpus_v2/v2_16k/train.bin only")
        self.assertEqual(meta["train_split_overlap_with_frozen"], [])
        items = p["items"]
        self.assertGreaterEqual(len(items), 1200)
        piece = ovr.PieceInfo()
        for it in items[:60]:
            self.assertEqual(gs.encode(it["prompt"]), it["pid"])
            self.assertEqual(gs.encode(it["answer"]), it["aid"])
            self.assertTrue(it["answer"].startswith(" "))
            self.assertTrue(piece.is_valid_word_span(tuple(it["aid"])))
            self.assertNotIn(it["gold"], gs.words_lower(it["prompt"]))

    def test_reranker_artifact(self):
        if not ovr.RERANKER_PATH.exists():
            self.skipTest("reranker.pt not built")
        import torch
        p = torch.load(str(ovr.RERANKER_PATH), map_location="cpu", weights_only=False)
        meta = p["meta"]
        self.assertEqual(meta["features"], ovr.FEATURES)
        self.assertLess(meta["mlp"]["params"], 1_000_000)
        self.assertLess(meta["logistic"]["params"], 1_000_000)
        self.assertGreater(meta["n_train_items"], 1000)
        _, m, models = ovr.load_reranker()
        self.assertEqual(ovr.count_params(models["mlp"]), meta["mlp"]["params"])

    def test_v1_results_artifact(self):
        if not ovr.OUT_PATH.exists():
            self.skipTest("v1 results not built")
        d = json.loads(ovr.OUT_PATH.read_text(encoding="utf-8"))
        sha = gs.sha256_file(gs.TASKS_PATH)
        self.assertEqual(d["meta"]["tasks_sha256"], sha)
        self.assertTrue(d["meta"]["tasks_unchanged"])
        base = d["frozen_baseline_reference"]["cloze_open"]["base_lm"]
        self.assertEqual(base["k"], 4)
        self.assertAlmostEqual(base["nll_per_token_mean"], 6.4178, places=3)
        conds = d["open_conditions"]
        for k in ("reranker_mlp64", "logistic", "base_lm_within_cands",
                  "shuffled_features_mlp", "null_untrained_mlp",
                  "knn_swap_wrong_book", "knn_swap_lobo", "knn_swap_in_store"):
            self.assertIn(k, conds)
        for k, v in conds.items():
            self.assertEqual(v["n"], 144)
            self.assertLessEqual(v["k"], d["open_oracle_ceiling"]["candidate_set_ceiling"]["span_exact_covered"])
        ce = d["open_oracle_ceiling"]["candidate_set_ceiling"]
        self.assertEqual(ce["span_exact_covered"], 110)
        self.assertEqual(ce["first_token_covered"], 138)
        self.assertEqual(ce["multi_token"]["span_covered"], 0)
        self.assertEqual(ce["one_token"]["span_covered"], 110)
        self.assertEqual(conds["shuffled_features_mlp"]["k"], 0)
        self.assertEqual(conds["null_untrained_mlp"]["k"], 0)
        self.assertEqual(conds["base_lm_within_cands"]["k"], 4)
        self.assertIn("open_splits", d)
        self.assertEqual(d["open_splits"]["multi_token"]["n"], 30)
        self.assertEqual(d["open_splits"]["one_token"]["n"], 114)
        self.assertIn("mc_conditions", d)
        self.assertEqual(d["mc_conditions"]["base_lm_frozen"]["k"], 104)
        self.assertIn("open_ablations", d)
        ab = d["open_ablations"]["cohorts"]
        self.assertEqual(ab["lm_only"]["k"], 4)
        self.assertGreater(ab["lm_type"]["k"], ab["lm_only"]["k"])
        v = d["verdict"]
        for f in ("success", "top1_gain_pp", "top1_gain_ci_pp", "nll_delta_ci",
                  "vs_controls_pairwise", "caveats"):
            self.assertIn(f, v)
        self.assertEqual(v["base_reference_candidate_lm_top1_matches"], 144)

    def test_v2_results_artifact(self):
        if not ovr.V2_OUT_PATH.exists():
            self.skipTest("v2 results not built")
        d = json.loads(ovr.V2_OUT_PATH.read_text(encoding="utf-8"))
        self.assertEqual(d["meta"]["tasks_sha256"], gs.sha256_file(ovr.V2_TASKS_PATH))
        self.assertEqual(d["meta"]["tasks_unchanged"], True)
        ce = d["open_oracle_ceiling"]
        self.assertEqual(ce["n"], 432)
        self.assertEqual(ce["one_token"]["span_covered"], 211)
        self.assertEqual(ce["multi_token"]["span_covered"], 19)
        conds = d["open_conditions"]
        for k in ("reranker_mlp64", "logistic", "base_lm_within_cands",
                  "shuffled_features_mlp", "null_untrained_mlp"):
            self.assertIn(k, conds)
            self.assertEqual(conds[k]["n"], 432)
        self.assertEqual(conds["shuffled_features_mlp"]["k"], 0)
        self.assertEqual(conds["null_untrained_mlp"]["k"], 0)
        self.assertEqual(d["verdict"]["base_reference_lm_top1_matches"], "432/432")
        self.assertEqual(d["mc_conditions"]["base_lm_frozen"]["k"], 290)
        self.assertTrue(d["verdict"]["untuned_replication"])


if __name__ == "__main__":
    unittest.main()
