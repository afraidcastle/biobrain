"""Tests for open_vocab_reranker_v2.py (card t_88f1a7e8): candidate/feature v2 primitives,
gate logic, frozen-suite immutability, train-only provenance, and result artifacts."""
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


class TestPrimitivesV2(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.piece = v2.PieceV2()
        cls.tasks, cls.meta = v2.load_frozen_tasks()
        cls.open_tasks = [t for t in cls.tasks if t["family"] == "cloze_open"]
        cls.mc_tasks = [t for t in cls.tasks if t["family"] == "cloze_mc"]

    def test_feature_schema_v2_fixed(self):
        self.assertEqual(v2.NF, len(v2.FEATURES))
        self.assertEqual(len(set(v2.FEATURES)), v2.NF)
        self.assertEqual(v2.NF, 60)
        self.assertEqual(v2.FEATURES[:55], list(ovr.FEATURES))
        self.assertEqual(v2.FEATURES[55:], v2.EXTRA_FEATURES)
        self.assertEqual(len(v2.EXTRA_FEATURES), 5)
        for n in v2.FEATURES:
            self.assertIn(n, v2.FIDX)
        self.assertEqual(len(v2.GATE_FEATURES), 10)
        for n in ("lm_pool_top1_prob", "frac_type_valid", "n_candidates", "any_type_valid"):
            self.assertIn(n, v2.GATE_FEATURES)

    def test_vectorised_valid_span_matches_piece_rule(self):
        p = self.piece
        rng = np.random.default_rng(3)
        ws = [int(x) for x in p.word_start_ids[:400]]
        cont = [int(x) for x in p.cont_ids[:400]]
        for _ in range(120):
            t1 = int(rng.choice(ws)); t2 = int(rng.choice(cont))
            self.assertEqual(v2.valid_span_tokens((t1, t2), p), p.is_valid_word_span((t1, t2)))
        for _ in range(120):
            t1 = int(rng.choice(ws)); t2 = int(rng.choice(cont)); t3 = int(rng.choice(cont))
            self.assertEqual(v2.valid_span_tokens((t1, t2, t3), p),
                             p.is_valid_word_span((t1, t2, t3)))
        self.assertFalse(v2.valid_span_tokens((int(cont[0]),), p))
        self.assertTrue(p.is_valid_word_span(tuple(gs.encode(t["answer"]))) for t in self.open_tasks[:5])

    def test_top_cont_from_row_order(self):
        V = gs.VOCAB_SIZE
        rng = np.random.default_rng(7)
        row = np.full(V, -50.0, dtype=np.float32)
        cont = self.piece.cont_ids[:20]
        vals = np.linspace(-10.0, -1.0, 20, dtype=np.float32)
        rng.shuffle(vals)
        row[cont] = vals
        sel = v2.top_cont_from_row(row, self.piece, 5)
        self.assertEqual(len(sel), 5)
        got = row[sel]
        self.assertTrue(np.all(np.diff(got) <= 1e-6))
        self.assertEqual(set(int(x) for x in sel), set(int(x) for x in cont[np.argsort(-vals)[:5]]))

    def test_gate_features_and_decision(self):
        p = self.piece
        ws = [int(t) for t in p.word_start_ids if 3 <= int(p.wlen[int(t)]) <= 24][:10]
        cont = [int(x) for x in p.cont_ids[:10]]
        # 4 all-valid single-token word candidates -> frac_type_valid = 1.0
        cand_ids = [np.asarray([int(t), -1, -1], dtype=np.int16) for t in ws[:4]]
        X = np.zeros((4, v2.NF), dtype=np.float32)
        X[:, v2.FIDX["lm_total_logp"]] = [-1.0, -2.0, -3.0, -4.0]
        gf = v2.gate_features(X, np.asarray([2.0, 1.0, 0.0, -1.0]), cand_ids, p)
        self.assertEqual(gf["n_candidates"], 4)
        self.assertEqual(gf["any_type_valid"], 1)
        self.assertAlmostEqual(gf["frac_type_valid"], 1.0, places=6)
        self.assertEqual(gf["top1_type_valid"], 1)
        self.assertGreater(gf["lm_pool_top1_prob"], 0.4)
        params = {"tau_conf": 0.95, "tau_min_pool": 2, "tau_frac": 0.95,
                  "require_type_valid": 1}
        # all-type-valid 4-option MC pool -> abstain
        self.assertEqual(v2.gate_decision(gf, params), 0)
        # open-like pool: type-invalid extra candidate, low LM confidence -> rerank
        cand_open = cand_ids + [np.asarray([0, -1, -1], dtype=np.int16)]
        Xo = np.zeros((5, v2.NF), dtype=np.float32)
        Xo[:, v2.FIDX["lm_total_logp"]] = [-5.0, -5.0, -6.0, -6.0, -7.0]
        gfo = v2.gate_features(Xo, np.zeros(5), cand_open, p)
        self.assertLess(gfo["frac_type_valid"], 1.0)
        self.assertEqual(v2.gate_decision(gfo, params), 1)
        # high LM confidence -> abstain
        gfo2 = dict(gfo, lm_pool_top1_prob=0.99)
        self.assertEqual(v2.gate_decision(gfo2, params), 0)
        # tiny pool -> abstain
        self.assertEqual(v2.gate_decision(gfo, dict(params, tau_min_pool=8)), 0)
        # no type-valid span -> abstain
        self.assertEqual(v2.gate_decision(dict(gfo, any_type_valid=0), params), 0)

    def test_candidate_plan_v2_feature_matrix_deterministic(self):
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
        ws = [int(x) for x in self.piece.word_start_ids[:4]]
        cont = [int(x) for x in self.piece.cont_ids[:3]]
        logp0[ws[0]] = -0.4
        logp0[cont[0]] = -0.2
        cfg = {"lm_top": 80, "seed1": 8, "cont_top": 3, "stage2_top": 1,
               "cont3_top": 1, "multi_cap_2": 5, "multi_cap_3": 3}
        plan = v2.plan_candidates_v2(pid, logp0, nv, kst, self.piece, cfg, is_train=False)
        rows1 = {}
        for s in plan["seeds"]:
            r = logp0.copy()
            r[cont[0]] = -0.05
            r[cont[1]] = -0.10
            rows1[int(s)] = r
        plan = v2.extend_stage1_v2(plan, rows1, self.piece, cfg)
        rows2 = {(int(a), int(b)): logp0.copy() for (a, b) in plan["stage2"]}
        plan = v2.finalize_candidates_v2(plan, rows1, rows2, self.piece, cfg,
                                         is_train=False, gold_span=None)
        cands = plan["cand_list"]
        self.assertGreater(len(cands), 10)
        self.assertTrue(all(1 <= len(sp) <= 3 for sp in cands))
        self.assertEqual(sum(1 for sp in cands if len(sp) == 2),
                         min(5, sum(1 for sp in plan["cand"] if len(sp) == 2)))
        self.assertLessEqual(sum(1 for sp in cands if len(sp) == 3), 3)
        cfeat = ovr.ctx_feature_cache(pid)
        X1 = v2.build_feature_matrix_v2(plan, cands, rows1, rows2, nv, self.piece, kst, cfeat)
        X2 = v2.build_feature_matrix_v2(plan, cands, rows1, rows2, nv, self.piece, kst, cfeat)
        self.assertEqual(X1.shape, (len(cands), v2.NF))
        self.assertTrue(np.isfinite(X1).all())
        self.assertTrue(np.array_equal(X1, X2))
        # extra feature sanity: first-token candidate has 0 continuation features
        idx1 = next(i for i, sp in enumerate(cands) if len(sp) == 1)
        self.assertEqual(float(X1[idx1, v2.FIDX["lm_cont_mean_logp"]]), 0.0)
        self.assertLessEqual(float(X1[:, v2.FIDX["lm_total_rel"]].max()), 1e-5)

    def test_train_only_mc_like_builder(self):
        if not v2.TRAIN_ITEMS_PATH.exists():
            self.skipTest("train_items not built")
        items, _ = v2.load_train_items()
        val_items = sorted([it for it in items if v2._is_val_item(it["item_id"])],
                           key=lambda x: x["item_id"])[:3]
        ng = gs.TokenNGram(order=3).fit(np.asarray(np.memmap(gs.TRAIN_BIN, dtype=np.uint16, mode="r")[:200000]).astype(np.int64))
        nv = ovr.NGramView(ng)
        built, nval = v2.build_train_mc_like_items(val_items, nv, self.piece)
        self.assertEqual(nval, 3)
        self.assertLessEqual(len(built), 3)
        for it in built:
            self.assertEqual(len(it["cand_ids"]), 4)
            self.assertEqual(len({tuple(c) for c in it["cand_ids"]}), 4)
            for c in it["cand_ids"]:
                self.assertTrue(self.piece.is_valid_word_span(tuple(int(x) for x in c)))
            self.assertIn(int(it["gold_idx"]), range(4))

    # ---------------------------------------------------------------- frozen suite
    def test_frozen_suite_tasks_sha_intact(self):
        sha = gs.sha256_file(gs.TASKS_PATH)
        self.assertEqual(sha, self.meta["tasks_sha256"])
        self.assertTrue(sha.startswith("d427378d"))
        v2_sha = gs.sha256_file(ovr.V2_TASKS_PATH)
        v2_meta = json.loads(ovr.V2_META_PATH.read_text(encoding="utf-8"))
        self.assertEqual(v2_sha, v2_meta["tasks_sha256"])
        self.assertTrue(v2_sha.startswith("f90ccbea"))
        ck = gs.sha256_file(gs.CHECKPOINT)
        self.assertTrue(ck.startswith("9ccb5a81"))


class TestArtifactsV2(unittest.TestCase):
    def test_train_items_provenance_v2(self):
        if not v2.TRAIN_ITEMS_PATH.exists():
            self.skipTest("train_items.json not built")
        p = json.loads(v2.TRAIN_ITEMS_PATH.read_text(encoding="utf-8"))
        meta = p["meta"]
        self.assertEqual(meta["source"], "corpus_v2/v2_16k/train.bin only")
        self.assertEqual(meta["train_split_overlap_with_frozen"], [])
        self.assertEqual(meta["train_bin_sha256"], gs.sha256_file(gs.TRAIN_BIN))
        self.assertEqual(len(p["items"]), 1600)
        self.assertEqual(meta["n_items"], 1600)

    def test_reranker_artifact_v2(self):
        if not v2.RERANKER_PATH.exists():
            self.skipTest("v2 reranker.pt not built")
        p = v2.torch_load(v2.RERANKER_PATH)
        meta = p["meta"]
        self.assertEqual(meta["features"], v2.FEATURES)
        self.assertEqual(meta["nf"], v2.NF)
        self.assertEqual(meta["mlp"]["params"], 3969)
        self.assertEqual(meta["logistic"]["params"], 61)
        self.assertGreater(meta["n_train_items"], 1000)
        self.assertIn("gate-cal", meta["model_selection"])
        self.assertEqual(meta["n_gate_cal_items"], 96)
        _, m, models = v2.load_reranker()
        self.assertEqual(v2.count_params(models["mlp"]), 3969)
        self.assertEqual(v2.count_params(models["logistic"]), 61)

    def test_gate_artifact_v2(self):
        if not v2.GATE_PATH.exists():
            self.skipTest("v2 gate.pt not built")
        params, meta = v2.load_gate()
        for k in ("tau_conf", "tau_min_pool", "tau_frac", "require_type_valid"):
            self.assertIn(k, params)
        self.assertIn("selection_set", meta)
        self.assertIn("train.bin", meta["selection_set"])
        self.assertEqual(meta["n_open_cal"], 96)
        self.assertLessEqual(meta["n_mc_cal"], 96)
        self.assertGreater(meta["admissible_count"], 0)
        # selected gate abstains on 4-option all-type-valid MC-like pools in calibration
        self.assertEqual(meta["selected_train_metrics"]["n_rerank_mc"], 0)
        self.assertEqual(meta["selected_train_metrics"]["n_rerank_open"], 96)

    def test_v1_results_artifact_v2(self):
        if not v2.OUT_PATH.exists():
            self.skipTest("v2 v1 results not built")
        d = json.loads(v2.OUT_PATH.read_text(encoding="utf-8"))
        meta = d["meta"]
        self.assertEqual(meta["suite"], "general_semantics_v1")
        self.assertEqual(meta["version"], "v2")
        self.assertEqual(meta["tasks_sha256"], gs.sha256_file(gs.TASKS_PATH))
        self.assertTrue(meta["tasks_sha256"].startswith("d427378d"))
        self.assertTrue(meta["tasks_unchanged"])
        self.assertEqual(meta["cortex_sha256"], gs.sha256_file(gs.CHECKPOINT))
        self.assertTrue(meta["cortex_unchanged"])
        self.assertEqual(meta["features"], v2.FEATURES)
        self.assertEqual(meta["nf"], 60)
        self.assertEqual(meta["gate"]["params"]["tau_frac"], 0.95)
        cc = meta["candidate_constants"]
        for k, v in (("SEED1_EVAL", 512), ("SEED1_TRAIN", 128), ("CONT_TOP_EVAL", 16),
                     ("CONT_TOP_TRAIN", 8), ("STAGE2_TOP", 2), ("CONT3_TOP", 2),
                     ("MULTI_CAP_2", 300), ("MULTI_CAP_3", 150), ("TRAIN_ITEMS_N", 1600)):
            self.assertEqual(cc[k], v)
        conds = d["open_conditions"]
        for k in ("gate_reranker_mlp64", "gate_logistic", "ungated_reranker_mlp64",
                  "base_lm_within_cands", "shuffled_features_mlp", "null_untrained_mlp",
                  "knn_swap_wrong_book", "knn_swap_lobo", "knn_swap_in_store"):
            self.assertIn(k, conds)
            self.assertEqual(conds[k]["n"], 144)
        self.assertEqual(conds["gate_reranker_mlp64"]["k"], 14)
        self.assertEqual(conds["base_lm_within_cands"]["k"], 4)
        self.assertEqual(conds["shuffled_features_mlp"]["k"], 1)
        self.assertEqual(conds["null_untrained_mlp"]["k"], 0)
        self.assertEqual(conds["knn_swap_wrong_book"]["k"], 15)
        self.assertEqual(conds["gate_reranker_mlp64"]["gate_rerank_items"], 144)
        ce = d["open_oracle_ceiling"]
        self.assertEqual(ce["n"], 144)
        self.assertEqual(ce["span_exact_covered"], 118)
        self.assertEqual(ce["one_token"]["span_covered"], 110)
        self.assertEqual(ce["multi_token"]["n"], 30)
        self.assertEqual(ce["multi_token"]["span_covered"], 8)
        self.assertEqual(ce["first_token_covered"], 138)
        self.assertEqual(ce["source_span_coverage"]["lm_multi"], 8)
        self.assertEqual(ce["source_span_coverage"]["lm"], 110)
        sp = d["open_splits"]
        self.assertEqual(sp["one_token"]["n"], 114)
        self.assertEqual(sp["one_token"]["rerank_span_k"], 14)
        self.assertEqual(sp["multi_token"]["n"], 30)
        self.assertEqual(sp["multi_token"]["candidate_ceiling_k"], 8)
        self.assertEqual(sp["multi_token"]["rerank_span_k"], 0)
        mc = d["mc_conditions"]
        self.assertEqual(mc["base_lm_frozen"]["k"], 104)
        self.assertEqual(mc["gate_reranker_mlp64"]["k"], 104)
        self.assertEqual(mc["gate_reranker_mlp64"]["diff_items"], 0)
        self.assertEqual(mc["gate_reranker_mlp64"]["gate_rerank_items"], 0)
        self.assertEqual(mc["ungated_reranker_mlp64"]["k"], 95)
        v = d["verdict"]
        self.assertFalse(v["bar_met"])
        self.assertEqual(v["bar"], {
            "a_top1_ci_lower_gt_0": True,
            "b_nll_ci_upper_lt_0": True,
            "c_content_specific_beats_controls": False,
            "d_no_mc_regression": True,
            "e_retention_delta_le_0p02": True,
        })
        self.assertTrue(v["separation_from_wrong_book_nll_sig"])
        self.assertFalse(v["separation_from_wrong_book_top1_sig"])
        self.assertEqual(v["retention_delta_val_nll"], 0.0)
        self.assertIn("vs_controls_pairwise", v)
        self.assertIn("knn_swap_wrong_book", v["vs_controls_pairwise"])
        # gate fallback fields present in rows
        row = d["rows"]["gate_reranker_mlp64"][0]
        for f in ("gate_rerank", "gate_features", "reranker_span_exact", "nll_token_fallback"):
            self.assertIn(f, row)

    def test_no_v2_run_when_bar_not_met(self):
        if not v2.OUT_PATH.exists():
            self.skipTest("v2 v1 results not built")
        d = json.loads(v2.OUT_PATH.read_text(encoding="utf-8"))
        if not d["verdict"]["bar_met"]:
            self.assertFalse(v2.V2_OUT_PATH.exists(),
                             "v2 replication must not run when v1 bar not met")
        else:
            self.assertTrue(v2.V2_OUT_PATH.exists())


if __name__ == "__main__":
    unittest.main()
