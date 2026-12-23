import json
import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import general_semantics as gs  # noqa: E402
import stats_conventions as sc  # noqa: E402
import benchmark_audit as ba  # noqa: E402
import leakage_audit as la  # noqa: E402


class TestFrozenIntegrity(unittest.TestCase):
    def test_frozen_shas_match(self):
        now = ba.sha_now()
        for name, v in now.items():
            self.assertTrue(v["ok"], f"{name} sha mismatch: {v['actual']} != {v['expected']}")

    def test_stats_convention_files_exist(self):
        self.assertTrue((ROOT / "stats_conventions.py").exists())
        self.assertTrue((ROOT / "stats_conventions.md").exists())
        txt = (ROOT / "stats_conventions.md").read_text(encoding="utf-8")
        for phrase in ("book-cluster bootstrap", "McNemar", "Holm", "G = 6", "MDE"):
            self.assertIn(phrase, txt)


class TestStatsHelpers(unittest.TestCase):
    def test_mcnemar_exact_known(self):
        self.assertAlmostEqual(sc.mcnemar_exact(11, 0), 2.0 / 2048.0, places=9)
        self.assertAlmostEqual(sc.mcnemar_exact(0, 0), 1.0, places=9)
        self.assertAlmostEqual(sc.mcnemar_exact(6, 3), sc.mcnemar_exact(3, 6), places=12)
        self.assertGreater(sc.mcnemar_exact(6, 3), 0.4)

    def test_holm(self):
        adj = sc.holm([0.01, 0.04, 0.03])
        # sorted: .01*3=.03 -> max .03; .03*2=.06; .04*1=.04 -> monotone => [.03, .06, .06]
        self.assertAlmostEqual(adj[0], 0.03, places=9)
        self.assertAlmostEqual(adj[2], 0.06, places=9)
        self.assertAlmostEqual(adj[1], 0.06, places=9)
        self.assertEqual(sc.holm([]), [])

    def test_mde_and_wilson(self):
        self.assertAlmostEqual(sc.mde_pp(0.0278, 144), 5.42, places=1)
        self.assertAlmostEqual(sc.mde_pp(0.7222, 144), 14.78, places=1)
        self.assertAlmostEqual(sc.mde_pp(0.0301, 432), 3.25, places=1)
        self.assertAlmostEqual(sc.mde_pp(0.6713, 432), 8.95, places=1)
        lo, hi = sc.wilson(104, 144)
        self.assertTrue(0 < lo < 104 / 144 < hi < 1)

    def test_paired_primary_test_small_clusters_warn(self):
        rows_a, rows_b = [], []
        for b in range(6):
            for i in range(24):
                tid = f"t:{b}:{i}"
                a = 1 if (b == 0 and i < 6) or (i % 12 == 0) else 0
                r = 1 if (i % 12 == 0) else 0
                rows_a.append({"id": tid, "book": f"b{b}", "correct": a})
                rows_b.append({"id": tid, "book": f"b{b}", "correct": r})
        out = sc.paired_primary_test(rows_a, rows_b, n_boot=200, seed=7)
        self.assertEqual(out["n"], 144)
        self.assertEqual(out["n_clusters"], 6)
        self.assertTrue(any("clusters" in w for w in out["warnings"]))
        out2 = sc.paired_primary_test(rows_a, rows_b, n_boot=200, seed=7)
        self.assertEqual(out["task_bootstrap_ci_pp"], out2["task_bootstrap_ci_pp"])
        self.assertEqual(out["mcnemar_exact_p"], out2["mcnemar_exact_p"])
        self.assertIn("cluster_signflip_exact_p", out)

    def test_annotate_mde(self):
        out = sc.annotate_mde_table([{"name": "x", "n": 100, "k": 20}])
        self.assertEqual(out["table"][0]["mde_pp_approx"], sc.mde_pp(0.2, 100))


class TestLeakageHelpers(unittest.TestCase):
    def test_normalisation_variants(self):
        t = "The old man’s coat, and the buffalo-skin!"
        ws = la.tokens_ws(t)
        al = la.tokens_alnum(t)
        self.assertIn("man's", ws)
        self.assertNotIn("man's", al)
        self.assertIn("buffalo", al)
        self.assertIn("skin", al)

    def test_rolling_hash_and_membership(self):
        ids = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        h8 = la.rolling_hashes(ids, 8)
        h8b = la.rolling_hashes(ids, 8)
        self.assertTrue((h8 == h8b).all())
        self.assertEqual(len(h8), 3)
        h8d = la.rolling_hashes([1, 2, 3, 4, 5, 6, 7, 8, 9, 99], 8)
        ref = la.np.sort(h8)
        m = la.hash_member_count(h8d, ref)
        self.assertEqual(int(m.sum()), 2)

    def test_meta_normalisation(self):
        self.assertEqual(la.norm_title("The House of the Seven Gables")["main"], "house of the seven gables")
        self.assertEqual(la.norm_title("She Stoops to Conquer; Or, The Mistakes")["main"], "she stoops to conquer")
        au = la.norm_author("Hawthorne, Nathaniel, 1804-1864")
        self.assertIn("hawthorne", au)


class TestRubricHelpers(unittest.TestCase):
    def test_levels_and_stem(self):
        self.assertLessEqual(ba.lev("walk", "walks", 2), 2)
        self.assertEqual(ba._stem("practise"), "practise")
        self.assertEqual(ba._stem("walking"), "walk")
        self.assertLessEqual(ba.lev("detail", "details", 2), 2)

    def test_synthetic_distractor_artifact(self):
        # duplicate option + gold surface valid
        prompt = " The old man stopped to warm his fingers at the"
        cands = [" lantern", " lantern", " window", " divide"]
        task_mc = {"id": "cloze_mc:x:000", "family": "cloze_mc", "book": "pg_missing",
                   "item_id": "x:000", "prompt": prompt, "candidates": cands, "answer": 0,
                   "answer_text": "lantern", "prompt_tokens": len(gs.encode(prompt)),
                   "answer_tokens": len(gs.encode(" lantern")),
                   "meta": {"target_word": "lantern", "distractor_source": "synthetic"}}
        task_open = {"id": "cloze_open:x:000", "family": "cloze_open", "book": "pg_missing",
                     "item_id": "x:000", "prompt": prompt, "answer": " lantern",
                     "answer_text": "lantern", "prompt_tokens": len(gs.encode(prompt)),
                     "answer_tokens": len(gs.encode(" lantern")),
                     "meta": {"sentence": "The old man stopped to warm his fingers at the lantern.",
                              "target_word": "lantern"}}
        base = {"cloze_mc:x:000": {"id": "cloze_mc:x:000", "correct": 0}}
        orc = {"cloze_mc:x:000": {"id": "cloze_mc:x:000", "correct": 0}}
        out = ba.classify_mc_rubric([task_open, task_mc], base, orc)
        r = out["cloze_mc:x:000"]
        self.assertIn("artifact:duplicate_or_variant_option", r["flags"])
        self.assertEqual(r["text_class"], "distractor_artifact")

    def test_synthetic_gold_questionable(self):
        prompt = " The old man stopped to warm his fingers at the"
        cands = [" lantern", " window", " divide", " breast"]
        task_mc = {"id": "cloze_mc:y:000", "family": "cloze_mc", "book": "pg_missing",
                   "item_id": "y:000", "prompt": prompt, "candidates": cands, "answer": 0,
                   "answer_text": "lantern", "prompt_tokens": len(gs.encode(prompt)),
                   "answer_tokens": len(gs.encode(" lantern")),
                   "meta": {"target_word": "lantern", "distractor_source": "synthetic"}}
        task_open = {"id": "cloze_open:y:000", "family": "cloze_open", "book": "pg_missing",
                     "item_id": "y:000", "prompt": prompt, "answer": " lantern",
                     "answer_text": "lantern", "prompt_tokens": len(gs.encode(prompt)),
                     "answer_tokens": len(gs.encode(" lantern")),
                     "meta": {"sentence": "The old man stopped to warm his fingers at the window.",
                              "target_word": "lantern"}}
        base = {"cloze_mc:y:000": {"id": "cloze_mc:y:000", "correct": 0}}
        orc = {"cloze_mc:y:000": {"id": "cloze_mc:y:000", "correct": 0}}
        out = ba.classify_mc_rubric([task_open, task_mc], base, orc)
        r = out["cloze_mc:y:000"]
        self.assertIn("gold:not_in_sentence", r["flags"])
        self.assertEqual(r["text_class"], "gold_questionable")


class TestFrozenSuiteInvariants(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tasks = [json.loads(l) for l in gs.TASKS_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
        cls.meta = json.loads((ROOT / "general_semantics_tasks.meta.json").read_text(encoding="utf-8"))

    def test_all_v1_boundaries_exact(self):
        for t in self.tasks:
            if t["family"] == "lm_block":
                continue
            ans = t["candidates"][int(t["answer"])] if t["family"] == "cloze_mc" else t["answer"]
            ok, pid, aid = gs.boundary_exact(t["prompt"], ans)
            self.assertTrue(ok, t["id"])
            self.assertEqual(len(pid), int(t["prompt_tokens"]), t["id"])
            self.assertEqual(len(aid), int(t["answer_tokens"]), t["id"])
            self.assertLessEqual(len(pid) + len(aid), 252, t["id"])

    def test_answer_hist_matches_meta(self):
        from collections import Counter
        h = Counter(str(t["answer_tokens"]) for t in self.tasks if t["family"] == "cloze_open")
        self.assertEqual(dict(h), {str(k): v for k, v in self.meta["answer_token_len_hist"].items()} if "answer_token_len_hist" in self.meta else
                         json.loads((ROOT / "general_semantics_baseline_results.json").read_text(encoding="utf-8"))["tasks_audit"]["answer_token_len_hist"])


class TestResultsSchema(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.path = ROOT / "benchmark_audit_results.json"
        cls.d = json.loads(cls.path.read_text(encoding="utf-8")) if cls.path.exists() else None

    def test_results_present_and_frozen_ok(self):
        self.assertIsNotNone(self.d, "run audit stages first")
        self.assertTrue(self.d["meta"].get("all_frozen_shas_ok", False))
        self.assertTrue(self.d["meta"].get("all_frozen_shas_ok_report", False))
        self.assertFalse(self.d["meta"].get("v2_targets_read", False))

    def test_both_wrong_counts(self):
        bw = self.d["both_wrong_audit"]
        self.assertEqual(bw["n_mc"], 144)
        self.assertEqual(bw["both_wrong_n"], 18)
        self.assertEqual(sum(bw["buckets"].values()), 144)
        self.assertEqual(sum(bw["both_wrong_class_counts"].values()), 18)
        ce = bw["corrected_ceiling"]
        self.assertEqual(ce["raw_oracle_k"], 124)
        self.assertAlmostEqual(ce["raw_oracle_ceiling"], 124 / 144, places=4)

    def test_normalization_clean(self):
        na = self.d["normalization_audit"]
        self.assertEqual(na["anomalies_found"], [])
        self.assertTrue(na["max_effect_on_reported_numbers"]["verified"])
        for fam in ("cloze_open", "cloze_mc", "paraphrase"):
            r = na["v1_surface_conventions"][fam]
            self.assertEqual(r["boundary_exact_ok"], r["n"])
            self.assertEqual(r["exceeds_255"], 0)
        self.assertEqual(na["stored_row_scoring_consistency"]["mc_choice_nll_argmin_matches_stored_correct"], "144/144")
        self.assertEqual(na["mc_option_order_and_position_bias"]["order_invariance_stored_choice_nll_ok"], "144/144")

    def test_controls_and_stats(self):
        cs = self.d["control_strengthening"]
        self.assertEqual(cs["reranker_v1_gap_tests_vs_controls"]["trained_mlp_k"], 11)
        t = cs["reranker_v1_gap_tests_vs_controls"]["tests"]["knn_swap_wrong_book"]
        self.assertEqual(t["b_k"], 8)
        self.assertGreater(t["mcnemar_exact_p"], 0.05)
        self.assertIn("mcnemar_holm_p", t)
        st = self.d["stats_convention"]
        self.assertEqual(len(st["mde_annotations_v1_v2"]["table"]), 4)

    def test_leakage_section_when_present(self):
        lk = self.d.get("leakage")
        if lk is None:
            self.skipTest("leakage stage not merged yet")
        for variant, vr in lk["word_shingles_corpus_v2"].items():
            if variant == "seconds":
                continue
            for n, v in vr["variants"].items():
                self.assertEqual(v["task_gold_covering_hits"], 0)
        self.assertTrue(lk["meta"]["all_shas_unchanged"])

    def test_gpu_probe_sections_when_present(self):
        if "oracle_probe1" in self.d:
            self.assertEqual(self.d["oracle_probe1"]["oracle_reproduction"]["reproduced_k"], 124)
        if "oracle_probe2" in self.d:
            sw = self.d["oracle_probe2"]["mc_option_order_swap_probe"]
            self.assertEqual(sw["same_pred"], sw["n_tasks"])
            self.assertAlmostEqual(sw["max_abs_choice_nll_diff"], 0.0, places=5)
        if "multitoken_expansion" in self.d:
            mt = self.d["multitoken_expansion"]
            self.assertEqual(mt["meta"]["n"], 30)
            self.assertGreaterEqual(mt["span_exact_covered_k"], 0)
        if "random_geometry_memory_control" in self.d:
            mg = self.d["random_geometry_memory_control"]
            self.assertGreater(mg["real_query_key"]["mean_top1_sim"],
                               mg["random_geometry_key"]["mean_top1_sim"])


if __name__ == "__main__":
    unittest.main()
