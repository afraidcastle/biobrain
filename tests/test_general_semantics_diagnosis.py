"""Tests for the general-semantics diagnosis artifacts (frozen suite v1).

Fast, CPU-only validation: frozen task sha, diagnosis JSON schema/consistency,
markdown report presence, and no mutation of frozen files.
"""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import general_semantics as gs

DIAG_JSON = ROOT / "general_semantics_diagnosis.json"
DIAG_MD = ROOT / "general_semantics_diagnosis.md"
SCRIPT = ROOT / "diagnose_general_semantics.py"


class TestDiagnosisArtifacts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.meta = json.loads(gs.TASKS_META_PATH.read_text(encoding="utf-8"))
        cls.tasks = [json.loads(l) for l in gs.TASKS_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
        cls.diag = json.loads(DIAG_JSON.read_text(encoding="utf-8"))

    def test_frozen_files_untouched(self):
        self.assertEqual(gs.sha256_file(gs.TASKS_PATH), self.meta["tasks_sha256"])
        self.assertEqual(gs.sha256_file(gs.CONFIG_PATH), self.meta["config_sha256"])
        self.assertEqual(gs.sha256_file(gs.TOKENIZER_PATH), self.meta["tokenizer_sha256"])
        self.assertEqual(len(self.tasks), 444)
        self.assertEqual(len({t["answer_text"] for t in self.tasks if t["family"] == "cloze_open"}), 144)

    def test_script_exists_and_compiles(self):
        self.assertTrue(SCRIPT.exists(), "reproducible diagnosis script missing")
        src = SCRIPT.read_text(encoding="utf-8")
        compile(src, str(SCRIPT), "exec")
        self.assertIn("diagnose_general_semantics.py", src)
        self.assertNotIn("afraidcastle/website", src)

    def test_json_has_error_table_and_controls(self):
        d = self.diag
        # accept either top-level error_table or nested error_tables
        et = d.get("error_table")
        if et is None:
            et = d.get("error_tables")
        self.assertIsNotNone(et, "diagnosis JSON lacks an error table")
        self.assertTrue(isinstance(et, (list, dict)) and len(et) > 0)
        # failure diagnostics (either schema)
        self.assertTrue(any(k in d for k in (
            "failure_taxonomy", "cloze_open_diagnosis", "cloze_mc_diagnosis",
            "error_table")), "no failure taxonomy/diagnosis section")
        # bridge / semantic transfer audit
        self.assertTrue(any(k in d for k in ("bridge_transfer", "bridge_diagnosis")),
                        "no TokenBridgeStore/semantic bridge audit")
        # paraphrase negative control
        self.assertIn("paraphrase", d)
        # headroom / oracle ceiling and verdict
        self.assertTrue(any(k in d for k in ("oracle_headroom", "headroom", "verdict")),
                        "no headroom/oracle-ceiling summary")
        self.assertTrue(any(k in d for k in ("verdict", "headroom", "summary")),
                        "no bottleneck verdict")
        # provenance / honest frozen hash record
        self.assertTrue("protocol" in d or "provenance" in d, "no provenance/protocol hashes")

    def test_bridge_audit_reports_nontransfer_and_paraphrase_floor(self):
        d = self.diag
        bt = d.get("bridge_transfer") or d.get("bridge_diagnosis")
        self.assertIsNotNone(bt)
        text = json.dumps(bt).lower()
        self.assertIn("paraphrase", text)
        self.assertTrue("honest_read" in bt or "verdict" in bt or "note" in bt,
                        "bridge audit lacks an explicit honest read/verdict")

    def test_markdown_report_exists_with_sections(self):
        self.assertTrue(DIAG_MD.exists(), "general_semantics_diagnosis.md missing")
        md = DIAG_MD.read_text(encoding="utf-8")
        self.assertGreater(len(md), 1500)
        for needle in ("General-semantics", "Error table", "Paraphrase", "Reproduce"):
            self.assertIn(needle, md)

    def test_per_task_sample_failures_present_somewhere(self):
        text = json.dumps(self.diag).lower()
        self.assertIn("samples", text)
        self.assertTrue("gold" in text or "answer_text" in text)
        self.assertTrue("failure" in text or "error" in text)


class TestDiagnosisDetail(unittest.TestCase):
    """Diagnosis-v2 checks: real episodic-store controls, retrieval/readout decomposition, rank headroom."""

    @classmethod
    def setUpClass(cls):
        cls.diag = json.loads(DIAG_JSON.read_text(encoding="utf-8"))
        cls.me = cls.diag.get("memory_experiments") or {}

    def test_memory_experiment_schema_and_conditions(self):
        me = self.me
        self.assertEqual(me.get("metric_schema_v2"), 2)
        self.assertEqual(set(me["protocol"]["conditions"]),
                         {"in_store", "unseen_context_lobo", "shuffled_targets"})
        for fam in ("cloze_mc", "cloze_open"):
            s = me[fam]["summary"]
            self.assertEqual(s["base"]["n"], 144)
            for cond in ("in_store", "unseen_context_lobo", "shuffled_targets"):
                for a in ("0.2", "0.5"):
                    x = s["conditions"][cond][a]
                    self.assertEqual(x["n"], 144)
                    self.assertIn("paired_diff_ci", x)
                    self.assertIn("nll_delta_vs_base", x)

    def test_memory_controls_behave_as_controls(self):
        mc = self.me["cloze_mc"]["summary"]
        base_acc = mc["base"]["acc"]
        # leave-one-book-out (unseen-context) and shuffled-target controls: no accuracy gain, NLL worse
        self.assertEqual(mc["conditions"]["unseen_context_lobo"]["0.2"]["acc"], base_acc)
        self.assertGreater(mc["conditions"]["unseen_context_lobo"]["0.2"]["nll_delta_vs_base"], 0)
        self.assertEqual(mc["conditions"]["shuffled_targets"]["0.2"]["acc"], base_acc)
        self.assertGreater(mc["conditions"]["shuffled_targets"]["0.2"]["nll_delta_vs_base"], 0)
        # in-store memory: large NLL improvement even where argmax accuracy barely moves
        self.assertLess(mc["conditions"]["in_store"]["0.2"]["nll_delta_vs_base"], -0.5)
        self.assertLess(abs(mc["conditions"]["in_store"]["0.2"]["acc"] - base_acc), 0.03)

    def test_retrieval_readout_decomposition(self):
        mc = self.me["cloze_mc"]
        d = mc["decomposition"]
        self.assertEqual(d["base_wrong"], 40)
        self.assertEqual(d["base_wrong_any_exact_target@16"] + d["exact_retrieval_miss_no_exact_hit_and_not_fixed"],
                         d["base_wrong"])
        self.assertEqual(d["exact_hit_but_mixing_not_fixed"] + d["fixed_and_exact_hit@16"],
                         d["base_wrong_any_exact_target@16"])
        self.assertGreater(d["readout_ceiling_exact_copy_mc_acc"], 0.95)
        self.assertGreater(d["exact_hit_but_mixing_not_fixed"], d["fixed_by_in_store_memory_a02"])
        diag = mc["diagnostics"]
        self.assertGreater(diag["top1_exact_target_rate"], 0.9)
        self.assertGreater(diag["gate_margin38_auc_in_store_vs_lobo"], 0.9)
        self.assertTrue(0.0 <= diag["top1_sim_median_in_store"] <= 1.0)

    def test_open_memory_readout_consistent(self):
        o = self.me["cloze_open"]
        s = o["summary"]
        d = o["decomposition"]
        self.assertEqual(s["base"]["k"], 4)
        self.assertEqual(round(s["base"]["nll_per_token_mean"], 4), 6.4178)
        self.assertEqual(s["conditions"]["in_store"]["0.2"]["first_token_k"], d["in_store_a02_first_token_correct"])
        self.assertLess(s["conditions"]["in_store"]["0.5"]["nll_per_token_mean"], 2.0)
        # ideal exact-copy readout: every task with an exact target row in top-16 has gold first token == stored target
        self.assertEqual(d["ideal_copy_first_token_top1"], 144 - d["n_no_exact_hit_tasks"])

    def test_oracle_rank_headroom(self):
        oh = self.me["oracle_headroom"]["open_gold_rank_base_lm"]
        a = oh["all"]
        self.assertEqual(a["n"], 144)
        self.assertAlmostEqual(a["first_token_rank1"], 0.0278, places=3)
        self.assertTrue(a["first_token_rank5"] >= a["first_token_rank1"])
        self.assertTrue(a["first_token_rank50"] >= a["first_token_rank5"])
        self.assertTrue(a["first_token_rank500"] >= a["first_token_rank50"])
        self.assertGreater(oh["multi_token"]["median_first_token_rank"],
                           oh["single_token"]["median_first_token_rank"])
        self.assertIn("median_first_token_rank", a)

    def test_verdict_and_md(self):
        v = self.diag["verdict"]
        self.assertTrue(v.get("headline"))
        self.assertGreaterEqual(len(v.get("bottleneck_ranking") or []), 3)
        self.assertEqual(v["bottleneck_ranking"][0]["rank"], 1)
        self.assertIn("readout", v["headline"].lower())
        md = DIAG_MD.read_text(encoding="utf-8")
        self.assertIn("Verdict:", md)
        self.assertIn("in_store", md)
        self.assertIn("exact target", md.lower())
        self.assertIn("Reproduce", md)
        self.assertNotIn("afraidcastle/website", md.lower())

    def test_diagnosis_helpers(self):
        import numpy as np
        import diagnose_general_semantics as dg
        book = np.asarray(dg.gs.encode("The cat sat on the mat quietly"), dtype=np.uint16)
        seq = book[1:5]
        self.assertEqual(dg.find_in_book(book, seq), 1)
        self.assertIsNone(dg.find_in_book(book, dg.gs.encode(" zebra galloped swiftly")))
        self.assertAlmostEqual(dg.auc_score([0.9, 0.8, 0.7], [0.1, 0.2, 0.3]), 1.0)
        self.assertAlmostEqual(dg.auc_score([0.1, 0.2], [0.3, 0.4]), 0.0)
        self.assertAlmostEqual(dg.auc_score([0.5, 0.5], [0.5]), 0.5)
        self.assertIsNone(dg.auc_score([], [1.0]))
        self.assertEqual(dg.prompt_len_bin(10), "<30")
        self.assertEqual(dg.prompt_len_bin(45), "30-59")
        self.assertEqual(dg.prompt_len_bin(500), "60+")


if __name__ == "__main__":
    unittest.main()
