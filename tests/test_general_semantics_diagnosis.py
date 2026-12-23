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


if __name__ == "__main__":
    unittest.main()
