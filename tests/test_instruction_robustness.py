"""Unit tests for instruction_robustness.py (no GPU; tiny fixtures)."""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import general_semantics as gs
import instruction_robustness as ir
import natural_trace_consolidation as ntc


class TestFrozenIntegrityAndTemplates(unittest.TestCase):
    def test_frozen_v1_tasks_sha_and_v2_untouched(self):
        meta = json.loads(gs.TASKS_META_PATH.read_text(encoding="utf-8"))
        self.assertEqual(gs.sha256_file(gs.TASKS_PATH), meta["tasks_sha256"])
        self.assertTrue(str(meta["tasks_sha256"]).startswith("d427378d"))
        v2meta = json.loads((ROOT / "general_semantics_v2_tasks.meta.json").read_text(encoding="utf-8"))
        self.assertEqual(gs.sha256_file(ROOT / "general_semantics_v2_tasks.jsonl"), v2meta["tasks_sha256"])
        for name in (v2meta.get("files_untouched") or []):
            self.assertTrue((ROOT / name).exists(), f"v1 file missing: {name}")

    def test_templates_distinct_and_valid(self):
        info = ir.validate_templates()
        self.assertTrue(info["all_distinct_from_frozen_v1_v2"])
        self.assertTrue(info["train_val_disjoint"])
        frozen = set(ir.FROZEN_V1_TEMPLATES) | set(ir.FROZEN_V2_TEMPLATES)
        for tmpl in list(ir.TRAIN_TEMPLATES.values()) + list(ir.VAL_TEMPLATES.values()) + list(ir.WRONG_TEMPLATES.values()):
            self.assertNotIn(tmpl, frozen)
            self.assertIn("____", tmpl)
            self.assertTrue(tmpl.endswith("Answer:"))
        self.assertEqual(len(set(ir.TRAIN_TEMPLATES.values())), len(ir.TRAIN_TEMPLATES))
        self.assertEqual(len(set(ir.VAL_TEMPLATES.values())), len(ir.VAL_TEMPLATES))

    def test_frozen_templates_match_task_meta(self):
        tasks = [json.loads(l) for l in gs.TASKS_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
        par = [t for t in tasks if t["family"] == "paraphrase"]
        seen = {t["meta"]["template"] for t in par}
        self.assertEqual(seen, set(ir.FROZEN_V1_TEMPLATES))
        for t in par:
            self.assertEqual(gs.encode(t["prompt"])[-4:], list(ir.ANSWER_SUFFIX))
            self.assertTrue(ir.ends_answer_suffix(gs.encode(t["prompt"])))

    def test_gate_suffix_absent_on_bare_families(self):
        tasks = [json.loads(l) for l in gs.TASKS_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
        for fam in ("cloze_open", "cloze_mc"):
            ts = [t for t in tasks if t["family"] == fam]
            self.assertGreater(len(ts), 0)
            for t in ts:
                self.assertFalse(ir.ends_answer_suffix(gs.encode(t["prompt"])), f"{fam} {t['id']} ends Answer:")
        for t in [t for t in tasks if t["family"] == "lm_block"]:
            ids = [int(x) for x in t["ids"]]
            for st in range(0, len(ids), 256):
                win = ids[st:st + 256]
                if len(win) >= 2:
                    self.assertFalse(ir.ends_answer_suffix(win[:-1]))


class TestTraceMining(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = gs.get_tokenizer()
        mm = np.memmap(ir.TRAIN_BIN, dtype=np.uint16, mode="r")
        cls.slice = np.asarray(mm[:400_000], dtype=np.int64)
        cls.items = ntc.sample_natural_items(cls.tok, cls.slice, 30, seed=ir.SEED + 11)

    def test_render_instruction_boundary_and_templates(self):
        rendered = 0
        for it in self.items:
            for key in ("T01", "T07", "T14"):
                tr = ir.render_instruction(self.tok, it, key, ir.TRAIN_TEMPLATES)
                if tr is None:
                    continue
                rendered += 1
                pid, aid = tr["prompt_ids"], tr["answer_ids"]
                self.assertEqual(pid[-4:], list(ir.ANSWER_SUFFIX))
                self.assertTrue(1 <= len(aid) <= ir.MAX_ANSWER_TOKENS)
                self.assertLessEqual(len(pid) + len(aid), ir.CTX - 3)
                # tokenised full form must equal prompt ids + answer ids
                ids, labels = ntc.trace_to_ids_labels(tr, ctx=ir.CTX)
                self.assertEqual(len(ids), len(labels))
                self.assertEqual(labels[len(pid):], aid)
                self.assertEqual(labels[:len(pid)], [-100] * len(pid))
                self.assertEqual(tr["word"], self.tok.decode(aid).strip())
                self.assertEqual(tr["template"], ir.TRAIN_TEMPLATES[key])
        self.assertGreater(rendered, 30)

    def test_shuffled_control_swaps_answers_not_prompts(self):
        base = []
        for k, it in enumerate(self.items[:20]):
            key = sorted(ir.TRAIN_TEMPLATES)[k % len(ir.TRAIN_TEMPLATES)]
            tr = ir.render_instruction(self.tok, it, key, ir.TRAIN_TEMPLATES)
            if tr is not None:
                base.append(tr)
        self.assertGreaterEqual(len(base), 12)
        import random
        sh = ir.sample_shuffled_traces(base, random.Random(ir.SEED + 303), self.tok)
        changed = 0
        for a, b in zip(base, sh):
            self.assertEqual(a["prompt_ids"], b["prompt_ids"])
            self.assertEqual(a["template_key"], b["template_key"])
            if a["answer_ids"] != b["answer_ids"]:
                changed += 1
                self.assertNotEqual(a["word"], b["word"])
                self.assertNotIn(b["word"], set(gs.words_lower(self.tok.decode(a["prompt_ids"]))))
                self.assertTrue(b.get("shuffled_from"))
        self.assertGreater(changed, len(base) // 2)

    def test_cache_hygiene_and_trace_counts(self):
        tr = ir.build_traces()
        self.assertFalse(tr["source"]["unseen_books_used_for_training"])
        self.assertEqual(tr["source"]["train_bin"], "corpus_v2/v2_16k/train.bin")
        counts = tr["counts"]
        self.assertEqual(counts["instr_multi"], len(tr["traces"]["instr_multi"]))
        self.assertEqual(counts["shuffled"], len(tr["traces"]["shuffled"]))
        self.assertEqual(counts["wrong_wrapper"], len(tr["traces"]["wrong_wrapper"]))
        self.assertEqual(counts["internal_val"], len(tr["internal_val"]))
        self.assertEqual(counts["shuffled_answers_changed"], counts["shuffled"])
        self.assertGreaterEqual(len(tr["demos"]), 4)
        train_tmpls = set(ir.TRAIN_TEMPLATES.values())
        val_tmpls = set(ir.VAL_TEMPLATES.values())
        self.assertFalse(train_tmpls & val_tmpls)
        for t in tr["traces"]["instr_multi"]:
            self.assertIn(t["template"], train_tmpls)
        for t in tr["internal_val"]:
            self.assertIn(t["template"], val_tmpls)
            self.assertNotIn(t["template"], train_tmpls)
            self.assertNotIn(t["item_id"], {x["item_id"] for x in tr["traces"]["instr_multi"]})


class TestWrapperStripParser(unittest.TestCase):
    def test_parse_recovers_bare_prefix_for_all_frozen_items(self):
        tasks = [json.loads(l) for l in gs.TASKS_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
        par = [t for t in tasks if t["family"] == "paraphrase"]
        op = {t["item_id"]: t for t in tasks if t["family"] == "cloze_open"}
        parsed = 0
        for t in par:
            prefix = ir.parse_frozen_paraphrase_prefix(t["prompt"])
            self.assertIsNotNone(prefix, t["id"])
            parsed += 1
            self.assertEqual(prefix, op[t["item_id"]]["prompt"])
        self.assertEqual(parsed, 144)

    def test_wrong_wrapper_prompt_preserves_answer_boundary(self):
        tasks = [json.loads(l) for l in gs.TASKS_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
        par = [t for t in tasks if t["family"] == "paraphrase"]
        for t in par:
            for wq in ir.WRONG_EVAL_QUESTIONS.values():
                wp = ir.make_wrong_wrapper_prompt(t["prompt"], wq)
                pid, aid = gs.encode(wp), gs.encode(t["answer"])
                self.assertEqual(pid + aid, gs.encode(wp + t["answer"]))
                self.assertTrue(ir.ends_answer_suffix(pid))
                self.assertLessEqual(len(pid) + len(aid), ir.CTX)


class TestInstructionHead(unittest.TestCase):
    def test_zero_init_is_identity_and_delta_shape(self):
        torch.manual_seed(0)
        head = ir.InstructionHead(8, 20, rank=2, alpha=4.0)
        h = torch.randn(3, 8)
        self.assertTrue(torch.allclose(head.delta(h), torch.zeros(3, 20)))
        with torch.no_grad():
            head.B.normal_(0, 0.2)
        d = head.delta(h)
        self.assertEqual(tuple(d.shape), (3, 20))
        n_params = sum(p.numel() for p in head.parameters())
        self.assertEqual(n_params, 8 * 2 + 2 * 20 + 20)

    def test_save_load_roundtrip(self):
        head = ir.InstructionHead(8, 20, rank=2, alpha=4.0)
        with torch.no_grad():
            head.A.normal_(0, 0.1)
            head.B.normal_(0, 0.1)
            head.bias.normal_(0, 0.1)
        with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR") or None) as td:
            p = Path(td) / "head_test_roundtrip.pt"
            try:
                ir.save_head(head, p, meta={"test": True})
                h2, meta = ir.load_head(p)
                self.assertEqual(meta["test"], True)
                h = torch.randn(2, 8)
                self.assertTrue(torch.allclose(head.delta(h), h2.delta(h), atol=1e-6))
            finally:
                if p.exists():
                    p.unlink()

    def test_answer_suffix_gate(self):
        self.assertTrue(ir.ends_answer_suffix([1, 2, 3, 32, 1804, 1475, 25]))
        self.assertFalse(ir.ends_answer_suffix([32, 1804, 1475, 25, 7]))
        self.assertFalse(ir.ends_answer_suffix([32, 1804, 1475]))
        self.assertFalse(ir.ends_answer_suffix([]))


class TestSummaryAndVerdictLogic(unittest.TestCase):
    def test_summarize_handles_missing_book_and_base_counts(self):
        rows = [{"id": f"x{i}", "correct": int(i < 2), "first_token_top1": int(i < 2),
                 "nll_per_token": 1.0 + i, "n_tokens": 1, "variant": "A" if i % 2 else "B"} for i in range(6)]
        base = [{"id": f"x{i}", "correct": 0, "first_token_top1": 0,
                 "nll_per_token": 2.0 + i, "n_tokens": 1, "variant": "A" if i % 2 else "B"} for i in range(6)]
        s = ir.summarize_family_rows(rows, base, paraphrase=True)
        self.assertEqual(s["k"], 2)
        self.assertEqual(s["base_k"], 0)
        self.assertEqual(s["flips_up"], 2)
        self.assertEqual(s["flips_down"], 0)
        self.assertIn("variant_A", s)
        self.assertIn("paraphrase_agreement", s)
        self.assertIn("first_token_paired", s)

    def test_mechanism_verdict_pass_and_fail(self):
        par = {"k": 8, "base_k": 0, "acc": 0.0556, "acc_wilson": [0.028, 0.105],
               "paired_diff_ci": [0.02, 0.09], "mcnemar_p": 0.007,
               "nll_per_token_mean": 10.0, "nll_delta_vs_base": -1.5, "nll_delta_ci": [-2.0, -1.0],
               "first_token_paired": {"k": 8, "base_k": 0, "acc_wilson": [0.02, 0.1],
                                      "paired_diff_ci": [0.02, 0.09], "mcnemar_p": 0.007}}
        open_s = {"k": 4, "base_k": 4, "mcnemar_p": 1.0, "flips_up": 0, "flips_down": 0,
                  "nll_delta_vs_base": 0.0, "nll_delta_ci": [-0.01, 0.01]}
        mc_s = {"k": 104, "base_k": 104, "mcnemar_p": 1.0, "flips_up": 0, "flips_down": 0,
                "nll_delta_vs_base": 0.0, "nll_delta_ci": [-0.01, 0.01]}
        lb = {"bpb_delta_vs_base": 0.0, "bpb_delta_ci": [-0.001, 0.001]}
        val = {"delta_vs_base": 0.0}
        vs_base = {"paraphrase": par, "cloze_open": open_s, "cloze_mc": mc_s, "val_retention": val}
        vs_ctrl = {"paraphrase": {"k": 1, "paired_diff_ci": [0.01, 0.08],
                                  "nll_delta_vs_base": -0.5, "nll_delta_ci": [-0.9, -0.1]}}
        v = ir._mechanism_verdict(vs_base, vs_ctrl, lb)
        self.assertTrue(v["passed_bar"])
        self.assertEqual(v["verdict"], "PASS_instruction_robustness_bar")
        # control cannot pass
        self.assertEqual(ir._mechanism_verdict(vs_base, vs_ctrl, lb, is_control=True)["verdict"],
                         "control_condition")
        # loss of regression constraint fails
        lb_bad = {"bpb_delta_vs_base": 0.02, "bpb_delta_ci": [0.01, 0.03]}
        v2 = ir._mechanism_verdict(vs_base, vs_ctrl, lb_bad)
        self.assertFalse(v2["passed_bar"])
        # retention failure fails
        v3 = ir._mechanism_verdict({**vs_base, "val_retention": {"delta_vs_base": 0.03}}, vs_ctrl, lb)
        self.assertFalse(v3["passed_bar"])
        self.assertEqual(v3["verdict"], "retention_guard_failed")
        # no matched-control advantage -> generic calibration, fail
        vs_ctrl_null = {"paraphrase": {"k": 7, "paired_diff_ci": [0.0, 0.02],
                                       "nll_delta_vs_base": 0.0, "nll_delta_ci": [-0.1, 0.1]}}
        v4 = ir._mechanism_verdict(vs_base, vs_ctrl_null, lb)
        self.assertFalse(v4["passed_bar"])
        self.assertEqual(v4["verdict"], "null_or_generic_calibration_not_content_specific")


class TestResultsIfPresent(unittest.TestCase):
    def test_results_schema_and_verdicts(self):
        p = ir.OUT_JSON
        if not p.exists():
            self.skipTest("instruction_robustness_results.json not built yet")
        r = json.loads(p.read_text(encoding="utf-8"))
        self.assertEqual(r["schema"], "instruction_robustness_results_v1")
        self.assertTrue(r["frozen_tasks_untouched"])
        self.assertTrue(r["base_reproduces_frozen_baseline"]["matches"])
        self.assertEqual(r["base_reproduces_frozen_baseline"]["paraphrase"]["frozen_k"], 0)
        self.assertIn("instr_multi", r["verdicts"])
        self.assertIn("head_correct", r["verdicts"])
        self.assertIn("wrapper_strip", r["baselines"])
        self.assertTrue(r["baselines"]["wrapper_strip"]["equals_base_bare_rows"])
        self.assertEqual(r["baselines"]["wrapper_strip"]["n_parsed"], 144)
        self.assertIn("instruction_selective_vs_wrong_wrapper", r["verdicts"]["instr_multi"])
        self.assertEqual(r["verdicts"]["wrapper_strip"]["verdict"],
                         "cheat_baseline_wrapper_removed__not_instruction_handling")


if __name__ == "__main__":
    unittest.main()
