"""Tests for scale_decision.py (card t_a1f7848d: scale/context decision, CPU-only)."""
from __future__ import annotations

import json
import unittest
from pathlib import Path

import scale_decision as sd

ROOT = Path(__file__).resolve().parent.parent

V1_SHA = "d427378d7d3525d5145d4fb91984acab7837e7a4a6f578b94b44c7b19ce0195c"
V2_SHA = "f90ccbeafe84a0bcf84dfb39ed7e2c2cf07adb7ff9491d4ba080e187fa1c9e25"


class TestFrozenInputs(unittest.TestCase):
    def test_frozen_suite_shas(self):
        self.assertEqual(sd.sha256_file(sd.TASKS_V1), V1_SHA)
        self.assertEqual(sd.sha256_file(sd.TASKS_V2), V2_SHA)
        self.assertEqual(sd.load_json(sd.TASKS_V1_META)["tasks_sha256"], V1_SHA)
        self.assertEqual(sd.load_json(sd.TASKS_V2_META)["tasks_sha256"], V2_SHA)

    def test_inputs_exclude_docs(self):
        res = sd.analyze()
        for k in res["inputs"]:
            self.assertFalse(k.startswith("docs/"), k)

    def test_constants(self):
        self.assertEqual(sd.DECISION, "do_not_scale")
        self.assertEqual(sd.CTX, 256)
        src = Path(sd.__file__).read_text(encoding="utf-8")
        self.assertNotIn("import torch", src)
        self.assertNotIn("cuda", src.lower())


class TestGateLedger(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.res = sd.analyze()
        cls.gate = cls.res["gate"]
        cls.ledger = {e["card"]: e for e in cls.gate["ledger"]}

    def test_decision_and_gate(self):
        self.assertEqual(self.res["card"], "t_a1f7848d")
        self.assertEqual(self.res["decision"], "do_not_scale")
        self.assertEqual(self.gate["mechanism_cards_checked"], 5)
        self.assertEqual(self.gate["cleared_v1_bar"], ["t_193af5d9"])
        self.assertEqual(set(self.gate["honest_negative"]),
                         {"t_60cbbe85", "t_b8f3e58b", "t_ee4b5ba4", "t_a61c83cc"})
        self.assertFalse(self.gate["gate_met_for_scaling"])
        self.assertEqual(self.gate["cleared_cards_unlocking_a_scale_axis"], [])

    def test_four_parents_are_honest_negatives(self):
        for card in ("t_60cbbe85", "t_b8f3e58b", "t_ee4b5ba4", "t_a61c83cc"):
            self.assertFalse(self.ledger[card]["bar_cleared"], card)
        # reranker cleared narrowly
        rr = self.ledger["t_193af5d9"]
        self.assertTrue(rr["bar_cleared"])
        self.assertEqual(rr["primary"]["reranker_open_k"], 11)
        self.assertEqual(rr["primary"]["base_within_candidates_k"], 4)
        self.assertEqual(rr["candidate_ceiling"]["span_exact_covered"], 110)
        self.assertEqual(rr["candidate_ceiling"]["multi_token"]["span_covered"], 0)
        self.assertFalse(rr["bar_criteria"]["separation_from_wrong_book_top1_sig"])

    def test_ledger_matches_source_artifacts(self):
        rr = sd.load_json(sd.RERANKER)
        self.assertEqual(self.ledger["t_193af5d9"]["primary"]["reranker_open_k"],
                         rr["open_conditions"]["reranker_mlp64"]["k"])
        self.assertEqual(self.ledger["t_193af5d9"]["primary"]["top1_gain_pp"],
                         rr["verdict"]["top1_gain_pp"])
        ds = sd.load_json(sd.DATA_SUP)
        self.assertFalse(self.ledger["t_a61c83cc"]["bar_cleared"])
        self.assertEqual(self.ledger["t_a61c83cc"]["primary"]["ft_mtp_open_k"],
                         ds["families"]["cloze_open"]["ft_mtp"]["correct"])
        ml = sd.load_json(sd.META_LEARN)
        self.assertEqual(self.ledger["t_ee4b5ba4"]["bar_cleared"], bool(ml["bar"]["all"]))
        ir = sd.load_json(sd.INSTRUCTION)
        self.assertEqual(self.ledger["t_b8f3e58b"]["primary"]["paraphrase_instr_multi_span_k"],
                         ir["state_summaries"]["instr_multi"]["families"]["paraphrase"]["k"])

    def test_each_entry_has_scale_signal(self):
        for card, e in self.ledger.items():
            self.assertTrue(e["scale_signal"], card)
            self.assertEqual(e["artifact"].endswith(".json"), True)
        cleared = self.ledger["t_193af5d9"]["scale_signal"]
        self.assertTrue(cleared.startswith("readout only"))
        for card in ("t_60cbbe85", "t_b8f3e58b", "t_ee4b5ba4"):
            self.assertTrue(self.ledger[card]["scale_signal"].startswith("none"), card)


class TestContextLength(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.res = sd.analyze()
        cls.cl = cls.res["context_length"]

    def test_no_frozen_prompt_exceeds_ctx(self):
        for path in (sd.TASKS_V1, sd.TASKS_V2):
            rows = sd.load_jsonl(path)
            for fam in ("cloze_open", "cloze_mc", "paraphrase"):
                for x in rows:
                    if x["family"] == fam:
                        self.assertLessEqual(int(x["prompt_tokens"]), sd.CTX)

    def test_ctx_512_changes_zero_prompt_logits(self):
        self.assertEqual(self.cl["prompts_over_ctx_v1"], 0)
        self.assertEqual(self.cl["prompts_over_ctx_v2"], 0)
        self.assertEqual(self.cl["tasks_whose_logits_change_at_ctx_512"], 0)
        self.assertEqual(self.cl["prompt_tasks_total"], 432 + 1152)
        self.assertLessEqual(self.cl["v1_max_prompt_tokens"], sd.CTX)
        self.assertLessEqual(self.cl["v2_max_prompt_tokens"], sd.CTX)

    def test_max_prompt_matches_jsonl(self):
        for path, key in ((sd.TASKS_V1, "v1_max_prompt_tokens"), (sd.TASKS_V2, "v2_max_prompt_tokens")):
            rows = sd.load_jsonl(path)
            mx = max(int(x["prompt_tokens"]) for x in rows
                     if x["family"] in ("cloze_open", "cloze_mc", "paraphrase"))
            self.assertEqual(self.cl[key], mx)

    def test_lm_block_is_only_affected_family(self):
        self.assertEqual(self.cl["v1"]["lm_block"]["n"], 12)
        self.assertEqual(self.cl["v2"]["lm_block"]["n"], 24)
        self.assertEqual(self.cl["v1"]["lm_block"]["n_tokens_each"], [1024])
        self.assertEqual(self.cl["lm_block_tasks_whose_windows_change_at_ctx_512"], 36)


class TestCapacity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.res = sd.analyze()
        cls.cap = cls.res["capacity"]

    def test_v1_oracle_and_residue(self):
        v1 = self.cap["v1"]
        self.assertEqual(v1["base_wrong_k"], 40)
        self.assertEqual(v1["oracle_context_wrong_k"], 18)
        self.assertEqual(self.cap["capacity_residue_frac"]["v1"], 0.125)
        self.assertEqual(v1["context_supply_gap_k"], 22)
        self.assertEqual(v1["oracle_flipped_down_k"], 2)
        self.assertAlmostEqual(v1["oracle_mc_acc"], 0.8611, places=4)
        self.assertEqual(v1["oracle_mc_k"], 124)
        self.assertEqual(v1["oracle_mc_valid_n"], 144)

    def test_v2_oracle_and_residue(self):
        v2 = self.cap["v2"]
        self.assertEqual(v2["oracle_context_wrong_k"], 71)
        self.assertEqual(v2["context_supply_gap_k"], 71)
        self.assertEqual(v2["oracle_flipped_down_k"], 13)
        self.assertEqual(v2["oracle_mc_valid_n"], 430)  # 2 no_right_context skipped
        self.assertEqual(self.cap["capacity_residue_frac"]["v2"], round(71 / 432, 4))

    def test_bottleneck_ranking(self):
        ranking = self.cap["diagnosis"]["bottleneck_ranking"]
        self.assertEqual([x["rank"] for x in ranking], [1, 2, 3])
        self.assertIn("readout", ranking[0]["stage"].lower())
        self.assertIn("representation", ranking[1]["stage"].lower())
        self.assertEqual(self.cap["diagnosis"]["exact_hit_but_mixing_not_fixed"], 37)
        self.assertEqual(self.cap["diagnosis"]["open_gold_median_rank"], 91)


class TestDataTokens(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.res = sd.analyze()
        cls.dat = cls.res["data_tokens"]

    def test_unique_tokens_and_chinchilla(self):
        self.assertEqual(self.dat["unique_train_tokens"], 45721156)
        self.assertEqual(self.dat["seen_tokens"], 373555200)
        self.assertEqual(self.dat["epochs_over_unique"], round(373555200 / 45721156, 3))
        self.assertEqual(self.dat["chinchilla_20x_tokens"], 20 * 33694208)
        self.assertLess(self.dat["unique_over_chinchilla"], 0.1)

    def test_val_bpb_plateau(self):
        ev = self.dat["val_bpb"]
        rows = [json.loads(line) for line in sd.RUN_LOG.read_text(encoding="utf-8").splitlines()
                if line.strip()]
        evals = [x for x in rows if x.get("type") == "eval"]
        best = min(evals, key=lambda x: x["bpb"])
        self.assertEqual(ev["best"]["step"], best["step"])
        self.assertAlmostEqual(ev["best"]["bpb"], round(best["bpb"], 4), places=4)
        self.assertEqual(ev["final"]["step"], evals[-1]["step"])
        self.assertLess(abs(ev["last_400_delta"]), 0.001)
        self.assertTrue(ev["plateau"])


class TestOptionsAndReport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.res = sd.analyze()
        cls.md = sd.report(cls.res)

    def test_options(self):
        by = {o["option"]: o["verdict"] for o in self.res["options"]}
        self.assertEqual(by["longer context (RoPE/ALiBi ctx 512+)"], "rejected_on_evidence")
        self.assertEqual(by["larger cortex (60M / 32k pre-existing configs)"], "deferred_no_headroom")
        self.assertTrue(any(v == "rejected_cost_local_first" for v in by.values()))
        self.assertTrue(any(v == "deferred_no_slope" for v in by.values()))
        for o in self.res["options"]:
            self.assertTrue(o["rationale"])
            self.assertTrue(o["measured_axis_headroom"])

    def test_reopen_triggers(self):
        ids = [t["id"] for t in self.res["reopen_triggers"]]
        self.assertEqual(ids, ["T1-context", "T2-capacity", "T3-data", "T4-longer-training"])
        for t in self.res["reopen_triggers"]:
            self.assertTrue(t["condition"])
            self.assertTrue(t["then"])
        self.assertTrue(self.res["reopen_triggers"][0]["condition"].startswith("A mechanism card clears the GS v1 bar AND"))
        self.assertTrue(self.res["reopen_triggers"][1]["condition"].startswith("A mechanism card clears the GS v1 bar AND"))
        self.assertTrue(any("plateaued" in x for x in self.res["not_triggered_by"]))

    def test_check_passes(self):
        self.assertEqual(sd.check(self.res), [])

    def test_report_mentions_decision_and_headroom(self):
        self.assertIn("DO NOT SCALE", self.md)
        self.assertIn("1,584", self.md)
        self.assertIn("18/144 (12.50%)", self.md)
        self.assertIn("71/432 (16.44%)", self.md)
        self.assertIn("T4-longer-training", self.md)
        self.assertIn("| `t_193af5d9` |", self.md)

    def test_artifacts_in_sync_and_deterministic(self):
        # stored JSON must equal a fresh analyze() (deterministic from the frozen inputs)
        stored = json.loads(sd.RESULTS.read_text(encoding="utf-8"))
        self.assertEqual(stored, self.res)
        # stored markdown must equal a fresh report()
        self.assertEqual(sd.REPORT.read_text(encoding="utf-8"), self.md)


if __name__ == "__main__":
    unittest.main()
