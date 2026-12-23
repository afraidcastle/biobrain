"""Tests for data_supervision_pilots.py (train-only data/supervision ceiling pilots)."""
from __future__ import annotations

import json
import math
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import data_supervision_pilots as dsp

ROOT = Path(__file__).resolve().parent.parent


class TestPrereg(unittest.TestCase):
    def test_constants_frozen(self):
        self.assertEqual(dsp.STEPS, 1000)
        self.assertEqual(dsp.BATCH, 16)
        self.assertEqual(dsp.CTX, 256)
        self.assertEqual(dsp.LR, 3e-5)
        self.assertEqual(dsp.WARMUP, 20)
        self.assertEqual(dsp.ANCHOR, 1e-3)
        self.assertEqual(dsp.MTP_ALPHA, 0.2)
        self.assertEqual(dsp.DISTILL_BETA, 0.5)
        self.assertEqual(dsp.TOPK, 32)
        self.assertEqual(dsp.MASS_THRESH, 0.5)
        self.assertEqual(dsp.GUARD_TOL, 0.02)
        self.assertEqual(dsp.SEED, 20261223)
        self.assertEqual(dsp.DATA_SEED, 20261223)
        self.assertEqual(dsp.CONDITIONS, ("ft_ntp", "ft_ntp_short", "ft_mtp", "ft_distill",
                                          "ft_distill_shuffled", "ft_distill_blank"))

    def test_frozen_suite_sha(self):
        self.assertEqual(dsp.gs.sha256_file(dsp.TASKS_PATH), dsp.SUITE_SHA_EXPECTED)
        meta = json.loads(dsp.TASKS_META_PATH.read_text(encoding="utf-8"))
        self.assertEqual(meta["tasks_sha256"], dsp.SUITE_SHA_EXPECTED)

    def test_teacher_meta(self):
        t = dsp.TEACHER_META
        self.assertEqual(t["model_id"], "gpt2")
        self.assertEqual(t["params"], 124439808)
        self.assertTrue(t["local_files_only"])
        self.assertEqual(t["snapshot"], "607a30d783dfa663caf39e06633721c8d4cfcd7e")
        self.assertIn("MIT", t["license"])
        self.assertIsNone(t["prompt_templates"])
        self.assertIsNone(t["sampling"])

    def test_protocol_param_count_matches_heads(self):
        head = dsp.MTPHead()
        self.assertEqual(head.n_params(), 512 * 512 + 512)
        self.assertEqual(2 * head.n_params(), 525312)
        txt = (ROOT / "data_supervision_pilots_protocol.md").read_text(encoding="utf-8")
        self.assertIn("525,312", txt)
        self.assertNotIn("525,824", txt)


class TestWindowsAndLeakage(unittest.TestCase):
    def test_sample_windows_deterministic_and_in_range(self):
        ranges = [(11, 0, 100), (22, 200, 300)]
        a, rej = dsp.sample_windows(ranges, 3, 4, 7)
        b, _ = dsp.sample_windows(ranges, 3, 4, 7)
        self.assertEqual(a, b)
        self.assertEqual(rej, 0)
        self.assertEqual(len(a), 3)
        valid = {11: (0, 100), 22: (200, 300)}
        for step in a:
            self.assertEqual(len(step), 4)
            for off, bid in step:
                lo, hi = valid[bid]
                self.assertTrue(lo <= off < hi)

    def test_sample_windows_accept_fn_rejects_contaminated(self):
        ranges = [(11, 0, 50)]
        steps, rej = dsp.sample_windows(ranges, 2, 4, 3, accept_fn=lambda off: off % 2 == 0)
        self.assertGreater(rej, 0)
        for step in steps:
            for off, _bid in step:
                self.assertEqual(off % 2, 0)

    def test_window_hashes(self):
        arr = np.arange(40, dtype=np.uint64)
        h = dsp.window_hashes(arr, 16)
        self.assertEqual(len(h), 25)
        h2 = dsp.window_hashes(arr.copy(), 16)
        self.assertTrue(np.array_equal(h, h2))
        arr2 = arr.copy()
        arr2[10] = 999
        self.assertFalse(np.array_equal(h, dsp.window_hashes(arr2, 16)))
        self.assertEqual(len(dsp.window_hashes(np.arange(5, dtype=np.uint64), 16)), 0)

    def test_leakage_artifact_if_present(self):
        p = dsp.LEAKAGE_PATH
        if not p.exists():
            self.skipTest("leakage.json not built")
        lk = json.loads(p.read_text(encoding="utf-8"))
        self.assertEqual(lk["book_id_overlap_corpus_vs_v1_v2"], [])
        self.assertEqual(lk["missing_book_files"], [])
        if lk.get("shingle_k") == 16:
            self.assertEqual(lk["window_windows_matched"], 0)


class TestMTP(unittest.TestCase):
    def test_mtp_head_identity_init_and_params(self):
        d, V = 8, 16
        torch.manual_seed(0)
        head = dsp.MTPHead(d=d)
        self.assertTrue(torch.allclose(head.W, torch.eye(d)))
        self.assertTrue(torch.allclose(head.b, torch.zeros(d)))
        E = torch.randn(V, d)
        h = torch.randn(3, 5, d)
        self.assertTrue(torch.allclose(head.logits(h, E), h @ E.t(), atol=1e-6))
        n = sum(p.numel() for p in head.parameters())
        self.assertEqual(n, d * d + d)

    def test_mtp_aux_losses_match_manual_ce(self):
        torch.manual_seed(1)
        B, T, d = 2, 10, 8
        E = torch.randn(dsp.VOCAB, d) * 0.02
        h = torch.randn(B, T - 1, d) * 0.1
        x = torch.randint(0, dsp.VOCAB, (B, T))
        heads = {2: dsp.MTPHead(d=d), 4: dsp.MTPHead(d=d)}
        l2, l4 = dsp.mtp_aux_losses(h, x, heads, E)
        ref2 = F.cross_entropy(heads[2].logits(h[:, :T - 2], E).reshape(-1, dsp.VOCAB),
                               x[:, 2:].reshape(-1))
        ref4 = F.cross_entropy(heads[4].logits(h[:, :T - 4], E).reshape(-1, dsp.VOCAB),
                               x[:, 4:].reshape(-1))
        self.assertTrue(torch.allclose(l2, ref2, atol=1e-5))
        self.assertTrue(torch.allclose(l4, ref4, atol=1e-5))
        self.assertTrue(float(l2) > 0 and float(l4) > 0)


class TestDistillMath(unittest.TestCase):
    def test_soft_ce_support_matches_manual_formula(self):
        torch.manual_seed(2)
        N, V, K = 4, 12, 3
        logits = torch.randn(N, V)
        sup = torch.randint(0, V, (N, K))
        sup[1, 2] = -1
        q = torch.rand(N, K)
        q[1, 2] = 0.0
        q = q / q.sum(-1, keepdim=True).clamp(min=1e-9)
        got = dsp.soft_ce_support(logits, sup, q, chunk=2)
        lb = logits.float()
        logz = torch.logsumexp(lb, dim=-1)
        sl = torch.gather(lb, 1, sup.clamp(min=0))
        ref = (logz - (q * sl).sum(-1)).mean()
        self.assertTrue(torch.allclose(got, ref, atol=1e-5), (got, ref))

    def test_soft_ce_empty_rows_is_zero_grad_safe(self):
        logits = torch.randn(0, 12, requires_grad=True)
        out = dsp.soft_ce_support(logits, torch.zeros((0, 2), dtype=torch.long),
                                  torch.zeros((0, 2)))
        self.assertEqual(float(out.detach()), 0.0)
        out.backward()
        self.assertTrue(logits.grad is None or logits.grad.numel() == 0)

    def test_build_distill_targets_blank_and_shuffled(self):
        cache = {
            "row": torch.tensor([0, 0, 0, 1, 1], dtype=torch.int16),
            "pos": torch.tensor([1, 2, 3, 5, 6], dtype=torch.int16),
            "sup": torch.tensor([[10, 11, -1], [20, 21, 22], [30, -1, -1],
                                 [40, 41, -1], [50, 51, 52]], dtype=torch.int16),
            "prob": torch.tensor([[0.6, 0.4, 0.0], [0.5, 0.3, 0.2], [1.0, 0.0, 0.0],
                                  [0.7, 0.3, 0.0], [0.4, 0.4, 0.2]], dtype=torch.float16),
        }
        r, p, sup, q = dsp.build_distill_targets(cache, "ft_distill_blank", 5)
        valid = (sup >= 0).float()
        self.assertTrue(torch.allclose(q, valid / valid.sum(-1, keepdim=True).clamp(min=1.0)))
        # shuffled keeps pairs and cyclic-shifts within each window deterministically
        r1, p1, sup1, q1 = dsp.build_distill_targets(cache, "ft_distill_shuffled", 5)
        r2, p2, sup2, q2 = dsp.build_distill_targets(cache, "ft_distill_shuffled", 5)
        self.assertTrue(torch.equal(sup1, sup2) and torch.equal(q1, q2))
        for row_id in (0, 1):
            idx = (r1 == row_id).nonzero(as_tuple=False).squeeze(1)
            a = sorted((tuple(s.tolist()), tuple(round(float(v), 3) for v in x.tolist()))
                       for s, x in zip(cache["sup"][idx], cache["prob"][idx].float()))
            b = sorted((tuple(s.tolist()), tuple(round(float(v), 3) for v in x.tolist()))
                       for s, x in zip(sup1[idx], q1[idx]))
            self.assertEqual(a, b)
        self.assertTrue(torch.equal(r1, r))

    def test_soft_ce_blank_uniform_is_larger_than_informed(self):
        # a peaked teacher target should have lower soft CE than uniform over the same support
        torch.manual_seed(3)
        logits = torch.randn(1, 32)
        order = torch.argsort(logits[0], descending=True)[:3].tolist()
        sup = torch.tensor([order + [-1]])
        q_peaked = torch.tensor([[0.9, 0.05, 0.05, 0.0]])
        q_blank = torch.tensor([[1 / 3, 1 / 3, 1 / 3, 0.0]])
        c_peaked = dsp.soft_ce_support(logits, sup, q_peaked)
        c_blank = dsp.soft_ce_support(logits, sup, q_blank)
        self.assertLess(float(c_peaked), float(c_blank))


class TestAlignmentAndBytes(unittest.TestCase):
    def test_boundary_pairs(self):
        # student next-token boundaries at offsets 2 and 5; teacher at 1,3,5 -> pair (1,2)
        pairs = dsp.boundary_pairs([2, 3, 1], [1, 2, 2, 1])
        self.assertEqual(pairs, [(1, 2)])
        self.assertEqual(dsp.boundary_pairs([1, 1], [1, 1]), [(0, 0)])
        self.assertEqual(dsp.boundary_pairs([2], [1, 1]), [])

    def test_token_byte_strings_roundtrip_student_and_teacher(self):
        from tokenizers import Tokenizer
        stu = Tokenizer.from_file(str(dsp.TOK_PATH))
        stub = dsp.token_byte_strings(stu)
        self.assertEqual(len(stub), dsp.VOCAB)
        self.assertEqual(len(set(stub)), dsp.VOCAB)
        text = "The old man wore his buffalo-skin coat, and stopped to warm his fingers."
        ids = stu.encode(text, add_special_tokens=False).ids
        self.assertEqual(b"".join(stub[i] for i in ids), text.encode("utf-8"))
        # teacher byte strings from the cached GPT-2 tokenizer.json (no model needed)
        snap = dsp.find_teacher_snapshot()
        ttok = Tokenizer.from_file(str(snap / "tokenizer.json"))
        ttb = dsp.token_byte_strings(ttok)
        self.assertEqual(len(ttb), 50257)
        tids = ttok.encode(text, add_special_tokens=False).ids
        self.assertEqual(b"".join(ttb[i] for i in tids), text.encode("utf-8"))
        # exact byte-string overlap with student vocabulary
        sset = set(stub)
        self.assertGreater(sum(1 for b in ttb if b in sset), 10000)


class TestGuardAndStats(unittest.TestCase):
    def test_guard_accept_threshold(self):
        self.assertTrue(dsp.guard_accept(-0.1))
        self.assertTrue(dsp.guard_accept(0.0))
        self.assertTrue(dsp.guard_accept(0.02))
        self.assertFalse(dsp.guard_accept(0.020001))
        self.assertFalse(dsp.guard_accept(0.2))

    def test_lr_schedule(self):
        self.assertAlmostEqual(dsp.lr_at_step(0), dsp.LR * (0.1 + 0.9 / dsp.WARMUP))
        self.assertAlmostEqual(dsp.lr_at_step(9), dsp.LR * (0.1 + 0.9 * 10 / dsp.WARMUP))
        self.assertEqual(dsp.lr_at_step(dsp.WARMUP - 1), dsp.LR)
        self.assertEqual(dsp.lr_at_step(500), dsp.LR)
        vals = [dsp.lr_at_step(i) for i in range(dsp.WARMUP)]
        self.assertTrue(all(vals[i] <= vals[i + 1] for i in range(len(vals) - 1)))

    def test_summarize_family_rows_and_lm_block(self):
        rows = [
            {"id": "a", "book": "pg1", "correct": 1, "first_token_top1": 1,
             "nll_per_token": 1.0},
            {"id": "b", "book": "pg1", "correct": 0, "first_token_top1": 1,
             "nll_per_token": 3.0},
        ]
        s = dsp.summarize_family_rows(rows, "cloze_open")
        self.assertEqual(s["n"], 2)
        self.assertEqual(s["correct"], 1)
        self.assertAlmostEqual(s["acc"], 0.5)
        self.assertAlmostEqual(s["mean_nll_per_token"], 2.0)
        self.assertEqual(s["first_token_top1"], 2)
        self.assertEqual(len(s["wilson"]), 2)
        lb = [{"id": "x", "book": "pg1", "nll": 4.0, "n_tokens": 10, "n_bytes": 8,
               "top1_k": 5},
              {"id": "y", "book": "pg2", "nll": 2.0, "n_tokens": 10, "n_bytes": 12,
               "top1_k": 3}]
        sl = dsp.summarize_lm_block(lb)
        self.assertEqual(sl["n_blocks"], 2)
        self.assertAlmostEqual(sl["bpb"], 6.0 / 20 / math.log(2), places=4)
        self.assertAlmostEqual(sl["top1"], 0.4)
        self.assertIn("pg1", sl["per_book"])

    def test_paired_stats(self):
        rows_b = [{"id": str(i), "book": f"pg{i % 2}", "correct": 1 if i < 4 else 0,
                   "nll_per_token": 2.0} for i in range(8)]
        rows_a = [{"id": str(i), "book": f"pg{i % 2}", "correct": 1 if i < 6 else 0,
                   "nll_per_token": 1.5} for i in range(8)]
        comp = dsp.compare_family(rows_a, rows_b, "cloze_open")
        self.assertGreater(comp["acc_diff"]["mean_diff"], 0.0)
        self.assertLess(comp["nll_diff"]["mean_diff"], 0.0)
        self.assertEqual(comp["mcnemar"]["b_up"], 2)
        self.assertEqual(comp["mcnemar"]["c_down"], 0)
        self.assertLess(comp["mcnemar"]["mcnemar_p"], 1.0)
        # strata
        a2 = [dict(r, n_tokens=1 if int(r["id"]) % 2 == 0 else 2, _gold_freq=int(r["id"]) + 1)
              for r in rows_a]
        b2 = [dict(r, n_tokens=1 if int(r["id"]) % 2 == 0 else 2, _gold_freq=int(r["id"]) + 1)
              for r in rows_b]
        st = dsp.strata_open(a2, b2, token_freq=None)
        self.assertIn("1", st["answer_length"])
        self.assertNotIn("freq_quartile", st)
        tf = np.arange(100)
        st2 = dsp.strata_open(a2, b2, token_freq=tf)
        self.assertIn("Q1", st2["freq_quartile"])
        self.assertEqual(sum(v["n"] for v in st2["freq_quartile"].values()), len(a2))

    def test_arm_bar_logic(self):
        def mk(acc_ci, nll_ci, accepted=True, delta=0.0):
            fam_summary = {"cloze_open": {"m": {
                "n": 144, "ccorrect": 0, "acc": 0.05, "wilson": [0, 1],
                "mean_nll_per_token": 6.0,
                "vs_base": {"acc_diff": {"ci": acc_ci}, "nll_diff": {"ci": nll_ci}}}},
                "cloze_mc": {}}
            return fam_summary
        guards = {"m": {"accepted": True, "delta_val_nll": 0.006}}
        conds = {"base": {}, "m": {"cloze_open": []}, "c": {"cloze_open": []}}
        fs = mk([0.01, 0.05], [-0.2, -0.05])
        cc = {"cloze_open": {"c": {"acc_diff": {"ci": [0, 0]}, "nll_diff": {"ci": [-0.3, -0.01]},
                                    "mcnemar": {"b_up": 0, "c_down": 0, "mcnemar_p": 1.0}}}}
        out = dsp.arm_bar("m", ("c",), conds, fs, cc, guards)
        self.assertTrue(out["evaluated"])
        self.assertTrue(out["bar"]["all"])
        self.assertEqual(out["verdict"], "positive_cleared_bar")
        fs2 = mk([0.0, 0.05], [-0.2, -0.05])
        out2 = dsp.arm_bar("m", ("c",), conds, fs2, cc, guards)
        self.assertFalse(out2["bar"]["all"])
        self.assertEqual(out2["verdict"], "honest_negative_not_cleared")
        out3 = dsp.arm_bar("missing", ("c",), conds, fs, cc, guards)
        self.assertFalse(out3["evaluated"])
        out4 = dsp.arm_bar("m", ("c",), conds, fs, cc,
                           {"m": {"accepted": False, "delta_val_nll": 0.3, "rolled_back": True}})
        self.assertFalse(out4["bar"]["retention_ok"])
        self.assertFalse(out4["bar"]["all"])
        out5 = dsp.arm_bar("m", ("c",), conds, fs, {"cloze_open": {}}, guards)
        self.assertFalse(out5["bar"]["nll_better_than_c"])

    def test_results_artifact_if_present(self):
        p = dsp.OUT_JSON
        if not p.exists():
            self.skipTest("results JSON not built")
        res = json.loads(p.read_text(encoding="utf-8"))
        self.assertEqual(res["frozen_tasks_sha256"], dsp.SUITE_SHA_EXPECTED)
        self.assertTrue(res["frozen_tasks_ok"])
        self.assertTrue(all(v.get("ok") for v in res["base_reproduction"].values()))
        self.assertEqual(res["leakage"]["window_windows_matched"], 0)
        self.assertEqual(res["teacher"]["snapshot"], dsp.TEACHER_META["snapshot"])
        self.assertIn("arm_a_mtp", res["verdict"])
        self.assertIn("arm_b_distill", res["verdict"])
        for c, g in res["guards"].items():
            if c == "base":
                continue
            self.assertEqual(bool(g["accepted"]), bool(g["delta_val_nll"] <= dsp.GUARD_TOL))
        if res["verdict"]["any_bar_cleared"]:
            self.assertIn("untuned v2", res["notes"]["suite_v2"])
        else:
            self.assertIn("not evaluated", res["notes"]["suite_v2"])


if __name__ == "__main__":
    unittest.main()
