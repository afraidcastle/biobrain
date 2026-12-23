"""Tests for meta_learning_pilot.py (episodic first-order MAML readout head pilot)."""
from __future__ import annotations

import json
import math
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import meta_learning_pilot as mlp

ROOT = Path(__file__).resolve().parent.parent


class TestHeadMath(unittest.TestCase):
    def test_head_predictor_equals_base_plus_residual_and_zero_is_base(self):
        torch.manual_seed(0)
        d, V = 8, 32
        E = torch.randn(V, d) * 0.1
        h = torch.randn(4, d)
        head = mlp.ReadoutHead(d=d)
        with torch.no_grad():
            head.dA.normal_(0, 0.05)
            head.b.normal_(0, 0.05)
        base = h @ E.t()
        resid = base + (h @ head.dA + head.b) @ E.t()
        full = (h @ (torch.eye(d) + head.dA) + head.b) @ E.t()
        self.assertTrue(torch.allclose(resid, full, atol=1e-5))
        z = mlp.ReadoutHead(d=d)
        self.assertTrue(torch.allclose((h @ (torch.eye(d) + z.dA) + z.b) @ E.t(), base, atol=1e-6))
        self.assertTrue(torch.allclose(z.dA, torch.zeros(d, d)))

    def test_param_budget(self):
        self.assertEqual(mlp.ReadoutHead().n_params(), 512 * 512 + 512)
        self.assertLess(mlp.ReadoutHead().n_params(), 1_000_000)
        r = mlp.ReadoutHead(init="random", seed=0)
        self.assertGreater(float(r.dA.detach().abs().sum()), 0.0)

    def test_support_loss_matches_manual_ce_with_mask(self):
        torch.manual_seed(1)
        B, K, d, V = 3, 5, 8, 16
        E = torch.randn(V, d) * 0.1
        H = torch.randn(B, K, d)
        dA = torch.randn(B, d, d) * 0.02
        b = torch.randn(B, d) * 0.02
        tgt = torch.randint(0, V, (B, K))
        mask = torch.ones(B, K)
        mask[1, 3:] = 0
        mask[2, 4:] = 0
        tgt[1, 3:] = -100
        tgt[2, 4:] = -100
        per = mlp.support_loss_batched(dA, b, H, mask, tgt, E)
        for i in range(B):
            z = H[i] @ (torch.eye(d) + dA[i]) + b[i]
            lg = z @ E.t()
            L = int(mask[i].sum())
            ref = F.cross_entropy(lg[:L], tgt[i, :L])
            self.assertTrue(torch.allclose(per[i], ref, atol=1e-5), (per[i], ref))

    def test_inner_adapt_reduces_support_loss_and_returns_grad_leaf(self):
        torch.manual_seed(2)
        B, K, d, V = 2, 8, 16, 64
        E = torch.randn(V, d) * 0.1
        H = torch.randn(B, K, d) * 0.1
        tgt = torch.randint(0, V, (B, K))
        mask = torch.ones(B, K)
        dA0 = torch.zeros(d, d)
        b0 = torch.zeros(d)
        with torch.enable_grad():
            before = mlp.support_loss_batched(
                dA0.unsqueeze(0).expand(B, -1, -1), b0.unsqueeze(0).expand(B, -1),
                H, mask, tgt, E).detach()
            dA_b, b_b = mlp.inner_adapt(dA0, b0, H, mask, tgt, E, k=2, lr=0.05)
            after = mlp.support_loss_batched(dA_b, b_b, H, mask, tgt, E).detach()
        self.assertTrue((after <= before + 1e-5).all())
        self.assertTrue(dA_b.requires_grad and b_b.requires_grad)
        self.assertEqual(tuple(dA_b.shape), (B, d, d))

    def test_query_logits_batched_matches_per_row(self):
        torch.manual_seed(3)
        B, d, V = 2, 8, 16
        E = torch.randn(V, d) * 0.1
        h = torch.randn(B, d)
        base = torch.randn(B, V) * 0.1
        dA = torch.randn(B, d, d) * 0.02
        b = torch.randn(B, d) * 0.02
        out = mlp.query_logits_batched(h, base, dA, b, E)
        for i in range(B):
            ref = base[i] + (h[i] @ dA[i] + b[i]) @ E.t()
            self.assertTrue(torch.allclose(out[i], ref, atol=1e-5))


def _tiny_cache():
    torch.manual_seed(4)
    d, V = 6, 12
    E = torch.eye(V, d)[:, :d] if V >= d else torch.randn(V, d)
    E = torch.randn(V, d)
    keys = [[1, 2, 3], [1, 2, 3, 4], [5, 6], [5, 6, 7]]
    seqs = []
    for k in keys:
        lg = torch.zeros(V)
        seqs.append({"key": list(k), "len": len(k),
                     "h_last": torch.randn(d).half(), "logits_last": lg})
    # prompt 0 ([1,2,3]) predicts token 4 strongly and token 6 second
    seqs[0]["logits_last"][4] = 3.0
    seqs[0]["logits_last"][6] = 0.5
    # seq 1 ([1,2,3,4]) predicts token 6
    seqs[1]["logits_last"][6] = 2.5
    # prompt 2 ([5,6]) predicts token 8 (wrong for gold 7)
    seqs[2]["logits_last"][8] = 3.0
    seqs[3]["logits_last"][7] = 1.0
    open_items = [
        {"id": "o1", "book": "b1", "item_id": "i1", "answer_text": "alpha",
         "answer_ids": [4, 6], "n_tokens": 2, "prompt_seq": 0, "ans_seqs": [0, 1]},
        {"id": "o2", "book": "b2", "item_id": "i2", "answer_text": "beta",
         "answer_ids": [7], "n_tokens": 1, "prompt_seq": 2, "ans_seqs": [2]},
    ]
    mc_items = [
        {"id": "m1", "book": "b1", "item_id": "i1", "answer": 0, "answer_text": "alpha",
         "candidates": [" four", " six four"], "cand_ids": [[4], [6, 4]],
         "cand_seqs": [[0], [0, 1]], "n_tokens": 1, "prompt_seq": 0},
        {"id": "m2", "book": "b2", "item_id": "i2", "answer": 1, "answer_text": "two",
         "candidates": [" eight", " seven"], "cand_ids": [[8], [7]],
         "cand_seqs": [[2], [2]], "n_tokens": 1, "prompt_seq": 2},
    ]
    cache = {"E": E, "seqs": seqs,
             "families": {"cloze_open": open_items, "cloze_mc": mc_items,
                          "paraphrase": [dict(open_items[0])]}}
    return cache


class TestScoring(unittest.TestCase):
    def test_open_base_scoring_multitoken_and_mc(self):
        cache = _tiny_cache()
        device = torch.device("cpu")
        rows = mlp.score_family(cache, "cloze_open", None, cache["E"], device, chunk=8)
        by_id = {r["id"]: r for r in rows}
        r1, r2 = by_id["o1"], by_id["o2"]
        self.assertEqual(r1["correct"], 1)
        self.assertEqual(r1["first_token_top1"], 1)
        self.assertEqual(r1["n_tokens"], 2)
        lp0 = torch.log_softmax(cache["seqs"][0]["logits_last"], -1)
        lp1 = torch.log_softmax(cache["seqs"][1]["logits_last"], -1)
        expected = float(-lp0[4] - lp1[6])
        self.assertAlmostEqual(r1["nll"], expected, places=4)
        self.assertAlmostEqual(r1["nll_per_token"], expected / 2.0, places=4)
        # o2: prompt predicts 8, gold 7 -> wrong, nll from gold 7
        self.assertEqual(r2["correct"], 0)
        self.assertEqual(r2["first_token_top1"], 0)
        lp2 = torch.log_softmax(cache["seqs"][2]["logits_last"], -1)
        self.assertAlmostEqual(r2["nll"], float(-lp2[7]), places=4)

        rows_mc = mlp.score_family(cache, "cloze_mc", None, cache["E"], device, chunk=8)
        m = {r["id"]: r for r in rows_mc}
        # m1: cand0 nll=-lp0[4]; cand1 mean=- （lp0[6]+lp1[4])/2. cand0 strongly favoured.
        self.assertEqual(m["m1"]["correct"], 1)
        self.assertEqual(m["m1"]["pred_id"], 0)
        cand0 = float(-lp0[4])
        cand1 = float(-(lp0[6] + lp1[4])) / 2.0
        self.assertAlmostEqual(m["m1"]["choice_nll_per_token"][0], cand0, places=4)
        self.assertAlmostEqual(m["m1"]["choice_nll_per_token"][1], cand1, places=4)
        # m2: cand0 token 8 is favoured, answer is 1 (token 7) -> wrong
        self.assertEqual(m["m2"]["correct"], 0)
        self.assertEqual(m["m2"]["pred_id"], 0)

    def test_zero_head_params_match_base_and_nonzero_uses_formula(self):
        cache = _tiny_cache()
        device = torch.device("cpu")
        base = mlp.score_family(cache, "cloze_open", None, cache["E"], device, chunk=8)
        d = cache["E"].shape[1]

        def zero_params(batch):
            B = len(batch)
            return torch.zeros(B, d, d), torch.zeros(B, d)

        zero = mlp.score_family(cache, "cloze_open", zero_params, cache["E"], device, chunk=8)
        for a, b in zip(base, zero):
            self.assertAlmostEqual(a["nll"], b["nll"], places=5)
            self.assertEqual(a["correct"], b["correct"])

        dA_const = torch.randn(d, d) * 0.01
        b_const = torch.randn(d) * 0.01

        def rand_params(batch):
            B = len(batch)
            return dA_const.unsqueeze(0).expand(B, -1, -1), b_const.unsqueeze(0).expand(B, -1)

        mixed = mlp.score_family(cache, "cloze_open", rand_params, cache["E"], device, chunk=8)
        by_id = {r["id"]: r for r in mixed}
        # recompute item o2 with the mixture formula
        h = cache["seqs"][2]["h_last"].float().unsqueeze(0)
        b_logits = cache["seqs"][2]["logits_last"].unsqueeze(0)
        lg = b_logits + (h @ dA_const + b_const) @ cache["E"].t()
        ref = float(-torch.log_softmax(lg, -1)[0, 7])
        self.assertAlmostEqual(by_id["o2"]["nll"], ref, places=4)


class TestStats(unittest.TestCase):
    def test_summarize_family_rows(self):
        rows = [{"correct": 1, "first_token_top1": 1, "nll_per_token": 2.0},
                {"correct": 0, "first_token_top1": 0, "nll_per_token": 4.0}]
        s = mlp.summarize_family_rows(rows, "cloze_open")
        self.assertEqual(s["n"], 2)
        self.assertEqual(s["correct"], 1)
        self.assertEqual(s["acc"], 0.5)
        self.assertEqual(s["mean_nll_per_token"], 3.0)
        self.assertEqual(s["first_token_top1"], 1)
        self.assertEqual(s["wilson"], [0.0945, 0.9055])
        s2 = mlp.summarize_family_rows(rows, "cloze_mc")
        self.assertNotIn("first_token_top1", s2)

    def test_book_boot_paired_and_mcnemar(self):
        rows = [{"id": str(i), "book": f"b{i % 3}", "correct": i % 2, "nll_per_token": 1.0 + i}
                for i in range(9)]
        out = mlp.book_boot_paired(rows, rows, "correct")
        self.assertEqual(out["ci"], [0.0, 0.0])
        other = [dict(r, correct=0, nll_per_token=r["nll_per_token"] + 1.0) for r in rows]
        out2 = mlp.book_boot_paired(rows, other, "correct")
        self.assertGreater(out2["mean_diff"], 0.0)
        out3 = mlp.book_boot_paired(rows, other, "nll_per_token")
        self.assertLess(out3["mean_diff"], 0.0)
        a = [{"id": "1", "correct": 1}, {"id": "2", "correct": 0}, {"id": "3", "correct": 1}]
        b = [{"id": "1", "correct": 0}, {"id": "2", "correct": 0}, {"id": "3", "correct": 0}]
        m = mlp.mcnemar_rows(a, b)
        self.assertEqual((m["b_up"], m["c_down"]), (2, 0))
        self.assertAlmostEqual(m["mcnemar_p"], 0.5)

    def test_window_hashes_detects_identical_shingles(self):
        a = np.arange(40, dtype=np.uint64)
        w = mlp.window_hashes(a, 4)
        self.assertEqual(len(w), 37)
        self.assertEqual(len(set(int(x) for x in w)), 37)
        pat = np.arange(10, 14, dtype=np.uint64)
        wp = set(int(x) for x in mlp.window_hashes(pat, 4))
        b = a.copy()
        b[20:24] = pat
        wb = mlp.window_hashes(b, 4)
        self.assertEqual(int(wb[20]), int(list(wp)[0]))
        self.assertEqual(int(wb[0]), int(w[0]))

    def test_constants_frozen(self):
        self.assertEqual(mlp.SUITE_SHA_EXPECTED, "d427378d7d3525d5145d4fb91984acab7837e7a4a6f578b94b44c7b19ce0195c")
        self.assertEqual(mlp.V2_SHA_EXPECTED, "f90ccbeafe84a0bcf84dfb39ed7e2c2cf07adb7ff9491d4ba080e187fa1c9e25")
        self.assertEqual(mlp.K_SUPPORT, 32)
        self.assertEqual(mlp.INNER_K, 3)
        self.assertIn("meta", mlp.CONDITIONS)
        self.assertIn("shuffled_support", mlp.CONDITIONS)


class TestArtifacts(unittest.TestCase):
    def test_protocol_exists_and_names_sha(self):
        p = ROOT / "meta_learning_pilot_protocol.md"
        self.assertTrue(p.exists())
        txt = p.read_text(encoding="utf-8")
        self.assertIn("d427378d7d3525d5145d4fb91984acab7837e7a4a6f578b94b44c7b19ce0195c", txt)
        self.assertIn("first-order MAML", txt)

    def test_results_schema_if_present(self):
        p = ROOT / "meta_learning_pilot_results.json"
        if not p.exists():
            self.skipTest("results not generated yet")
        res = json.loads(p.read_text(encoding="utf-8"))
        self.assertEqual(res["schema"], "meta_learning_pilot_results_v1")
        self.assertIn(res["verdict"], ("positive_cleared_bar", "honest_negative_not_cleared",
                                       "not_evaluated"))
        self.assertTrue(res["frozen_tasks_ok"])
        self.assertEqual(res["frozen_tasks_sha256"], mlp.SUITE_SHA_EXPECTED)
        fams = res["families"]
        self.assertIn("cloze_open", fams)
        # base reproduces the published frozen-suite numbers
        self.assertEqual(fams["cloze_open"]["base"]["n"], 144)
        self.assertEqual(fams["cloze_open"]["base"]["correct"], 4)
        self.assertAlmostEqual(fams["cloze_open"]["base"]["mean_nll_per_token"], 6.4178, places=3)
        self.assertEqual(fams["cloze_mc"]["base"]["correct"], 104)
        self.assertEqual(fams["paraphrase"]["base"]["correct"], 0)
        self.assertEqual(res["leakage"]["episode_windows_matched"], 0)
        self.assertEqual(res["leakage"]["book_id_overlap_corpus_vs_v1_v2"], [])
        self.assertTrue(res["audit"]["checkpoint_unchanged"])
        self.assertTrue(res["audit"]["sleep_lora_unchanged"])
        self.assertEqual(res["audit"]["val_bin_retention_delta_nll"], 0.0)
        self.assertIn("meta", fams["cloze_open"])
        bar = res["bar"]
        self.assertIn("all", bar)
        self.assertEqual(res["verdict"] == "positive_cleared_bar", bool(bar["all"]))


if __name__ == "__main__":
    unittest.main()
