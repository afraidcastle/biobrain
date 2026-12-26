"""CPU unit tests for E8b — E8 language-integration autopsy (card t_25452719)."""
from __future__ import annotations

import json
import math
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import plastic_8k as p8  # noqa: E402
import plastic_8k_2l_e8 as e8  # noqa: E402
import plastic_8k_2l_e8b as e8b  # noqa: E402

DEV = torch.device("cpu")


class TestHelpers(unittest.TestCase):
    def test_mcnemar_exact(self):
        self.assertAlmostEqual(e8b.exact_mcnemar_p(0, 0), 1.0)
        self.assertAlmostEqual(e8b.exact_mcnemar_p(6, 0), 2 * 0.5 ** 6)
        # symmetric
        self.assertAlmostEqual(e8b.exact_mcnemar_p(5, 1), e8b.exact_mcnemar_p(1, 5))
        self.assertLess(e8b.exact_mcnemar_p(10, 0), 0.01)

    def test_sign_test(self):
        self.assertAlmostEqual(e8b.sign_test_two_sided(0, 0), 1.0)
        self.assertAlmostEqual(e8b.sign_test_two_sided(29, 0), 2 * 0.5 ** 29)
        self.assertAlmostEqual(e8b.sign_test_two_sided(14, 15), 1.0)

    def test_block_bootstrap_deterministic(self):
        d = [0.01 * i for i in range(29)]
        c1 = e8b.block_bootstrap_ci(d, n_boot=500, seed=1234)
        c2 = e8b.block_bootstrap_ci(d, n_boot=500, seed=1234)
        self.assertEqual(c1, c2)
        self.assertLess(c1[0], np.mean(d))
        self.assertGreater(c1[1], np.mean(d))

    def test_lm_summary(self):
        rows = [{"n_tokens": 100, "nll": 200.0, "top1": 0.2},
                {"n_tokens": 300, "nll": 400.0, "top1": 0.4}]
        s = e8b.lm_block_summary_from_rows(rows)
        self.assertEqual(s["n_tokens"], 400)
        self.assertAlmostEqual(s["mean_nll_per_token"], 1.5)
        self.assertAlmostEqual(s["bpb"], 1.5 / math.log(2) / e8b.BPT)
        self.assertAlmostEqual(s["top1"], (0.2 * 100 + 0.4 * 300) / 400)

    def test_recall_compare(self):
        a = [{"id": f"t{i}", "correct": 1 if i < 5 else 0} for i in range(10)]
        b = [{"id": f"t{i}", "correct": 1 if i in (0, 6) else 0} for i in range(10)]
        c = e8b.recall_compare(a, b)
        self.assertEqual(c["a_correct"], 5)
        self.assertEqual(c["b_correct"], 2)
        self.assertEqual(c["n10"], 4)
        self.assertEqual(c["n01"], 1)

    def test_pair_grid(self):
        cfg = e8b.load_cfg()
        conds, pair_of = e8b._pairs_for_arm("e8-capture", cfg)
        self.assertIn(("total:1.0", "total", 1.0), conds)
        self.assertEqual(pair_of["total:0.0"], (0.0, 0.0))
        self.assertEqual(pair_of["slow:0.0"], (1.0, 0.0))
        self.assertEqual(pair_of["slow:1.0"], (1.0, 1.0))
        self.assertEqual(pair_of["fast:0.0"], (0.0, 1.0))
        self.assertEqual(pair_of["fast:1.0"], (1.0, 1.0))
        self.assertEqual(len(set(pair_of.values())), 14)
        c2, p2 = e8b._pairs_for_arm("e8-capture-off", cfg)
        self.assertEqual(p2["fast:0.3"], (0.3, 1.0))
        self.assertEqual(len(set(p2.values())), 11)
        c3, p3 = e8b._pairs_for_arm("e8-p0-obj001", cfg)
        self.assertEqual(len(c3), 2)

    def test_frozen_hashes_present_and_match(self):
        cfg = e8b.load_cfg()
        for rel, sha in cfg["frozen_inputs_sha256"].items():
            p = ROOT / rel
            self.assertTrue(p.exists(), rel)
            self.assertEqual(e8b.sha256_file(p), sha, rel)


class TestCaptureRunnerEquivalence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # tiny model (fast, CPU) with the exact E8 capture_slow architecture
        p8.seed_all(e8.SEED)
        m, cfg = e8.build_model("e8-capture", tiny=True, seed=e8.SEED, device=DEV)
        m.eval()
        cls.model = m
        cls.cfg = cfg
        cls.runner = e8b._CaptureRunner(m)
        g = torch.Generator().manual_seed(3)
        cls.ids1 = torch.randint(0, e8.VOCAB, (1, min(32, m.ctx)), generator=g)
        cls.ids2 = torch.randint(0, e8.VOCAB, (1, min(32, m.ctx)), generator=g)

    def test_output_split_and_logits(self):
        rec = self.runner.forward_chunk(self.ids1, None)
        logits_o, _h, st_o, _ls = self.model.forward_chunk(self.ids1, state=None, flags=None)
        self.assertLess(float((rec["logits"] - logits_o).abs().max()), 1e-5)
        out_ref = rec["x_out"] - rec["x_pre"]
        out_sum = rec["out_fast"] + rec["out_slow"]
        self.assertLess(float((out_sum - out_ref).abs().max()), 1e-5)

    def test_plugs_match_components(self):
        rec = self.runner.forward_chunk(self.ids1, None)
        l_s, _h, _st, _ = self.model.forward_chunk(self.ids1, state=None, flags={"slow": "off"})
        ref_s = self.model.head(self.model.ln_f(rec["x_pre"] + rec["out_fast"]))
        self.assertLess(float((l_s - ref_s).abs().max()), 1e-5)
        l_f, _h, _st, _ = self.model.forward_chunk(self.ids1, state=None, flags={"fast": "off"})
        ref_f = self.model.head(self.model.ln_f(rec["x_pre"] + rec["out_slow"]))
        self.assertLess(float((l_f - ref_f).abs().max()), 1e-5)
        l_g, _h, _st, _ = self.model.forward_chunk(self.ids1, state=None, flags={"gate": "off"})
        ref_g = self.model.head(self.model.ln_f(rec["x_pre"]))
        self.assertLess(float((l_g - ref_g).abs().max()), 1e-5)

    def test_flags_do_not_change_state(self):
        rec1 = self.runner.forward_chunk(self.ids1, None)
        _l2, _h2, st2, _ = self.model.forward_chunk(self.ids1, state=None, flags={"slow": "off"})
        for k in ("keys", "vals", "occ", "util", "w2", "tau"):
            self.assertLess(float((rec1["new_state"]["engram"][k] - st2["engram"][k]).abs().max()),
                            1e-6, k)

    def test_alpha_endpoints_equivalent(self):
        # two-chunk streaming trajectory: alpha total 1 == learned; 0 == gateoff
        rec1 = self.runner.forward_chunk(self.ids1, None)
        rec2 = self.runner.forward_chunk(self.ids2, rec1["new_state"])
        lo1, _h, st_o, _ = self.model.forward_chunk(self.ids1, state=None, flags=None)
        lo2, _h, _st, _ = self.model.forward_chunk(self.ids2, state=st_o, flags=None)
        lg1, _h, stg, _ = self.model.forward_chunk(self.ids1, state=None, flags={"gate": "off"})
        lg2, _h, _st, _ = self.model.forward_chunk(self.ids2, state=stg, flags={"gate": "off"})
        for rec, lo, lg in [(rec1, lo1, lg1), (rec2, lo2, lg2)]:
            of, os_ = rec["out_fast"], rec["out_slow"]
            assert_1 = self.model.head(self.model.ln_f(rec["x_pre"] + 1.0 * (of + os_)))
            assert_0 = self.model.head(self.model.ln_f(rec["x_pre"] + 0.0 * (of + os_)))
            self.assertLess(float((assert_1 - lo).abs().max()), 1e-5)
            self.assertLess(float((assert_0 - lg).abs().max()), 1e-5)

    def test_token_diag_shapes(self):
        rec = self.runner.forward_chunk(self.ids1, None)
        arrs = e8b._token_diag(rec)
        for k in e8b.DIAG_FIELDS:
            self.assertEqual(arrs[k].shape[0], self.ids1.shape[1], k)
            self.assertTrue(np.all(np.isfinite(arrs[k])), k)


class TestDecompositionOutputs(unittest.TestCase):
    """If Step-1 artifacts exist, check internal consistency of the recorded numbers."""

    def test_decompose_json_consistent(self):
        p = e8b.ART / "decompose.json"
        if not p.exists():
            self.skipTest("decompose.json not yet produced")
        d = json.loads(p.read_text(encoding="utf-8"))
        self.assertTrue(d["anchor_ok"])
        cd = d["capture_decomposition"]
        self.assertAlmostEqual(cd["H_total"], cd["D_all"] + cd["H_alloff_gateoff"], places=8)
        self.assertAlmostEqual(cd["interaction_I"], cd["D_fast"] + cd["D_slow"] - cd["D_all"], places=8)
        self.assertAlmostEqual(cd["D_all"], cd["bpb"]["learned"] - cd["bpb"]["gateoff"], places=8)
        self.assertLess(abs(cd["H_alloff_gateoff"]), 0.002)
        co = d["capture_off_decomposition"]
        self.assertLess(abs(co["H_alloff_gateoff"]), 0.005)
        self.assertAlmostEqual(co["H_total"], co["D_all"] + co["H_alloff_gateoff"], places=8)
        # off plugs are identical
        for k, v in co["off_plug_consistency"].items():
            self.assertAlmostEqual(v, co["off_plug_consistency"]["e8-capture-off@gateoff"], places=6)
        self.assertAlmostEqual(d["fast_eval_anchor"]["e8-capture"]["lm_block_bpb_29_saved"], 2.2786)

    def test_trainlogs_json_consistent(self):
        p = e8b.ART / "trainlogs.json"
        if not p.exists():
            self.skipTest("trainlogs.json not yet produced")
        t = json.loads(p.read_text(encoding="utf-8"))
        self.assertTrue(t["steps_aligned_all_arms"])
        c = t["arms"]["e8-capture"]
        vals = {e["step"]: e for e in c["anchors"]}
        self.assertAlmostEqual(vals[34179]["s.n_captures"], 2.4, places=6)
        self.assertGreater(vals[34179]["s.slow_w2_norm"], 5.0)
        self.assertLess(abs(t["arms"]["e8-capture-off"]["tail_mean"]["s.slow_w2_norm"]), 1e-9)
        self.assertIsNone(t["arms"]["e8-capture-off"]["gap_vs_plain"]["onset_step_gap_ge_thr_persistent"])


if __name__ == "__main__":
    unittest.main()
