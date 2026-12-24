"""CPU unit tests for E2b sparse key geometry in the 2L/8k plastic language pilot (t_f70a94e0)."""
from __future__ import annotations

import json
import math
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import plastic_8k as p8  # noqa: E402
import plastic_8k_2l as m2  # noqa: E402
import plastic_8k_2l_e2 as e2  # noqa: E402
import stats_conventions as sc  # noqa: E402


class TestArmsAndParams(unittest.TestCase):
    def test_arm_set_and_new_arm_cap(self):
        self.assertEqual(e2.NEW_ARMS, ("2l-p1-e2-d512k16", "2l-p1-e2-d256k16", "2l-p0-wide"))
        self.assertEqual(len(e2.NEW_ARMS), 3)
        self.assertEqual(e2.REUSED_ARMS, ("2l-p0", "2l-p0b", "2l-p1"))
        self.assertEqual(set(e2.ARMS), set(e2.NEW_ARMS) | set(e2.REUSED_ARMS))
        self.assertEqual(e2.PRIMARY_COMPARISONS,
                         (("2l-p1-e2-d512k16", "2l-p1"), ("2l-p1-e2-d512k16", "2l-p0-wide")))
        # parent module constants untouched
        self.assertEqual(m2.DK, 64)
        self.assertEqual(m2.KWTA, 32)
        self.assertEqual(m2.DV, 64)
        self.assertEqual(m2.PLASTIC_H, 4)
        # parent arms reused unchanged
        for arm in e2.REUSED_ARMS:
            for k in ("layout", "kind", "d_ff", "params"):
                self.assertEqual(e2.ARM_SPECS[arm][k], m2.ARM_SPECS[arm][k], (arm, k))

    def test_param_counts_analytic_and_built(self):
        for arm in e2.ARMS:
            ana = e2.analytic_param_breakdown(arm)
            self.assertEqual(ana["total"], e2.ARM_SPECS[arm]["params"], arm)
            self.assertEqual(ana["total"], ana["embedding"] + ana["attention"] + ana["mlp"] + ana["plastic"])
            m, cfg = e2.build_model(arm)
            self.assertEqual(m.num_params(), ana["total"], arm)
            self.assertEqual(m.num_params(), sum(p.numel() for p in m.parameters()))
            self.assertEqual(len(m.plastic), 2 if e2.ARM_SPECS[arm]["kind"] != "none" else 0)
            if e2.ARM_SPECS[arm]["kind"] != "none":
                self.assertEqual(cfg["plastic_dk"], e2.ARM_SPECS[arm]["dk"])
                self.assertEqual(cfg["plastic_kwta"], e2.ARM_SPECS[arm]["kwta"])
                self.assertEqual(cfg["plastic_dv"], 64)
                self.assertEqual(cfg["plastic_heads"], 4)
                for mod in m.plastic.values():
                    self.assertEqual(mod.dk, e2.ARM_SPECS[arm]["dk"])
                    self.assertEqual(mod.kwta, e2.ARM_SPECS[arm]["kwta"])
                    self.assertEqual(mod.dv, 64)
                    self.assertEqual(mod.H, 4)
            del m
        # pre-registered exact counts
        self.assertEqual(e2.analytic_param_breakdown("2l-p0")["total"], 6786816)
        self.assertEqual(e2.analytic_param_breakdown("2l-p0b")["total"], 7574784)
        self.assertEqual(e2.analytic_param_breakdown("2l-p1")["total"], 7574800)
        self.assertEqual(e2.analytic_param_breakdown("2l-p0-wide")["total"], 10327296)
        self.assertEqual(e2.analytic_param_breakdown("2l-p1-e2-d256k16")["total"], 8754448)
        self.assertEqual(e2.analytic_param_breakdown("2l-p1-e2-d512k16")["total"], 10327312)
        d512 = e2.ARM_SPECS["2l-p1-e2-d512k16"]["params"]
        wide = e2.ARM_SPECS["2l-p0-wide"]["params"]
        self.assertEqual(d512 - wide, 16)                 # -16 params, 0.0002%
        self.assertLess(abs(d512 - wide) / d512, 1e-5)
        # added plastic params: 2 layers for fill
        m, _ = e2.build_model("2l-p1-e2-d512k16")
        self.assertEqual(m.n_added_params(), 2 * 1770248)
        del m
        m, _ = e2.build_model("2l-p1-e2-d256k16")
        self.assertEqual(m.n_added_params(), 2 * 983816)
        del m
        m, _ = e2.build_model("2l-p0-wide")
        self.assertEqual(m.n_added_params(), 0)
        del m

    def test_key_geometry_ratios(self):
        L = e2.arm_layout("2l-p1-e2-d512k16")
        self.assertEqual((L["dk"], L["kwta"], L["dv"], L["plastic_heads"]), (512, 16, 64, 4))
        self.assertAlmostEqual(L["kwta"] / L["dk"], 0.03125)
        L = e2.arm_layout("2l-p1-e2-d256k16")
        self.assertEqual((L["dk"], L["kwta"]), (256, 16))
        self.assertAlmostEqual(L["kwta"] / L["dk"], 0.0625)
        L = e2.arm_layout("2l-p1")
        self.assertEqual((L["dk"], L["kwta"]), (64, 32))
        self.assertAlmostEqual(L["kwta"] / L["dk"], 0.5)

    def test_flops_per_token(self):
        for arm in e2.ARMS:
            fl = e2.flops_per_token(arm)
            parts = (fl["lm_head"] + fl["attn_proj"] + fl["attn_bilinear"] + fl["mlp"] +
                     fl["plastic_proj"] + fl["plastic_read"] + fl["plastic_state"])
            self.assertEqual(fl["total"], parts, arm)
        self.assertEqual(e2.flops_per_token("2l-p1")["total"], 16254464)
        self.assertEqual(e2.flops_per_token("2l-p1-e2-d512k16")["total"], 24512000)
        self.assertEqual(e2.flops_per_token("2l-p1-e2-d256k16")["total"], 19793408)
        self.assertEqual(e2.flops_per_token("2l-p0-wide")["total"], 20845056)
        self.assertGreater(e2.flops_per_token("2l-p1-e2-d512k16")["total"],
                           e2.flops_per_token("2l-p1")["total"])


class TestInitAndGeometry(unittest.TestCase):
    def test_backbone_init_bitwise_equal_parent(self):
        m_ref, cfg_ref = m2.build_model("2l-p1")
        ref = {k: v.detach().clone() for k, v in m_ref.named_parameters()}
        del m_ref
        for arm in ("2l-p1-e2-d512k16", "2l-p1-e2-d256k16"):
            m, _ = e2.build_model(arm)
            for name, p in m.named_parameters():
                if "plastic." in name:
                    continue
                self.assertIn(name, ref, arm)
                self.assertTrue(torch.equal(p.detach(), ref[name]), f"{arm} {name}")
            del m
        # reused parent arms are bitwise equal to the parent build
        for arm in e2.REUSED_ARMS:
            m, _ = e2.build_model(arm)
            mp, _ = m2.build_model(arm)
            for (na, pa), (nb, pb) in zip(m.named_parameters(), mp.named_parameters()):
                self.assertEqual(na, nb)
                self.assertTrue(torch.equal(pa.detach(), pb.detach()), (arm, na))
            del m, mp

    def test_plain_wide_backbone_matches_cortex_skeleton(self):
        # plain arms go through p8.PlasticLM(kind='none'); compare with an independent build
        p8.seed_all(e2.SEED)
        cfg = e2.cfg_for_arm("2l-p0-wide")
        sk = p8.PlasticLM(cfg)
        p8.seed_all(e2.SEED)
        m = m2.TwoLLM(cfg)
        self.assertEqual(sk.num_params(), m.num_params())
        for (na, pa), (nb, pb) in zip(sk.named_parameters(), m.named_parameters()):
            self.assertEqual(na, nb)
            self.assertTrue(torch.equal(pa.detach(), pb.detach()), na)

    def test_kwta_sparsity_and_state_shapes(self):
        for arm, dk, kwta in (("2l-p1-e2-d512k16", 64, 2), ("2l-p1-e2-d256k16", 32, 2),
                              ("2l-p1", 8, 4)):
            p8.seed_all(e2.SEED)
            m, cfg = e2.build_model(arm, tiny=True)
            self.assertEqual(cfg["plastic_dk"], dk)
            self.assertEqual(cfg["plastic_kwta"], kwta)
            mod = m.plastic["0"]
            self.assertEqual((mod.dk, mod.kwta, mod.dv, mod.H), (dk, kwta, 8, 2))
            x = torch.randn(2, 12, cfg["d_model"])
            with torch.no_grad():
                h = mod.ln(x.float())
                kp = mod.w_k(h).view(2, 12, mod.H, mod.dk).transpose(1, 2)
                kk = F.softplus(kp)
                topv, topi = kk.topk(mod.kwta, dim=-1)
                kk = torch.zeros_like(kk).scatter_(-1, topi, topv)
                self.assertTrue(((kk > 0).sum(-1) == kwta).all(), arm)
                out, st, stats = mod(x, None, None)
            self.assertEqual(tuple(out.shape), tuple(x.shape))
            self.assertTrue(torch.isfinite(out).all())
            self.assertEqual(tuple(st["sf"].shape), (2, mod.H, mod.dv, mod.dk))
            self.assertEqual(tuple(st["ss"].shape), (2, mod.H, mod.dv, mod.dk))
            self.assertIn("gate_mean", stats)
            del m

    def test_tiny_streaming_and_plugs(self):
        for arm in ("2l-p1-e2-d512k16", "2l-p1-e2-d256k16", "2l-p0-wide"):
            p8.seed_all(e2.SEED)
            m, cfg = e2.build_model(arm, tiny=True)
            m.eval()
            x = torch.randint(0, e2.VOCAB, (1, 16))
            with torch.inference_mode():
                l1, _h, st1, _ = m.forward_chunk(x, None)
                l2, _h2, st2, _ = m.forward_chunk(x, st1)
                self.assertTrue(torch.isfinite(l1).all() and torch.isfinite(l2).all())
                if e2.ARM_SPECS[arm]["kind"] != "none":
                    self.assertIn("0", st1)
                    for plug in ("gateoff", "gate1", "stateoff", "randomwrite"):
                        flags = p8.flags_for_plug(plug) if plug != "stateoff" else None
                        lg, _hg, _stg, _ = m.forward_chunk(x, None, flags=flags)
                        self.assertTrue(torch.isfinite(lg).all(), (arm, plug))
            del m


class TestBudgetsAndRules(unittest.TestCase):
    def test_budgets_and_labels(self):
        self.assertEqual(e2.DEFAULT_BUDGET, "fast")
        fast, mid = e2.budget_spec("fast"), e2.budget_spec("mid")
        self.assertEqual((fast["steps"], fast["tokens_total"], fast["warmup"]), (300, 1228800, 30))
        self.assertTrue(fast["pre_registered"])
        self.assertIn("NOT semantic evidence", fast["evidence_label"])
        self.assertEqual((mid["steps"], mid["tokens_total"], mid["warmup"]), (4883, 20000768, 300))
        self.assertFalse(mid["pre_registered"])
        self.assertIn("EXPLORATORY_MID_NOT_PREREGISTERED", mid["evidence_label"])
        self.assertIn("NOT pre-registered", mid["evidence_label"])
        self.assertAlmostEqual(mid["tokens_per_param"]["2l-p1-e2-d512k16"], 1.937, places=3)
        self.assertAlmostEqual(mid["tokens_per_param"]["2l-p1"], 2.64, places=3)
        self.assertLess(fast["tokens_per_param"]["2l-p1"], 0.25)
        self.assertEqual(mid["seed"], 20261224)
        # lr schedule: warmup to LR, cosine to LR_MIN
        self.assertAlmostEqual(e2.lr_at_step(0, 4883, 300), p8.LR / 300, places=9)
        self.assertAlmostEqual(e2.lr_at_step(299, 4883, 300), p8.LR, places=9)
        self.assertAlmostEqual(e2.lr_at_step(4882, 4883, 300), p8.LR_MIN, places=5)
        # mid snapshot isolation enforced when missing
        orig = e2.MID_DIR
        tmp = Path(tempfile.mkdtemp())
        try:
            e2.MID_DIR = tmp / "snap"
            with self.assertRaises(RuntimeError):
                e2.check_mid_snapshot()
            man = e2.snapshot_mid_cmd(SimpleNamespace(force=True))
            self.assertEqual(man["schema"], "plastic_8k_2l_e2_mid_snapshot_v1")
            self.assertTrue((tmp / "snap" / man["code_snapshot"]).exists())
            self.assertEqual(man["budget_spec"]["steps"], 4883)
            self.assertEqual(man["frozen_ruler_sha256"][:16], "013f9f75d411f01f")
            self.assertIn("EXPLORATORY_MID_NOT_PREREGISTERED", man["label"])
            self.assertEqual(e2.check_mid_snapshot()["module_sha256"], man["module_sha256"])
        finally:
            e2.MID_DIR = orig
            shutil.rmtree(tmp, ignore_errors=True)

    def test_reading_rule(self):
        cr = e2.classify_reading
        self.assertEqual(cr(True, False, 0.10), "SPARSE_KEY_GEOMETRY_SUPPORTED_IN_LANGUAGE_CANDIDATE_FOR_E3")
        self.assertEqual(cr(True, True, 0.10), "HARM")
        self.assertEqual(cr(False, True, 0.10), "HARM")
        self.assertEqual(cr(False, False, 0.01), "AT_FLOOR_OR_UNINFORMATIVE")
        self.assertEqual(cr(False, False, 0.20), "NULL_NO_GAIN_AT_MID")
        self.assertEqual(e2.P_NEAR_FLOOR, 0.05)

    def test_mde_min_discordant(self):
        k = e2.mcnemar_min_discordant(0.05, len(e2.PRIMARY_COMPARISONS))
        self.assertLess(sc.mcnemar_exact(k, 0), 0.05 / len(e2.PRIMARY_COMPARISONS))
        self.assertGreaterEqual(sc.mcnemar_exact(k - 1, 0), 0.05 / len(e2.PRIMARY_COMPARISONS))
        self.assertEqual(e2.PRIMARY_COMPARISONS.__len__(), 2)
        self.assertEqual(e2.mcnemar_min_discordant(), 6)       # Holm m=1 alpha .05: 2/2^6 < .05
        self.assertEqual(k, 7)                                 # Holm m=2 alpha .025: 2/2^7 < .025
        self.assertGreater(k, e2.mcnemar_min_discordant())


class TestDataAndConfig(unittest.TestCase):
    def test_frozen_ruler_unchanged(self):
        meta = json.loads(p8.DEV_META.read_text(encoding="utf-8"))
        self.assertEqual(meta["tasks_sha256"][:16], "013f9f75d411f01f")
        tasks, meta2, by_fam, tsha = p8.load_dev_tasks()
        self.assertEqual(len(tasks), 696)
        self.assertEqual(tsha, "013f9f75d411f01fb5218759ef5675bc351937d7bbd8359751aa841fc98c408c")
        self.assertEqual({k: len(v) for k, v in by_fam.items()},
                         {"cloze_open": 174, "cloze_mc": 174, "recall_far": 232,
                          "recall_near": 87, "lm_block": 29})

    def test_config_mirror_matches_module(self):
        cfg = json.loads(e2.CONFIG_MIRROR.read_text(encoding="utf-8"))
        self.assertEqual(cfg["card"], e2.CARD)
        self.assertEqual(cfg["protocol"], e2.PROTOCOL)
        self.assertTrue((ROOT / cfg["protocol"]).exists())
        for arm in e2.ARMS:
            c = cfg["arms"][arm]
            self.assertEqual(c["params"], e2.ARM_SPECS[arm]["params"], arm)
            self.assertEqual(c["layout"], e2.ARM_SPECS[arm]["layout"], arm)
            if e2.ARM_SPECS[arm]["dk"] is not None:
                self.assertEqual(c["dk"], e2.ARM_SPECS[arm]["dk"], arm)
                self.assertEqual(c["kwta"], e2.ARM_SPECS[arm]["kwta"], arm)
        self.assertEqual(tuple(tuple(x) for x in cfg["primary_endpoint"]["comparisons"]),
                         e2.PRIMARY_COMPARISONS)
        self.assertEqual(cfg["primary_endpoint"]["holm_m"], 2)
        self.assertEqual(cfg["budgets"]["mid"]["steps"], 4883)
        self.assertEqual(cfg["budgets"]["mid"]["tokens_total"], 20000768)
        self.assertEqual(cfg["budgets"]["fast"]["steps"], 300)
        self.assertFalse(cfg["budgets"]["mid"]["pre_registered"])
        self.assertEqual(cfg["e2_source"]["winner"], "sparse_highd_512_16")
        self.assertEqual(cfg["change_vs_parent"]["plastic_dk"], [64, 512])
        self.assertEqual(cfg["change_vs_parent"]["plastic_kwta"], [32, 16])

    def test_leakage_zero_if_present(self):
        if not e2.LEAKAGE_PATH.exists():
            self.skipTest("leakage not run yet")
        lk = json.loads(e2.LEAKAGE_PATH.read_text(encoding="utf-8"))
        self.assertEqual(lk["budgets"]["fast"]["n_windows_checked"], 2400)
        self.assertEqual(lk["budgets"]["fast"]["n_episode_streams_checked"], 600)
        self.assertEqual(lk["budgets"]["mid"]["n_windows_checked"], 4883 * 8)
        self.assertEqual(lk["budgets"]["mid"]["n_episode_streams_checked"], 4883 * 2)
        for b in ("fast", "mid"):
            v = lk["budgets"][b]
            self.assertEqual(v["n_windows_with_heldout_shingle"], 0, b)
            self.assertEqual(v["n_episode_streams_with_heldout_shingle"], 0, b)
            self.assertEqual(v["n_anchor_boundary_violations"], 0, b)
        self.assertEqual(lk["frozen_ruler_sha256"][:16], "013f9f75d411f01f")


if __name__ == "__main__":
    unittest.main(verbosity=2)
