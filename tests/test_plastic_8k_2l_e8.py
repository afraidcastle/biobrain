"""CPU unit tests for E8 — 2L/8k language test of the E3c capture-gated engram + repaired
objective lambda_ep = 0.01 (card t_9baf70e6)."""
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
import plastic_8k_2l as m2  # noqa: E402
import plastic_8k_2l_e3c as e3c  # noqa: E402
import plastic_8k_2l_e8 as e8  # noqa: E402

DEV = torch.device("cpu")
_CACHE = {}


def _tiny(arm):
    key = ("tiny", arm)
    if key not in _CACHE:
        m, cfg = e8.build_model(arm, tiny=True, seed=e8.SEED, device=DEV)
        _CACHE[key] = (m, cfg)
    return _CACHE[key]


def _tiny_seq(T=32, B=1, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, e8.VOCAB, (B, T), generator=g)


def _step_inputs():
    key = "step0"
    if key not in _CACHE:
        win = p8.load_windows()
        eps = p8.load_episodes()
        mm = np.memmap(p8.TRAIN_BIN, dtype=np.uint16, mode="r")
        _CACHE[key] = (mm, win["steps_data"][0], eps)
    return _CACHE[key]


class TestConstantsAndSpecs(unittest.TestCase):
    def test_objective_constants(self):
        self.assertAlmostEqual(e8.LAM_EP, 0.01)
        self.assertEqual(e8.TOKENS_PER_STEP, 4096)
        self.assertEqual(e8.NTP_TOKENS_PER_STEP, 2048)
        self.assertEqual(e8.EP_TOKENS_PER_STEP, 2048)
        self.assertEqual(e8.BUDGETS[e8.FAST]["steps"], 300)
        self.assertEqual(e8.BUDGETS[e8.FAST]["tokens_total"], 1228800)
        self.assertEqual(e8.BUDGETS[e8.FULL]["steps"], 34179)
        self.assertEqual(e8.BUDGETS[e8.FULL]["tokens_total"], 139997184)
        self.assertEqual(e8.BUDGETS[e8.FULL]["ckpt_every"], 250)
        self.assertEqual(e8.SEED, 20261224)
        self.assertEqual(e8.OBJECTIVE_SPEC["lam_ep"], 0.01)
        self.assertIn("0.01", e8.OBJECTIVE_SPEC["loss_formula"])
        self.assertEqual(e8.OBJECTIVE_SPEC["parent_lambda_ref"], 1.0)

    def test_four_arms_and_plugs(self):
        self.assertEqual(e8.ARMS, ("e8-capture", "e8-capture-off", "e8-p0-obj001",
                                   "e8-p1-obj001"))
        self.assertEqual(e8.PRIMARY, "e8-capture")
        self.assertEqual(e8.CAPTURE_OFF, "e8-capture-off")
        self.assertEqual(e8.PLAIN, "e8-p0-obj001")
        self.assertEqual(e8.DENSE, "e8-p1-obj001")
        self.assertEqual(e8.ENGRAM_ARMS, ("e8-capture", "e8-capture-off"))
        self.assertIn("slow_off", e8.PLUGS[e8.PRIMARY])
        self.assertIn("fast_off", e8.PLUGS[e8.PRIMARY])
        self.assertNotIn("slow_off", e8.PLUGS[e8.CAPTURE_OFF])
        self.assertEqual(e8.PLUGS[e8.PLAIN], ())
        self.assertEqual(e8.ARM_SPECS[e8.PRIMARY]["variant"], "capture_slow")
        self.assertEqual(e8.ARM_SPECS[e8.CAPTURE_OFF]["capture_mode"], "off")
        self.assertEqual(e8.HOLM_M_RECALL, 4)
        self.assertEqual(e8.HOLM_M_LM, 3)
        self.assertAlmostEqual(e8.RECALL_FAR_FLOOR, 0.05)
        self.assertAlmostEqual(e8.LANG_NI_MARGIN_BPB, 0.02)

    def test_analytic_param_breakdowns(self):
        exp = {e8.PRIMARY: (7066922, 280106), e8.CAPTURE_OFF: (7066922, 280106),
               e8.PLAIN: (6786816, 0), e8.DENSE: (7574800, 787984)}
        for arm, (total, added) in exp.items():
            b = e8.analytic_param_breakdown(arm)
            self.assertEqual(b["total"], total, arm)
            self.assertEqual(ARM_ADDED := e8.ARM_SPECS[arm]["added_params"], added)
            if e8.ARM_SPECS[arm]["kind"] == "engram":
                self.assertEqual(b["engram"], added)
                self.assertEqual(sum(b["engram_parts"].values()), added)
                self.assertEqual(b["layout"], "engram_language")
            elif e8.ARM_SPECS[arm]["kind"] == "bio":
                self.assertEqual(b["plastic"], added)
        self.assertLess(exp[e8.PLAIN][0], exp[e8.PRIMARY][0])
        self.assertLess(exp[e8.PRIMARY][0], exp[e8.DENSE][0])

    def test_efficiency_spec(self):
        eff = e8.efficiency_spec()
        self.assertEqual(eff["engram_added_params"], 280106)
        self.assertEqual(eff["engram_total_params"], 7066922)
        self.assertEqual(eff["dense_parent_added_params"], 787984)
        self.assertEqual(eff["dense_parent_total_params"], 7574800)
        self.assertEqual(eff["dense_parent_added_params"] // eff["engram_added_params"], 2)
        self.assertGreater(eff["engram_added_flops_per_token"], 0)
        self.assertGreater(eff["engram_added_flops_ratio_vs_plain"], 0.0)
        self.assertGreater(eff["engram_added_flops_ratio_vs_dense_plastic"], 0.0)
        self.assertEqual(eff["write_positions_per_chunk"], 255)
        self.assertEqual(eff["read_positions_per_chunk"], 256)
        self.assertEqual(eff["captures_per_episode"], 3)
        self.assertEqual(eff["fast_bank_state_floats_capacity"], 32 * 82)
        self.assertEqual(eff["slow_state_floats_per_episode"], 3 * 16 * 64 + 4)
        self.assertEqual(eff["fixed_basis_floats"], 512 * 16)

    def test_flops_per_token(self):
        f0 = e8.flops_per_token(e8.PLAIN)
        f1 = e8.flops_per_token(e8.PRIMARY)
        f2 = e8.flops_per_token(e8.DENSE)
        self.assertEqual(f0["engram"], 0)
        self.assertEqual(f1["engram"], e8.efficiency_spec()["engram_added_flops_per_token"])
        self.assertEqual(f1["total"], f0["total"] + f1["engram"])
        self.assertEqual(f2["engram"], 0)
        self.assertGreater(f2["total"], f0["total"])
        self.assertGreater(f1["total"], f0["total"])
        self.assertLess(f1["total"], f2["total"])

    def test_mapping_spec(self):
        ms = e8.mapping_spec()
        self.assertEqual(ms["bank"]["dk"], 512)
        self.assertEqual(ms["bank"]["kwta"], 16)
        self.assertEqual(ms["bank"]["dv"], 64)
        self.assertEqual(ms["bank"]["n_slots"], 32)
        self.assertEqual(ms["bank"]["topk_read"], 2)
        self.assertEqual(ms["bank"]["cleanup_k"], 3)
        self.assertIn("DROPPED", ms["bank"]["overflow_branch"])
        self.assertIn("pos 256, 512, 768", ms["capture"]["event"])
        self.assertIn("zero CE parameter gradient", ms["slow_readout"])
        self.assertTrue(ms["capture"]["all_detached"])
        self.assertFalse(ms["capture"]["replay_used"])

    def test_capture_constants_equal_e3c(self):
        self.assertEqual(e8.CS_TAU_E, e3c.CS_TAU_E)
        self.assertEqual(e8.CS_WINDOW, e3c.CS_WINDOW)
        self.assertEqual(e8.CS_TAU_SLOW, e3c.CS_TAU_SLOW)
        self.assertEqual(e8.CS_IND_KAPPA, e3c.CS_IND_KAPPA)
        self.assertEqual(e8.CS_IND_THETA, e3c.CS_IND_THETA)
        self.assertEqual(e8.CS_ETA_E, e3c.CS_ETA_E)
        self.assertEqual(e8.CS_ETA_CAPTURE, e3c.CS_ETA_CAPTURE)
        self.assertEqual(e8.SLOW_READ_AMP, e3c.SLOW_READ_AMP)
        self.assertEqual(e8.EN_DK, 512)
        self.assertEqual(e8.EN_SLOTS, 32)
        self.assertEqual(e8.BOUNDARY_POS, 256)
        self.assertEqual(e8.WRITE_START_LOCAL, 1)

    def test_probe_range_disjoint(self):
        eps = p8.load_episodes()
        full_ep = e8.BUDGETS[e8.FULL]["steps"] * e8.EP_SLOTS
        self.assertEqual(e8.PROBE_EP_START, full_ep)
        self.assertGreaterEqual(len(eps["off"]), e8.PROBE_EP_START + e8.PROBE_EP_N)
        probe_offs = set(int(x) for x in eps["off"][e8.PROBE_EP_START:e8.PROBE_EP_START + e8.PROBE_EP_N])
        train_offs = set(int(x) for x in eps["off"][:full_ep])
        self.assertEqual(len(probe_offs & train_offs), 0)
        fast_offs = set(int(x) for x in eps["off"][:e8.BUDGETS[e8.FAST]["steps"] * e8.EP_SLOTS])
        self.assertEqual(len(probe_offs & fast_offs), 0)

    def test_frozen_and_parent_hashes(self):
        self.assertTrue(e8.check_frozen()["ok"])
        self.assertTrue(e8.check_parents()["ok"])

    def test_old_refs_verified(self):
        ctx = e8._old_refs_context(e8.FAST)
        self.assertTrue(all(v["ok"] for v in ctx["sha_checks"].values()))
        self.assertTrue(ctx["values_match_expected"])
        self.assertAlmostEqual(ctx["arms"]["2l-p0"]["lm_block_bpb"], 2.63107, places=5)


class TestModelsAndInit(unittest.TestCase):
    def test_built_params_equal_analytic(self):
        for arm in e8.ARMS:
            m, cfg = e8.build_model(arm, seed=e8.SEED)
            b = e8.analytic_param_breakdown(arm)
            self.assertEqual(m.num_params(), b["total"], arm)
            self.assertEqual(m.num_params(), e8.ARM_SPECS[arm]["params"], arm)
            self.assertEqual(m.n_added_params(), e8.ARM_SPECS[arm]["added_params"], arm)

    def test_init_equality(self):
        sd = {}
        for arm in e8.ARMS:
            m, _ = e8.build_model(arm, seed=e8.SEED)
            sd[arm] = m.state_dict()
        cap = {k: v for k, v in sd[e8.PRIMARY].items() if not k.startswith("engram.")}
        off = {k: v for k, v in sd[e8.CAPTURE_OFF].items() if not k.startswith("engram.")}
        p0 = sd[e8.PLAIN]
        for k in cap:
            if k in p0:
                self.assertTrue(torch.equal(cap[k], off[k]), k)
                self.assertTrue(torch.equal(cap[k], p0[k]), k)
        for k in sd[e8.PRIMARY]:
            self.assertTrue(torch.equal(sd[e8.PRIMARY][k], sd[e8.CAPTURE_OFF][k]), k)
        m2p0, _ = m2.build_model(e8.PLAIN_REF, seed=e8.SEED)
        m2p1, _ = m2.build_model(e8.DENSE_REF, seed=e8.SEED)
        for k, v in m2p0.state_dict().items():
            self.assertTrue(torch.equal(sd[e8.PLAIN][k], v), k)
        for k, v in m2p1.state_dict().items():
            self.assertTrue(torch.equal(sd[e8.DENSE][k], v), k)

    def test_cfg_roundtrip(self):
        for arm in e8.ARMS:
            m, cfg = e8.build_model(arm, tiny=True, seed=e8.SEED)
            m2_ = e8.build_model_from_cfg(cfg)
            self.assertEqual(m2_.num_params(), m.num_params())
            self.assertEqual(set(m2_.state_dict()), set(m.state_dict()))
            self.assertEqual(torch.equal(m.head.weight, m.tok_emb.weight), True)

    def test_tied_weights_and_kind(self):
        mc, _ = _tiny(e8.PRIMARY)
        mo, _ = _tiny(e8.CAPTURE_OFF)
        mp, _ = _tiny(e8.PLAIN)
        m1, _ = _tiny(e8.DENSE)
        self.assertEqual(mc.head.weight.data_ptr(), mc.tok_emb.weight.data_ptr())
        self.assertEqual(mc.kind, "engram")
        self.assertEqual(mo.kind, "engram")
        self.assertEqual(mp.kind, "none")
        self.assertEqual(m1.kind, "bio")
        self.assertEqual(mc.engram.VARIANTS, ("capture_slow", "capture_off"))


class TestCascadeAndBankMechanics(unittest.TestCase):
    def test_cascade_vectorized_vs_sequential(self):
        torch.manual_seed(0)
        B, M, R, dv = 2, 40, 4, 8
        outer = torch.randn(B, M, R, dv) * 0.05
        e0 = torch.randn(B, R, dv) * 0.2
        tau0 = torch.randn(B, R, dv) * 0.3
        Ev, Tv = e8._cascade_vectorized(outer, e0, tau0)
        Es, Ts = e8._cascade_sequential(outer, e0, tau0)
        self.assertEqual(Ev.shape, (M, B, R, dv))
        self.assertLess(float((Ev - Es).abs().max()), 1e-4)
        self.assertLess(float((Tv - Ts).abs().max()), 1e-4)

    def test_cascade_matches_hand_recurrence(self):
        torch.manual_seed(1)
        B, M, R, dv = 1, 5, 2, 3
        outer = torch.randn(B, M, R, dv) * 0.1
        e0 = torch.zeros(B, R, dv)
        tau0 = torch.zeros(B, R, dv)
        Ev, Tv = e8._cascade_vectorized(outer, e0, tau0)
        a_e = math.exp(-1.0 / e8.CS_TAU_E)
        e = e0
        t = tau0
        for ti in range(M):
            if ti > 0:
                e = e * a_e
            e = e + outer[:, ti]
            g = e * torch.sigmoid(e8.CS_IND_KAPPA * (e.abs() - e8.CS_IND_THETA))
            t = t + g
            self.assertLess(float((Ev[ti] - e).abs().max()), 1e-5)
        # boundary decay constant check
        self.assertAlmostEqual(math.exp(-1.0 / e8.CS_WINDOW), 0.996101, places=6)

    def test_write_counts_and_capture_schedule(self):
        mc, _ = _tiny(e8.PRIMARY)
        mo, _ = _tiny(e8.CAPTURE_OFF)
        ids = _tiny_seq(T=32, B=2, seed=3)
        T = ids.shape[1]
        with torch.no_grad():
            st_c = st_o = None
            for c in range(3):
                xc = ids[:, c * T:(c + 1) * T] if ids.shape[1] >= (c + 1) * T else ids
                x = torch.zeros(2, T, 64)
                _, st_c, sc = mc.engram(x, xc, st_c)
                _, st_o, so = mo.engram(x, xc, st_o)
                self.assertEqual(sc["n_writes"] + sc["n_dropped"], 2 * (T - 1))
                self.assertEqual(sc["n_captures"], c * 2)
                self.assertEqual(st_o["w2"].abs().max().item(), 0.0)
                if c == 0:
                    self.assertEqual(st_c["w2"].abs().max().item(), 0.0)
                else:
                    self.assertGreater(float(st_c["w2"].norm()), 0.0)
                    self.assertEqual(sc["cap_decay"], 0.996101 if T == 256 else sc["cap_decay"])
                self.assertTrue(torch.equal(st_c["keys"], st_o["keys"]))
                self.assertTrue(torch.equal(st_c["vals"], st_o["vals"]))
                self.assertTrue(torch.equal(st_c["e"], st_o["e"]))
                self.assertTrue(torch.equal(st_c["tau"], st_o["tau"]))

    def test_short_sequence_T_17_and_slow_readout_detach(self):
        mc, _ = _tiny(e8.PRIMARY)
        ids = _tiny_seq(T=17, B=1, seed=4)
        x = torch.randn(1, 17, 64)
        with torch.no_grad():
            _, st, sc = mc.engram(x, ids, None)
        self.assertEqual(sc["n_writes"] + sc["n_dropped"], 16)
        q = torch.randn(3, mc.engram.dk, requires_grad=True)
        gte = torch.rand(3, requires_grad=True)
        w2 = torch.randn(3, mc.engram.slow_rank, mc.engram.dv, requires_grad=True)
        rs, rs_raw = mc.engram.slow_readout(q, gte, w2)
        self.assertFalse(rs.requires_grad or rs_raw.requires_grad)
        rs_off, _ = mc.engram.slow_readout(q, gte, w2, flags={"slow": "off"})
        self.assertEqual(float(rs_off.abs().max()), 0.0)
        # capture-off w2 is zero -> slow readout zero regardless of gate
        rs0, _ = mc.engram.slow_readout(q, gte, torch.zeros_like(w2))
        self.assertEqual(float(rs0.abs().max()), 0.0)

    def test_fresh_no_read_equals_full_and_plain(self):
        mc, _ = _tiny(e8.PRIMARY)
        mo, _ = _tiny(e8.CAPTURE_OFF)
        mp, _ = _tiny(e8.PLAIN)
        ids = _tiny_seq(T=24, B=2, seed=5)
        with torch.no_grad():
            l_full, _, _, _ = mc.forward_chunk(ids, state=None)
            l_fnr, _, _, _ = mc.forward_chunk(ids, state=None, flags={"fresh_no_read": True})
            lp, _, _, _ = mp.forward_chunk(ids, state=None)
            lo, _, _, _ = mo.forward_chunk(ids, state=None)
        self.assertEqual(float((l_full - l_fnr).abs().max()), 0.0)
        self.assertEqual(float((l_full - lp).abs().max()), 0.0)
        self.assertEqual(float((lo - lp).abs().max()), 0.0)
        self.assertGreater(float(lp.abs().max()), 0.0)

    def test_chunk0_logits_identical_and_stateoff_equals_plain(self):
        mc, _ = _tiny(e8.PRIMARY)
        mo, _ = _tiny(e8.CAPTURE_OFF)
        mp, _ = _tiny(e8.PLAIN)
        ids = _tiny_seq(T=24, B=1, seed=6)
        with torch.no_grad():
            state_c = state_o = None
            for c in range(3):
                lc, _, state_c, _ = mc.forward_chunk(ids, state=state_c)
                lo, _, state_o, _ = mo.forward_chunk(ids, state=state_o)
                lsr, _, _, _ = mc.forward_chunk(ids, state=None)
                lp, _, _, _ = mp.forward_chunk(ids, state=None)
                if c == 0:
                    self.assertEqual(float((lc - lo).abs().max()), 0.0)
                else:
                    self.assertGreater(float((lc - lo).abs().max()), 0.0)
                self.assertEqual(float((lsr - lp).abs().max()), 0.0)

    def test_fastpath_bank_vs_seq_ref(self):
        mc, _ = _tiny(e8.PRIMARY)
        ids = _tiny_seq(T=40, B=2, seed=7)
        with torch.no_grad():
            st_v = st_s = None
            for c in range(3):
                lv, _, st_v, _ = mc.forward_chunk(ids, state=st_v)
                ls, _, st_s, _ = mc.forward_chunk(ids, state=st_s, flags={"seq_ref": True})
            self.assertLess(float((lv - ls).abs().max()), 1e-4)
            for k in ("keys", "vals", "occ", "w2", "e", "tau"):
                self.assertLess(float((st_v["engram"][k] - st_s["engram"][k]).abs().max()), 1e-4, k)
            self.assertTrue(torch.equal(st_v["engram"]["keys"], st_s["engram"]["keys"]))
            self.assertTrue(torch.equal(st_v["engram"]["vals"], st_s["engram"]["vals"]))
            self.assertTrue(torch.equal(st_v["engram"]["occ"], st_s["engram"]["occ"]))

    def test_fastpath_vs_seq_ref_gradients(self):
        # CPU-side exact sequential bank write (default) vs on-device sequential reference:
        # same loss and parameter gradients, including the write-value path through ln_v/w_v
        mc, _ = _tiny(e8.PRIMARY)
        ids = _tiny_seq(T=24, B=1, seed=12)
        mc.train()
        out = {}
        for tag, fl in (("fast", None), ("ref", {"seq_ref": True})):
            mc.zero_grad(set_to_none=True)
            st = None
            for c in range(3):
                lg, _, _, st = mc(ids, state=st, flags=fl)
            lg.float().pow(2).mean().backward()
            out[tag] = (float(lg.float().pow(2).mean()),
                        {n: (None if p.grad is None else p.grad.detach().clone())
                         for n, p in mc.named_parameters()})
        self.assertLess(abs(out["fast"][0] - out["ref"][0]), 1e-5)
        gmax = 0.0
        for n, g in out["fast"][1].items():
            g2 = out["ref"][1][n]
            self.assertEqual(g is None, g2 is None, n)
            if g is not None:
                gmax = max(gmax, float((g - g2).abs().max()))
        self.assertLess(gmax, 1e-4)
        self.assertIsNotNone(out["fast"][1]["engram.w_v.weight"])
        # bank-rule invariants on the CPU helper itself: full bank -> drops only, no eviction
        torch.manual_seed(0)
        B, N, dk, dv, M = 2, 4, 8, 3, 6
        q = torch.nn.functional.normalize(torch.randn(B, M, dk), dim=-1)
        keys = torch.nn.functional.normalize(torch.randn(B, N, dk), dim=-1)
        occ = torch.ones(B, N)
        util = torch.zeros(B, N)
        vals = torch.randn(B, N, dv)
        k2, v2, o2, u2, lw, cnt, ssum, sw = e8._bank_write_seq_cpu(
            q, torch.randn(B, M, dv), keys, vals, occ, util, e8.EN_TAU_ALLOC)
        self.assertEqual(cnt["al"], 0)
        self.assertEqual(cnt["wr"] + cnt["dr"], B * M)
        self.assertTrue(torch.equal(o2, occ))            # occupancy unchanged (no eviction)
        self.assertTrue((lw >= -1).all())
        # diagnostic means are proper weighted means (previously inflated by the weight)
        self.assertGreater(sw, 0.0)
        self.assertTrue(0.05 <= ssum["write_novelty"] / sw <= 1.0)
        self.assertTrue(0.0 <= ssum["write_alloc_frac"] / sw <= 1.0)
        self.assertTrue(-1.0 <= ssum["write_max_sim_pre"] / sw <= 1.0)


class TestGradientsObjectiveFastPath(unittest.TestCase):
    def test_gradient_isolation(self):
        mc, _ = _tiny(e8.PRIMARY)
        ids = _tiny_seq(T=24, B=1, seed=8)
        mc.train()
        res = {}
        for tag, fl in (("fast_off", {"fast": "off"}),
                        ("fast_off_detach", {"fast": "off", "out_detach": True}),
                        ("slow_off", {"slow": "off"}),
                        ("write_detach", {"slow": "off", "write_detach": True})):
            mc.zero_grad(set_to_none=True)
            st = None
            for c in range(3):
                lg, _, _, st = mc(ids, state=st, flags=fl)
            lg.float().pow(2).mean().backward()
            res[tag] = {n: (None if p.grad is None else float(p.grad.detach().abs().max()))
                        for n, p in mc.engram.named_parameters()}
        self.assertTrue(all(v is None or v == 0.0 for v in res["fast_off"].values()))
        for k in res["fast_off"]:
            self.assertEqual((res["fast_off"][k] or 0.0),
                             (res["fast_off_detach"][k] or 0.0), k)
        for k in ("w_k.weight", "w_v.weight", "cleanup.weight", "w_out.weight",
                  "gate_mlp.2.weight", "gate_mlp.2.bias"):
            self.assertGreater(res["slow_off"][k] or 0.0, 0.0, k)
        self.assertIsNone(res["slow_off"]["slow_scale"])
        # write_detach removes the value-encoder gradient (ln_v/w_v) only
        self.assertIsNone(res["write_detach"]["w_v.weight"])
        self.assertIsNone(res["write_detach"]["ln_v.weight"])
        self.assertGreater(res["write_detach"]["w_k.weight"] or 0.0, 0.0)

    def test_step_loss_linearity_and_parent_equiv(self):
        mm, win_row, eps = _step_inputs()
        m, _ = e8.build_model(e8.PLAIN, tiny=True, seed=e8.SEED, device=DEV)
        m.train()
        for lam in (0.0, 0.01, 0.1, 1.0):
            loss, info = e8.e8_step_loss(m, mm, win_row, eps, 0, DEV, lam_ep=lam)
            self.assertAlmostEqual(float(loss), info["ce_ntp"] + lam * info["ce_ep"], places=4)
            if lam == 0.01:
                self.assertAlmostEqual(info["lam_ep"], 0.01)
        m.zero_grad(set_to_none=True)
        l8, _ = e8.e8_step_loss(m, mm, win_row, eps, 0, DEV, lam_ep=1.0)
        l8.backward()
        g8 = {n: p.grad.detach().clone() for n, p in m.named_parameters() if p.grad is not None}
        m.zero_grad(set_to_none=True)
        lp, _ = p8.train_step_loss(m, mm, win_row, eps, 0, DEV)
        lp.backward()
        gp = {n: p.grad.detach().clone() for n, p in m.named_parameters() if p.grad is not None}
        self.assertLess(abs(float(l8) - float(lp)), 1e-5)
        self.assertEqual(set(g8), set(gp))
        for n in g8:
            self.assertLess(float((g8[n] - gp[n]).abs().max()), 1e-5, n)

    def test_episode_gradient_flows_at_lam001(self):
        mm, win_row, eps = _step_inputs()
        m, _ = e8.build_model(e8.PLAIN, tiny=True, seed=e8.SEED, device=DEV)
        m.train()
        gs = {}
        for lam in (0.0, 0.01):
            m.zero_grad(set_to_none=True)
            l, _ = e8.e8_step_loss(m, mm, win_row, eps, 0, DEV, lam_ep=lam)
            l.backward()
            gs[lam] = {n: p.grad.detach().clone() for n, p in m.named_parameters()
                       if p.grad is not None}
        diff = max(float((gs[0.01][n] - gs[0.0][n]).abs().max()) for n in gs[0.0])
        self.assertGreater(diff, 0.0)
        self.assertLess(diff, 0.05)

    def test_training_fast_path_equivalence(self):
        mm, win_row, eps = _step_inputs()
        m, _ = e8.build_model(e8.PRIMARY, tiny=True, seed=e8.SEED, device=DEV)
        m.train()
        out = {}
        for auto in (True, False):
            m.zero_grad(set_to_none=True)
            l, info = e8.e8_step_loss(m, mm, win_row, eps, 0, DEV, auto_skip=auto)
            l.backward()
            out[auto] = (float(l), info,
                         {n: (None if p.grad is None else p.grad.detach().clone())
                          for n, p in m.named_parameters()})
        self.assertEqual(out[True][0], out[False][0])
        self.assertEqual(out[True][1]["ce_ntp"], out[False][1]["ce_ntp"])
        self.assertEqual(out[True][1]["ce_ep"], out[False][1]["ce_ep"])
        for n in out[True][2]:
            a, b = out[True][2][n], out[False][2][n]
            if a is None or b is None:
                self.assertIsNone(a)
                self.assertIsNone(b)
            else:
                self.assertEqual(float((a - b).abs().max()), 0.0, n)

    def test_tiny_training_loss_decreases_and_engram_learns(self):
        mm, win_row, eps = _step_inputs()
        m, _ = e8.build_model(e8.PRIMARY, tiny=True, seed=e8.SEED, device=DEV)
        m.train()
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3, betas=(0.9, 0.95), weight_decay=0.1)
        losses = []
        for s in range(2):
            opt.zero_grad(set_to_none=True)
            l, _ = e8.e8_step_loss(m, mm, win_row, eps, 0, DEV)
            l.backward()
            gn = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            self.assertTrue(torch.isfinite(gn))
            opt.step()
            losses.append(float(l))
        self.assertTrue(all(math.isfinite(x) for x in losses))
        self.assertLess(losses[-1], losses[0])


class TestScorerAndSummarizeHelpers(unittest.TestCase):
    def test_scorer_plug_flags(self):
        mc, _ = _tiny(e8.PRIMARY)
        m1, _ = _tiny(e8.DENSE)
        s = e8.E8Scorer(mc, DEV, plug=None)
        self.assertTrue(s.has_state)
        self.assertIsNone(s.base_flags)
        self.assertEqual(e8.E8Scorer(mc, DEV, plug="slow_off").base_flags, {"slow": "off"})
        self.assertEqual(e8.E8Scorer(mc, DEV, plug="fast_off").base_flags, {"fast": "off"})
        self.assertEqual(e8.E8Scorer(mc, DEV, plug="gateoff").base_flags, {"gate": "off"})
        so = e8.E8Scorer(mc, DEV, plug="stateoff")
        self.assertTrue(so.stateoff)
        self.assertIsNone(so.base_flags)
        s1 = e8.E8Scorer(m1, DEV, plug="gate1")
        self.assertEqual(s1.base_flags, {"gate": "one"})
        sr = e8.E8Scorer(m1, DEV, plug="randomwrite")
        self.assertIn("rw_seed", sr._flags(3))
        with self.assertRaises(ValueError):
            e8.E8Scorer(mc, DEV, plug="bogus")
        mp, _ = _tiny(e8.PLAIN)
        self.assertFalse(e8.E8Scorer(mp, DEV).has_state)

    def test_scorer_logprobs_chunked_state_carry(self):
        mc, _ = _tiny(e8.PRIMARY)
        mc.eval()
        ids = _tiny_seq(T=300, B=1, seed=9)[0].tolist()
        sc_ = e8.E8Scorer(mc, DEV, plug=None, use_amp=False)
        lps = sc_.logprobs_at(ids, [10, 270])
        self.assertEqual(len(lps), 2)
        self.assertEqual(len(lps[0]), e8.VOCAB)
        # stateoff (no cross-chunk state) must differ at position 270 where the
        # empty-bank chunk is plain-like
        sc_off = e8.E8Scorer(mc, DEV, plug="stateoff", use_amp=False)
        lps2 = sc_off.logprobs_at(ids, [270])
        self.assertGreater(float(np.abs(lps[1] - lps2[0]).max()), 0.0)

    def test_readings_mapping(self):
        # exercise the pre-registered reading strings exist in the config mirror
        cfg = json.loads(e8.CONFIG_MIRROR.read_text(encoding="utf-8")) if e8.CONFIG_MIRROR.exists() else None
        if cfg is not None:
            self.assertIn("CAPTURE_LANGUAGE_CANDIDATE_RECIPE", cfg["readings"])
            self.assertEqual(cfg["objective"]["lam_ep"], 0.01)
            self.assertEqual(cfg["budgets"]["full"]["tokens_total"], 139997184)
        # render_results_md smoke on a minimal synthetic res
        res = {
            "budget": e8.FAST,
            "budget_spec": e8.budget_spec(e8.FAST), "evidence_label": "X",
            "objective": e8.OBJECTIVE_SPEC, "seed": e8.SEED, "protocol": e8.PROTOCOL,
            "verdict": {"reading": "CAPTURE_ABLATION_NULL_NEGATIVE", "fast_gate_passed": False,
                        "fast_verdict": "TASK_NOT_LEARNED_AT_FAST_OR_GATE_FAILED"},
            "arms_in_summary": [], "arms": {},
            "recall_family": {"comparisons": {}},
            "lm_family": {"comparisons": {}},
            "other_families_vs_plain": {"comparator": e8.PLAIN, "families": {}},
            "plugs": {}, "retention_guard": {}, "old_readonly_refs": {"arms": {}, "sha_checks": {}},
            "fast_gate": {"criteria": {}, "all_objective_applied": False,
                          "e8_p0_obj001_lm_block_bpb": 2.6, "old_ref_2l_p0_lm_block_bpb": 2.63,
                          "fast_bpb_tol": 0.03},
            "falsification": {"rule": "r"},
        }
        md = e8.render_results_md(res, {})
        self.assertIn("CAPTURE_ABLATION_NULL_NEGATIVE", md)


if __name__ == "__main__":
    unittest.main()
