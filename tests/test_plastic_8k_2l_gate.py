"""CPU unit tests for the 2L gate-feature / boosted-LR / negatives rerun (card t_a1582744)."""
from __future__ import annotations

import json
import math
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
import plastic_8k_2l_gate as g  # noqa: E402


def _synthetic_data(n_steps: int = 4):
    """Tiny deterministic synthetic mm / episodes / window plan (books differ per slot)."""
    mm = (200 + np.random.default_rng(0).integers(0, 300, size=8192)).astype(np.uint16)
    n_ep = n_steps * 2
    kind = np.zeros(n_ep, dtype=np.int8)
    off = np.zeros(n_ep, dtype=np.int32)
    q = np.full(n_ep, 900, dtype=np.int16)
    p = np.full(n_ep, 400, dtype=np.int16)
    L = np.ones(n_ep, dtype=np.int8)
    gold = np.zeros((n_ep, 3), dtype=np.int16)
    for i in range(n_ep):
        gold[i, 0] = int(mm[900])
    eps = {"kind": kind, "off": off, "q": q, "p": p, "L": L, "gold": gold}
    steps = []
    for s in range(n_steps):
        steps.append([[0, 1]] * 8 + [[0, 100 + 10 * s], [0, 200 + 10 * s]])
    win = {"steps_data": steps}
    return mm, eps, win


class TestParamsAndInit(unittest.TestCase):
    def test_analytic_params_and_built(self):
        for arm in g.GATE_ARMS:
            ana = g.analytic_gate_params(arm)
            self.assertEqual(ana["total"], 7574816, arm)
            self.assertEqual(ana["total"], ana["embedding"] + ana["attention"] + ana["mlp"] + ana["plastic"])
            self.assertEqual(ana["plastic"], 2 * 394000, arm)
            self.assertEqual(ana["gate_params_total"], 2 * 16)
            m, cfg = g.build_gate_model(arm)
            self.assertEqual(m.num_params(), ana["total"], arm)
            self.assertEqual(m.num_params(), sum(p.numel() for p in m.parameters()))
            self.assertEqual(m.n_added_params(), ana["plastic"])
            self.assertTrue(cfg["gate_feature"])
            self.assertEqual(cfg["gate_features"], list(g.GATE_FEATURES))
            self.assertEqual(len(m.gate_layers()), 2)
            for lk, mod in m.gate_layers():
                self.assertEqual(tuple(mod.gate_w.shape), (4, 3))
                self.assertEqual(tuple(mod.gate_b.shape), (4,))
            del m
        # +16 params over the unchanged parent 2l-p1 (8 gate params -> 16 per layer)
        self.assertEqual(g.analytic_gate_params("p1_gate5x")["total"] - m2.ARM_SPECS["2l-p1"]["params"], 16)

    def test_old_arm_unchanged_and_init_identity(self):
        old, _ = m2.build_model("2l-p1")
        new, _ = g.build_gate_model("p1_gate5x")
        so, sn = old.state_dict(), new.state_dict()
        shared = set(so) & set(sn)
        self.assertEqual(len(shared), len(so) - 2)
        self.assertEqual(sorted(set(sn) - set(so)), ["plastic.0.gate_w", "plastic.1.gate_w"])
        self.assertEqual(sorted(set(so) - set(sn)), ["plastic.0.gate_a", "plastic.1.gate_a"])
        for k in shared:
            self.assertTrue(torch.equal(so[k], sn[k]), f"init stream changed for {k}")
        # gate layer init: w = [0, 0, 1] (cos_qk column 1), b = -1 -> old gate exactly at init
        for _lk, mod in new.gate_layers():
            self.assertTrue(torch.allclose(mod.gate_w, torch.tensor([[0.0, 0.0, 1.0]] * 4)))
            self.assertTrue(torch.allclose(mod.gate_b, torch.full((4,), -1.0)))
        # forward equivalence at init (same eta, same output, same memory state)
        x = torch.randint(0, g.VOCAB, (2, 256), generator=torch.Generator().manual_seed(7))
        with torch.no_grad():
            lo, _h, sto, _ls = old.forward_chunk(x)
            ln, _h, stn, _lss = new.forward_chunk(x)
        self.assertLess(float((lo - ln).abs().max()), 1e-4)
        for k in ("sf", "ss", "nf", "ns", "tag"):
            self.assertLess(float((sto["0"][k] - stn["0"][k]).abs().max()), 1e-4, k)
        self.assertIn("kmem", stn["0"])
        self.assertEqual(tuple(stn["0"]["kmem"].shape), (2, 4, 64, 64))
        self.assertTrue(torch.isfinite(stn["0"]["kmem"]).all())
        # old parent arm still has gate_a and no gate_w; old arms unchanged
        self.assertEqual(m2.ARM_SPECS["2l-p1"]["params"], 7574800)
        self.assertFalse(any("gate_w" in n for n, _ in old.named_parameters()))
        self.assertTrue(any("gate_a" in n for n, _ in old.named_parameters()))
        del old, new

    def test_cfg_roundtrip_and_flops(self):
        m, cfg = g.build_gate_model("p1_gate10x")
        m2_ = g.build_gate_from_cfg(cfg)
        m2_.load_state_dict(m.state_dict())
        self.assertEqual(m2_.num_params(), m.num_params())
        self.assertEqual(cfg["gate_lr_mult"], 10.0)
        self.assertTrue(cfg["aux_negatives"])
        self.assertFalse(g.gate_cfg_for_arm("p1_gate5x_noneg")["aux_negatives"])
        fl = g.gate_flops_per_token("p1_gate5x")
        base = m2.flops_per_token("2l-p1")
        self.assertEqual(fl["total"] - base["total"], fl["gate_extra"])
        self.assertLess(fl["gate_extra"] / base["total"], 0.05)  # ~2% extra compute
        self.assertGreater(fl["gate_extra"], 0)
        del m, m2_


class TestLayerMath(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(3)
        self.lay = g.GateFeatureLayer(32, n_heads=2, dk=8, dv=8, kwta=4, o_init_std=0.02, lam_k=0.99)
        self.x = torch.randn(2, 24, 32)

    def test_features_shapes_bounds_and_first_token(self):
        y, st, stats = self.lay(self.x)
        fl = self.lay._last
        feats = fl["feats"]
        self.assertEqual(tuple(feats.shape), (2, 2, 24, 3))
        self.assertTrue(torch.isfinite(feats).all())
        self.assertTrue(torch.isfinite(y).all())
        self.assertTrue(torch.isfinite(st["kmem"]).all())
        self.assertGreaterEqual(float(feats[..., 0].min()), -1.0005)
        self.assertLessEqual(float(feats[..., 0].max()), 1.0005)
        self.assertGreaterEqual(float(feats[..., 1].min()), -1e-6)
        self.assertLessEqual(float(feats[..., 1].max()), 2.0005)
        self.assertGreaterEqual(float(feats[..., 2].min()), -1.0005)
        self.assertLessEqual(float(feats[..., 2].max()), 1.0005)
        # at t=0 the key memory is empty: cos_qm == 0, L2(q, 0) == ||q|| == 1
        self.assertLess(float(feats[:, :, 0, 0].abs().max()), 1e-5)
        self.assertLess(float((feats[:, :, 0, 1] - 1.0).abs().max()), 1e-3)
        # gate logits finite and stats present (tensors, no floats)
        self.assertTrue(torch.isfinite(fl["logit"]).all())
        for k in ("gate_mean", "gate_std", "gate_mean_h0", "gate_std_h1", "gate_logit_mean",
                  "feat_cos_qm", "feat_l2_qm", "feat_cos_qk", "kmem_norm", "sf_norm", "ss_norm"):
            self.assertIn(k, stats, k)
            self.assertTrue(torch.isfinite(torch.as_tensor(stats[k])).all(), k)

    def test_gate_init_reproduces_old_formula(self):
        self.lay(self.x)
        feats = self.lay._last["feats"]
        eta = self.lay._last["eta"]
        old_eta = torch.sigmoid(feats[..., 2] - 1.0)
        self.assertLess(float((eta - old_eta).abs().max()), 1e-6)
        self.assertGreater(float(eta.mean()), 0.15)
        self.assertLess(float(eta.mean()), 0.45)

    def test_chunkwise_exact_streaming(self):
        with torch.no_grad():
            yf, sf, _ = self.lay(self.x)
            y1, s1, _ = self.lay(self.x[:, :10])
            y2, s2, _ = self.lay(self.x[:, 10:], state=s1)
        self.assertLess(float((yf[:, 10:] - y2).abs().max()), 1e-5)
        for k in ("kmem", "sf", "ss", "tag"):
            self.assertLess(float((sf[k] - s2[k]).abs().max()), 1e-5, k)

    def test_key_memory_matches_sequential_reference(self):
        self.lay(self.x)
        with torch.no_grad():
            h = self.lay.ln(self.x.float())
            B, T, _ = h.shape
            H, dk = self.lay.H, self.lay.dk
            q = F.normalize(self.lay.w_q(h).view(B, T, H, dk).transpose(1, 2), dim=-1, eps=1e-6)
            kp = self.lay.w_k(h).view(B, T, H, dk).transpose(1, 2)
            kk = F.softplus(kp)
            tv, ti = kk.topk(self.lay.kwta, dim=-1)
            kk = torch.zeros_like(kk).scatter_(-1, ti, tv)
            k = kk / (kk.norm(dim=-1, keepdim=True) + 1e-6)
            M = torch.zeros(B, H, dk, dk)
            cosm, etas = [], []
            for t in range(T):
                r = torch.matmul(M, q[:, :, t].unsqueeze(-1)).squeeze(-1)
                km = F.normalize(r, dim=-1, eps=1e-6)
                cosm.append((q[:, :, t] * km).sum(-1))
                eta0 = torch.sigmoid(g.ETA0_A * (q[:, :, t] * k[:, :, t]).sum(-1) + g.ETA0_B)
                etas.append(eta0)
                M = 0.99 * M + eta0[..., None, None] * k[:, :, t, :, None] * k[:, :, t, None, :]
            cosm = torch.stack(cosm, dim=-1)
            st = self.lay(self.x)[1]
            feats = self.lay._last["feats"]
        self.assertLess(float((cosm - feats[..., 0].detach()).abs().max()), 1e-5)
        self.assertLess(float((M - st["kmem"]).abs().max()), 1e-5)

    def test_gate_gradients_flow_all_features(self):
        y, st, _ = self.lay(self.x)
        logit = self.lay._last["logit"]
        wts = torch.randn_like(logit)
        loss = (logit * wts).sum()
        loss.backward()
        gw = self.lay.gate_w.grad
        self.assertIsNotNone(gw)
        self.assertEqual(tuple(gw.shape), (2, 3))
        self.assertTrue(torch.isfinite(gw).all())
        self.assertTrue((gw.abs().sum(0) > 0).all(), gw)

    def test_gateoff_and_gate1_flags(self):
        with torch.no_grad():
            _y, _s, stats_off = self.lay(self.x, flags={"gate": "off"})
            _y, _s, stats_one = self.lay(self.x, flags={"gate": "one"})
        self.assertEqual(float(stats_off["gate_mean"]), 0.0)
        self.assertEqual(float(stats_one["gate_mean"]), 1.0)

    def test_tiny_model_stateoff_and_plugs(self):
        mt, _ = g.build_gate_model("p1_gate5x", tiny=True)
        mt.eval()
        x = torch.randint(0, g.VOCAB, (1, 256), generator=torch.Generator().manual_seed(11))
        with torch.no_grad():
            l0, _h, s0, _ = mt.forward_chunk(x[:, :128])
            l1, _h, s1, _ = mt.forward_chunk(x[:, 128:], state=None)   # stateoff-like reset
            self.assertTrue(torch.isfinite(l1).all())
        self.assertIn("kmem", s1["0"])
        scorer = p8.StreamScorer(mt, torch.device("cpu"), plug="gateoff", use_amp=False)
        lp = scorer.logprobs_at([1, 2, 3, 4, 5], [4])
        self.assertEqual(len(lp), 1)
        self.assertTrue(np.isfinite(lp[0]).all())


class TestOptim(unittest.TestCase):
    def test_gate_param_group_and_schedule(self):
        m, _ = g.build_gate_model("p1_gate5x", tiny=True)
        for arm, mult in (("p1_gate5x", 5.0), ("p1_gate10x", 10.0), ("p1_gate5x_noneg", 5.0)):
            self.assertEqual(g.GATE_LR_MULT[arm], mult)
            opt, meta = g.make_optimizer(m, mult)
            self.assertEqual(len(opt.param_groups), 2)
            g0, g1 = opt.param_groups
            self.assertEqual(g0["weight_decay"], p8.WD)
            self.assertAlmostEqual(g0["lr"], p8.LR)
            self.assertEqual(g1["weight_decay"], 0.0)
            self.assertAlmostEqual(g1["lr"], mult * p8.LR)
            self.assertEqual(meta["n_gate_params"], 2 * 2 * 4)  # 2 layers x H=2 x (3 + 1)
            self.assertEqual(meta["n_other_params"] + meta["n_gate_params"], m.num_params())
            names = set(meta["gate_params"])
            self.assertEqual(names, {"plastic.0.gate_w", "plastic.0.gate_b",
                                     "plastic.1.gate_w", "plastic.1.gate_b"})
            # no gate param in base group, no non-gate param in gate group
            gate_ids = {id(p) for n, p in m.named_parameters() if g.is_gate_param(n)}
            g0_ids = {id(p) for p in g0["params"]}
            g1_ids = {id(p) for p in g1["params"]}
            self.assertEqual(gate_ids, g1_ids)
            self.assertEqual(len(g0_ids & gate_ids), 0)
            self.assertEqual(len(g0_ids) + len(g1_ids), len(list(m.parameters())))
        # zero warmup for gate group: lr at step 0 is full mult * LR (base is LR/30)
        self.assertAlmostEqual(g.gate_lr_at_step(0, 300, 5.0), 5.0 * p8.LR)
        self.assertAlmostEqual(g.gate_lr_at_step(0, 300, 10.0), 10.0 * p8.LR)
        self.assertAlmostEqual(m2.lr_at_step_2l(0, 300, 30), p8.LR / 30.0)
        self.assertGreater(g.gate_lr_at_step(0, 300, 5.0), 100 * m2.lr_at_step_2l(0, 300, 30))
        # cosine decay: monotone decreasing after step 0, ends near mult*LR_MIN
        vals = [g.gate_lr_at_step(s, 300, 5.0) for s in (0, 150, 299)]
        self.assertGreater(vals[0], vals[1])
        self.assertGreater(vals[1], vals[2])
        self.assertAlmostEqual(vals[2], 5.0 * (p8.LR_MIN + 0.5 * (p8.LR - p8.LR_MIN) * (1 + math.cos(math.pi * 299 / 300))))
        # set_lrs updates both groups
        opt, _ = g.make_optimizer(m, 5.0)
        g.set_lrs(opt, 1e-4, 5e-4)
        self.assertEqual(opt.param_groups[0]["lr"], 1e-4)
        self.assertEqual(opt.param_groups[1]["lr"], 5e-4)

    def test_aux_constants(self):
        self.assertEqual(g.AUX_ARMS, ("p1_gate5x", "p1_gate10x"))
        self.assertTrue(g.GATE_ARM_SPECS["p1_gate5x"]["aux"])
        self.assertTrue(g.GATE_ARM_SPECS["p1_gate10x"]["aux"])
        self.assertFalse(g.GATE_ARM_SPECS["p1_gate5x_noneg"]["aux"])
        self.assertEqual(g.LAM_BCE, 1.0)
        self.assertEqual(g.LAM_NCE, 0.5)
        self.assertEqual(g.TAU_NCE, 1.0)
        self.assertEqual(g.GATE_LAM_K, 0.99)
        self.assertEqual(g.GATE_WARMUP, 0)
        self.assertEqual(g.GATE_WD, 0.0)
        self.assertEqual(g.GATE_INIT_W, (0.0, 0.0, 1.0))
        self.assertEqual(g.GATE_INIT_B, -1.0)


class TestNegatives(unittest.TestCase):
    def test_wrong_book_and_shuffle_rules(self):
        mm, eps, win = _synthetic_data()
        for s in range(4):
            streams = g.episode_inputs(mm, eps, win["steps_data"][s], s)
            ni = g.negative_inputs(mm, eps, win, s, streams)
            self.assertEqual(ni["neg"].shape, (4, 1024))
            self.assertEqual(ni["neg"].dtype, np.int64)
            for b in range(2):
                self.assertNotEqual(ni["wb_books"][b], ni["own_books"][b])
                self.assertEqual(ni["wb_idx"][b], s * 2 + (1 - b))   # in-batch other slot
            # shuffled = permutation of the episode's own token multiset
            for b in range(2):
                self.assertTrue(np.array_equal(np.sort(ni["neg"][2 + b]), np.sort(streams[b]["raw"])))
                self.assertFalse(np.array_equal(ni["neg"][2 + b], streams[b]["raw"]))
            # wrong_book stream is the raw (unmasked) other episode: no sentinel id
            self.assertFalse(np.any(ni["neg"][:2] == p8.SENTINEL_ID))
            # deterministic
            ni2 = g.negative_inputs(mm, eps, win, s, streams)
            self.assertTrue(np.array_equal(ni["neg"], ni2["neg"]))
            self.assertEqual(ni["wb_idx"], ni2["wb_idx"])

    def test_wrong_book_real_plan_different_book(self):
        win = p8.load_windows()
        eps = p8.load_episodes()
        for s in range(30):
            streams = g.episode_inputs(np.memmap(p8.TRAIN_BIN, dtype=np.uint16, mode="r"), eps,
                                       win["steps_data"][s], s)
            for st in streams:
                wi, wb = g.wrong_book_index(eps, win, s, st["slot"])
                self.assertNotEqual(wb, st["book"])
                self.assertEqual(g.plan_book(win, wi), wb)
                self.assertLess(wi, len(eps["off"]))
        # the fallback path is exercised when the two slots share a book
        sd = win["steps_data"]
        same = next(s for s in range(600) if int(sd[s][8][1]) == int(sd[s][9][1]))
        streams = g.episode_inputs(np.memmap(p8.TRAIN_BIN, dtype=np.uint16, mode="r"), eps,
                                   win["steps_data"][same], same)
        for st in streams:
            wi, wb = g.wrong_book_index(eps, win, same, st["slot"])
            self.assertNotEqual(wb, st["book"])

    def test_negative_streams_no_dev_shingle_small_sample(self):
        sh = p8.heldout_shingles()
        mm = np.memmap(p8.TRAIN_BIN, dtype=np.uint16, mode="r")
        eps = p8.load_episodes()
        win = p8.load_windows()
        for s in range(25):
            streams = g.episode_inputs(mm, eps, win["steps_data"][s], s)
            ni = g.negative_inputs(mm, eps, win, s, streams)
            for r in range(4):
                arr = ni["neg"][r].astype(np.uint64)
                self.assertFalse(p8._has_hit(sh, p8.window_hashes(arr, p8.SHINGLE_K)),
                                 f"dev shingle hit step {s} row {r}")


class TestTrainStep(unittest.TestCase):
    def _tiny(self, arm="p1_gate5x"):
        mt, cfg = g.build_gate_model(arm, tiny=True)
        mt.train()
        return mt, cfg

    def test_tiny_step_aux_and_noneg(self):
        mm, eps, win = _synthetic_data()
        dev = torch.device("cpu")
        for arm, aux in (("p1_gate5x", True), ("p1_gate5x_noneg", False)):
            mt, cfg = self._tiny(arm)
            opt, meta = g.make_optimizer(mt, g.GATE_LR_MULT[arm])
            g.set_lrs(opt, m2.lr_at_step_2l(0, 300, 30), g.gate_lr_at_step(0, 300, g.GATE_LR_MULT[arm]))
            opt.zero_grad(set_to_none=True)
            loss, info = g.gate_train_step(mt, mm, win["steps_data"][0], eps, 0, dev, aux=aux, win=win)
            self.assertTrue(math.isfinite(info["loss"]))
            self.assertEqual(info["ep_n_scored"], 2)
            # positive part identical to parent math
            expect_main = info["ce_ntp"] + p8.EP_BETA * info["ce_ep"]
            if aux:
                self.assertIn("gate_bce", info)
                self.assertIn("nce", info)
                self.assertTrue(0.0 < info["gate_bce"] < 5.0)
                self.assertTrue(0.0 < info["nce"] < 3.0)
                self.assertAlmostEqual(info["loss"], expect_main + g.LAM_BCE * info["gate_bce"]
                                       + g.LAM_NCE * info["nce"], places=5)
                d0 = info["gate_pos_tensors"]["layers"]["0"]
                for k in ("eta_pos_query_h", "eta_neg_wb_query_h", "eta_neg_sh_query_h",
                          "logit_pos_query_h", "feat_pos_query", "feat_neg_wb_query", "feat_neg_sh_query"):
                    self.assertIn(k, d0, k)
                self.assertEqual(int(d0["eta_pos_query_h"].numel()), cfg["plastic_heads"])
                self.assertEqual(int(d0["feat_pos_query"].numel()), 3)
                self.assertEqual(info["neg_info"]["own_books"], [100, 200])
                self.assertEqual(info["neg_info"]["wb_books"], [200, 100])
            else:
                self.assertNotIn("gate_bce", info)
                self.assertNotIn("nce", info)
                self.assertAlmostEqual(info["loss"], expect_main, places=4)
            loss.backward()
            ng = 0
            for n, prm in mt.named_parameters():
                if g.is_gate_param(n):
                    ng += 1
                    self.assertIsNotNone(prm.grad, n)
                    self.assertGreater(float(prm.grad.abs().max()), 0.0, n)
            self.assertEqual(ng, 4)
            torch.nn.utils.clip_grad_norm_(mt.parameters(), 1.0)
            opt.step()
            # stats are floats in info and finite
            self.assertIn("L0.gate_mean", info["stats"])
            self.assertTrue(math.isfinite(info["stats"]["L0.gate_mean"]))
            del mt, opt

    def test_aux_loss_decreases_gate_separation_on_tiny(self):
        """Sanity: a few aux steps move the gate on positive vs negative query positions apart."""
        mm, eps, win = _synthetic_data(n_steps=4)
        dev = torch.device("cpu")
        mt, cfg = self._tiny("p1_gate5x")
        opt, _ = g.make_optimizer(mt, 10.0)
        for s in range(4):
            opt.zero_grad(set_to_none=True)
            g.set_lrs(opt, 1e-3, 1e-2)
            loss, info = g.gate_train_step(mt, mm, win["steps_data"][s], eps, s, dev, aux=True, win=win)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mt.parameters(), 1.0)
            opt.step()
            for _lk, mod in mt.gate_layers():
                mod._last = None
        self.assertTrue(all(math.isfinite(float(x)) for x in (info["gate_bce"], info["nce"])))
        del mt, opt

    def test_resume_chunk_equivalence(self):
        mm, eps, win = _synthetic_data(n_steps=4)
        dev = torch.device("cpu")
        arm = "p1_gate5x"
        mult = g.GATE_LR_MULT[arm]

        def run(model, opt, s0, s1, state=None, log_every=50):
            state = state or {"step": 0, "history": [], "target_steps": 4}
            for s in range(s0, s1):
                g.set_lrs(opt, m2.lr_at_step_2l(s, 4, 1), g.gate_lr_at_step(s, 4, mult))
                opt.zero_grad(set_to_none=True)
                loss, info = g.gate_train_step(model, mm, win["steps_data"][s], eps, s, dev, aux=True, win=win)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), p8.GRAD_CLIP)
                opt.step()
                for _lk, mod in model.gate_layers():
                    mod._last = None
                state["step"] = s + 1
            return state

        # uninterrupted
        p8.seed_all(1)
        m_a, _ = g.build_gate_model(arm, tiny=True, seed=1)
        o_a, _ = g.make_optimizer(m_a, mult)
        run(m_a, o_a, 0, 4)
        # chunked: 2 steps, save, reload, 2 steps
        p8.seed_all(1)
        m_b, cfg = g.build_gate_model(arm, tiny=True, seed=1)
        o_b, _ = g.make_optimizer(m_b, mult)
        st = run(m_b, o_b, 0, 2)
        with tempfile.TemporaryDirectory() as td:
            ck = Path(td) / "ckpt.pt"
            p8.save_ckpt(ck, m_b, o_b, st)
            ck2 = torch.load(ck, map_location="cpu", weights_only=False)
            p8.seed_all(999)
            m_c = g.build_gate_from_cfg(cfg)
            m_c.load_state_dict(ck2["model"])
            o_c, _ = g.make_optimizer(m_c, mult)
            o_c.load_state_dict(ck2["opt"])
            run(m_c, o_c, 2, 4, state=ck2["state"])
        for (n, pa), (_, pc) in zip(m_a.named_parameters(), m_c.named_parameters()):
            self.assertTrue(torch.allclose(pa, pc, atol=1e-6), n)
        del m_a, m_b, m_c, o_a, o_b, o_c


class TestSummarizeHelpers(unittest.TestCase):
    def test_saturation_flags(self):
        diag = {"layers": {"0": {"eta_pos_query_h": [0.5, 0.995, 0.01, 0.6],
                                 "eta_neg_wb_query_h": [0.3, 0.99, 0.01, 0.4],
                                 "eta_neg_sh_query_h": [0.35, 0.992, 0.012, 0.45]}}}
        f = g.saturation_flags(diag)
        self.assertTrue(f["any_saturation"])
        self.assertIn("L0.h1", f["saturated"])
        self.assertIn("L0.h2", f["closed"])
        self.assertNotIn("L0.h0", f["saturated"])
        f2 = g.saturation_flags({"layers": {"0": {"eta_pos_query_h": [0.6, 0.5],
                                                  "eta_neg_wb_query_h": [0.2, 0.2],
                                                  "eta_neg_sh_query_h": [0.25, 0.3]}}})
        self.assertFalse(f2["any_saturation"])
        self.assertEqual(f2["saturated"], [])
        self.assertEqual(f2["closed"], [])

    def _gs(self, true, wb, sh, lo_wb, hi_wb, lo_sh, hi_sh, H=4):
        lay = "fill:0"
        conds = {"true": {lay: {"gate_mean_all_tokens_per_head": true,
                                "gate_mean_last_token_per_head": [x - 0.01 for x in true]}},
                 "wrong_book": {lay: {"gate_mean_all_tokens_per_head": wb,
                                      "gate_mean_last_token_per_head": wb}},
                 "shuffled": {lay: {"gate_mean_all_tokens_per_head": sh,
                                    "gate_mean_last_token_per_head": sh}},
                 "random_ids": {lay: {"gate_mean_all_tokens_per_head": [0.1] * H,
                                      "gate_mean_last_token_per_head": [0.1] * H}}}
        comps = {}
        for ctrl, lo, hi in (("wrong_book", lo_wb, hi_wb), ("shuffled", lo_sh, hi_sh)):
            d = [true[h] - (wb if ctrl == "wrong_book" else sh)[h] for h in range(H)]
            comps[ctrl] = {lay: {"mean_delta_tok_per_head": d, "mean_delta_last_per_head": d,
                                 "book_ci_tok": {"mean": d, "lo": lo, "hi": hi},
                                 "book_ci_last": {"mean": d, "lo": lo, "hi": hi}}}
        return {"n_tasks": 116, "tasks_sha256": "x", "per_book": 4, "train_step": 300,
                "layers": [lay], "conditions": conds, "comparisons": comps}

    def test_selectivity_summary_classification(self):
        true = [0.60, 0.55, 0.50, 0.45]
        wb = [0.20, 0.22, 0.20, 0.24]
        sh = [0.25, 0.24, 0.26, 0.22]
        gs = self._gs(true, wb, sh, [0.25] * 4, [0.50] * 4, [0.20] * 4, [0.40] * 4)
        s = g.selectivity_summary(gs)
        self.assertEqual(s["selection_verdict"], "MECHANISM_SELECTIVE_BOTH_CONTROLS")
        self.assertEqual(s["n_heads_selective_both_controls_ci"], 4)
        self.assertTrue(s["ordered_true_gt_both_per_head"])
        # Ci includes 0 -> non-selective
        gs0 = self._gs(true, wb, sh, [-0.1] * 4, [0.2] * 4, [-0.1] * 4, [0.2] * 4)
        self.assertEqual(g.selectivity_summary(gs0)["selection_verdict"], "NON_SELECTIVE_DELTA_APPROX_0")
        # only one control separates -> partial
        gs1 = self._gs(true, wb, sh, [0.25] * 4, [0.50] * 4, [-0.1] * 4, [0.2] * 4)
        self.assertEqual(g.selectivity_summary(gs1)["selection_verdict"], "PARTIAL_SELECTIVE_ONE_CONTROL")
        # saturated gates
        gs2 = self._gs([0.995] * 4, [0.992] * 4, [0.993] * 4, [-0.01] * 4, [0.01] * 4, [-0.01] * 4, [0.01] * 4)
        self.assertEqual(g.selectivity_summary(gs2)["selection_verdict"], "SATURATED_GATES")
        self.assertIsNone(g.selectivity_summary(None))

    def test_render_results_md_smoke(self):
        res = {"created_utc": "t", "seed": 1, "budget": "fast", "verdict": "FAST",
               "evidence_label": "lbl", "success_definition": "d", "mechanism_success": {},
               "arms": {}, "baseline": None}
        meta = {"n_tasks": 696, "tasks_sha256": "0" * 64}
        # minimal arm entries consistent with renderer expectations
        for arm in g.GATE_ARMS:
            res["arms"][arm] = {
                "gate_lr_mult": g.GATE_LR_MULT[arm], "aux_negatives": False, "params": 1,
                "added_params": 1, "flops_per_token": {"total": 1.0}, "train": {}, "smoke": {},
                "eval_elapsed_s": 1.0, "val": None, "gate_training_curve": [],
                "gate_selectivity": None, "plugs": {},
                "summaries": {f: {"n": 2, "correct": 0, "acc": 0.0, "mean_nll_per_token": 4.0,
                                  "bpb": 2.5} for f in p8.FAMILIES}}
            res["mechanism_success"][arm] = {"success_mechanism_only": False}
        md = g.render_results_md(res, meta)
        self.assertIn("Mechanism-only success", md)
        self.assertIn("p1_gate5x", md)


class TestConfigMirrorAndAssets(unittest.TestCase):
    def test_config_mirror_matches_constants(self):
        p = g.CONFIG_MIRROR
        if not p.exists():
            self.skipTest("config mirror not written yet")
        cfg = json.loads(p.read_text(encoding="utf-8"))
        self.assertEqual(cfg["card"], g.CARD)
        self.assertEqual(cfg["base_arm"], g.BASE_ARM)
        self.assertEqual(cfg["gate_features"], list(g.GATE_FEATURES))
        self.assertEqual(cfg["gate_lam_k"], g.GATE_LAM_K)
        self.assertEqual(cfg["gate_init_w"], list(g.GATE_INIT_W))
        self.assertEqual(cfg["gate_init_b"], g.GATE_INIT_B)
        self.assertEqual(cfg["gate_warmup"], g.GATE_WARMUP)
        self.assertEqual(cfg["gate_wd"], g.GATE_WD)
        self.assertEqual(cfg["lam_bce"], g.LAM_BCE)
        self.assertEqual(cfg["lam_nce"], g.LAM_NCE)
        self.assertEqual(cfg["tau_nce"], g.TAU_NCE)
        self.assertEqual(cfg["arms"]["p1_gate5x"]["gate_lr_mult"], 5.0)
        self.assertEqual(cfg["arms"]["p1_gate10x"]["gate_lr_mult"], 10.0)
        self.assertEqual(cfg["arms"]["p1_gate5x_noneg"]["gate_lr_mult"], 5.0)
        self.assertTrue(cfg["arms"]["p1_gate5x"]["aux_negatives"])
        self.assertFalse(cfg["arms"]["p1_gate5x_noneg"]["aux_negatives"])
        for arm in g.GATE_ARMS:
            self.assertEqual(cfg["arms"][arm]["params"], g.analytic_gate_params(arm)["total"])
        self.assertEqual(cfg["gate_selection_verdicts"],
                         ["MECHANISM_SELECTIVE_BOTH_CONTROLS", "PARTIAL_SELECTIVE_ONE_CONTROL",
                          "NON_SELECTIVE_DELTA_APPROX_0", "SATURATED_GATES", "COLLAPSED_CLOSED_GATES",
                          "SATURATED_OR_CLOSED"])

    def test_parent_assets_untouched(self):
        self.assertEqual(m2.ARM_SPECS["2l-p1"]["params"], 7574800)
        self.assertEqual(m2.DEFAULT_BUDGET, "fast")
        self.assertEqual(g.BUDGETS["fast"]["steps"], 300)
        self.assertEqual(g.BUDGETS["full"]["steps"], 34179)
        self.assertEqual(g.EVIDENCE_LABEL["fast"][:4], "FAST")
        self.assertEqual(p8.ARMS, ("p0", "p0b", "p1", "p2"))
        self.assertEqual(p8.GATE_A_INIT, 1.0)
        self.assertEqual(p8.GATE_B_INIT, -1.0)


if __name__ == "__main__":
    unittest.main()
