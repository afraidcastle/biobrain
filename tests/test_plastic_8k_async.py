"""Unit tests for the async/delayed plasticity extension (card t_cd6b1204)."""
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

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import plastic_8k as p8  # noqa: E402
import plastic_8k_async as a8  # noqa: E402
import plastic_8k_audit as aud  # noqa: E402
import stats_conventions as sc  # noqa: E402


def _rand_bio_inputs(B, H, T, DK, DV, seed=2):
    torch.manual_seed(seed)
    q = torch.nn.functional.normalize(torch.randn(B, H, T, DK), dim=-1, eps=1e-6)
    kk = torch.nn.functional.softplus(torch.randn(B, H, T, DK))
    topv, topi = kk.topk(max(1, DK // 2), dim=-1)
    kk = torch.zeros_like(kk).scatter_(-1, topi, topv)
    k = kk / (kk.norm(dim=-1, keepdim=True) + 1e-6)
    v = torch.nn.functional.softplus(torch.randn(B, H, T, DV))
    eta = torch.sigmoid(1.0 * (q * k).sum(-1) - 1.0)
    etas = eta * 0.5
    s_k = k.sum(-1)
    return q, k, v, eta, etas, s_k


class TestAsyncArms(unittest.TestCase):
    def test_init_identical_to_parent_p1(self):
        p8.seed_all(p8.SEED)
        m_par, c_par = p8.build_model("p1", seed=p8.SEED)
        p8.seed_all(p8.SEED)
        m_sync, c_sync = a8.build_model("p1_sync", seed=p8.SEED)
        p8.seed_all(p8.SEED)
        m_async, c_async = a8.build_model("p1_async", seed=p8.SEED)
        sd_par, sd_s, sd_a = m_par.state_dict(), m_sync.state_dict(), m_async.state_dict()
        self.assertEqual(set(sd_par), set(sd_s))
        self.assertEqual(set(sd_par), set(sd_a))
        for k in sd_par:
            self.assertTrue(torch.equal(sd_s[k], sd_par[k]), k)
            self.assertTrue(torch.equal(sd_a[k], sd_par[k]), k)
        self.assertEqual(m_sync.num_params(), p8.P1_PARAMS_EXPECTED)
        self.assertEqual(m_async.num_params(), p8.P1_PARAMS_EXPECTED)
        self.assertEqual(m_async.n_added_params(), p8.PLASTIC_ADDED_EXPECTED)
        self.assertEqual(c_sync["plastic_async"], "sync")
        self.assertEqual(c_async["plastic_async"], "chunk_commit")
        self.assertEqual(c_async["plastic_async_chunk"], a8.ASYNC_C)
        self.assertEqual(a8.ASYNC_C, 64)
        self.assertIsInstance(m_sync, p8.PlasticLM)
        self.assertIsInstance(m_async, a8.AsyncPlasticLM)
        del m_par, m_sync, m_async

    def test_sync_path_bit_identical_to_parent_layer_with_state_carry(self):
        torch.manual_seed(0)
        layer = p8.FastWeightLayer(64, n_heads=2, dk=8, dv=8, mode="bio", kwta=4, o_init_std=0.05)
        x1 = torch.randn(2, 24, 64)
        x2 = torch.randn(2, 16, 64)
        with torch.no_grad():
            y1, st1, s1 = layer(x1)
            ys1, sts1, ss1 = a8.plastic_forward(layer, x1, None, None, mode="sync")
            self.assertTrue(torch.equal(y1, ys1))
            self.assertEqual(s1, ss1)
            for k in st1:
                self.assertTrue(torch.equal(st1[k], sts1[k]), k)
            y2, st2, s2 = layer(x2, state=st1)
            ys2, sts2, ss2 = a8.plastic_forward(layer, x2, sts1, None, mode="sync")
            self.assertTrue(torch.equal(y2, ys2))
            self.assertEqual(s2, ss2)
            for k in st2:
                self.assertTrue(torch.equal(st2[k], sts2[k]), k)
        # generic layer sync path delegates to parent layer
        lg = p8.FastWeightLayer(64, n_heads=2, dk=8, dv=8, mode="generic", kwta=4, o_init_std=0.05)
        with torch.no_grad():
            g1 = lg(x1)
            g2 = a8.plastic_forward(lg, x1, None, None, mode="sync")
            self.assertTrue(torch.equal(g1[0], g2[0]))
        with self.assertRaises(ValueError):
            a8.plastic_forward(lg, x1, None, None, mode="chunk_commit")

    def test_tiny_model_sync_equals_parent_pipeline(self):
        p8.seed_all(p8.SEED)
        m_s, cfg_s = a8.build_model("p1_sync", tiny=True, seed=p8.SEED)
        p8.seed_all(p8.SEED)
        m_p, cfg_p = p8.build_model("p1", tiny=True, seed=p8.SEED)
        m_s.eval(); m_p.eval()
        ids = torch.randint(0, 200, (2, 48))
        with torch.no_grad():
            lp_, _, stp, lsp = m_p.forward_chunk(ids)
            ls_, _, sts, lss = m_s.forward_chunk(ids)
        self.assertTrue(torch.equal(lp_, ls_))
        self.assertEqual(lsp, lss)
        for k in stp:
            self.assertTrue(torch.equal(stp[k]["sf"], sts[k]["sf"]), k)


class TestChunkwiseEquivalence(unittest.TestCase):
    def test_sync_dual_trace_parallel_matches_sequential_real_dims(self):
        q, k, v, eta, etas, s_k = _rand_bio_inputs(2, 4, 256, 64, 64, seed=2)
        yf, ys, Sf, nf, Ss, ns = p8.dual_trace_read(q, k, v, eta, etas, p8.LAM_F, p8.LAM_S, s_k)
        yr = a8.dual_trace_read_sequential(q, k, v, eta, etas, p8.LAM_F, p8.LAM_S, s_k)
        yfr, ysr, Sfr, nfr, Ssr, nsr = yr
        # reads and weight matrices: absolute max diff < 1e-5
        self.assertLess(float((yf.double() - yfr).abs().max()), 1e-5)
        self.assertLess(float((ys.double() - ysr).abs().max()), 1e-5)
        self.assertLess(float((Sf.double() - Sfr).abs().max()), 1e-5)
        self.assertLess(float((Ss.double() - Ssr).abs().max()), 1e-5)
        # normaliser traces (scale ~15-67) match to < 1e-5 relative (float32 rounding only)
        self.assertLess(float((nf.double() - nfr).abs().max() / nfr.abs().max()), 1e-5)
        self.assertLess(float((ns.double() - nsr).abs().max() / nsr.abs().max()), 1e-5)
        # carry split == full chunk call
        T1 = 100
        yfa, ysa, Sfa, nfa, Ssa, nsa = p8.dual_trace_read(
            q[:, :, :T1], k[:, :, :T1], v[:, :, :T1], eta[:, :, :T1], etas[:, :, :T1],
            p8.LAM_F, p8.LAM_S, s_k[:, :, :T1])
        yfb, ysb, Sfb, nfb, Ssb, nsb = p8.dual_trace_read(
            q[:, :, T1:], k[:, :, T1:], v[:, :, T1:], eta[:, :, T1:], etas[:, :, T1:],
            p8.LAM_F, p8.LAM_S, s_k[:, :, T1:], state_f=(Sfa, nfa), state_s=(Ssa, nsa))
        self.assertLess(float((torch.cat([yfa, yfb], 2) - yf).abs().max()), 1e-5)
        self.assertLess(float((torch.cat([ysa, ysb], 2) - ys).abs().max()), 1e-5)
        self.assertLess(float((Sfb - Sf).abs().max()), 1e-5)

    def test_chunk_commit_parallel_matches_sequential(self):
        for T in (256, 100):   # 256 = 4 x 64; 100 exercises the partial final sub-chunk
            q, k, v, eta, etas, s_k = _rand_bio_inputs(2, 4, T, 16, 16, seed=3)
            out = a8.dual_trace_chunk_commit(q, k, v, eta, etas, p8.LAM_F, p8.LAM_S, s_k,
                                             chunk=a8.ASYNC_C)
            ref = a8.dual_trace_chunk_commit_sequential(q, k, v, eta, etas, p8.LAM_F, p8.LAM_S,
                                                        s_k, chunk=a8.ASYNC_C)
            for nm, a_, b_ in (("yf", out[0], ref[0]), ("ys", out[1], ref[1]),
                               ("Sf", out[2], ref[2]), ("Ss", out[4], ref[4])):
                self.assertLess(float((a_.double() - b_.double()).abs().max()), 1e-5, f"T={T} {nm}")
            for nm, a_, b_ in (("nf", out[3], ref[3]), ("ns", out[5], ref[5])):
                self.assertLess(float((a_.double() - b_.double()).abs().max() / b_.abs().max()), 1e-5,
                                f"T={T} {nm}")

    def test_chunk_commit_matches_sequential_with_carried_state(self):
        q, k, v, eta, etas, s_k = _rand_bio_inputs(2, 2, 128, 8, 8, seed=4)
        o1 = a8.dual_trace_chunk_commit(q[:, :, :64], k[:, :, :64], v[:, :, :64], eta[:, :, :64],
                                        etas[:, :, :64], p8.LAM_F, p8.LAM_S, s_k[:, :, :64],
                                        chunk=a8.ASYNC_C)
        o2 = a8.dual_trace_chunk_commit(q[:, :, 64:], k[:, :, 64:], v[:, :, 64:], eta[:, :, 64:],
                                        etas[:, :, 64:], p8.LAM_F, p8.LAM_S, s_k[:, :, 64:],
                                        state_f=(o1[2], o1[3]), state_s=(o1[4], o1[5]),
                                        chunk=a8.ASYNC_C)
        r1 = a8.dual_trace_chunk_commit_sequential(q[:, :, :64], k[:, :, :64], v[:, :, :64],
                                                   eta[:, :, :64], etas[:, :, :64], p8.LAM_F, p8.LAM_S,
                                                   s_k[:, :, :64], chunk=a8.ASYNC_C)
        r2 = a8.dual_trace_chunk_commit_sequential(q[:, :, 64:], k[:, :, 64:], v[:, :, 64:],
                                                   eta[:, :, 64:], etas[:, :, 64:], p8.LAM_F, p8.LAM_S,
                                                   s_k[:, :, 64:], state_f=(r1[2], r1[3]),
                                                   state_s=(r1[4], r1[5]), chunk=a8.ASYNC_C)
        for nm, a_, b_ in (("yf1", o1[0], r1[0]), ("yf2", o2[0], r2[0]),
                           ("ys1", o1[1], r1[1]), ("ys2", o2[1], r2[1]),
                           ("Sf", o2[2], r2[2]), ("Ss", o2[4], r2[4])):
            self.assertLess(float((a_.double() - b_.double()).abs().max()), 1e-5, nm)

    def test_chunk_commit_boundary_state_equals_sync_and_reads_differ(self):
        q, k, v, eta, etas, s_k = _rand_bio_inputs(2, 4, 256, 32, 32, seed=5)
        yf, ys, Sf, nf, Ss, ns = p8.dual_trace_read(q, k, v, eta, etas, p8.LAM_F, p8.LAM_S, s_k)
        ayf, ays, aSf, anf, aSs, ans = a8.dual_trace_chunk_commit(q, k, v, eta, etas,
                                                                 p8.LAM_F, p8.LAM_S, s_k, chunk=64)
        # boundary states (end of the 256 chunk) agree to float32 rounding only (different summation order)
        self.assertLess(float((aSf.double() - Sf.double()).abs().max()), 1e-5)
        self.assertLess(float((aSs.double() - Ss.double()).abs().max()), 1e-5)
        self.assertLess(float((anf.double() - nf.double()).abs().max() / nf.abs().max()), 1e-5)
        self.assertLess(float((ans.double() - ns.double()).abs().max() / ns.abs().max()), 1e-5)
        # reads are delayed/stale inside a sub-chunk: first sub-chunk is silent, later ones differ
        self.assertEqual(float(ayf[:, :, :64].abs().max()), 0.0)
        self.assertGreater(float((ayf - yf).abs().max()), 1e-4)
        self.assertGreater(float((ays - ys).abs().max()), 1e-4)
        # first token of each sub-chunk reads the state as of the previous boundary
        k2 = 128
        y2 = a8.dual_trace_chunk_commit(q[:, :, :k2], k[:, :, :k2], v[:, :, :k2], eta[:, :, :k2],
                                        etas[:, :, :k2], p8.LAM_F, p8.LAM_S, s_k[:, :, :k2], chunk=64)
        yfs, yss, Sfs, nfs, _, _ = p8.dual_trace_read(
            q[:, :, :k2], k[:, :, :k2], v[:, :, :k2], eta[:, :, :k2], etas[:, :, :k2], p8.LAM_F, p8.LAM_S,
            s_k[:, :, :k2])
        # token 64 read uses the state committed through token 63 (== sync state at token 63)
        _, _, S64f, n64f, _, _ = a8.dual_trace_chunk_commit(
            q[:, :, :64], k[:, :, :64], v[:, :, :64], eta[:, :, :64], etas[:, :, :64],
            p8.LAM_F, p8.LAM_S, s_k[:, :, :64], chunk=64)
        expect = 0.5 * torch.einsum("bhk,bhok->bho", q[:, :, 64], S64f) / (n64f[:, :, None] + p8.NORM_EPS)
        self.assertLess(float((y2[0][:, :, 64] - expect).abs().max()), 1e-6)

    def test_chunk_commit_gradients_match_sequential(self):
        torch.manual_seed(4)
        B, H, T, DK, DV = 1, 2, 12, 4, 3
        qs = torch.randn(B, H, T, DK)
        ks = torch.randn(B, H, T, DK)
        vs = torch.randn(B, H, T, DV)
        wf = torch.rand(B, H, T)
        ws = torch.rand(B, H, T)
        sk = torch.rand(B, H, T) + 0.5
        for name, fns in (
            ("sync", (lambda z: p8.dual_trace_read(z[0], z[1], z[2], z[3], z[4], 0.9, 0.99, z[5]),
                      lambda z: a8.dual_trace_read_sequential(z[0], z[1], z[2], z[3], z[4], 0.9, 0.99, z[5]))),
            ("chunk", (lambda z: a8.dual_trace_chunk_commit(z[0], z[1], z[2], z[3], z[4], 0.9, 0.99, z[5], chunk=4),
                       lambda z: a8.dual_trace_chunk_commit_sequential(z[0], z[1], z[2], z[3], z[4], 0.9, 0.99, z[5],
                                                                       chunk=4)))):
            grads = []
            for fn in fns:
                z = [t.clone().requires_grad_(True) for t in (qs, ks, vs, wf, ws, sk)]
                out = fn(z)
                loss = sum(o.pow(2).mean() for o in out)
                loss.backward()
                grads.append([t.grad.clone() for t in z])
            md = max(float((a - b).abs().max()) for a, b in zip(*grads))
            self.assertLess(md, 1e-4, name)

    def test_linear_memory_parallel_matches_sequential_p2(self):
        torch.manual_seed(3)
        q2 = torch.nn.functional.normalize(torch.randn(2, 4, 256, 64), dim=-1, eps=1e-6)
        k2 = torch.nn.functional.normalize(torch.randn(2, 4, 256, 64), dim=-1, eps=1e-6)
        v2 = torch.randn(2, 4, 256, 64)
        lam_h = torch.sigmoid(torch.tensor([0.5, -0.2, 0.9, 0.1]))
        beta = torch.full((2, 4, 256), 0.6)
        s_k2 = torch.ones(2, 4, 256)
        y2, S2, n2, _ = p8.linear_memory(q2, k2, v2, beta, lam_h, s_k2, w_norm=torch.ones_like(beta))
        y2r, S2r, n2r = a8.linear_memory_sequential(q2, k2, v2, beta, lam_h, s_k2,
                                                    w_norm=torch.ones_like(beta))
        self.assertLess(float((y2.double() - y2r).abs().max()), 1e-5)
        self.assertLess(float((S2.double() - S2r).abs().max()), 1e-5)
        self.assertLess(float((n2.double() - n2r).abs().max()), 1e-5)


def sk_par(z):
    return z[5]


class TestAsyncBehavior(unittest.TestCase):
    def test_stats_lag_and_no_stats_flag(self):
        torch.manual_seed(1)
        layer = p8.FastWeightLayer(32, n_heads=2, dk=8, dv=8, mode="bio", kwta=4, o_init_std=0.05)
        x = torch.randn(1, 256, 32)
        with torch.no_grad():
            _, _, st = a8.plastic_forward(layer, x, None, None, mode="chunk_commit", chunk=64)
            self.assertEqual(st["commit_delay_tokens"], 64.0)
            self.assertAlmostEqual(st["read_staleness_mean"], 32.5, places=4)
            self.assertEqual(st["read_staleness_max"], 64.0)
            for k in ("gate_mean", "gate_std", "gate_slow_mean", "tag_mean", "sf_norm", "ss_norm",
                      "nf_mean", "ns_mean", "snorm", "v_mean", "out_rms"):
                self.assertIn(k, st)
            _, _, st100 = a8.plastic_forward(layer, x[:, :100], None, None, mode="chunk_commit", chunk=64)
            expect = (64 * 32.5 + 36 * 18.5) / 100
            self.assertAlmostEqual(st100["read_staleness_mean"], expect, places=4)
            self.assertAlmostEqual(st100["read_staleness_max"], 64.0, places=4)
            _, _, st_none = a8.plastic_forward(layer, x, None, {"no_stats": True}, mode="chunk_commit")
            self.assertEqual(st_none, {})
            _, _, st_sync = a8.plastic_forward(layer, x, None, None, mode="sync")
            self.assertNotIn("commit_delay_tokens", st_sync)

    def test_chunk_larger_than_sequence_is_silent_but_commits(self):
        torch.manual_seed(2)
        layer = p8.FastWeightLayer(32, n_heads=2, dk=8, dv=8, mode="bio", kwta=4, o_init_std=0.05)
        x = torch.randn(1, 32, 32)
        with torch.no_grad():
            y_a, st_a, _ = a8.plastic_forward(layer, x, None, None, mode="chunk_commit", chunk=64)
            y_s, st_s, _ = a8.plastic_forward(layer, x, None, None, mode="sync")
        # T < C with zero start state: nothing has committed yet, so the plastic residual is silent
        self.assertEqual(float((y_a - x).abs().max()), 0.0)
        self.assertGreater(float((y_s - x).abs().max()), 1e-4)
        # ...but the end state equals the sync end state (commit at the final boundary)
        for k in ("sf", "nf", "ss", "ns"):
            self.assertLess(float((st_a[k] - st_s[k]).abs().max()), 1e-5, k)

    def test_state_bytes_and_meta(self):
        p8.seed_all(p8.SEED)
        m, cfg = a8.build_model("p1_async", tiny=True, seed=p8.SEED)
        m.eval()
        with torch.no_grad():
            _, _, st, _ = m.forward_chunk(torch.zeros(2, 64, dtype=torch.long), flags={"no_stats": True})
        n_layers = len(m.plastic)
        H, dk, dv = cfg["plastic_heads"], cfg["plastic_dk"], cfg["plastic_dv"]
        per_layer = (2 * 2 * H * dv * dk * 4) + (2 * 2 * H * 4) + (2 * H * 4)
        self.assertEqual(a8.state_bytes(st), n_layers * per_layer)
        devs, dts = a8.state_device_dtype(st)
        self.assertEqual(devs, ["cpu"])
        self.assertEqual(dts, ["torch.float32"])

    def test_train_step_async_sync_matches_parent_and_async_runs(self):
        torch.manual_seed(4)
        mm = np.random.default_rng(0).integers(0, 500, size=8192, dtype=np.uint16)
        n_ep = 8
        kind = np.zeros(n_ep, dtype=np.int8)
        off = np.zeros(n_ep, dtype=np.int32)
        q = np.zeros(n_ep, dtype=np.int16)
        p = np.zeros(n_ep, dtype=np.int16)
        L = np.ones(n_ep, dtype=np.int8)
        gold = np.zeros((n_ep, 3), dtype=np.int16)
        for i in range(n_ep):
            q[i] = 900
            gold[i, 0] = int(mm[900]); p[i] = 400
            mm[400] = mm[900]
        eps = {"kind": kind, "off": off, "q": q, "p": p, "L": L, "gold": gold}
        win = {"steps_data": [[[0, 1]] * 10 for _ in range(2)]}
        dev = torch.device("cpu")
        # p1_sync: loss/info equal to parent p8.train_step_loss on the same weights/data
        p8.seed_all(p8.SEED)
        m_par, _ = p8.build_model("p1", tiny=True, seed=p8.SEED)
        m_sync, _ = a8.build_model("p1_sync", tiny=True, seed=p8.SEED)
        m_async, cfg_a = a8.build_model("p1_async", tiny=True, seed=p8.SEED)
        loss_par, info_par = p8.train_step_loss(m_par, mm, win["steps_data"][0], eps, 0, dev)
        loss_sync, info_sync = a8.train_step_loss_async(m_sync, mm, win["steps_data"][0], eps, 0, dev,
                                                        collect_stats=True)
        self.assertEqual(float(loss_par), float(loss_sync))
        self.assertEqual(info_par["loss"], info_sync["loss"])
        self.assertEqual(info_par["ce_ntp"], info_sync["ce_ntp"])
        self.assertEqual(info_par["stats"], info_sync["stats"])
        loss_a, info_a = a8.train_step_loss_async(m_async, mm, win["steps_data"][0], eps, 0, dev,
                                                  collect_stats=True)
        self.assertTrue(math.isfinite(float(loss_a)))
        self.assertNotAlmostEqual(float(loss_a), float(loss_sync), places=5)
        self.assertIn("L1.read_staleness_mean", info_a["stats"])
        self.assertIn("L1.gate_mean", info_a["stats"])
        self.assertIn("L1.sf_norm", info_a["stats"])
        self.assertAlmostEqual(info_a["stats"]["L1.commit_delay_tokens"], 64.0)
        # gradients reach the gate parameters for the async arm
        loss_a.backward()
        for name, prm in m_async.named_parameters():
            if "gate_" in name:
                self.assertIsNotNone(prm.grad, name)
                self.assertGreater(float(prm.grad.abs().max()), 0.0, name)
        # stats-free step returns empty stats
        _, info_off = a8.train_step_loss_async(m_async, mm, win["steps_data"][0], eps, 0, dev,
                                               collect_stats=False)
        self.assertEqual(info_off["stats"], {})
        self.assertEqual(info_off["loss"], info_a["loss"])

    def test_tiny_sanity_both_arms(self):
        with tempfile.TemporaryDirectory() as td:
            old = a8.ASYNC_ART
            a8.ASYNC_ART = Path(td)
            try:
                out = a8.sanity_cmd(SimpleNamespace(steps=12, device="cpu"))
            finally:
                a8.ASYNC_ART = old
        for arm in a8.ASYNC_ARMS:
            self.assertTrue(out[arm]["decreased"], arm)
            self.assertLess(out[arm]["loss_end"], out[arm]["loss_start"])
            self.assertGreater(len(out[arm]["gate_grads_step0"]), 0)
            for k, g in out[arm]["gate_grads_step0"].items():
                self.assertGreater(g, 0.0, f"{arm}:{k}")
        self.assertIn("read_staleness_mean", out["p1_async"]["final_stats"]["0"])
        self.assertNotIn("read_staleness_mean", out["p1_sync"]["final_stats"]["0"])

    def test_eval_scorer_async_streaming_differs_from_sync(self):
        p8.seed_all(p8.SEED)
        m_s, _ = a8.build_model("p1_sync", tiny=True, seed=p8.SEED)
        p8.seed_all(p8.SEED)
        m_a, _ = a8.build_model("p1_async", tiny=True, seed=p8.SEED)
        m_s.eval(); m_a.eval()
        ids = [int(x) for x in np.random.default_rng(0).integers(0, 200, size=600)]
        pos = [300, 599]
        s_s = p8.StreamScorer(m_s, torch.device("cpu"), use_amp=False)
        s_a = p8.StreamScorer(m_a, torch.device("cpu"), use_amp=False)
        la = s_s.logprobs_at(ids, pos)
        lb = s_a.logprobs_at(ids, pos)
        for p, x, y in zip(pos, la, lb):
            self.assertEqual(x.shape, (p8.VOCAB,))
            self.assertGreater(float(np.abs(x - y).max()), 0.0, f"pos {p} identical sync vs async")
        # stateoff plug works on the async model too
        s_off = p8.StreamScorer(m_a, torch.device("cpu"), plug="stateoff", use_amp=False)
        lc = s_off.logprobs_at(ids, pos)
        self.assertGreater(float(np.abs(lb[1] - lc[1]).max()), 0.0)
        r = s_a.score_span([1, 2, 3, 4], [5, 6])
        self.assertEqual(r["n_tokens"], 2)


class TestSummarizeAsync(unittest.TestCase):
    def _mk_eval(self, rows_by_fam, arm, plug=None, cfg=None):
        fams = {}
        for fam in p8.FAMILIES:
            rows = rows_by_fam[fam]
            if fam != "lm_block":
                corr = sum(r["correct"] for r in rows)
                summ = {"n": len(rows), "correct": int(corr), "acc": corr / len(rows),
                        "first_token_top1": int(corr),
                        "mean_nll_per_token": float(np.mean([r["nll_per_token"] for r in rows]))}
            else:
                summ = {"n_blocks": len(rows), "n_tokens": 64 * len(rows), "bpb": rows[0]["bpb"],
                        "mean_nll_per_token": rows[0]["nll_per_token"], "top1": 0.3}
            fams[fam] = {"rows": rows, "summary": summ}
        return {"arm": arm, "plug": plug, "config": cfg or {"arm": arm}, "params": 14658832,
                "added_params": 787984, "checkpoint_sha256": "x", "train_step": 100, "families": fams}

    def test_summarize_synthetic_superior_and_null(self):
        n_books, n_items = 8, 12
        rng = np.random.default_rng(11)

        def mk_fam(nll=4.0, corr_fn=None):
            rows = []
            for bi in range(n_books):
                for i in range(n_items):
                    id_ = f"pg{bi}:{i:02d}"
                    corr = int(corr_fn(bi, i) if corr_fn else rng.random() < 0.5)
                    rows.append({"id": id_, "book": f"pg{bi}", "correct": corr,
                                 "nll_per_token": float(nll + 0.1 * (1 - corr))})
            return rows

        def lm_block(nll=3.0):
            return [{"id": f"pg{bi}", "book": f"pg{bi}", "n_tokens": 64, "nll": nll * 64,
                     "nll_per_token": nll, "bpb": nll / math.log(2) / 3.705, "top1": 0.3}
                    for bi in range(n_books)]

        base = {fam: mk_fam() for fam in ("cloze_open", "cloze_mc", "recall_far", "recall_near")}
        base["lm_block"] = lm_block()
        # async better on recall_far (same task ids; flip ~40% of sync's misses to hits)
        rng2 = np.random.default_rng(5)
        async_rows = {f: [dict(r) for r in rows] for f, rows in base.items()}
        for r in async_rows["recall_far"]:
            if r["correct"] == 0 and rng2.random() < 0.45:
                r["correct"] = 1
        async_rows["recall_far"] = async_rows["recall_far"]  # same ids/books as sync
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            evdir = tdp / "async_evals"; evdir.mkdir()
            p0dir = tdp / "p0_evals"; p0dir.mkdir()
            (evdir / "eval_p1_sync.json").write_text(json.dumps(
                self._mk_eval(base, "p1_sync", cfg={"plastic_async": "sync"})), encoding="utf-8")
            (evdir / "eval_p1_async.json").write_text(json.dumps(
                self._mk_eval(async_rows, "p1_async", cfg={"plastic_async": "chunk_commit"})), encoding="utf-8")
            (p0dir / "eval_p0.json").write_text(json.dumps(
                self._mk_eval(base, "p0", cfg={"plastic_kind": "none"})), encoding="utf-8")
            old = (a8.ASYNC_EVALS, a8.ASYNC_OUT_JSON, a8.ASYNC_OUT_MD, p8.EVALS, a8.ASYNC_VAL)
            a8.ASYNC_EVALS, a8.ASYNC_OUT_JSON, a8.ASYNC_OUT_MD = evdir, tdp / "res.json", tdp / "res.md"
            p8.EVALS = p0dir
            a8.ASYNC_VAL = tdp / "val"
            try:
                res = a8.summarize_cmd()
                self.assertEqual(res["bars"]["verdict"], "ASYNC_JUSTIFIED_SUPERIOR")
                self.assertTrue(res["bars"]["async_vs_sync_cleared_superiority"])
                self.assertTrue(res["bars"]["async_no_harm_vs_sync"])
                self.assertEqual(res["primary_recall_far"]["holm_m"], 2)
                self.assertTrue((tdp / "res.json").exists() and (tdp / "res.md").exists())
                # now a null case: async equal to sync everywhere, sync > sync identical
                (evdir / "eval_p1_async.json").write_text(json.dumps(
                    self._mk_eval(base, "p1_async", cfg={"plastic_async": "chunk_commit"})),
                    encoding="utf-8")
                res2 = a8.summarize_cmd()
                self.assertEqual(res2["bars"]["verdict"], "ASYNC_JUSTIFIED_NONINFERIOR")
                # and a harmful case: async much worse on recall_far -> honest negative
                worse = {f: [dict(r) for r in rows] for f, rows in base.items()}
                for r in worse["recall_far"]:
                    if r["correct"] == 1:
                        r["correct"] = 0
                (evdir / "eval_p1_async.json").write_text(json.dumps(
                    self._mk_eval(worse, "p1_async", cfg={"plastic_async": "chunk_commit"})),
                    encoding="utf-8")
                res3 = a8.summarize_cmd()
                self.assertEqual(res3["bars"]["verdict"], "ASYNC_NULL_OR_WORSE")
                self.assertFalse(res3["bars"]["async_justified"])
            finally:
                (a8.ASYNC_EVALS, a8.ASYNC_OUT_JSON, a8.ASYNC_OUT_MD, p8.EVALS, a8.ASYNC_VAL) = old


class TestAuditHelpers(unittest.TestCase):
    def test_profiler_counts_host_syncs_in_forward(self):
        p8.seed_all(p8.SEED)
        m, _ = a8.build_model("p1_async", tiny=True, seed=p8.SEED)
        m.eval()
        ids = torch.randint(0, 100, (2, 64))
        prof = aud.HostSyncProfiler(torch.device("cpu"))
        with torch.no_grad():
            with prof:
                m.forward_chunk(ids, flags={"no_stats": True})
                snap_off = prof.snapshot()
            with prof:
                m.forward_chunk(ids)
                snap_on = prof.snapshot()
        self.assertEqual(snap_off["host_sync_total"], 0)
        self.assertEqual(snap_off["to_cpu"], 0)
        # 13 float() conversions per bio layer per chunk when stats are collected
        self.assertEqual(snap_on["__float__"], 13 * len(m.plastic))

    def test_tensor_dispatch_monitor(self):
        p8.seed_all(p8.SEED)
        m, _ = a8.build_model("p1_async", tiny=True, seed=p8.SEED)
        m.eval()
        ids = torch.randint(0, 100, (2, 32))
        mon = aud.TensorDispatchMonitor()
        with torch.no_grad(), mon:
            logits, _, state, _ = m.forward_chunk(ids, flags={"no_stats": True})
        s = mon.summary(2 * 32 * p8.VOCAB)
        self.assertGreater(s["n_tensors"], 50)
        self.assertEqual(s["float64_tensors"], 0)
        self.assertEqual(s["tensors_larger_than_logits"], 0)
        self.assertEqual(s["vocab_x_vocab_tensors"], 0)
        self.assertEqual(s["device_types"], {"cpu": s["n_tensors"]})

    def test_prefetcher_requires_cuda(self):
        with self.assertRaises(ValueError):
            a8.PinnedBatchPrefetcher(torch.device("cpu"))

    def test_config_mirror_matches_constants(self):
        p = ROOT / "configs" / "plastic_8k_async.json"
        if not p.exists():
            self.skipTest("configs/plastic_8k_async.json not built yet")
        cfg = json.loads(p.read_text(encoding="utf-8"))
        self.assertEqual(cfg["async"]["chunk"], a8.ASYNC_C)
        self.assertEqual(cfg["async"]["arms"], list(a8.ASYNC_ARMS))
        self.assertEqual(cfg["async"]["primary_comparisons"], [list(x) for x in a8.ASYNC_PRIMARY_COMPARISONS])
        self.assertEqual(cfg["async"]["margins"]["top1_pp"], a8.ASYNC_MARGIN_TOP1_PP)
        self.assertEqual(cfg["async"]["margins"]["nll_per_token"], a8.ASYNC_MARGIN_NLL)
        self.assertEqual(cfg["dose"]["steps"], p8.STEPS)
        self.assertEqual(cfg["dose"]["tokens_total"], p8.TOKENS_TOTAL)
        self.assertEqual(cfg["dev_ruler"]["tasks_sha256"], json.loads(
            p8.DEV_META.read_text(encoding="utf-8"))["tasks_sha256"])


if __name__ == "__main__":
    unittest.main()
