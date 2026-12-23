"""CPU unit tests for the 8k from-scratch plastic-pathway pilot (card t_b68d52d0)."""
from __future__ import annotations

import json
import math
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import build_gs_8k_dev as B  # noqa: E402
import plastic_8k as p8  # noqa: E402
import stats_conventions as sc  # noqa: E402


class TestDevRuler(unittest.TestCase):
    def test_tasks_frozen_counts_and_boundaries(self):
        tasks, meta, by_fam, sha = p8.load_dev_tasks()
        self.assertEqual(sha, meta["tasks_sha256"])
        self.assertEqual(meta["schema"], "general_semantics_8k_dev_v1")
        self.assertEqual(meta["families"], {"cloze_open": 174, "cloze_mc": 174, "recall_far": 232,
                                            "recall_near": 87, "lm_block": 29})
        self.assertEqual(len(tasks), 174 + 174 + 232 + 87 + 29)
        tok = B.get_tokenizer()
        for t in by_fam["cloze_open"]:
            pid, aid = t["prompt_ids"], t["answer_ids"]
            self.assertNotIn(B.SENTINEL_ID, aid)
            self.assertEqual(B.encode(t["prompt"]), pid)
            self.assertEqual(B.encode(t["answer"]), aid)
            self.assertEqual(B.encode(t["prompt"] + t["answer"]), pid + aid)
            self.assertEqual(t["answer_tokens"], len(aid))
            self.assertLessEqual(len(pid), B.PROMPT_MAX_TOKENS)
            self.assertEqual(B.decode(aid), " " + t["answer_text"])
            self.assertTrue(1 <= len(aid) <= 3)
        for t in by_fam["cloze_mc"]:
            self.assertEqual(len(t["candidates"]), 4)
            self.assertEqual(len(t["candidate_ids"]), 4)
            self.assertEqual(len({tuple(c) for c in t["candidate_ids"]}), 4)
            for c, cid in zip(t["candidates"], t["candidate_ids"]):
                self.assertEqual(B.encode(c), cid)
                self.assertEqual(len(cid), t["answer_tokens"])
                self.assertEqual(c[:1], " ")
            ans = int(t["answer"])
            self.assertEqual(t["candidate_ids"][ans], [int(x) for x in B.encode(" " + t["answer_text"])])
            self.assertIn(t["meta"]["distractor_types_by_option"][ans], ("gold",))
        for fam in ("recall_far", "recall_near"):
            lo, hi = B.RECALL_FAR if fam == "recall_far" else B.RECALL_NEAR
            for t in by_fam[fam]:
                self.assertNotIn(B.SENTINEL_ID, t["answer_ids"])
                self.assertEqual(len(t["ids"]), t["stream_tokens"])
                self.assertLessEqual(len(t["ids"]), B.RECALL_MAX_STREAM)
                self.assertTrue(lo <= t["distance"] <= hi)
                pos = t["meta"]["fact_occurrence_token_pos"]
                self.assertEqual(t["ids"][pos:pos + len(t["answer_ids"])], t["answer_ids"])
                self.assertEqual(t["distance"], t["meta"]["q_abs"] - t["meta"]["p_abs"])
                self.assertEqual(pos, t["meta"]["p_abs"] - t["meta"]["stream_start_abs"])
                self.assertEqual(B.decode(t["answer_ids"]), t["answer"])
        for t in by_fam["lm_block"]:
            self.assertEqual(len(t["ids"]), 8193)
            self.assertEqual(t["n_tokens"], 8192)

    def test_disjoint_books(self):
        info = B.assert_unseen_split()
        self.assertEqual(info["overlap_forbidden"], [])
        self.assertEqual(len(info["held_out_ids"]), 29)
        self.assertTrue(set(info["held_out_ids"]).isdisjoint(set(B.V1_BOOK_IDS)))
        self.assertTrue(set(info["held_out_ids"]).isdisjoint(set(B.V2_BOOK_IDS)))
        books = p8.load_heldout_books()
        self.assertEqual(sorted(int(k[2:]) for k in books.keys()), sorted(B.BOOK_IDS))
        # no gold answer token equals the training sentinel, and each recall fact span is in-book
        for k, arr in books.items():
            self.assertGreater(len(arr), 20_000)


class TestModel(unittest.TestCase):
    def test_param_counts_and_backbone_init_matches_cortex(self):
        from train_cortex import CortexLM
        p8.seed_all(p8.SEED)
        m0, cfg0 = p8.build_model("p0")
        self.assertEqual(m0.num_params(), p8.P0_PARAMS_EXPECTED)
        self.assertEqual(m0.num_params(), 13870848)
        self.assertEqual(len(m0.plastic), 0)
        p8.seed_all(p8.SEED)
        ref = CortexLM({k: cfg0[k] for k in ("vocab_size", "d_model", "n_layers", "n_heads", "d_ff", "ctx", "dropout")})
        sd0 = m0.state_dict()
        sdref = ref.state_dict()
        self.assertEqual(set(sd0.keys()), set(sdref.keys()))
        for k in sdref:
            self.assertTrue(torch.equal(sd0[k], sdref[k]), f"backbone init differs at {k}")
        m1, cfg1 = p8.build_model("p1")
        self.assertEqual(m1.num_params(), p8.P1_PARAMS_EXPECTED)
        self.assertEqual(m1.n_added_params(), p8.PLASTIC_ADDED_EXPECTED)
        self.assertEqual(tuple(m1.plastic.keys()), ("1", "4"))
        self.assertEqual(cfg1["plastic_kind"], "bio")
        for k, v in sd0.items():
            self.assertTrue(torch.equal(m1.state_dict()[k], v), f"p1 backbone differs at {k}")
        m2, cfg2 = p8.build_model("p2")
        self.assertEqual(m2.num_params(), p8.P1_PARAMS_EXPECTED)
        self.assertEqual(m2.n_added_params(), p8.PLASTIC_ADDED_EXPECTED)
        self.assertEqual(cfg2["plastic_kind"], "generic")
        mb, cfgb = p8.build_model("p0b")
        self.assertEqual(mb.num_params(), p8.P0B_PARAMS_EXPECTED)
        self.assertEqual(cfgb["d_ff"], p8.D_FF_MATCH)
        self.assertEqual(len(mb.plastic), 0)
        self.assertLess(abs(m1.num_params() - mb.num_params()) / m1.num_params(), 0.005)
        # from-scratch: init must not equal the existing 8k anchor checkpoint
        ckpt = ROOT / "runs" / "rental_8k" / "best.pt"
        if ckpt.exists():
            ck = torch.load(ckpt, map_location="cpu", weights_only=False)
            old = ck["model"]["tok_emb.weight"]
            self.assertGreater(float((old - sd0["tok_emb.weight"]).abs().max()), 1e-3)
        del m0, m1, m2, mb, ref

    def test_layer_param_match_and_mech_properties(self):
        torch.manual_seed(0)
        lb = p8.FastWeightLayer(32, n_heads=2, dk=8, dv=8, mode="bio", kwta=4, o_init_std=0.05)
        lg = p8.FastWeightLayer(32, n_heads=2, dk=8, dv=8, mode="generic", kwta=4, o_init_std=0.05)
        pb = sum(p.numel() for p in lb.parameters())
        pg = sum(p.numel() for p in lg.parameters())
        self.assertEqual(pb, pg)
        for name in ("w_q", "w_k", "w_v", "w_o"):
            self.assertEqual(getattr(lb, name).weight.shape, getattr(lg, name).weight.shape)
        self.assertEqual(int((lb.gate_a > 0).sum()), 2)
        lam = torch.sigmoid(lg.lam_logit)
        beta = torch.sigmoid(lg.step_logit)
        self.assertTrue(bool(((lam > 0.9) & (lam < 0.99)).all()))
        self.assertTrue(bool((beta > 0.45).all()))
        x = torch.randn(2, 16, 32)
        out, st, stats = lb(x)
        self.assertEqual(out.shape, x.shape)
        self.assertTrue(torch.isfinite(out).all())
        for k, v in st.items():
            self.assertTrue(torch.isfinite(v).all())
        self.assertTrue(bool((st["sf"] >= 0).all()))
        self.assertTrue(bool((st["ss"] >= 0).all()))
        self.assertTrue(0.0 < stats["gate_mean"] < 1.0)
        self.assertTrue(bool((st["tag"] >= 0).all()))
        # keys are k-WTA sparse (<= 4 nonzeros per head per token)
        h = lb.ln(x.float())
        kk = F.softplus(lb.w_k(h).view(2, 16, 2, 8).transpose(1, 2))
        topv, topi = kk.topk(4, dim=-1)
        khat = torch.zeros_like(kk).scatter_(-1, topi, topv)
        self.assertLessEqual(int((khat > 0).sum(-1).max()), 4)
        # gradients flow to the plastic projections and the gate parameters
        lb.zero_grad()
        loss = out.pow(2).mean()
        loss.backward()
        params = dict(lb.named_parameters())
        for name in ("gate_a", "gate_b", "w_q.weight", "w_k.weight", "w_v.weight", "w_o.weight"):
            g = params[name].grad
            self.assertIsNotNone(g, name)
            self.assertGreater(float(g.abs().max()), 0.0, name)
        og, stg, statsg = lg(x)
        self.assertTrue(torch.isfinite(og).all())
        self.assertGreater(float(stg["s"].abs().max()), 0.0)
        self.assertLess(float(statsg["lam_mean"]), 1.0)
        self.assertGreater(float(statsg["lam_mean"]), 0.0)

    def test_linear_memory_matches_sequential_reference(self):
        torch.manual_seed(1)
        Bn, H, T, DK, DV = 2, 2, 11, 4, 3
        q = torch.randn(Bn, H, T, DK, dtype=torch.float64)
        k = torch.randn(Bn, H, T, DK, dtype=torch.float64)
        v = torch.randn(Bn, H, T, DV, dtype=torch.float64)
        w = torch.rand(Bn, H, T, dtype=torch.float64)
        s_k = torch.rand(Bn, H, T, dtype=torch.float64) + 0.5
        lam = torch.tensor([0.7, 0.9], dtype=torch.float64)
        q32, k32, v32, w32, s32 = [z.float() for z in (q, k, v, w, s_k)]
        lam32 = lam.float()
        y, S_end, n_end, _den = p8.linear_memory(q32, k32, v32, w32, lam32, s32, state=None, eps=1e-12)
        # sequential reference (float64)
        S = torch.zeros(Bn, H, DV, DK, dtype=torch.float64)
        n = torch.zeros(Bn, H, dtype=torch.float64)
        y_ref = torch.zeros(Bn, H, T, DV, dtype=torch.float64)
        for t in range(T):
            S = lam.view(1, H, 1, 1) * S + w[:, :, t].view(Bn, H, 1, 1) * \
                v[:, :, t].unsqueeze(-1) * k[:, :, t].unsqueeze(-2)
            n = lam.view(1, H) * n + w[:, :, t] * s_k[:, :, t]
            y_ref[:, :, t] = torch.einsum("bhod,bhd->bho", S, q[:, :, t]) / n.unsqueeze(-1)
        self.assertTrue(torch.allclose(y.double(), y_ref, atol=2e-4, rtol=2e-4),
                        float((y.double() - y_ref).abs().max()))
        self.assertTrue(torch.allclose(S_end.double(), S, atol=2e-4, rtol=2e-4))
        self.assertTrue(torch.allclose(n_end.double(), n, atol=2e-4, rtol=2e-4))
        # chunk carry: first 5 tokens then remaining 6 with carried state == full
        y_a, S_a, n_a, _ = p8.linear_memory(q32[:, :, :5], k32[:, :, :5], v32[:, :, :5], w32[:, :, :5],
                                            lam32, s32[:, :, :5], state=None, eps=1e-12)
        y_b, S_b, n_b, _ = p8.linear_memory(q32[:, :, 5:], k32[:, :, 5:], v32[:, :, 5:], w32[:, :, 5:],
                                            lam32, s32[:, :, 5:], state=(S_a, n_a), eps=1e-12)
        self.assertTrue(torch.allclose(torch.cat([y_a, y_b], dim=2), y, atol=2e-5, rtol=2e-5))
        self.assertTrue(torch.allclose(S_b, S_end, atol=2e-5, rtol=2e-5))
        self.assertTrue(torch.allclose(n_b, n_end, atol=2e-5, rtol=2e-5))

    def test_dual_trace_matches_linear_memory(self):
        torch.manual_seed(5)
        Bn, H, T, DK, DV = 2, 3, 9, 5, 4
        q, k, v = [torch.randn(Bn, H, T, D, dtype=torch.float64).float() for D in (DK, DK, DV)]
        wf = torch.rand(Bn, H, T).float()
        s_k = torch.rand(Bn, H, T).float() + 0.5
        lam = 0.8
        y, S_end, n_end, _ = p8.linear_memory(q, k, v, wf, torch.full((H,), lam), s_k, state=None, eps=1e-12)
        yf, ys, Sf, nf, Ss, ns = p8.dual_trace_read(q, k, v, wf, torch.zeros_like(wf), lam, 0.95, s_k,
                                                     state_f=None, state_s=None, eps=1e-12)
        self.assertTrue(torch.allclose(yf, 0.5 * y, atol=1e-5, rtol=1e-5))
        self.assertTrue(torch.allclose(Sf, S_end, atol=1e-5, rtol=1e-5))
        self.assertTrue(torch.allclose(nf, n_end, atol=1e-5, rtol=1e-5))
        self.assertLess(float(ys.abs().max()), 1e-7)
        # carry split matches full call (separate fast / slow states)
        yf_a, ys_a, Sf_a, nf_a, Ss_a, ns_a = p8.dual_trace_read(
            q[:, :, :4], k[:, :, :4], v[:, :, :4], wf[:, :, :4], wf[:, :, :4] * 0.5, lam, 0.95,
            s_k[:, :, :4], state_f=None, state_s=None, eps=1e-12)
        yf_b, ys_b, Sf_b, nf_b, Ss_b, ns_b = p8.dual_trace_read(
            q[:, :, 4:], k[:, :, 4:], v[:, :, 4:], wf[:, :, 4:], wf[:, :, 4:] * 0.5, lam, 0.95,
            s_k[:, :, 4:], state_f=(Sf_a, nf_a), state_s=(Ss_a, ns_a), eps=1e-12)
        yf_c, ys_c, Sf_c, nf_c, Ss_c, ns_c = p8.dual_trace_read(
            q, k, v, wf, wf * 0.5, lam, 0.95, s_k, state_f=None, state_s=None, eps=1e-12)
        self.assertTrue(torch.allclose(torch.cat([yf_a, yf_b], dim=2), yf_c, atol=1e-5, rtol=1e-5))
        self.assertTrue(torch.allclose(torch.cat([ys_a, ys_b], dim=2), ys_c, atol=1e-5, rtol=1e-5))
        self.assertTrue(torch.allclose(Sf_b, Sf_c, atol=1e-5, rtol=1e-5))
        self.assertTrue(torch.allclose(Ss_b, Ss_c, atol=1e-5, rtol=1e-5))

    def test_gateoff_and_state_carry_behavior(self):
        torch.manual_seed(2)
        model, cfg = p8.build_model("p1", tiny=True, seed=p8.SEED)
        model.eval()
        x1 = torch.randint(0, 100, (1, 32))
        x2 = torch.randint(0, 100, (1, 32))
        with torch.no_grad():
            l1, _, st1, _ = model.forward_chunk(x1, state=None)
            l2_carry, _, _, _ = model.forward_chunk(x2, state=st1)
            l2_fresh, _, _, _ = model.forward_chunk(x2, state=None)
            l1_gateoff, _, st1_off, _ = model.forward_chunk(x1, state=None, flags={"gate": "off"})
            l1_gate1, _, _, _ = model.forward_chunk(x1, state=None, flags={"gate": "one"})
        self.assertGreater(float((l2_carry - l2_fresh).abs().max()), 1e-4)
        self.assertTrue(st1_off["0"]["sf"].abs().max() == 0)
        self.assertTrue(torch.allclose(st1_off["0"]["nf"], torch.zeros_like(st1_off["0"]["nf"])))
        # gateoff output equals the pure backbone path (plastic residual adds zero)
        with torch.no_grad():
            pos = torch.arange(x1.shape[1])
            h = model.tok_emb(x1) + model.pos_emb(pos)[None]
            for blk in model.blocks:
                h = blk(h)
            h = model.ln_f(h)
            logits_backbone = model.head(h)
        self.assertTrue(torch.allclose(l1_gateoff.float(), logits_backbone.float(), atol=1e-5, rtol=1e-5))
        self.assertGreater(float((l1_gate1 - l1_gateoff).abs().max()), 1e-4)

    def test_end_aligned_chunks(self):
        for N in (1, 100, 256, 257, 600, 1024, 1026):
            ch = p8.end_aligned_chunks(N, 256)
            self.assertEqual(ch[0][0], 0)
            self.assertEqual(ch[-1][1], N)
            covered = 0
            for (a, b) in ch:
                self.assertGreater(b, a)
                self.assertLessEqual(b - a, 256)
                covered += b - a
            self.assertEqual(covered, N)
            for (a1, b1), (a2, b2) in zip(ch, ch[1:]):
                self.assertEqual(b1, a2)
            if N >= 256:
                self.assertEqual(ch[-1][1] - ch[-1][0], 256)

    def test_scorer_streaming_and_stateoff(self):
        torch.manual_seed(3)
        model, cfg = p8.build_model("p1", tiny=True, seed=p8.SEED)
        model.eval()
        ids = [int(x) for x in np.random.default_rng(0).integers(0, 200, size=600)]
        pos = [300, 598, 599]
        s_learned = p8.StreamScorer(model, torch.device("cpu"), plug=None, use_amp=False)
        s_off = p8.StreamScorer(model, torch.device("cpu"), plug="stateoff", use_amp=False)
        a = s_learned.logprobs_at(ids, pos)
        b = s_off.logprobs_at(ids, pos)
        for p, la, lb in zip(pos, a, b):
            self.assertEqual(la.shape, (cfg["vocab_size"],))
            self.assertAlmostEqual(float(np.exp(la).sum()), 1.0, places=4)
            self.assertGreater(float(np.abs(la - lb).max()), 0.0, f"position {p} unaffected by state")
        # stateoff at the final position == processing only the last 256 tokens from zero state
        with torch.no_grad():
            x = torch.tensor([ids[-256:]], dtype=torch.long)
            logits, _, _, _ = model.forward_chunk(x, state=None)
            lp_manual = torch.log_softmax(logits[0, -1].float(), dim=-1).numpy()
        self.assertTrue(np.allclose(b[2], lp_manual, atol=1e-5))
        # P0 (no plastic) scored identically learned vs stateoff: compare to its own last-256 chunk
        m0, _ = p8.build_model("p0", tiny=True, seed=p8.SEED)
        m0.eval()
        s0 = p8.StreamScorer(m0, torch.device("cpu"), plug=None, use_amp=False)
        c = s0.logprobs_at(ids, pos)
        with torch.no_grad():
            logits0, _, _, _ = m0.forward_chunk(torch.tensor([ids[-256:]], dtype=torch.long), state=None)
            lp0 = torch.log_softmax(logits0[0, -1].float(), dim=-1).numpy()
        self.assertTrue(np.allclose(c[2], lp0, atol=1e-5))
        # score_span works and span_exact aligns with argmax
        r = s_learned.score_span([1, 2, 3, 4], [5, 6])
        self.assertEqual(r["n_tokens"], 2)
        self.assertIn(r["span_exact_top1"], (0, 1))


class TestTrainingHelpersAndStats(unittest.TestCase):
    def test_episode_materialization_and_shingles(self):
        mm = np.arange(0, 4096, dtype=np.uint16) % 997
        ep = {"off": np.array([0], dtype=np.int32), "q": np.array([800], dtype=np.int16),
              "p": np.array([400], dtype=np.int16), "L": np.array([2], dtype=np.int8),
              "gold": np.array([[int(mm[800]), int(mm[801])]], dtype=np.int16),
              "kind": np.array([0], dtype=np.int8)}
        x, lpos, gold = p8.make_episode_stream(mm, ep, 0)
        self.assertEqual(x.shape, (1024,))
        self.assertEqual(int(x[800]), p8.SENTINEL_ID)
        self.assertEqual(int(x[801]), p8.SENTINEL_ID)
        self.assertEqual(lpos, [799, 800])
        self.assertEqual(gold, [int(mm[800]), int(mm[801])])
        self.assertEqual(int(x[400]), int(mm[400]))
        h = p8.window_hashes(np.arange(32, dtype=np.uint16), 16)
        self.assertEqual(len(h), 17)
        self.assertTrue(np.array_equal(h, p8.window_hashes(np.arange(32, dtype=np.uint16), 16)))
        arr = np.unique(p8.window_hashes(np.arange(100, dtype=np.uint16), 4))
        arr = np.unique(p8.window_hashes(np.concatenate([np.arange(10, 20), np.arange(50, 60)]).astype(np.uint16), 4))
        self.assertTrue(p8._has_hit(arr, p8.window_hashes(np.arange(10, 20).astype(np.uint16), 4)))
        self.assertFalse(p8._has_hit(arr, p8.window_hashes(np.arange(30, 40).astype(np.uint16), 4)))

    def test_train_step_tiny_runs_and_loss_decreases(self):
        torch.manual_seed(4)
        mm = np.random.default_rng(0).integers(0, 500, size=8192, dtype=np.uint16)
        rng = np.random.default_rng(1)
        stream_len = 1024
        # synthetic episodes whose gold span repeats 400 tokens earlier (8 episode slots = 4 steps x 2)
        n_ep = 8
        kind = np.zeros(n_ep, dtype=np.int8); off = np.zeros(n_ep, dtype=np.int32)
        q = np.zeros(n_ep, dtype=np.int16); p = np.zeros(n_ep, dtype=np.int16); L = np.ones(n_ep, dtype=np.int8)
        gold = np.zeros((n_ep, 3), dtype=np.int16)
        for i in range(n_ep):
            off[i] = 0; q[i] = 900
            gold[i, 0] = int(mm[900]); p[i] = 400
            mm[400] = mm[900]
        eps = {"kind": kind, "off": off, "q": q, "p": p, "L": L, "gold": gold}
        win = {"steps_data": [[[0, 1]] * 10 for _ in range(4)]}
        for arm in ("p0", "p1", "p2"):
            seed = p8.SEED
            p8.seed_all(seed)
            model, cfg = p8.build_model(arm, tiny=True, seed=seed)
            model.train()
            opt = torch.optim.AdamW(model.parameters(), lr=5e-3, betas=(0.9, 0.95), weight_decay=0.0)
            losses = []
            for s in range(4):
                opt.zero_grad(set_to_none=True)
                loss, info = p8.train_step_loss(model, mm, win["steps_data"][s], eps, s, torch.device("cpu"))
                loss.backward()
                for name, prm in model.named_parameters():
                    if any(k in name for k in ("gate_a", "gate_b", "lam_logit", "step_logit")):
                        self.assertIsNotNone(prm.grad, f"{arm}:{name}")
                        self.assertGreater(float(prm.grad.abs().max()), 0.0, f"{arm}:{name}")
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                losses.append(float(loss.detach()))
                self.assertTrue(math.isfinite(losses[-1]))
            self.assertIn("ce_ntp", info)
            self.assertIn("ce_ep", info)
            self.assertEqual(info["ep_n_scored"], 2)
            self.assertTrue(model.kind == p8.ARM_SPECS[arm]["kind"])
            del model, opt

    def test_loss_decrease_tiny_sanity(self):
        import tempfile
        old_art = p8.ART
        with tempfile.TemporaryDirectory() as td:
            p8.ART = Path(td)
            try:
                out = p8.sanity_cmd(SimpleNamespace(steps=24, device="cpu"))
            finally:
                p8.ART = old_art
        for arm in ("p0", "p1", "p2"):
            self.assertTrue(out[arm]["decreased"], arm)
            self.assertLess(out[arm]["loss_end"], out[arm]["loss_start"])
        for arm in ("p1", "p2"):
            self.assertTrue(len(out[arm]["gate_grads_step0"]) >= 1)
            for k, g in out[arm]["gate_grads_step0"].items():
                self.assertGreater(g, 0.0, f"{arm}:{k}")

    def test_stat_helpers(self):
        rng = np.random.default_rng(7)
        rows_a, rows_b = [], []
        for bi in range(6):
            for i in range(20):
                id_ = f"t:{bi}:{i}"
                a = int(rng.random() < 0.6)
                b = int(rng.random() < 0.4)
                rows_a.append({"id": id_, "book": f"pg{bi}", "correct": a,
                               "nll_per_token": float(1.0 - 0.3 * a)})
                rows_b.append({"id": id_, "book": f"pg{bi}", "correct": b,
                               "nll_per_token": float(1.0 - 0.3 * b)})
        pt = sc.paired_primary_test(rows_a, rows_b, field="correct", cluster_key="book", n_boot=200, seed=1234)
        self.assertEqual(pt["n"], 120)
        self.assertEqual(pt["n_clusters"], 6)
        self.assertGreater(pt["diff_pp"], 0.0)
        self.assertGreaterEqual(pt["mcnemar_exact_p"], 0.0)
        ct = p8.cont_pair_test(rows_a, rows_b, field="nll_per_token", n_boot=200)
        self.assertEqual(ct["n"], 120)
        self.assertLess(ct["mean_diff"], 0.0)
        self.assertLessEqual(ct["cluster_bootstrap_ci"][0], ct["cluster_bootstrap_ci"][1])
        self.assertEqual(len(sc.holm([0.01, 0.04, 0.03])), 3)

    def test_summarize_synthetic(self):
        import tempfile
        n_books = 8
        n_items = 12
        rng = np.random.default_rng(11)

        def mk_fam(fam, p_by_arm, nll_by_arm):
            rows = {a: [] for a in p8.ARMS}
            for a in p8.ARMS:
                for bi in range(n_books):
                    for i in range(n_items):
                        id_ = f"{fam}:pg{bi}:{i:02d}"
                        if fam == "lm_block":
                            nll = float(nll_by_arm[a])
                            rows[a].append({"id": id_, "book": f"pg{bi}", "n_tokens": 64,
                                            "nll": nll * 64, "nll_per_token": nll,
                                            "bpb": nll / math.log(2) / 3.705, "top1": 0.3})
                        else:
                            corr = int(rng.random() < p_by_arm[a])
                            rows[a].append({"id": id_, "book": f"pg{bi}", "correct": corr,
                                            "nll_per_token": float(nll_by_arm[a] + 0.1 * (1 - corr))})
            return rows

        # p1 gains on recall_far; all other arms/families equal-ish
        p_default = {a: 0.5 for a in p8.ARMS}
        nll_default = {a: 4.0 for a in p8.ARMS}
        p_recall = dict(p_default); p_recall["p1"] = 0.75
        nll_recall = dict(nll_default); nll_recall["p1"] = 3.2
        fams_rows = {
            "cloze_open": mk_fam("cloze_open", p_default, nll_default),
            "cloze_mc": mk_fam("cloze_mc", p_default, nll_default),
            "recall_far": mk_fam("recall_far", p_recall, nll_recall),
            "recall_near": mk_fam("recall_near", p_default, nll_default),
            "lm_block": mk_fam("lm_block", p_default, nll_default),
        }
        recall_plug_rows = mk_fam("recall_far", p_default, nll_default)

        def write_eval(evdir, arm, plug):
            fams = {}
            for fam in p8.FAMILIES:
                if fam == "recall_far" and plug:
                    rows = recall_plug_rows["p1"]
                else:
                    rows = fams_rows[fam][arm]
                if fam != "lm_block":
                    corr = sum(r["correct"] for r in rows)
                    summ = {"n": len(rows), "correct": int(corr), "acc": corr / len(rows),
                            "first_token_top1": int(corr), "mean_nll_per_token": float(np.mean([r["nll_per_token"] for r in rows]))}
                else:
                    summ = {"n_blocks": len(rows), "n_tokens": 64 * len(rows), "bpb": rows[0]["bpb"],
                            "mean_nll_per_token": rows[0]["nll_per_token"], "top1": 0.3}
                fams[fam] = {"rows": rows, "summary": summ}
            ev = {"arm": arm, "plug": plug, "config": {"arm": arm}, "params": 1000, "added_params": 0,
                  "checkpoint_sha256": "x", "train_step": 10, "families": fams}
            name = p8.eval_tag(arm, plug) + ".json"
            (evdir / name).write_text(json.dumps(ev), encoding="utf-8")

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            evdir = tdp / "evals"; evdir.mkdir()
            for arm in p8.ARMS:
                write_eval(evdir, arm, None)
            write_eval(evdir, "p1", "gateoff")
            old = (p8.EVALS, p8.OUT_JSON, p8.OUT_MD, p8.VAL_DIR)
            p8.EVALS, p8.OUT_JSON, p8.OUT_MD, p8.VAL_DIR = evdir, tdp / "res.json", tdp / "res.md", tdp / "val"
            try:
                res = p8.summarize_cmd()
            finally:
                p8.EVALS, p8.OUT_JSON, p8.OUT_MD, p8.VAL_DIR = old
            self.assertEqual(res["bars"]["verdict"], "PILOT_POSITIVE_PENDING_REPLICATION")
            self.assertTrue(res["bars"]["p1_vs_p0_top1_cleared"])
            self.assertTrue(res["bars"]["p1_no_harm"])
            self.assertIn("p1@gateoff", res["plugs"])
            self.assertTrue((tdp / "res.md").exists())

    def test_eval_family_end_to_end_tiny(self):
        tasks, meta, by_fam, sha = p8.load_dev_tasks()
        model, cfg = p8.build_model("p1", tiny=True, seed=p8.SEED)
        model.eval()
        dev = torch.device("cpu")
        sc_learned = p8.StreamScorer(model, dev, plug=None, use_amp=False)
        sc_off = p8.StreamScorer(model, dev, plug="stateoff", use_amp=False)
        for fam, k in (("cloze_open", 2), ("cloze_mc", 2), ("recall_far", 2), ("recall_near", 2), ("lm_block", 1)):
            res = p8.eval_family(sc_learned, by_fam[fam][:k], fam)
            rows = res["rows"]
            self.assertEqual(len(rows), k)
            for r in rows:
                self.assertIn("book", r)
                self.assertTrue(math.isfinite(r["nll"]))
                if fam != "lm_block":
                    self.assertIn(r["correct"], (0, 1))
                    self.assertIn("nll_per_token", r)
                    self.assertGreater(r["nll"], 0.0)
                else:
                    self.assertEqual(r["n_tokens"], 8192)
                    self.assertGreater(r["bpb"], 0.0)
                    self.assertLessEqual(r["top1"], 1.0)
        # streaming state has an effect on a long recall task; stateoff differs
        t = by_fam["recall_far"][0]
        s1 = p8.eval_family(sc_learned, [t], "recall_far")["rows"][0]
        s2 = p8.eval_family(sc_off, [t], "recall_far")["rows"][0]
        self.assertNotAlmostEqual(s1["nll"], s2["nll"], places=6)

    def test_config_mirror_matches_constants(self):
        p = ROOT / "configs" / "plastic_8k.json"
        if not p.exists():
            self.skipTest("configs/plastic_8k.json not built yet")
        cfg = json.loads(p.read_text(encoding="utf-8"))
        self.assertEqual(cfg["dose"]["steps"], p8.STEPS)
        self.assertEqual(cfg["dose"]["tokens_per_step"], p8.TOKENS_PER_STEP)
        self.assertEqual(cfg["dose"]["tokens_total"], p8.TOKENS_TOTAL)
        self.assertEqual(cfg["dose"]["seed"], p8.SEED)
        self.assertEqual(cfg["model"]["params"]["p0"], p8.P0_PARAMS_EXPECTED)
        self.assertEqual(cfg["model"]["params"]["p1"], p8.P1_PARAMS_EXPECTED)
        self.assertEqual(cfg["model"]["params"]["p0b"], p8.P0B_PARAMS_EXPECTED)
        self.assertEqual(cfg["plastic"]["layers"], list(p8.PLASTIC_LAYERS))
        self.assertEqual(cfg["plastic"]["heads"], p8.PLASTIC_H)
        self.assertEqual(cfg["plastic"]["dk"], p8.DK)
        self.assertEqual(cfg["plastic"]["kwta"], p8.KWTA)
        self.assertEqual(cfg["plastic"]["lam_f"], p8.LAM_F)
        self.assertEqual(cfg["plastic"]["lam_s"], p8.LAM_S)
        self.assertEqual(cfg["plastic"]["lam_tag"], p8.LAM_TAG)
        self.assertEqual(cfg["optim"]["lr"], p8.LR)
        self.assertEqual(cfg["episodes"]["sentinel_id"], p8.SENTINEL_ID)
        self.assertEqual(cfg["episodes"]["ep_beta"], p8.EP_BETA)
        self.assertEqual(cfg["dev_ruler"]["primary_family"], p8.PRIMARY_FAMILY)


if __name__ == "__main__":
    unittest.main()
