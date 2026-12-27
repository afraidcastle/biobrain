"""CPU unit tests for E10b — selective, position-safe attention-read memory-token interface
on 2L/8k language (card t_93285871)."""
from __future__ import annotations

import copy
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import plastic_8k as p8  # noqa: E402
import plastic_8k_2l as m2  # noqa: E402
import plastic_8k_2l_e10 as e10  # noqa: E402
import plastic_8k_2l_e10b as e10b  # noqa: E402

DEV = torch.device("cpu")
_CACHE = {}


def _tiny(arm):
    key = ("tiny", arm)
    if key not in _CACHE:
        _CACHE[key] = e10b.build_model(arm, tiny=True, seed=e10b.SEED, device=DEV)
    return _CACHE[key]


def _full(arm):
    key = ("full", arm)
    if key not in _CACHE:
        _CACHE[key] = e10b.build_model(arm, tiny=False, seed=e10b.SEED, device=DEV)
    return _CACHE[key]


def _step_inputs():
    if "step" not in _CACHE:
        win = p8.load_windows()
        boundaries = e10b._read_json(p8.BOUNDARIES_PATH)["boundaries"]
        book_start = {int(b["book_id"]): int(b["tok_start"]) for b in boundaries}
        mm = np.memmap(p8.TRAIN_BIN, dtype=np.uint16, mode="r")
        plan = e10.load_train_plan()
        _CACHE["step"] = (mm, win["steps_data"][0], book_start, plan,
                          e10.train_tasks_for_step(plan, 0))
    return _CACHE["step"]


class TestConstantsAndSpecs(unittest.TestCase):
    def test_interface_constants(self):
        self.assertEqual(e10b.K_TOKENS, 8)
        self.assertEqual(e10b.BANK_RANK, 64)
        self.assertEqual(e10b.BANK_MAX_POS, 64)
        self.assertEqual(e10b.BANK_ADDED_PARAMS, 227840)
        self.assertEqual(e10b.MEM_POS_PARAMS, 3072)
        self.assertEqual(e10b.ADDED_PARAMS, 230912)
        self.assertEqual(e10b.TOTAL_PARAMS, 7017728)
        self.assertEqual(e10b.TOTAL_PARAMS, 6786816 + 227840 + 3072)
        self.assertAlmostEqual(e10b.MEM_POS_INIT_STD, 0.02)
        self.assertAlmostEqual(e10b.DROPOUT_P, 0.5)
        self.assertAlmostEqual(e10b.LAM_FACT, 0.01)
        self.assertEqual(e10b.CTX, 256)

    def test_arms_and_modes(self):
        self.assertEqual(e10b.ARMS, ("e10b-cond-mem", "e10b-cond-mem-shuffled",
                                     "e10b-dropout", "e10b-posfix"))
        self.assertEqual(e10b.ARM_SPECS[e10b.PRIMARY]["kind"], "cond")
        self.assertFalse(e10b.ARM_SPECS[e10b.PRIMARY]["ntp_memory"])
        self.assertEqual(e10b.ARM_SPECS[e10b.SHUFFLED]["mode"], "shuffled")
        self.assertFalse(e10b.ARM_SPECS[e10b.SHUFFLED]["ntp_memory"])
        self.assertTrue(e10b.ARM_SPECS[e10b.DROPOUT]["ntp_memory"])
        self.assertAlmostEqual(e10b.ARM_SPECS[e10b.DROPOUT]["dropout_p"], 0.5)
        self.assertTrue(e10b.ARM_SPECS[e10b.POSFIX]["ntp_memory"])
        self.assertEqual(e10b.ARM_SPECS[e10b.POSFIX]["dropout_p"], 0.0)
        for a in e10b.ARMS:
            self.assertEqual(e10b.ARM_SPECS[a]["params"], 7017728)
            self.assertEqual(e10b.ARM_SPECS[a]["added_params"], 230912)

    def test_ruler_mode_mapping(self):
        self.assertEqual(e10b.ruler_mode_for(e10b.PRIMARY, None), "plain")
        self.assertEqual(e10b.ruler_mode_for(e10b.SHUFFLED, None), "plain")
        self.assertEqual(e10b.ruler_mode_for(e10b.DROPOUT, None), "mem")
        self.assertEqual(e10b.ruler_mode_for(e10b.POSFIX, None), "mem")
        self.assertEqual(e10b.ruler_mode_for(e10b.PRIMARY, "memoff"), "plain")
        self.assertEqual(e10b.ruler_mode_for(e10b.PRIMARY, "forced_mem"), "mem")
        for a in (e10b.DROPOUT, e10b.POSFIX, e10b.SHUFFLED):
            self.assertEqual(e10b.ruler_mode_for(a, "memoff"), "plain")
        with self.assertRaises(ValueError):
            e10b.ruler_mode_for(e10b.POSFIX, "forced_mem")
        with self.assertRaises(ValueError):
            e10b.ruler_mode_for(e10b.DROPOUT, "shuffled_mem")

    def test_budgets_and_stats(self):
        self.assertEqual(e10b.BUDGETS[e10b.FAST]["steps"], 300)
        self.assertEqual(e10b.BUDGETS[e10b.FAST]["tokens_total"], 1228800)
        self.assertEqual(e10b.BUDGETS[e10b.FULL]["steps"], 34179)
        self.assertEqual(e10b.BUDGETS[e10b.FULL]["tokens_total"], 139997184)
        self.assertEqual(e10b.BUDGETS[e10b.FULL]["ckpt_every"], 250)
        self.assertEqual(e10b.HOLM_M_FACT, 5)
        self.assertEqual(e10b.HOLM_M_LM, 4)
        self.assertEqual(e10b.HOLM_M_HARM, 4)
        self.assertEqual(e10b.HOLM_M_RECALL, 3)
        self.assertAlmostEqual(e10b.FACT_FLOOR, 0.30)
        self.assertAlmostEqual(e10b.PRIMARY_TOP1_MIN, 0.90)
        self.assertAlmostEqual(e10b.LANG_NI_MARGIN_BPB, 0.02)
        self.assertAlmostEqual(e10b.ATTN_UNUSED_MASS, 0.02)
        self.assertEqual(len(e10b.FACT_COMPARISONS), 5)
        self.assertEqual(len(e10b.LM_COMPARISONS), 4)
        self.assertEqual(len(e10b.RECALL_COMPARISONS), 3)
        self.assertEqual(e10b.E10_PLAIN_REF, "e10-plain")
        self.assertEqual(e10b.E10_PARAM_PLAIN_REF, "e10-param-plain")

    def test_efficiency(self):
        eff = e10b.efficiency_spec()
        self.assertEqual(eff["base_flops_per_token_T256"], m2.flops_per_token("2l-p0")["total"])
        self.assertEqual(eff["added_params_total"], 230912)
        self.assertEqual(eff["e10b_total_params"], 7017728)
        self.assertEqual(eff["e10_param_plain_vs_e10b_delta"], -3584)
        self.assertGreater(eff["added_flops_per_nominal_token_always_on"],
                           eff["added_flops_per_nominal_token_cond"])
        self.assertEqual(eff["writer_flops_per_step_2tasks"], 976896)
        self.assertEqual(eff["added_flops_per_nominal_token_always_on"], 1288.6)

    def test_interface_spec_strings(self):
        sp = e10b.interface_spec()
        self.assertIn("mem_pos", sp["position_fix"]["memory_positions"])
        self.assertIn("pos_emb", sp["position_fix"]["query_positions"])
        self.assertIn("PLAIN", sp["conditional_routing"]["primary"])
        self.assertEqual(sp["memory_dropout"]["arm"], e10b.DROPOUT)
        self.assertIn("NTP windows only", sp["memory_dropout"]["fact_path"])


class TestModelAndPositionFix(unittest.TestCase):
    def test_params_tiny_and_full_match_analytic(self):
        for arm in e10b.ARMS:
            m, b, cfg = _tiny(arm)
            n = sum(p.numel() for p in m.parameters()) + sum(p.numel() for p in b.parameters())
            self.assertEqual(n, e10b.analytic_param_breakdown(arm, tiny=True)["total"])
            self.assertEqual(int(m.mem_pos.numel()), e10b.K_TOKENS * int(cfg["d_model"]))

    def test_params_full(self):
        for arm in e10b.ARMS:
            m, b, cfg = _full(arm)
            n = sum(p.numel() for p in m.parameters()) + sum(p.numel() for p in b.parameters())
            self.assertEqual(n, 7017728)
            self.assertEqual(m.num_params() + b.num_params(), 7017728)
            self.assertEqual(e10b.analytic_param_breakdown(arm)["total"], 7017728)
            self.assertEqual(e10b.analytic_param_breakdown(arm)["added_vs_plain"], 230912)

    def test_init_equality_full(self):
        ref, _ = m2.build_model("2l-p0", tiny=False, seed=e10b.SEED, device=DEV)
        m0, b0, _ = _full(e10b.PRIMARY)
        for arm in e10b.ARMS:
            m, b, _ = _full(arm)
            for k, v in m0.state_dict().items():
                if k == "mem_pos":
                    continue
                self.assertTrue(torch.equal(m.state_dict()[k], v), f"{arm} {k}")
            self.assertTrue(torch.equal(m.mem_pos, m0.mem_pos))
            for k in b0.state_dict():
                self.assertTrue(torch.equal(b.state_dict()[k], b0.state_dict()[k]))
        for k in ref.state_dict():
            self.assertTrue(torch.equal(ref.state_dict()[k], m0.state_dict()[k]))

    def test_mem_pos_init_std_and_grad(self):
        m, b, _ = _tiny(e10b.PRIMARY)
        self.assertEqual(tuple(m.mem_pos.shape), (e10b.K_TOKENS, int(m.cfg["d_model"])))
        self.assertTrue(m.mem_pos.requires_grad)
        self.assertLess(float(m.mem_pos.std()), 0.05)

    def test_forward_positions_and_disjointness(self):
        m, b, cfg = _tiny(e10b.PRIMARY)
        g = torch.Generator().manual_seed(0)
        q = torch.randint(0, e10b.VOCAB, (2, 12), generator=g)
        ql = torch.tensor([12, 8])
        T = int(q.shape[1])
        mm = torch.randn(2, e10b.K_TOKENS, int(cfg["d_model"]), generator=g) * 0.1
        with torch.no_grad():
            lg = e10b.forward_with_memory(m, mm, q, ql)
            self.assertEqual(tuple(lg.shape), (2, e10b.K_TOKENS + T, e10b.VOCAB))
            cap = {}
            h = m.blocks[0].register_forward_pre_hook(
                lambda mod, inp: cap.setdefault("x", inp[0].detach().clone()))
            _ = e10b.forward_with_memory(m, mm, q, ql)
            h.remove()
            xin = cap["x"]
            self.assertEqual(int(xin.shape[1]), e10b.K_TOKENS + T)
            d_q = float((xin[:, e10b.K_TOKENS:] -
                         (m.tok_emb(q) + m.pos_emb(torch.arange(T)).unsqueeze(0))).abs().max())
            d_m = float((xin[:, :e10b.K_TOKENS] - (mm + m.mem_pos.unsqueeze(0))).abs().max())
            self.assertEqual(d_q, 0.0)
            self.assertEqual(d_m, 0.0)
            # random-direction perturbation: mem_pos only affects the memory slice
            dlt = torch.randn(e10b.K_TOKENS, int(cfg["d_model"]), generator=g) * 0.5
            m2_ = copy.deepcopy(m)
            m2_.mem_pos += dlt
            cap2 = {}
            h2 = m2_.blocks[0].register_forward_pre_hook(
                lambda mod, inp: cap2.setdefault("x", inp[0].detach().clone()))
            _ = e10b.forward_with_memory(m2_, mm, q, ql)
            h2.remove()
            self.assertEqual(float((cap2["x"][:, e10b.K_TOKENS:] - xin[:, e10b.K_TOKENS:]).abs().max()), 0.0)
            self.assertGreater(float((cap2["x"][:, :e10b.K_TOKENS] - xin[:, :e10b.K_TOKENS]).abs().max()), 1e-4)
            # pos_emb rows 0..K-1 affect the query slice only (never the memory slice)
            m3_ = copy.deepcopy(m)
            m3_.pos_emb.weight[:e10b.K_TOKENS] += dlt
            cap3 = {}
            h3 = m3_.blocks[0].register_forward_pre_hook(
                lambda mod, inp: cap3.setdefault("x", inp[0].detach().clone()))
            _ = e10b.forward_with_memory(m3_, mm, q, ql)
            h3.remove()
            self.assertEqual(float((cap3["x"][:, :e10b.K_TOKENS] - xin[:, :e10b.K_TOKENS]).abs().max()), 0.0)
            self.assertGreater(float((cap3["x"][:, e10b.K_TOKENS:] - xin[:, e10b.K_TOKENS:]).abs().max()), 1e-4)
            # plain path invariant to mem_pos
            self.assertEqual(e10b._logits_max_diff(m.forward_chunk(q)[0], m2_.forward_chunk(q)[0]), 0.0)
            # T = CTX boundary
            q256 = torch.randint(0, e10b.VOCAB, (1, e10b.CTX), generator=g)
            mm1 = torch.randn(1, e10b.K_TOKENS, int(cfg["d_model"]), generator=g) * 0.1
            lg256 = e10b.forward_with_memory(m, mm1, q256, torch.tensor([e10b.CTX]))
            self.assertEqual(tuple(lg256.shape), (1, e10b.K_TOKENS + e10b.CTX, e10b.VOCAB))

    def test_forward_rejects_bad_shapes(self):
        m, b, cfg = _tiny(e10b.PRIMARY)
        mm = torch.randn(1, 4, int(cfg["d_model"]))
        q = torch.zeros(1, 4, dtype=torch.long)
        with self.assertRaises(ValueError):
            e10b.forward_with_memory(m, mm, q, torch.tensor([4]))
        with self.assertRaises(ValueError):
            e10b.forward_with_memory(m, torch.randn(1, e10b.K_TOKENS, int(cfg["d_model"])),
                                     torch.zeros(1, e10b.CTX + 1, dtype=torch.long),
                                     torch.tensor([e10b.CTX + 1]))

    def test_zero_qkv_no_additive_path(self):
        m, b, cfg = _tiny(e10b.PRIMARY)
        g = torch.Generator().manual_seed(1)
        q = torch.randint(0, e10b.VOCAB, (2, 10), generator=g)
        ql = torch.tensor([10, 10])
        mm = torch.randn(2, e10b.K_TOKENS, int(cfg["d_model"]), generator=g) * 0.1
        m0 = copy.deepcopy(m)
        with torch.no_grad():
            for blk in m0.blocks:
                blk.qkv.weight.zero_()
            lg_p = m0.forward_chunk(q)[0]
            lg_m = e10b.forward_with_memory(m0, mm, q, ql)
            d = max(e10b._logits_max_diff(lg_m[i, e10b.K_TOKENS:e10b.K_TOKENS + 10], lg_p[i])
                    for i in range(2))
        self.assertLess(d, 1e-6)

    def test_manual_attention_replica(self):
        m, b, cfg = _tiny(e10b.PRIMARY)
        g = torch.Generator().manual_seed(2)
        x = torch.randint(0, e10b.VOCAB, (2, 16), generator=g)
        with torch.no_grad():
            lg_ref = m.forward_chunk(x)[0]
            xx = m.drop(m.tok_emb(x) + m.pos_emb(torch.arange(16)).unsqueeze(0))
            for blk in m.blocks:
                xx, _p = e10.block_with_attn(blk, xx)
            lg_man = m.head(m.ln_f(xx))
        self.assertLess(e10b._logits_max_diff(lg_ref, lg_man), 1e-4)

    def test_plain_forward_parity_with_parent(self):
        m, b, cfg = _tiny(e10b.PRIMARY)
        ref = m2.TwoLLM(cfg)
        ref.load_state_dict({k: v for k, v in m.state_dict().items() if k != "mem_pos"})
        g = torch.Generator().manual_seed(3)
        x = torch.randint(0, e10b.VOCAB, (2, 24), generator=g)
        with torch.no_grad():
            self.assertEqual(e10b._logits_max_diff(m.forward_chunk(x)[0], ref.forward_chunk(x)[0]), 0.0)

    def test_ckpt_roundtrip_includes_mem_pos(self):
        tasks0 = _step_inputs()[4]
        g = torch.Generator().manual_seed(0)
        q = torch.randint(0, e10b.VOCAB, (1, 10), generator=g)
        m, b, cfg = _tiny(e10b.PRIMARY)
        with tempfile.TemporaryDirectory() as td:
            cp = Path(td) / "ck.pt"
            e10b.save_ckpt_e10b(cp, m, b, None, {"completed": True, "step": 0}, cfg)
            m2_, b2_, c2_, ck = e10b.load_model_from_ckpt(cp, device=DEV)
            self.assertTrue(torch.equal(m.mem_pos, m2_.mem_pos))
            with torch.no_grad():
                l1 = e10b.forward_with_memory(m, e10b.write_memory(m, b, [tasks0[0]["a_ids"]]),
                                              q, torch.tensor([10]))
                l2 = e10b.forward_with_memory(m2_, e10b.write_memory(m2_, b2_, [tasks0[0]["a_ids"]]),
                                              q, torch.tensor([10]))
            self.assertLess(e10b._logits_max_diff(l1, l2), 1e-7)

    def test_load_rejects_non_e10b_ckpt(self):
        m, b, cfg = _tiny(e10b.PRIMARY)
        with tempfile.TemporaryDirectory() as td:
            cp = Path(td) / "ck.pt"
            torch.save({"config": cfg, "model": m.state_dict(), "bank": b.state_dict(),
                        "state": {"completed": True}}, cp)
            with self.assertRaises(RuntimeError):
                e10b.load_model_from_ckpt(cp, device=DEV)


class TestRoutingDropoutObjective(unittest.TestCase):
    def test_cond_ntp_ce_equals_plain_forward(self):
        mm, w0, bs, plan, tasks0 = _step_inputs()
        m, b, cfg = _tiny(e10b.PRIMARY)
        ref = m2.TwoLLM(cfg)
        ref.load_state_dict({k: v for k, v in m.state_dict().items() if k != "mem_pos"})
        with torch.no_grad():
            _, i_o = e10b.e10b_step_loss(m, b, mm, w0, bs, tasks0, DEV, e10b.PRIMARY, lam_fact=0.0)
            _, i_e = e10.e10_step_loss(ref, None, mm, w0, bs, tasks0, DEV, "plain", lam_fact=0.0)
        self.assertLess(abs(i_o["ce_ntp"] - i_e["ce_ntp"]), 1e-6)
        self.assertEqual(i_o["ntp_memory_applied"], 0)
        self.assertEqual(i_o["mem_ntp_norm"], 0.0)

    def test_cond_ntp_only_no_writer_or_mempos_grad(self):
        mm, w0, bs, plan, tasks0 = _step_inputs()
        m, b, _ = e10b.build_model(e10b.PRIMARY, tiny=True, seed=e10b.SEED, device=DEV)
        m.zero_grad(set_to_none=True)
        b.zero_grad(set_to_none=True)
        loss, _ = e10b.e10b_step_loss(m, b, mm, w0, bs, tasks0, DEV, e10b.PRIMARY, lam_fact=0.0)
        loss.backward()
        self.assertTrue(all(p.grad is None or float(p.grad.abs().max()) == 0.0 for p in b.parameters()))
        self.assertTrue(m.mem_pos.grad is None or float(m.mem_pos.grad.abs().max()) == 0.0)
        self.assertTrue(all(p.grad is not None and float(p.grad.abs().max()) > 0
                            for n_, p in m.named_parameters() if n_ != "mem_pos"))

    def test_fact_only_trains_writer_mempos_backbone(self):
        mm, w0, bs, plan, tasks0 = _step_inputs()
        m, b, _ = e10b.build_model(e10b.PRIMARY, tiny=True, seed=e10b.SEED, device=DEV)
        loss, info = e10b.e10b_step_loss(m, b, mm, w0, bs, tasks0, DEV, e10b.PRIMARY,
                                         lam_fact=1.0, lam_ntp=0.0, want_diag=True)
        loss.backward()
        gb = [float(p.grad.abs().max()) for p in b.parameters()]
        self.assertEqual(len(gb), 7)
        self.assertTrue(all(g > 0 for g in gb))
        self.assertGreater(float(m.mem_pos.grad.abs().max()), 0.0)
        self.assertTrue(all(p.grad is not None and float(p.grad.abs().max()) > 0
                            for n_, p in m.named_parameters() if n_ != "mem_pos"))
        a_only = [t for t in tasks0[0]["a_ids"]
                  if t not in set(tasks0[0]["q_ids"]) and t not in set(tasks0[0]["cand_ids"])]
        self.assertTrue(a_only)
        self.assertEqual(max(float(m.tok_emb.weight.grad[t].abs().max()) for t in a_only), 0.0)
        self.assertGreater(info["mem_norm"], 0.0)
        self.assertIn("attn_mass_mem_last_L0", info)

    def test_writer_input_detached(self):
        mm, w0, bs, plan, tasks0 = _step_inputs()
        m, b, _ = _tiny(e10b.PRIMARY)
        A, M = e10b._a_embeddings(m, [tasks0[0]["a_ids"], tasks0[1]["a_ids"]])
        self.assertFalse(A.requires_grad)
        mem = e10b.write_memory(m, b, [tasks0[0]["a_ids"], tasks0[1]["a_ids"]])
        g = torch.autograd.grad(mem.sum(), m.tok_emb.weight, allow_unused=True)[0]
        self.assertIsNone(g)

    def test_objective_linear_in_lambda(self):
        mm, w0, bs, plan, tasks0 = _step_inputs()
        for arm in (e10b.PRIMARY, e10b.POSFIX):
            m, b, _ = _tiny(arm)
            for lam in (0.0, 0.01, 0.1, 1.0):
                loss, info = e10b.e10b_step_loss(m, b, mm, w0, bs, tasks0, DEV, arm, lam_fact=lam)
                self.assertLess(abs(float(loss.detach()) - info["ce_ntp"] - lam * info["ce_fact"]), 1e-4)

    def test_dropout_mask(self):
        a = e10b.ntp_dropout_mask(7)
        b = e10b.ntp_dropout_mask(7)
        c = e10b.ntp_dropout_mask(8)
        self.assertTrue(np.array_equal(a, b))
        self.assertFalse(np.array_equal(a, c))
        self.assertEqual(len(a), 8)
        rate = float(np.mean([e10b.ntp_dropout_mask(s).mean() for s in range(300)]))
        self.assertLess(abs(rate - 0.5), 0.07)

    def test_dropout_step_semantics(self):
        mm, w0, bs, plan, tasks0 = _step_inputs()
        s_none = next(s for s in range(200) if not e10b.ntp_dropout_mask(s).any())
        s_some = next(s for s in range(200) if e10b.ntp_dropout_mask(s).any())
        md, bd, _ = _tiny(e10b.DROPOUT)
        mp, bp, _ = _tiny(e10b.POSFIX)
        with torch.no_grad():
            _, i0 = e10b.e10b_step_loss(md, bd, mm, w0, bs, tasks0, DEV, e10b.DROPOUT, step=s_none)
            _, ip = e10b.e10b_step_loss(mp, bp, mm, w0, bs, tasks0, DEV, e10b.POSFIX, step=0)
            _, i1 = e10b.e10b_step_loss(md, bd, mm, w0, bs, tasks0, DEV, e10b.DROPOUT, step=s_some)
        self.assertLess(abs(i0["ce_ntp"] - ip["ce_ntp"]), 1e-6)
        self.assertGreater(abs(i1["ce_ntp"] - ip["ce_ntp"]), 1e-6)
        self.assertIn("ntp_drop_frac", i1)
        self.assertGreater(i1["ntp_drop_frac"], 0.0)
        self.assertEqual(i0["ntp_drop_frac"], 0.0)

    def test_null_memory_is_zero_vectors(self):
        mm, w0, bs, plan, tasks0 = _step_inputs()
        m, b, cfg = _tiny(e10b.DROPOUT)
        d = int(cfg["d_model"])
        # all windows nulled -> memory tensor is zeros -> equals explicit zeros memory forward
        with torch.no_grad():
            prevs = []
            hb = {int(k): int(v) for k, v in bs.items()}
            offs = [int(w0[j][0]) for j in range(e10b.NTP_SLOTS)]
            bids = [int(w0[j][1]) for j in range(e10b.NTP_SLOTS)]
            for j in range(e10b.NTP_SLOTS):
                ps = max(int(hb.get(bids[j], 0)), offs[j] - e10b.MEM_CTX)
                prevs.append(np.asarray(mm[ps:offs[j]], dtype=np.int64).tolist())
            mem = e10b.write_memory(m, b, prevs)
            x = torch.from_numpy(np.stack([np.asarray(mm[o:o + e10b.CTX], dtype=np.int64) for o in offs]))
            lg1 = e10b.forward_with_memory(m, mem * 0.0, x,
                                           torch.full((e10b.NTP_SLOTS,), e10b.CTX, dtype=torch.long))
            lg2 = e10b.forward_with_memory(m, torch.zeros_like(mem), x,
                                           torch.full((e10b.NTP_SLOTS,), e10b.CTX, dtype=torch.long))
            self.assertLess(e10b._logits_max_diff(lg1, lg2), 1e-7)

    def test_shuffled_conditional_uses_other_example(self):
        mm, w0, bs, plan, tasks0 = _step_inputs()
        m, b, _ = _tiny(e10b.SHUFFLED)
        with torch.no_grad():
            own = e10b.write_memory(m, b, [tasks0[0]["a_ids"], tasks0[1]["a_ids"]])
            sw = e10b.write_memory(m, b, [tasks0[1]["a_ids"], tasks0[0]["a_ids"]])
        self.assertGreater(float((own - sw).abs().max()), 1e-6)

    def test_two_step_trajectory_finite_and_diverges(self):
        mm, w0, bs, plan, tasks0 = _step_inputs()
        res = {}
        for arm in e10b.ARMS:
            m, b, _ = _tiny(arm)
            ps = list(m.parameters()) + list(b.parameters())
            opt = torch.optim.AdamW(ps, lr=p8.LR, betas=(p8.BETA1, p8.BETA2), weight_decay=p8.WD)
            ls = []
            for s in (0, 1):
                opt.zero_grad(set_to_none=True)
                ts = e10.train_tasks_for_step(plan, s)
                loss, _ = e10b.e10b_step_loss(m, b, mm, w0, bs, ts, DEV, arm, step=s)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(ps, p8.GRAD_CLIP)
                opt.step()
                ls.append(float(loss.detach()))
            res[arm] = (m, b, ls)
        for arm, (m, b, ls) in res.items():
            self.assertTrue(all(math.isfinite(x) for x in ls), arm)
        d = max(float((a.detach() - c.detach()).abs().max())
                for a, c in zip(res[e10b.PRIMARY][1].parameters(), res[e10b.SHUFFLED][1].parameters()))
        self.assertGreater(d, 1e-6)
        d2 = max(float((a.detach() - c.detach()).abs().max())
                 for a, c in zip(res[e10b.DROPOUT][0].parameters(), res[e10b.POSFIX][0].parameters()))
        self.assertGreater(d2, 1e-6)


class TestScorerAndFactEval(unittest.TestCase):
    def test_ruler_scorer_plain_parity_and_modes(self):
        m, b, cfg = _tiny(e10b.PRIMARY)
        tasks_dev, meta, by_fam, tsha = p8.load_dev_tasks()
        t_c = by_fam["cloze_open"][0]
        sc_p = p8.StreamScorer(m, DEV, plug=None, use_amp=False)
        sc_b = e10b.E10bRulerScorer(m, None, DEV, mode="plain", use_amp=False)
        pos = [len(t_c["prompt_ids"]) - 1]
        d = float(np.abs(sc_p.logprobs_at(t_c["prompt_ids"], pos)[0] -
                         sc_b.logprobs_at(t_c["prompt_ids"], pos)[0]).max())
        self.assertLess(d, 1e-5)
        seq = [((i * 37) % (e10b.VOCAB - 1)) + 1 for i in range(300)]
        sc_m = e10b.E10bRulerScorer(m, b, DEV, mode="mem", use_amp=False)
        p0m = sc_m.logprobs_at(seq[:200], [10])[0]
        p0p = sc_p.logprobs_at(seq[:200], [10])[0]
        p1m = sc_m.logprobs_at(seq, [280])[0]
        p1p = sc_p.logprobs_at(seq, [280])[0]
        self.assertLess(float(np.abs(p0m - p0p).max()), 1e-5)
        self.assertGreater(float(np.abs(p1m - p1p).max()), 1e-6)
        sc_sh = e10b.E10bRulerScorer(m, b, DEV, mode="shuffled", use_amp=False)
        p1s = sc_sh.logprobs_at(seq, [280], shuffle_ids=seq)[0]
        self.assertLess(float(np.abs(p1m - p1s).max()), 1e-6)

    def test_fact_eval_modes(self):
        suites = e10.load_suite("test")[:6]
        mm_val = np.memmap(p8.VAL_BIN, dtype=np.uint16, mode="r")
        tok = e10.tokenizer()
        for arm, mode in ((e10b.PRIMARY, "memory"), (e10b.PRIMARY, "memoff"),
                          (e10b.PRIMARY, "shuffled_eval"), (e10b.SHUFFLED, "learned"),
                          (e10b.DROPOUT, "memory"), (e10b.POSFIX, "memory")):
            m, b, _ = _tiny(arm)
            ev = e10b._fact_eval_suite(m, b, suites, mode, arm, DEV, tok, mm_val, amp=False)
            self.assertEqual(len(ev["rows"]), 6)
            self.assertTrue(all(r["correct"] in (0, 1) for r in ev["rows"]))
            self.assertTrue(all(math.isfinite(r["nll_cand"]) for r in ev["rows"]))
            if mode != "memoff":
                self.assertIn("attn_last_L0", ev["diagnostics"])
            else:
                self.assertEqual(ev["diagnostics"], {})

    def test_fact_eval_memoff_equals_plain_query(self):
        suites = e10.load_suite("test")[:6]
        mm_val = np.memmap(p8.VAL_BIN, dtype=np.uint16, mode="r")
        tok = e10.tokenizer()
        m, b, _ = _tiny(e10b.PRIMARY)
        ev = e10b._fact_eval_suite(m, b, suites, "memoff", e10b.PRIMARY, DEV, tok, mm_val, amp=False)
        # manual plain logits
        Q, ql = e10b._pad_q([t["q_ids"] for t in suites], DEV)
        with torch.no_grad():
            cl = e10b.plain_query_logits(m, Q, ql).gather(
                1, torch.tensor([t["cand_ids"] for t in suites])).float()
            lp = torch.log_softmax(cl, dim=-1)
            nll = -lp[torch.arange(6), torch.tensor([t["answer"] for t in suites])]
        for r, v in zip(ev["rows"], nll.tolist()):
            self.assertAlmostEqual(r["nll_cand"], v, places=4)


class TestStatsHelpers(unittest.TestCase):
    def test_fisher_two_sided(self):
        self.assertAlmostEqual(e10b.fisher_two_sided(10, 0, 0, 10), e10b.fisher_two_sided(0, 10, 10, 0))
        self.assertLess(e10b.fisher_two_sided(594, 6, 212, 388), 1e-10)
        self.assertGreater(e10b.fisher_two_sided(100, 100, 100, 100), 0.9)
        self.assertGreater(e10b.fisher_two_sided(5, 5, 5, 5), 0.9)

    def test_cluster_boot_counts_zero_when_identical(self):
        n = {str(i): 3 for i in range(10)}
        ka = {k: 1 for k in n}
        kb = {k: 1 for k in n}
        self.assertEqual(e10b._cluster_boot_counts(ka, kb, n, n_boot=200), [0.0, 0.0])

    def test_cluster_boot_counts_positive_for_large_gain(self):
        n = {str(i): 3 for i in range(10)}
        ka = {k: 3 for k in n}
        kb = {k: 1 for k in n}
        ci = e10b._cluster_boot_counts(ka, kb, n, n_boot=500)
        self.assertGreater(ci[0], 0.0)

    def test_e10_ref_per_book_integrity(self):
        if not e10b.E10_FULL_RESULTS.exists():
            self.skipTest("E10 full results not present")
        for (ra, rm), key in e10b.E10_FACT_REF_KEY.items():
            pb = e10b._e10_ref_fact_per_book(ra, rm)
            n = sum(v["n"] for v in pb.values())
            k = sum(v["k"] for v in pb.values())
            top = e10b._e10_full()["fact_family"]["comparisons"][key]["top1"]
            self.assertEqual(n, 600)
            self.assertEqual(k, int(top["b_k"]))
        for ra in (e10b.E10_PLAIN_REF, e10b.E10_PARAM_PLAIN_REF):
            pb = e10b._e10_ref_recall_per_book(ra)
            self.assertEqual(sum(v["n"] for v in pb.values()), 232)

    def test_e10_ref_values(self):
        if not e10b.E10_FULL_RESULTS.exists():
            self.skipTest("E10 full results not present")
        d = e10b._e10_full()
        self.assertAlmostEqual(d["arms"]["e10-plain"]["summaries"]["lm_block"]["bpb"], 1.56778, places=5)
        self.assertAlmostEqual(d["arms"]["e10-param-plain"]["summaries"]["lm_block"]["bpb"], 1.56431, places=5)
        self.assertAlmostEqual(d["arms"]["e10-plain"]["summaries"]["cloze_mc"]["acc"], 0.6724, places=4)
        self.assertAlmostEqual(d["arms"]["e10-plain"]["summaries"]["recall_near"]["acc"], 0.1724, places=4)

    def test_holm_family_sizes(self):
        self.assertEqual(len(e10b.FACT_COMPARISONS), e10b.HOLM_M_FACT)
        self.assertEqual(len(e10b.LM_COMPARISONS), e10b.HOLM_M_LM)
        self.assertEqual(len(e10b.NO_HARM_FAMILIES), 3)
        self.assertEqual(e10b.NO_HARM_FAMILIES, ("cloze_open", "cloze_mc", "recall_near"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
