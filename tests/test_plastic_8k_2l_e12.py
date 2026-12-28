"""CPU unit tests for E12 — multi-fact binding/capacity repair for the selective memory-token
interface at 2L/8k (card t_6924547d).
Run: python3.13 -m unittest tests.test_plastic_8k_2l_e12 -v
"""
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
import plastic_8k_2l_e12 as e12  # noqa: E402

DEV = torch.device("cpu")
_CACHE = {}


def _tiny(arm):
    key = ("tiny", arm)
    if key not in _CACHE:
        _CACHE[key] = e12.build_model(arm, tiny=True, seed=e12.SEED, device=DEV)
    return _CACHE[key]


def _full(arm):
    key = ("full", arm)
    if key not in _CACHE:
        _CACHE[key] = e12.build_model(arm, tiny=False, seed=e12.SEED, device=DEV)
    return _CACHE[key]


def _step_inputs():
    if "step" not in _CACHE:
        win = p8.load_windows()
        boundaries = e12._read_json(p8.BOUNDARIES_PATH)["boundaries"]
        book_start = {int(b["book_id"]): int(b["tok_start"]) for b in boundaries}
        mm = np.memmap(p8.TRAIN_BIN, dtype=np.uint16, mode="r")
        _CACHE["step"] = (mm, win["steps_data"][0], book_start)
    mm, win_row, book_start = _CACHE["step"]
    if "tiny_tasks" not in _CACHE:
        g = torch.Generator().manual_seed(11)
        tasks = []
        for j in range(e12.N_FACT_SLOTS):
            wid = torch.randint(1, 500, (int(torch.randint(4, 12, (1,), generator=g)),),
                                generator=g).tolist()
            if j == 2:   # multi-fact slot: 3 segments (exercises the slot writer)
                segs = [torch.randint(1, 500, (5,), generator=g).tolist() for _ in range(3)]
                wid = [x for s_ in segs for x in s_]
            else:
                segs = [list(wid)]
            tasks.append({"slot": j, "slot_name": e12.TRAIN_SLOT_NAMES[j], "kind": "tiny",
                          "w_ids": wid, "seg_ids": segs,
                          "q_ids": torch.randint(1, 500, (int(torch.randint(3, 8, (1,), generator=g)),),
                                                 generator=g).tolist(),
                          "cand_ids": torch.randint(1, 500, (4,), generator=g).tolist(),
                          "answer": int(torch.randint(0, 4, (1,), generator=g)),
                          "collision_idxs": []})
        _CACHE["tiny_tasks"] = tasks
    return mm, win_row, book_start, _CACHE["tiny_tasks"]


class TestConstantsAndSpecs(unittest.TestCase):
    def test_interface_constants(self):
        self.assertEqual(e12.K_TOKENS, 8)
        self.assertEqual(e12.K_TOKENS_WIDE, 16)
        self.assertEqual(e12.BANK_RANK, 64)
        self.assertEqual(e12.BANK_MAX_POS, 64)
        self.assertEqual(e12.BANK_ADDED_PARAMS, 227840)
        self.assertEqual(e12.MEM_POS_PARAMS, 3072)
        self.assertEqual(e12.ADDED_PARAMS, 230912)
        self.assertEqual(e12.TOTAL_PARAMS, 7017728)
        self.assertEqual(e12.PLAIN_PARAMS, 6786816)
        self.assertEqual(e12.WIDE_BANK_ADDED_PARAMS, 430592)
        self.assertEqual(e12.WIDE_MEM_POS_PARAMS, 6144)
        self.assertEqual(e12.WIDE_ADDED_PARAMS, 436736)
        self.assertEqual(e12.WIDE_TOTAL_PARAMS, 7223552)
        self.assertEqual(e12.LAM_FACT, 0.01)
        self.assertEqual(e12.N_FACT_SLOTS, 5)
        self.assertEqual(e12.WRITER_SPAN, 768)
        self.assertEqual(e12.SEED, 20261227)
        self.assertEqual(e12.DATA_SEED, 20261224)
        self.assertEqual(e12.PLAN_SEED, 20261228)
        self.assertEqual(e12.SUITE_SEED, 20261229)
        self.assertEqual(e12.MULTI_TRAIN_K, (2, 4, 8))
        self.assertEqual(e12.SLOT2_KINDS,
                         ("multi_k2", "multi_k4", "multi_k8", "distract_entity",
                          "distract_object"))
        self.assertEqual(e12.TRAIN_GAPS, (64, 192, 448))

    def test_arms_and_modes(self):
        self.assertEqual(e12.ARMS, ("e12-slot-mem", "e12-slot-mem-shuffled",
                                    "e12-cond-mem-k16", "e12-plain"))
        self.assertLessEqual(len(e12.ARMS), 4)
        self.assertEqual(e12.ARM_SPECS[e12.PRIMARY]["kind"], "cond")
        self.assertEqual(e12.ARM_SPECS[e12.PRIMARY]["write"], "slot")
        self.assertEqual(e12.ARM_SPECS[e12.SHUFFLED]["mode"], "shuffled")
        self.assertEqual(e12.ARM_SPECS[e12.WIDE]["k_tokens"], 16)
        self.assertEqual(e12.ARM_SPECS[e12.WIDE]["write"], "pooled")
        self.assertEqual(e12.ARM_SPECS[e12.PLAIN]["kind"], "plain")
        self.assertEqual(e12.ARM_SPECS[e12.PLAIN]["params"], 6786816)
        self.assertEqual(e12.FACT_MODES[e12.PRIMARY],
                         ("memory", "memoff", "shuffled_eval", "stale_eval"))
        self.assertEqual(e12.FACT_MODES[e12.SHUFFLED], ("learned", "memoff"))
        self.assertEqual(e12.FACT_MODES[e12.WIDE],
                         ("memory", "memoff", "shuffled_eval", "stale_eval"))
        self.assertEqual(e12.FACT_MODES[e12.PLAIN], ("truncated", "note"))
        for arm in e12.ARMS:
            self.assertEqual(e12.RULER_MODE_STD[arm], "plain")
        self.assertEqual(e12.RULER_PLUGS[e12.PRIMARY], ("memoff", "forced_mem"))
        self.assertEqual(e12.RULER_PLUGS[e12.WIDE], ("memoff",))

    def test_budgets_and_thresholds(self):
        self.assertEqual(e12.BUDGETS[e12.FAST]["steps"], 300)
        self.assertEqual(e12.BUDGETS[e12.FULL]["steps"], 34179)
        self.assertEqual(e12.BUDGETS[e12.FULL]["tokens_total"], 139997184)
        self.assertEqual(e12.THRESH_AXIS1, 0.60)
        self.assertEqual(e12.THRESH_AXIS2, {1: 0.90, 2: 0.80, 4: 0.60, 8: 0.40})
        self.assertEqual(e12.THRESH_AXIS3_GAP,
                         {0: 0.90, 64: 0.80, 192: 0.80, 448: 0.80, 704: 0.60})
        self.assertEqual(e12.THRESH_AXIS3_DISTRACT,
                         {"distract_entity": 0.70, "distract_object": 0.70})
        self.assertEqual(e12.THRESH_AXIS4, 0.60)
        self.assertEqual(e12.ANCHOR_TOP1_MIN, 0.90)
        self.assertEqual(e12.COLLISION_MAX_AXIS2_K8, 0.20)
        self.assertEqual(e12.COLLISION_MAX_DISTRACT, 0.15)
        self.assertEqual(e12.HOLM_M_SUITE, 4)
        self.assertEqual(e12.HOLM_M_LM, 6)
        self.assertEqual(e12.HOLM_M_HARM, 4)
        self.assertEqual(e12.SUITE_N, {"anchor": 600, "axis1": 320, "axis2": 800,
                                       "axis3_gap": 600, "axis3_distract": 400, "axis4": 200})

    def test_templates_disjoint(self):
        tq = set(e12.TRAIN_QUERY_TEMPLATE_SET)
        self.assertEqual(set(e12.HELDOUT_QUERY) & tq, set())
        self.assertEqual(len(set(e12.HELDOUT_QUERY)), 8)
        self.assertEqual(len(set(e12.TRAIN_VARIED)), 4)
        for h in e12.HELDOUT_QUERY:
            self.assertNotIn(h, tq)
        self.assertNotIn(e12.NAT_QUERY, e12.HELDOUT_QUERY)

    def test_suite_sizes(self):
        self.assertEqual(e12.AXIS1_PER_TEMPLATE * 8, e12.SUITE_N["axis1"])
        self.assertEqual(e12.AXIS2_PER_K * 4, e12.SUITE_N["axis2"])
        self.assertEqual(e12.AXIS3_PER_GAP * 5, e12.SUITE_N["axis3_gap"])
        self.assertEqual(e12.AXIS3_DISTRACT_PER_KIND * 2, e12.SUITE_N["axis3_distract"])
        self.assertEqual(e12.AXIS4_N, e12.SUITE_N["axis4"])

    def test_readonly_parent_hashes_present(self):
        for relp in ("plastic_8k_2l_e10.py", "plastic_8k_2l_e10c.py", "plastic_8k_2l_e11.py",
                     "plastic_8k_2l_e11_results_full.json",
                     "runs/plastic_8k_2l_e11/e11_suite_axis2.jsonl",
                     "runs/plastic_8k_2l_e10/plan_meta.json"):
            self.assertIn(relp, e12.PARENT_SHA256)
            self.assertIsNotNone(e12.sha_or_none(ROOT / relp), relp)


class TestModelAndInterface(unittest.TestCase):
    def test_params_tiny_and_full_match_analytic(self):
        for arm in e12.ARMS:
            m, b, cfg = _tiny(arm)
            built = sum(p.numel() for p in m.parameters()) + (b.num_params() if b is not None else 0)
            self.assertEqual(built, e12.analytic_param_breakdown(arm, tiny=True)["total"], arm)
            self.assertEqual(e12.analytic_param_breakdown(arm)["total"], e12.ARM_SPECS[arm]["params"])
        self.assertEqual(e12.analytic_param_breakdown(e12.PRIMARY)["total"], 7017728)
        self.assertEqual(e12.analytic_param_breakdown(e12.WIDE)["total"], 7223552)
        self.assertEqual(e12.analytic_param_breakdown(e12.WIDE)["added_vs_plain"], 436736)
        self.assertEqual(e12.analytic_param_breakdown(e12.PLAIN)["total"], 6786816)
        self.assertEqual(e12.analytic_param_breakdown(e12.PRIMARY)["added_vs_plain"], 230912)

    def test_init_digests_and_pins(self):
        m1, b1, _ = _full(e12.PRIMARY)
        m2_, b2, _ = _full(e12.SHUFFLED)
        mw, bw, _ = _full(e12.WIDE)
        mp, _, _ = _full(e12.PLAIN)
        d = e12.init_digest(m1, b1)
        self.assertEqual(d, e12.init_digest(m2_, b2))
        self.assertEqual(d, e12.E12_INIT_DIGEST_20261227)
        self.assertEqual(e12.init_digest(mw, bw), e12.E12_WIDE_INIT_DIGEST_20261227)
        self.assertEqual(e12._backbone_digest(m1), e12._backbone_digest(mp))
        self.assertEqual(e12._backbone_digest(m1), e12._backbone_digest(mw))
        self.assertEqual(e12._backbone_digest(mp), e12.M2_PLAIN_INIT_DIGEST_20261227)
        self.assertEqual(e12.init_digest(mp, None), e12.M2_PLAIN_INIT_DIGEST_20261227)
        out = m2.build_model("2l-p0", seed=e12.SEED, device=DEV)
        m_plain = out[0] if isinstance(out, tuple) else out
        self.assertEqual(e12.init_digest(m_plain, None), e12.M2_PLAIN_INIT_DIGEST_20261227)
        # E11 interface-unchanged checks (K=8 arms identical init stream to E10b/E10c/E11)
        m26, b26, _ = e12.build_model(e12.PRIMARY, tiny=False, seed=20261226, device=DEV)
        self.assertEqual(e12.init_digest(m26, b26), e12.E11_INIT_DIGEST_20261226)
        import plastic_8k_2l_e11 as e11m
        me, be, _ = e11m.build_model(e11m.PRIMARY, tiny=False, seed=e12.SEED, device=DEV)
        self.assertEqual(e12.init_digest(me, be), d)
        m25, b25, _ = e11m.build_model(e11m.PRIMARY, tiny=False, seed=20261225, device=DEV)
        self.assertEqual(e12.init_digest(m25, b25), e12.E10C_INIT_DIGEST_20261225)

    def test_mem_pos_and_plain_path_basics(self):
        m, b, cfg = _tiny(e12.PRIMARY)
        self.assertEqual(tuple(m.mem_pos.shape), (8, 64))
        self.assertAlmostEqual(float(m.mem_pos.detach().std()), 0.02, delta=0.01)
        self.assertIsNotNone(b)
        mw, bw, _ = _tiny(e12.WIDE)
        self.assertEqual(tuple(mw.mem_pos.shape), (16, 64))
        self.assertEqual(bw.n_tokens, 16)
        mp, bp, _ = _tiny(e12.PLAIN)
        self.assertIsNone(bp)
        self.assertFalse(hasattr(mp, "mem_pos"))

    def test_position_fix_invariants_k8_and_k16(self):
        m, b, cfg = _tiny(e12.PRIMARY)
        g = torch.Generator().manual_seed(0)
        q = torch.randint(0, e12.VOCAB, (2, 10), generator=g)
        q[1, 6:] = 0
        ql = torch.tensor([10, 6])
        T = 10
        with torch.no_grad():
            mem = torch.randn(2, 8, 64, generator=g) * 0.1
            lg, st = e12.forward_with_memory_k(m, mem, q, ql, want_attn=True)
            self.assertEqual(tuple(lg.shape), (2, 8 + T, e12.VOCAB))
            self.assertEqual(len(st), 2)
            cap = {}
            h = m.blocks[0].register_forward_pre_hook(
                lambda mod, inp: cap.setdefault("x", inp[0].detach().clone()))
            e12.forward_with_memory_k(m, mem, q, ql)
            h.remove()
            x = cap["x"]
            self.assertLess(float((x[:, :8] - (mem + m.mem_pos.unsqueeze(0))).abs().max()), 1e-6)
            self.assertLess(float((x[:, 8:] - (m.tok_emb(q) + m.pos_emb(torch.arange(T)).unsqueeze(0))).abs().max()), 1e-6)
            m2_ = copy.deepcopy(m)
            m2_.pos_emb.weight[:8] += torch.randn(8, 64, generator=g) * 0.5
            cap2 = {}
            h = m2_.blocks[0].register_forward_pre_hook(
                lambda mod, inp: cap2.setdefault("x", inp[0].detach().clone()))
            e12.forward_with_memory_k(m2_, mem, q, ql)
            h.remove()
            self.assertEqual(float((cap2["x"][:, :8] - x[:, :8]).abs().max()), 0.0)
            m3_ = copy.deepcopy(m)
            m3_.mem_pos += torch.randn(8, 64, generator=g) * 0.5
            cap3 = {}
            h = m3_.blocks[0].register_forward_pre_hook(
                lambda mod, inp: cap3.setdefault("x", inp[0].detach().clone()))
            e12.forward_with_memory_k(m3_, mem, q, ql)
            h.remove()
            self.assertEqual(float((cap3["x"][:, 8:] - x[:, 8:]).abs().max()), 0.0)
            xq = torch.randint(1, e12.VOCAB, (2, 12), generator=g)
            l0, _1, _2, _3 = m.forward_chunk(xq, state=None)
            l1, _1, _2, _3 = m3_.forward_chunk(xq, state=None)
            self.assertEqual(float((l0 - l1).abs().max()), 0.0)
            # K=16 wide
            mw, bw, _ = _tiny(e12.WIDE)
            mw16 = torch.randn(2, 16, 64, generator=g) * 0.1
            lg16 = e12.forward_with_memory_k(mw, mw16, q, ql)
            self.assertEqual(tuple(lg16.shape), (2, 16 + T, e12.VOCAB))
            capw = {}
            h = mw.blocks[0].register_forward_pre_hook(
                lambda mod, inp: capw.setdefault("x", inp[0].detach().clone()))
            e12.forward_with_memory_k(mw, mw16, q, ql)
            h.remove()
            xw = capw["x"]
            self.assertLess(float((xw[:, :16] - (mw16 + mw.mem_pos.unsqueeze(0))).abs().max()), 1e-6)
            self.assertLess(float((xw[:, 16:] - (mw.tok_emb(q) + mw.pos_emb(torch.arange(T)).unsqueeze(0))).abs().max()), 1e-6)

    def test_forward_k8_matches_e10c_bitwise(self):
        m, b, _ = _tiny(e12.PRIMARY)
        g = torch.Generator().manual_seed(1)
        q = torch.randint(0, e12.VOCAB, (2, 9), generator=g)
        ql = torch.tensor([9, 7])
        mem = torch.randn(2, 8, 64, generator=g) * 0.1
        with torch.no_grad():
            self.assertTrue(torch.equal(e12.forward_with_memory_k(m, mem, q, ql),
                                        e12.e10c.forward_with_memory(m, mem, q, ql)))

    def test_slot_writer_contract(self):
        m, b, _ = _tiny(e12.PRIMARY)
        segs_m1 = [[4, 5, 6]]
        segs3 = [[4, 5, 6], [7, 8, 9, 10], [11, 12]]
        segs8 = [[3, 4, 5, 6, 7], [8, 9, 10], [11, 12, 13, 14], [15, 16],
                 [17, 18, 19], [20, 21], [22, 23, 24, 25], [26, 27, 28]]
        with torch.no_grad():
            mem = e12.write_memory_slot(m, b, [segs_m1, segs3, segs8])
            self.assertEqual(tuple(mem.shape), (3, 8, 64))
            pooled = b.write(*e12._a_embeddings(m, [segs_m1[0]]))
            self.assertTrue(torch.equal(mem[0], pooled[0].float()))
            for j in range(3):
                sj = b.write(*e12._a_embeddings(m, [segs3[j]]))[0, j]
                self.assertLess(float((mem[1, j] - sj.float()).abs().max()), 1e-6)
            self.assertEqual(float(mem[1, 3:].abs().max()), 0.0)
            for j in range(8):
                sj = b.write(*e12._a_embeddings(m, [segs8[j]]))[0, j]
                self.assertLess(float((mem[2, j] - sj.float()).abs().max()), 1e-6)
            # arm wrapper: WIDE pooled K=16
            mw, bw, _ = _tiny(e12.WIDE)
            wids = [[4, 5, 6, 7, 8], [9, 10, 11, 12]]
            memw = e12.write_memory_arm(mw, bw, e12.WIDE, [[w] for w in wids], wids)
            self.assertEqual(tuple(memw.shape), (2, 16, 64))
            self.assertTrue(torch.equal(memw, bw.write(*e12._a_embeddings(mw, wids)).float()))
            # PRIMARY wrapper dispatches to the slot writer
            memp = e12.write_memory_arm(m, b, e12.PRIMARY, [segs_m1, segs3], [[4, 5, 6], [7, 8, 9]])
            self.assertTrue(torch.equal(memp, e12.write_memory_slot(m, b, [segs_m1, segs3])))
            # >K segments rejected
            with self.assertRaises(ValueError):
                e12.write_memory_slot(m, b, [segs8 + [[29, 30]]])

    def test_ckpt_roundtrip_all_arms(self):
        for arm in (e12.PRIMARY, e12.WIDE, e12.PLAIN):
            m, b, cfg = _tiny(arm)
            with tempfile.TemporaryDirectory() as td:
                p = Path(td) / "ckpt.pt"
                e12.save_ckpt_e11(p, m, b, None, {"step": 7, "completed": True}, cfg)
                m2_, b2_, cfg2, ck = e12.load_model_from_ckpt(p, device=DEV, eval_mode=True)
                if b is not None:
                    self.assertIsNotNone(b2_)
                    self.assertEqual(e12.init_digest(m, b), e12.init_digest(m2_, b2_))
                    self.assertEqual(int(b2_.n_tokens), int(b.n_tokens))
                else:
                    self.assertIsNone(b2_)
                    self.assertEqual(e12.init_digest(m, None), e12.init_digest(m2_, None))


class TestStepLoss(unittest.TestCase):
    def test_routing_ce_ntp_equals_e10_plain_bitwise(self):
        m, b, _ = _tiny(e12.PRIMARY)
        mm, win_row, book_start, tasks = _step_inputs()
        e10tasks = [{"a_ids": t["w_ids"], "q_ids": t["q_ids"], "cand_ids": t["cand_ids"],
                     "answer": t["answer"]} for t in tasks[:2]]
        with torch.no_grad():
            _l, info = e12.e12_step_loss(m, b, mm, win_row, book_start, tasks, DEV, e12.PRIMARY)
            _l2, info2 = e10.e10_step_loss(m, None, mm, win_row, book_start, e10tasks, DEV, "plain")
        self.assertEqual(abs(info["ce_ntp"] - info2["ce_ntp"]), 0.0)
        self.assertIn("ce_fact_slot0_syn_poss", info)
        self.assertEqual(len([k for k in info if k.startswith("ce_fact_slot")]), e12.N_FACT_SLOTS)

    def test_objective_is_linear_in_lambda(self):
        m, b, _ = _tiny(e12.PRIMARY)
        mm, win_row, book_start, tasks = _step_inputs()
        with torch.no_grad():
            l1, i1 = e12.e12_step_loss(m, b, mm, win_row, book_start, tasks, DEV, e12.PRIMARY,
                                       lam_fact=0.0, lam_ntp=1.0)
            l2, i2 = e12.e12_step_loss(m, b, mm, win_row, book_start, tasks, DEV, e12.PRIMARY,
                                       lam_fact=1.0, lam_ntp=1.0)
        self.assertAlmostEqual(float(l1), i1["ce_ntp"], places=5)
        self.assertAlmostEqual(float(l2), i2["ce_ntp"] + i2["ce_fact"], places=5)

    def test_ntp_only_gradients_no_bank_or_mempos(self):
        m, b, _ = _tiny(e12.PRIMARY)
        mm, win_row, book_start, tasks = _step_inputs()
        l, _i = e12.e12_step_loss(m, b, mm, win_row, book_start, tasks, DEV, e12.PRIMARY,
                                  lam_ntp=1.0, lam_fact=0.0)
        l.backward()
        for p in b.parameters():
            self.assertTrue(p.grad is None or float(p.grad.abs().max()) == 0.0)
        self.assertTrue(m.mem_pos.grad is None or float(m.mem_pos.grad.abs().max()) == 0.0)
        nz = sum(1 for n_, p in m.named_parameters()
                 if p.grad is not None and float(p.grad.abs().max()) > 0.0)
        self.assertGreater(nz, 5)
        m.zero_grad(set_to_none=True); b.zero_grad(set_to_none=True)

    def test_fact_only_gradients_and_detached_writer_input(self):
        m, b, _ = _tiny(e12.PRIMARY)
        mm, win_row, book_start, tasks = _step_inputs()
        l, _i = e12.e12_step_loss(m, b, mm, win_row, book_start, tasks, DEV, e12.PRIMARY,
                                  lam_ntp=0.0, lam_fact=1.0)
        l.backward()
        self.assertGreater(max(float(p.grad.abs().max()) for p in b.parameters()), 0.0)
        self.assertGreater(float(m.mem_pos.grad.abs().max()), 0.0)
        used = set()
        for t in tasks:
            used.update(t["q_ids"]); used.update(t["cand_ids"])
        g = m.tok_emb.weight.grad
        mask = torch.ones(e12.VOCAB, dtype=torch.bool)
        mask[list(used)] = False
        self.assertEqual(float(g[mask].abs().max()), 0.0)
        m.zero_grad(set_to_none=True); b.zero_grad(set_to_none=True)

    def test_plain_arm_has_no_memory_path(self):
        mp, _, _ = _tiny(e12.PLAIN)
        mm, win_row, book_start, tasks = _step_inputs()
        with torch.no_grad():
            l_pl, i_pl = e12.e12_step_loss(mp, None, mm, win_row, book_start, tasks, DEV, e12.PLAIN,
                                           want_diag=True)
        self.assertTrue(math.isfinite(float(l_pl)))
        self.assertEqual(i_pl["mem_norm"], 0.0)
        self.assertAlmostEqual(float(l_pl), i_pl["ce_ntp"] + e12.LAM_FACT * i_pl["ce_fact"], places=5)

    def test_wide_arm_step_loss_finite(self):
        mw, bw, _ = _tiny(e12.WIDE)
        mm, win_row, book_start, tasks = _step_inputs()
        with torch.no_grad():
            lw, iw = e12.e12_step_loss(mw, bw, mm, win_row, book_start, tasks, DEV, e12.WIDE,
                                       want_diag=True)
        self.assertTrue(math.isfinite(float(lw)))
        self.assertGreater(iw["mem_norm"], 0.0)
        self.assertGreater(iw["mem_task_diff"], 0.0)

    def test_shuffled_arm_equals_rotated_batch(self):
        m, b, _ = _tiny(e12.PRIMARY)
        mm, win_row, book_start, tasks = _step_inputs()
        rot = [dict(t, w_ids=tasks[(j + 1) % e12.N_FACT_SLOTS]["w_ids"],
                    seg_ids=tasks[(j + 1) % e12.N_FACT_SLOTS]["seg_ids"])
               for j, t in enumerate(tasks)]
        with torch.no_grad():
            _l, i_sh = e12.e12_step_loss(m, b, mm, win_row, book_start, tasks, DEV, e12.SHUFFLED)
            _l2, i_ro = e12.e12_step_loss(m, b, mm, win_row, book_start, rot, DEV, e12.PRIMARY)
            _l3, i_pr = e12.e12_step_loss(m, b, mm, win_row, book_start, tasks, DEV, e12.PRIMARY)
        self.assertLessEqual(abs(i_sh["ce_fact"] - i_ro["ce_fact"]), 1e-9)
        self.assertGreater(abs(i_sh["ce_fact"] - i_pr["ce_fact"]), 1e-6)

    def test_two_step_trajectory_finite_and_arms_diverge(self):
        outs = {}
        for arm in e12.ARMS:
            torch.manual_seed(3)
            m, b, _ = _tiny(arm)
            mm, win_row, book_start, tasks = _step_inputs()
            ps = list(m.parameters()) + (list(b.parameters()) if b is not None else [])
            opt = torch.optim.AdamW(ps, lr=1e-3)
            hist = []
            for s in range(2):
                opt.zero_grad(set_to_none=True)
                l, info = e12.e12_step_loss(m, b, mm, win_row, book_start, tasks, DEV, arm, step=s)
                self.assertTrue(math.isfinite(float(l)))
                l.backward()
                torch.nn.utils.clip_grad_norm_(ps, 1.0)
                opt.step()
                hist.append(float(l))
            outs[arm] = hist
        self.assertEqual(len(outs[e12.PRIMARY]), 2)
        self.assertNotEqual(outs[e12.PRIMARY], outs[e12.PLAIN])


class TestEvalModes(unittest.TestCase):
    def _tasks(self):
        if "evtasks" in _CACHE:
            return _CACHE["evtasks"]
        mm, win_row, book_start, tasks = _step_inputs()
        ev = []
        for j, t in enumerate(tasks):
            ev.append({"id": f"tiny-{j}", "suite": "tiny", "kind": "tiny", "cluster": str(j),
                       "book": str(j), "template": "tiny", "K": (3 if j == 2 else 1), "gap": 0,
                       "w_ids": t["w_ids"], "seg_ids": t["seg_ids"], "q_ids": t["q_ids"],
                       "b_ids": [0] * 256,
                       "cand_ids": t["cand_ids"], "cand_words": ["a", "b", "c", "d"],
                       "answer": t["answer"], "gold": "a", "gold_i": 0,
                       "notes_text": "Earlier note text", "query_text": "query text",
                       "collision_idxs": ([1] if j % 2 == 0 else []),
                       "stale_w_ids": (t["w_ids"] if j % 2 == 1 else None)})
        _CACHE["evtasks"] = ev
        return ev

    def test_eval_modes_rows_and_consistency(self):
        ev = self._tasks()
        m1, b1, _ = _tiny(e12.PRIMARY)
        m2_, b2, _ = _tiny(e12.SHUFFLED)
        m2_.load_state_dict(m1.state_dict()); b2.load_state_dict(b1.state_dict())
        mw, bw, _ = _tiny(e12.WIDE)
        with torch.no_grad():
            em = e12._eval_suite(m1, b1, ev, "memory", e12.PRIMARY, DEV, amp=False)
            emo = e12._eval_suite(m1, b1, ev, "memoff", e12.PRIMARY, DEV, amp=False)
            esh = e12._eval_suite(m1, b1, ev, "shuffled_eval", e12.PRIMARY, DEV, amp=False)
            elr = e12._eval_suite(m2_, b2, ev, "learned", e12.SHUFFLED, DEV, amp=False)
            est = e12._eval_suite(m1, b1, ev, "stale_eval", e12.PRIMARY, DEV, amp=False)
            etr = e12._eval_suite(m1, b1, ev, "truncated", e12.PLAIN, DEV, amp=False)
            eno = e12._eval_suite(m1, b1, ev, "note", e12.PLAIN, DEV, amp=False)
            ewm = e12._eval_suite(mw, bw, ev, "memory", e12.WIDE, DEV, amp=False)
            ewmo = e12._eval_suite(mw, bw, ev, "memoff", e12.WIDE, DEV, amp=False)
            ewsh = e12._eval_suite(mw, bw, ev, "shuffled_eval", e12.WIDE, DEV, amp=False)
        for x in (em, emo, esh, elr, est, etr, eno, ewm, ewmo, ewsh):
            self.assertEqual(len(x["rows"]), len(ev))
            self.assertIn("top1", x["summary"])
        self.assertEqual([r["pred"] for r in esh["rows"]], [r["pred"] for r in elr["rows"]])
        self.assertEqual([r["stale_kind"] for r in est["rows"]],
                         ["in_context_stale_fact" if t["stale_w_ids"] is not None else "next_task"
                          for t in ev])
        self.assertTrue(all(r["is_collision"] == int(int(r["pred"]) in set(r["collision_idxs"]))
                            for r in em["rows"]))
        Q, qlens = e12._pad_q([t["q_ids"] for t in ev], DEV)
        cands = torch.tensor([t["cand_ids"] for t in ev], dtype=torch.long)
        with torch.no_grad():
            preds = e12.plain_query_logits(m1, Q, qlens).gather(1, cands).argmax(-1).tolist()
        self.assertEqual(preds, [r["pred"] for r in emo["rows"]])
        self.assertEqual(preds, [r["pred"] for r in ewmo["rows"]])
        self.assertTrue("attn_last_L0" in em["diagnostics"])

    def test_suite_summary_collision_metrics(self):
        rows = [
            {"correct": 0, "nll_cand": 1.0, "is_collision": 1, "kind": "k", "gap": 0},
            {"correct": 1, "nll_cand": 0.5, "is_collision": 0, "kind": "k", "gap": 0},
            {"correct": 0, "nll_cand": 2.0, "is_collision": 0, "kind": "k", "gap": 0},
            {"correct": 0, "nll_cand": 1.5, "is_collision": 1, "kind": "k", "gap": 0},
        ]
        s = e12._suite_summary(rows)
        self.assertEqual(s["n"], 4)
        self.assertAlmostEqual(s["collision_rate"], 0.5)
        self.assertAlmostEqual(s["collision_share_of_errors"], 2 / 3, places=3)
        self.assertAlmostEqual(s["top1"], 0.25)
        s2 = e12._suite_summary([dict(r, correct=1) for r in rows])
        self.assertIsNone(s2["collision_share_of_errors"])


class TestBuildersAndTaskbed(unittest.TestCase):
    def test_absent_places_and_cand_order(self):
        pid = e12.place_id_list()
        filler = [0, 1, 2, pid[0], pid[1], 3]
        absent = e12._absent_places(filler)
        self.assertNotIn(0, absent)
        self.assertNotIn(1, absent)
        self.assertEqual(len(absent), len(e12.PLACE_POOL) - 2)
        rng = np.random.default_rng(0)
        for _ in range(20):
            gi = int(absent[int(rng.integers(len(absent)))])
            co, ans = e12._cand_order(absent, rng, gi)
            self.assertEqual(len(set(co)), 4)
            self.assertEqual(co[ans], gi)
            self.assertIn(gi, co)

    def test_frozen_e11_suites_exist_and_segments(self):
        if not all(e12.SUITE_FILE[s].exists() for s in e12.SUITES_E11):
            self.skipTest("frozen E11 suites not present")
        for s in e12.SUITES_E11:
            self.assertEqual(e12.sha_or_none(e12.SUITE_FILE[s]), e12.SUITE_SHA256[s], s)
        suites = {s: e12.load_e12_suite(s) for s in e12.SUITES_E11}
        chk, probs, stats = e12._suite_checks(suites)
        self.assertEqual(probs, [])
        segc, segp, segstats = e12._segment_checks(suites)
        self.assertEqual(segp, [], segp)
        self.assertEqual(segstats["n_multi_tasks"], 1000)
        for s in e12.SUITES_E11:
            self.assertEqual(stats[s]["structural_bad"], 0)
            self.assertLessEqual(stats[s]["writer_len_max"], e12.WRITER_SPAN)
            self.assertLessEqual(stats[s]["q_len_max"], e12.CTX)
        # K=1 tasks are single-segment; K>=2 tasks carry K segments
        for t in suites["axis2"]:
            self.assertEqual(len(t["seg_ids"]), 1 if t["K"] == 1 else t["K"])
        for t in suites["axis3_distract"]:
            self.assertEqual(len(t["seg_ids"]), 2)

    def test_anchor_tasks_frozen(self):
        at = e12.load_anchor_tasks()
        self.assertEqual(len(at), 600)
        self.assertTrue(all(len(t["b_ids"]) == 256 for t in at))
        self.assertTrue(all(t["seg_ids"] == [list(t["w_ids"])] for t in at))
        self.assertEqual(sum(1 for t in at if t["kind"] == "synthetic"), 400)
        self.assertEqual(sum(1 for t in at if t["kind"] == "natural"), 200)

    def test_plan_tasks_materialization(self):
        if not e12.PLAN_NPZ.exists():
            self.skipTest("E12 plan not built yet")
        plan = e12.load_e12_plan()
        self.assertEqual(int(plan["steps"]), e12.PLAN_STEPS)
        for s in (0, 1, 2, 3, 4, 100, 34178):
            ts = e12.e12_tasks_for_step(plan, s)
            self.assertEqual([t["slot_name"] for t in ts], list(e12.TRAIN_SLOT_NAMES))
            kind = e12.SLOT2_KINDS[s % 5]
            self.assertEqual(ts[2]["meta"]["slot2_kind"], kind)
            if kind.startswith("multi_k"):
                kf = e12.MULTI_TRAIN_K[e12.SLOT2_KINDS.index(kind)]
                self.assertEqual(ts[2]["meta"]["K"], kf)
                self.assertEqual(len(ts[2]["seg_ids"]), kf)
            else:
                self.assertEqual(ts[2]["meta"]["K"], 2)
                self.assertEqual(len(set(tuple(x) for x in ts[2]["seg_ids"])), 2)
                pairs = ts[2]["meta"]["pairs"]
                if kind == "distract_entity":
                    self.assertEqual(pairs[0][0], pairs[1][0])
                    self.assertNotEqual(pairs[0][1], pairs[1][1])
                else:
                    self.assertEqual(pairs[0][1], pairs[1][1])
                    self.assertNotEqual(pairs[0][0], pairs[1][0])
            self.assertEqual(ts[4]["meta"]["gap"], e12.TRAIN_GAPS[s % 3])
            for t in ts:
                self.assertLessEqual(len(t["w_ids"]), e12.WRITER_SPAN)
                self.assertLessEqual(len(t["q_ids"]), e12.CTX)
                self.assertEqual(len(set(t["cand_ids"])), 4)
                self.assertTrue(0 <= t["answer"] < 4)
                self.assertGreaterEqual(len(t["seg_ids"]), 1)
                self.assertLessEqual(len(t["seg_ids"]), 8)
                for seg in t["seg_ids"]:
                    self.assertGreater(len(seg), 0)
                    if len(t["seg_ids"]) >= 2:      # per-fact slot segments (multi/distract)
                        self.assertLessEqual(len(seg), e12.MAX_SEG_TOKENS)
                    else:                            # pooled single segment (E11 writer, incl. gap)
                        self.assertLessEqual(len(seg), e12.WRITER_SPAN)
                self.assertTrue(e12.place_id_list()[e12.PLACE_POOL.index(t["cand_words"][t["answer"]])]
                                == t["cand_ids"][t["answer"]])

    def test_leakage_and_audit_if_present(self):
        if e12.LEAK_PATH.exists():
            lk = e12._read_json(e12.LEAK_PATH)
            self.assertEqual(lk["train_plan_streams_with_heldout_shingle"], 0)
            self.assertEqual(lk["train_plan_tail_candidate_hits"], 0)
            self.assertEqual(lk["train_plan_multi_structure_violations"], 0)
            self.assertEqual(lk["train_plan_segment_violations"], 0)
            self.assertEqual(lk["suite_wq_tasks_half_covered_in_train_bin"], 0)
            self.assertEqual(lk["suite_wq_train_bin_matching_shingles"], 0)
        if e12.AUDIT_PATH.exists():
            au = e12._read_json(e12.AUDIT_PATH)
            self.assertTrue(au["all_ok"], au.get("problems"))
            self.assertEqual(au["own_files_sha256"].get(e12.MODULE),
                             e12.sha_or_none(ROOT / e12.MODULE))

    def test_reading_cascade(self):
        ok_thr = {k: True for k in ("axis1", "axis2", "axis3_gap", "axis3_distract", "axis4")}
        ok_clr = dict(ok_thr)
        ok_col = {"axis2_k8": True, "distract": True}
        r = e12.e12_reading(False, True, True, ok_thr, ok_clr, ok_col, False)
        self.assertEqual(r["reading"], e12.READ_GENERALIZES)
        self.assertEqual(r["failed_axes"], [])
        r = e12.e12_reading(True, False, False, dict(ok_thr, axis1=False), ok_clr, ok_col, False)
        self.assertEqual(r["reading"], e12.READ_LANG_HARM)
        self.assertIn("anchor", r["failed_axes"])
        r = e12.e12_reading(False, False, True, ok_thr, ok_clr, ok_col, False)
        self.assertEqual(r["reading"], e12.READ_ANCHOR_FAILED)
        r = e12.e12_reading(False, True, False, ok_thr, ok_clr, ok_col, False)
        self.assertEqual(r["reading"], e12.READ_SINGLEFACT_REGRESSION)
        r = e12.e12_reading(False, True, True, ok_thr, ok_clr,
                            {"axis2_k8": True, "distract": False}, False)
        self.assertEqual(r["reading"], e12.READ_BINDING_FAILED)
        r = e12.e12_reading(False, True, True, dict(ok_thr, axis2=False), ok_clr, ok_col, True)
        self.assertEqual(r["reading"], e12.READ_K16_ONLY)
        r = e12.e12_reading(False, True, True, dict(ok_thr, axis2=False), ok_clr, ok_col, False)
        self.assertEqual(r["reading"], e12.READ_SLOT_MEM_FAILED)
        r = e12.e12_reading(False, True, True, ok_thr, dict(ok_clr, axis4=False), ok_col, False)
        self.assertEqual(r["reading"], e12.READ_UNCLEARED)

    def test_interface_checks_all_ok(self):
        chk, probs = e12._interface_checks(tiny=True)
        self.assertEqual(probs, [], probs)
        for k in ("init_pins", "init_e12_at_20261226_equals_e11",
                  "init_equals_e11_module_at_seed", "routing_ce_ntp_equals_e10_plain_bitwise",
                  "slot_writer_single_segment_equals_pooled",
                  "slot_writer_fact_j_into_slot_j_and_absent_zero",
                  "forward_k8_equals_e10c_forward_bitwise", "wide_forward_shape",
                  "reading_rules"):
            self.assertTrue(chk[k]["ok"], (k, chk[k]))

    def test_stats_helpers(self):
        self.assertAlmostEqual(e12.e10c.fisher_two_sided(10, 0, 0, 10), 0.0000108, places=6)
        self.assertEqual(len(e12.sc.holm([0.01, 0.04, 0.03])), 3)


if __name__ == "__main__":
    unittest.main()
