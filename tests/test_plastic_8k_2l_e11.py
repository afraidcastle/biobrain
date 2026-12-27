"""CPU unit tests for E11 — generalization stress test of the replicated selective memory-token
interface at 2L/8k (card t_16d3eebf).  Run: python3.13 -m unittest tests.test_plastic_8k_2l_e11 -v
"""
from __future__ import annotations

import copy
import json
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
import plastic_8k_2l_e11 as e11  # noqa: E402

DEV = torch.device("cpu")
_CACHE = {}


def _tiny(arm):
    key = ("tiny", arm)
    if key not in _CACHE:
        _CACHE[key] = e11.build_model(arm, tiny=True, seed=e11.SEED, device=DEV)
    return _CACHE[key]


def _full(arm):
    key = ("full", arm)
    if key not in _CACHE:
        _CACHE[key] = e11.build_model(arm, tiny=False, seed=e11.SEED, device=DEV)
    return _CACHE[key]


def _step_inputs(tasks=None):
    if "step" not in _CACHE:
        win = p8.load_windows()
        boundaries = e11._read_json(p8.BOUNDARIES_PATH)["boundaries"]
        book_start = {int(b["book_id"]): int(b["tok_start"]) for b in boundaries}
        mm = np.memmap(p8.TRAIN_BIN, dtype=np.uint16, mode="r")
        _CACHE["step"] = (mm, win["steps_data"][0], book_start)
    mm, win_row, book_start = _CACHE["step"]
    if tasks is None:
        if "tiny_tasks" not in _CACHE:
            g = torch.Generator().manual_seed(11)
            tasks = []
            for j in range(e11.N_FACT_SLOTS):
                tasks.append({"slot": j, "slot_name": e11.TRAIN_SLOT_NAMES[j], "kind": "tiny",
                              "w_ids": torch.randint(1, 500, (int(torch.randint(4, 12, (1,), generator=g)),),
                                                     generator=g).tolist(),
                              "q_ids": torch.randint(1, 500, (int(torch.randint(3, 8, (1,), generator=g)),),
                                                     generator=g).tolist(),
                              "cand_ids": torch.randint(1, 500, (4,), generator=g).tolist(),
                              "answer": int(torch.randint(0, 4, (1,), generator=g)),
                              "collision_idxs": []})
            _CACHE["tiny_tasks"] = tasks
        tasks = _CACHE["tiny_tasks"]
    return mm, win_row, book_start, tasks


class TestConstantsAndSpecs(unittest.TestCase):
    def test_interface_constants(self):
        self.assertEqual(e11.K_TOKENS, 8)
        self.assertEqual(e11.BANK_RANK, 64)
        self.assertEqual(e11.BANK_MAX_POS, 64)
        self.assertEqual(e11.BANK_ADDED_PARAMS, 227840)
        self.assertEqual(e11.MEM_POS_PARAMS, 3072)
        self.assertEqual(e11.ADDED_PARAMS, 230912)
        self.assertEqual(e11.TOTAL_PARAMS, 7017728)
        self.assertEqual(e11.PLAIN_PARAMS, 6786816)
        self.assertEqual(e11.LAM_FACT, 0.01)
        self.assertEqual(e11.N_FACT_SLOTS, 5)
        self.assertEqual(e11.WRITER_SPAN, 768)
        self.assertEqual(e11.SEED, 20261226)
        self.assertEqual(e11.DATA_SEED, 20261224)
        self.assertEqual(e11.PLAN_SEED, 20261227)
        self.assertEqual(e11.SUITE_SEED, 20261228)
        self.assertEqual(e11.MULTI_TRAIN_K, (2, 4))
        self.assertEqual(e11.TRAIN_GAPS, (64, 192, 448))

    def test_arms_and_modes(self):
        self.assertEqual(e11.ARMS, ("e11-cond-mem", "e11-cond-mem-shuffled", "e11-plain"))
        self.assertLessEqual(len(e11.ARMS), 4)
        self.assertEqual(e11.ARM_SPECS[e11.PRIMARY]["kind"], "cond")
        self.assertEqual(e11.ARM_SPECS[e11.SHUFFLED]["mode"], "shuffled")
        self.assertEqual(e11.ARM_SPECS[e11.PLAIN]["kind"], "plain")
        self.assertEqual(e11.ARM_SPECS[e11.PLAIN]["params"], 6786816)
        self.assertEqual(e11.FACT_MODES[e11.PRIMARY],
                         ("memory", "memoff", "shuffled_eval", "stale_eval"))
        self.assertEqual(e11.FACT_MODES[e11.SHUFFLED], ("learned", "memoff"))
        self.assertEqual(e11.FACT_MODES[e11.PLAIN], ("truncated", "note"))
        for arm in e11.ARMS:
            self.assertEqual(e11.RULER_MODE_STD[arm], "plain")
        self.assertEqual(e11.RULER_PLUGS[e11.PRIMARY], ("memoff", "forced_mem"))

    def test_budgets_and_thresholds(self):
        self.assertEqual(e11.BUDGETS[e11.FAST]["steps"], 300)
        self.assertEqual(e11.BUDGETS[e11.FULL]["steps"], 34179)
        self.assertEqual(e11.BUDGETS[e11.FULL]["tokens_total"], 139997184)
        self.assertEqual(e11.THRESH_AXIS1, 0.60)
        self.assertEqual(e11.THRESH_AXIS2, {1: 0.90, 2: 0.80, 4: 0.60, 8: 0.40})
        self.assertEqual(e11.THRESH_AXIS3_GAP, {0: 0.90, 64: 0.80, 192: 0.80, 448: 0.80, 704: 0.60})
        self.assertEqual(e11.THRESH_AXIS3_DISTRACT, {"distract_entity": 0.70, "distract_object": 0.70})
        self.assertEqual(e11.THRESH_AXIS4, 0.60)
        self.assertEqual(e11.ANCHOR_TOP1_MIN, 0.90)
        self.assertEqual(e11.COLLISION_MAX_AXIS2_K8, 0.20)
        self.assertEqual(e11.COLLISION_MAX_DISTRACT, 0.15)
        self.assertEqual(e11.SUITE_N, {"anchor": 600, "axis1": 320, "axis2": 800,
                                      "axis3_gap": 600, "axis3_distract": 400, "axis4": 200})

    def test_templates_disjoint(self):
        tq = set(e11.TRAIN_QUERY_TEMPLATE_SET)
        self.assertEqual(set(e11.HELDOUT_QUERY) & tq, set())
        self.assertEqual(len(set(e11.HELDOUT_QUERY)), 8)
        self.assertEqual(len(set(e11.TRAIN_VARIED)), 4)
        for h in e11.HELDOUT_QUERY:
            self.assertNotIn(h, tq)
        self.assertNotIn(e11.NAT_QUERY, e11.HELDOUT_QUERY)

    def test_suite_sizes(self):
        self.assertEqual(e11.AXIS1_PER_TEMPLATE * 8, e11.SUITE_N["axis1"])
        self.assertEqual(e11.AXIS2_PER_K * 4, e11.SUITE_N["axis2"])
        self.assertEqual(e11.AXIS3_PER_GAP * 5, e11.SUITE_N["axis3_gap"])
        self.assertEqual(e11.AXIS3_DISTRACT_PER_KIND * 2, e11.SUITE_N["axis3_distract"])
        self.assertEqual(e11.AXIS4_N, e11.SUITE_N["axis4"])

    def test_readonly_parent_hashes_present(self):
        for relp in ("plastic_8k_2l_e10.py", "plastic_8k_2l_e10c.py",
                     "plastic_8k_2l_e10c_results_full.json", "runs/plastic_8k_2l_e10/plan_meta.json"):
            self.assertIn(relp, e11.PARENT_SHA256)
            self.assertIsNotNone(e11.sha_or_none(ROOT / relp), relp)


class TestModelAndInterface(unittest.TestCase):
    def test_params_tiny_and_full_match_analytic(self):
        for arm in e11.ARMS:
            m, b, cfg = _tiny(arm)
            built = sum(p.numel() for p in m.parameters()) + (b.num_params() if b is not None else 0)
            self.assertEqual(built, e11.analytic_param_breakdown(arm, tiny=True)["total"], arm)
            self.assertEqual(e11.analytic_param_breakdown(arm)["total"], e11.ARM_SPECS[arm]["params"])
        self.assertEqual(e11.analytic_param_breakdown(e11.PRIMARY)["total"], 7017728)
        self.assertEqual(e11.analytic_param_breakdown(e11.PLAIN)["total"], 6786816)
        self.assertEqual(e11.analytic_param_breakdown(e11.PRIMARY)["added_vs_plain"], 230912)

    def test_init_digests_and_pins(self):
        m1, b1, _ = _full(e11.PRIMARY)
        m2_, b2, _ = _full(e11.SHUFFLED)
        mp, _, _ = _full(e11.PLAIN)
        d = e11.init_digest(m1, b1)
        self.assertEqual(d, e11.init_digest(m2_, b2))
        self.assertEqual(d, e11.E11_INIT_DIGEST_20261226)
        self.assertEqual(e11._backbone_digest(m1), e11._backbone_digest(mp))
        self.assertEqual(e11._backbone_digest(mp), e11.M2_PLAIN_INIT_DIGEST_20261226)
        self.assertEqual(e11.init_digest(mp, None), e11.M2_PLAIN_INIT_DIGEST_20261226)
        out = m2.build_model("2l-p0", seed=e11.SEED, device=DEV)
        m_plain = out[0] if isinstance(out, tuple) else out
        self.assertEqual(e11.init_digest(m_plain, None), e11.M2_PLAIN_INIT_DIGEST_20261226)
        # E10c interface-unchanged check
        m25, b25, _ = e11.build_model(e11.PRIMARY, tiny=False, seed=20261225, device=DEV)
        self.assertEqual(e11.init_digest(m25, b25), e11.E10C_INIT_DIGEST_20261225)

    def test_mem_pos_and_plain_path_basics(self):
        m, b, cfg = _tiny(e11.PRIMARY)
        self.assertEqual(tuple(m.mem_pos.shape), (8, 64))
        self.assertAlmostEqual(float(m.mem_pos.detach().std()), 0.02, delta=0.01)
        self.assertIsNotNone(b)
        mp, bp, _ = _tiny(e11.PLAIN)
        self.assertIsNone(bp)
        self.assertFalse(hasattr(mp, "mem_pos"))

    def test_position_fix_invariants(self):
        m, b, cfg = _tiny(e11.PRIMARY)
        g = torch.Generator().manual_seed(0)
        q = torch.randint(0, e11.VOCAB, (2, 10), generator=g)
        q[1, 6:] = 0
        ql = torch.tensor([10, 6])
        T = 10
        with torch.no_grad():
            mem = torch.randn(2, 8, 64, generator=g) * 0.1
            lg, st = e11.forward_with_memory(m, mem, q, ql, want_attn=True)
            self.assertEqual(tuple(lg.shape), (2, 8 + T, e11.VOCAB))
            self.assertEqual(len(st), 2)
            cap = {}
            h = m.blocks[0].register_forward_pre_hook(
                lambda mod, inp: cap.setdefault("x", inp[0].detach().clone()))
            e11.forward_with_memory(m, mem, q, ql)
            h.remove()
            x = cap["x"]
            self.assertLess(float((x[:, :8] - (mem + m.mem_pos.unsqueeze(0))).abs().max()), 1e-6)
            self.assertLess(float((x[:, 8:] - (m.tok_emb(q) + m.pos_emb(torch.arange(T)).unsqueeze(0))).abs().max()), 1e-6)
            # pos_emb rows 0..7 do not touch the memory slice
            m2_ = copy.deepcopy(m)
            m2_.pos_emb.weight[:8] += torch.randn(8, 64, generator=g) * 0.5
            cap2 = {}
            h = m2_.blocks[0].register_forward_pre_hook(
                lambda mod, inp: cap2.setdefault("x", inp[0].detach().clone()))
            e11.forward_with_memory(m2_, mem, q, ql)
            h.remove()
            self.assertEqual(float((cap2["x"][:, :8] - x[:, :8]).abs().max()), 0.0)
            # mem_pos does not touch the query slice or the plain path
            m3_ = copy.deepcopy(m)
            m3_.mem_pos += torch.randn(8, 64, generator=g) * 0.5
            cap3 = {}
            h = m3_.blocks[0].register_forward_pre_hook(
                lambda mod, inp: cap3.setdefault("x", inp[0].detach().clone()))
            e11.forward_with_memory(m3_, mem, q, ql)
            h.remove()
            self.assertEqual(float((cap3["x"][:, 8:] - x[:, 8:]).abs().max()), 0.0)
            xq = torch.randint(1, e11.VOCAB, (2, 12), generator=g)
            l0, _1, _2, _3 = m.forward_chunk(xq, state=None)
            l1, _1, _2, _3 = m3_.forward_chunk(xq, state=None)
            self.assertEqual(float((l0 - l1).abs().max()), 0.0)

    def test_ckpt_roundtrip_and_plain_ckpt(self):
        for arm in (e11.PRIMARY, e11.PLAIN):
            m, b, cfg = _tiny(arm)
            with tempfile.TemporaryDirectory() as td:
                p = Path(td) / "ckpt.pt"
                e11.save_ckpt_e11(p, m, b, None, {"step": 7, "completed": True}, cfg)
                m2_, b2_, cfg2, ck = e11.load_model_from_ckpt(p, device=DEV, eval_mode=True)
                if b is not None:
                    self.assertIsNotNone(b2_)
                    self.assertEqual(e11.init_digest(m, b), e11.init_digest(m2_, b2_))
                else:
                    self.assertIsNone(b2_)
                    self.assertEqual(e11.init_digest(m, None), e11.init_digest(m2_, None))


class TestStepLoss(unittest.TestCase):
    def test_routing_ce_ntp_equals_e10_plain_bitwise(self):
        m, b, _ = _tiny(e11.PRIMARY)
        mm, win_row, book_start, tasks = _step_inputs()
        e10tasks = [{"a_ids": t["w_ids"], "q_ids": t["q_ids"], "cand_ids": t["cand_ids"],
                     "answer": t["answer"]} for t in tasks[:2]]
        with torch.no_grad():
            _l, info = e11.e11_step_loss(m, b, mm, win_row, book_start, tasks, DEV, e11.PRIMARY)
            _l2, info2 = e10.e10_step_loss(m, None, mm, win_row, book_start, e10tasks, DEV, "plain")
        self.assertEqual(abs(info["ce_ntp"] - info2["ce_ntp"]), 0.0)
        self.assertIn("ce_fact_slot0_syn_poss", info)
        self.assertEqual(len([k for k in info if k.startswith("ce_fact_slot")]), e11.N_FACT_SLOTS)

    def test_objective_is_linear_in_lambda(self):
        m, b, _ = _tiny(e11.PRIMARY)
        mm, win_row, book_start, tasks = _step_inputs()
        with torch.no_grad():
            l1, i1 = e11.e11_step_loss(m, b, mm, win_row, book_start, tasks, DEV, e11.PRIMARY,
                                       lam_fact=0.0, lam_ntp=1.0)
            l2, i2 = e11.e11_step_loss(m, b, mm, win_row, book_start, tasks, DEV, e11.PRIMARY,
                                       lam_fact=1.0, lam_ntp=1.0)
        self.assertAlmostEqual(float(l1), i1["ce_ntp"], places=5)
        self.assertAlmostEqual(float(l2), i2["ce_ntp"] + i2["ce_fact"], places=5)

    def test_ntp_only_gradients_no_bank_or_mempos(self):
        m, b, _ = _tiny(e11.PRIMARY)
        mm, win_row, book_start, tasks = _step_inputs()
        l, _i = e11.e11_step_loss(m, b, mm, win_row, book_start, tasks, DEV, e11.PRIMARY,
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
        m, b, _ = _tiny(e11.PRIMARY)
        mm, win_row, book_start, tasks = _step_inputs()
        l, _i = e11.e11_step_loss(m, b, mm, win_row, book_start, tasks, DEV, e11.PRIMARY,
                                  lam_ntp=0.0, lam_fact=1.0)
        l.backward()
        self.assertGreater(max(float(p.grad.abs().max()) for p in b.parameters()), 0.0)
        self.assertGreater(float(m.mem_pos.grad.abs().max()), 0.0)
        used = set()
        for t in tasks:
            used.update(t["q_ids"]); used.update(t["cand_ids"])
        g = m.tok_emb.weight.grad
        mask = torch.ones(e11.VOCAB, dtype=torch.bool)
        mask[list(used)] = False
        self.assertEqual(float(g[mask].abs().max()), 0.0)
        m.zero_grad(set_to_none=True); b.zero_grad(set_to_none=True)

    def test_plain_arm_has_no_memory_path(self):
        mp, _, _ = _tiny(e11.PLAIN)
        mm, win_row, book_start, tasks = _step_inputs()
        with torch.no_grad():
            l_pl, i_pl = e11.e11_step_loss(mp, None, mm, win_row, book_start, tasks, DEV, e11.PLAIN,
                                           want_diag=True)
        self.assertTrue(math.isfinite(float(l_pl)))
        self.assertEqual(i_pl["mem_norm"], 0.0)
        self.assertAlmostEqual(float(l_pl), i_pl["ce_ntp"] + e11.LAM_FACT * i_pl["ce_fact"], places=5)

    def test_shuffled_arm_equals_rotated_batch(self):
        m, b, _ = _tiny(e11.PRIMARY)
        mm, win_row, book_start, tasks = _step_inputs()
        rot = [dict(t, w_ids=tasks[(j + 1) % e11.N_FACT_SLOTS]["w_ids"]) for j, t in enumerate(tasks)]
        with torch.no_grad():
            _l, i_sh = e11.e11_step_loss(m, b, mm, win_row, book_start, tasks, DEV, e11.SHUFFLED)
            _l2, i_ro = e11.e11_step_loss(m, b, mm, win_row, book_start, rot, DEV, e11.PRIMARY)
            _l3, i_pr = e11.e11_step_loss(m, b, mm, win_row, book_start, tasks, DEV, e11.PRIMARY)
        self.assertLessEqual(abs(i_sh["ce_fact"] - i_ro["ce_fact"]), 1e-9)
        self.assertGreater(abs(i_sh["ce_fact"] - i_pr["ce_fact"]), 1e-6)

    def test_two_step_trajectory_finite_and_arms_diverge(self):
        outs = {}
        for arm in e11.ARMS:
            torch.manual_seed(3)
            m, b, _ = _tiny(arm)
            mm, win_row, book_start, tasks = _step_inputs()
            ps = list(m.parameters()) + (list(b.parameters()) if b is not None else [])
            opt = torch.optim.AdamW(ps, lr=1e-3)
            hist = []
            for s in range(2):
                opt.zero_grad(set_to_none=True)
                l, info = e11.e11_step_loss(m, b, mm, win_row, book_start, tasks, DEV, arm, step=s)
                self.assertTrue(math.isfinite(float(l)))
                l.backward()
                torch.nn.utils.clip_grad_norm_(ps, 1.0)
                opt.step()
                hist.append(float(l))
            outs[arm] = hist
        self.assertEqual(len(outs[e11.PRIMARY]), 2)
        self.assertNotEqual(outs[e11.PRIMARY], outs[e11.PLAIN])


class TestEvalModes(unittest.TestCase):
    def _tasks(self):
        if "evtasks" in _CACHE:
            return _CACHE["evtasks"]
        mm, win_row, book_start, tasks = _step_inputs()
        ev = []
        for j, t in enumerate(tasks):
            ev.append({"id": f"tiny-{j}", "suite": "tiny", "kind": "tiny", "cluster": str(j),
                       "book": str(j), "template": "tiny", "K": 1, "gap": 0,
                       "w_ids": t["w_ids"], "q_ids": t["q_ids"], "b_ids": [0] * 256,
                       "cand_ids": t["cand_ids"], "cand_words": ["a", "b", "c", "d"],
                       "answer": t["answer"], "gold": "a", "gold_i": 0,
                       "notes_text": "Earlier note text", "query_text": "query text",
                       "collision_idxs": ([1] if j % 2 == 0 else []),
                       "stale_w_ids": (t["w_ids"] if j % 2 == 1 else None)})
        _CACHE["evtasks"] = ev
        return ev

    def test_eval_modes_rows_and_consistency(self):
        ev = self._tasks()
        m1, b1, _ = _tiny(e11.PRIMARY)
        m2_, b2, _ = _tiny(e11.SHUFFLED)
        m2_.load_state_dict(m1.state_dict()); b2.load_state_dict(b1.state_dict())
        with torch.no_grad():
            em = e11._eval_suite(m1, b1, ev, "memory", e11.PRIMARY, DEV, amp=False)
            emo = e11._eval_suite(m1, b1, ev, "memoff", e11.PRIMARY, DEV, amp=False)
            esh = e11._eval_suite(m1, b1, ev, "shuffled_eval", e11.PRIMARY, DEV, amp=False)
            elr = e11._eval_suite(m2_, b2, ev, "learned", e11.SHUFFLED, DEV, amp=False)
            est = e11._eval_suite(m1, b1, ev, "stale_eval", e11.PRIMARY, DEV, amp=False)
            etr = e11._eval_suite(m1, b1, ev, "truncated", e11.PLAIN, DEV, amp=False)
            eno = e11._eval_suite(m1, b1, ev, "note", e11.PLAIN, DEV, amp=False)
        for x in (em, emo, esh, elr, est, etr, eno):
            self.assertEqual(len(x["rows"]), len(ev))
            self.assertIn("top1", x["summary"])
        self.assertEqual([r["pred"] for r in esh["rows"]], [r["pred"] for r in elr["rows"]])
        self.assertEqual([r["stale_kind"] for r in est["rows"]],
                         ["in_context_stale_fact" if t["stale_w_ids"] is not None else "next_task"
                          for t in ev])
        self.assertTrue(all(r["is_collision"] == int(int(r["pred"]) in set(r["collision_idxs"]))
                            for r in em["rows"]))
        Q, qlens = e11._pad_q([t["q_ids"] for t in ev], DEV)
        cands = torch.tensor([t["cand_ids"] for t in ev], dtype=torch.long)
        with torch.no_grad():
            preds = e11.plain_query_logits(m1, Q, qlens).gather(1, cands).argmax(-1).tolist()
        self.assertEqual(preds, [r["pred"] for r in emo["rows"]])
        self.assertTrue("attn_last_L0" in em["diagnostics"])

    def test_suite_summary_collision_metrics(self):
        rows = [
            {"correct": 0, "nll_cand": 1.0, "is_collision": 1, "kind": "k", "gap": 0},
            {"correct": 1, "nll_cand": 0.5, "is_collision": 0, "kind": "k", "gap": 0},
            {"correct": 0, "nll_cand": 2.0, "is_collision": 0, "kind": "k", "gap": 0},
            {"correct": 0, "nll_cand": 1.5, "is_collision": 1, "kind": "k", "gap": 0},
        ]
        s = e11._suite_summary(rows)
        self.assertEqual(s["n"], 4)
        self.assertAlmostEqual(s["collision_rate"], 0.5)
        self.assertAlmostEqual(s["collision_share_of_errors"], 2 / 3, places=3)
        self.assertAlmostEqual(s["top1"], 0.25)
        s2 = e11._suite_summary([dict(r, correct=1) for r in rows])
        self.assertIsNone(s2["collision_share_of_errors"])


class TestBuildersAndTaskbed(unittest.TestCase):
    def test_absent_places_and_cand_order(self):
        pid = e11.place_id_list()
        filler = [0, 1, 2, pid[0], pid[1], 3]
        absent = e11._absent_places(filler)
        self.assertNotIn(0, absent)
        self.assertNotIn(1, absent)
        self.assertEqual(len(absent), len(e11.PLACE_POOL) - 2)
        rng = np.random.default_rng(0)
        for _ in range(20):
            gi = int(absent[int(rng.integers(len(absent)))])
            co, ans = e11._cand_order(absent, rng, gi)
            self.assertEqual(len(set(co)), 4)
            self.assertEqual(co[ans], gi)
            self.assertIn(gi, co)

    def test_suites_exist_and_structural_checks(self):
        if not all(e11.SUITE_FILE[s].exists() for s in e11.SUITES_E11):
            self.skipTest("E11 suites not built yet")
        suites = {s: e11.load_e11_suite(s) for s in e11.SUITES_E11}
        chk, probs, stats = e11._suite_checks(suites)
        self.assertEqual(probs, [])
        self.assertEqual(stats["axis1"]["n"], 320)
        self.assertEqual(stats["axis2"]["n"], 800)
        self.assertEqual(stats["axis3_gap"]["n"], 600)
        self.assertEqual(stats["axis3_distract"]["n"], 400)
        self.assertEqual(stats["axis4"]["n"], 200)
        for s in e11.SUITES_E11:
            self.assertEqual(stats[s]["structural_bad"], 0)
            self.assertLessEqual(stats[s]["writer_len_max"], e11.WRITER_SPAN)
            self.assertLessEqual(stats[s]["q_len_max"], e11.CTX)

    def test_anchor_tasks_frozen(self):
        if not e11.SUITE_FILE[e11.SUITE_AXIS1].exists():
            self.skipTest("E11 suites not built yet")
        at = e11.load_anchor_tasks()
        self.assertEqual(len(at), 600)
        self.assertTrue(all(len(t["b_ids"]) == 256 for t in at))
        self.assertEqual(sum(1 for t in at if t["kind"] == "synthetic"), 400)
        self.assertEqual(sum(1 for t in at if t["kind"] == "natural"), 200)

    def test_plan_tasks_materialization(self):
        if not e11.PLAN_NPZ.exists():
            self.skipTest("E11 plan not built yet")
        plan = e11.load_e11_plan()
        self.assertEqual(int(plan["steps"]), e11.PLAN_STEPS)
        for s in (0, 1, 2, 3, 100, 34178):
            ts = e11.e11_tasks_for_step(plan, s)
            self.assertEqual([t["slot_name"] for t in ts], list(e11.TRAIN_SLOT_NAMES))
            self.assertEqual(ts[2]["meta"]["K"], e11.MULTI_TRAIN_K[s % 2])
            self.assertEqual(ts[4]["meta"]["gap"], e11.TRAIN_GAPS[s % 3])
            for t in ts:
                self.assertLessEqual(len(t["w_ids"]), e11.WRITER_SPAN)
                self.assertLessEqual(len(t["q_ids"]), e11.CTX)
                self.assertEqual(len(set(t["cand_ids"])), 4)
                self.assertEqual(t["cand_ids"][t["answer"]], t["cand_ids"][t["answer"]])
                self.assertTrue(0 <= t["answer"] < 4)
                self.assertTrue(e11.place_id_list()[e11.PLACE_POOL.index(t["cand_words"][t["answer"]])]
                                == t["cand_ids"][t["answer"]])

    def test_leakage_and_audit_if_present(self):
        if e11.LEAK_PATH.exists():
            lk = e11._read_json(e11.LEAK_PATH)
            self.assertEqual(lk["train_plan_streams_with_heldout_shingle"], 0)
            self.assertEqual(lk["train_plan_tail_candidate_hits"], 0)
            self.assertEqual(lk["suite_wq_tasks_half_covered_in_train_bin"], 0)
            self.assertEqual(lk["suite_wq_train_bin_matching_shingles"], 0)
        if e11.AUDIT_PATH.exists():
            au = e11._read_json(e11.AUDIT_PATH)
            self.assertTrue(au["all_ok"], au.get("problems"))
            self.assertEqual(au["own_files_sha256"].get(e11.MODULE), e11.sha_or_none(ROOT / e11.MODULE))

    def test_reading_cascade(self):
        ok = {k: True for k in ("axis1", "axis2", "axis3_gap", "axis3_distract", "axis4")}
        r = e11.e11_reading(False, True, ok, ok)
        self.assertEqual(r["reading"], e11.READ_GENERALIZES)
        self.assertEqual(r["failed_axes"], [])
        r = e11.e11_reading(True, False, dict(ok, axis1=False), dict(ok, axis4=False))
        self.assertEqual(r["reading"], e11.READ_LANG_HARM)
        self.assertIn("anchor", r["failed_axes"])
        self.assertIn("axis1", r["failed_axes"])
        r = e11.e11_reading(False, True, dict(ok, axis2=False), ok)
        self.assertEqual(r["reading"], e11.READ_MULTIFACT_FAILED)
        r = e11.e11_reading(False, True, dict(ok, axis3_gap=False), ok)
        self.assertEqual(r["reading"], e11.READ_GAP_FAILED)
        r = e11.e11_reading(False, True, ok, dict(ok, axis1=False))
        self.assertEqual(r["reading"], e11.READ_UNCLEARED)

    def test_interface_checks_all_ok(self):
        chk, probs = e11._interface_checks(tiny=True)
        self.assertEqual(probs, [], probs)
        self.assertTrue(chk["init_pins"]["ok"])
        self.assertTrue(chk["init_e11_at_20261225_equals_e10c"]["ok"])
        self.assertTrue(chk["routing_ce_ntp_equals_e10_plain_bitwise"]["ok"])

    def test_stats_helpers(self):
        self.assertAlmostEqual(e11.e10c.fisher_two_sided(10, 0, 0, 10), 0.0000108, places=6)
        self.assertEqual(len(e11.sc.holm([0.01, 0.04, 0.03])), 3)


if __name__ == "__main__":
    unittest.main()
