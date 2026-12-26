"""CPU unit tests for E10 — attention-read memory-token bank on 2L/8k language (card t_5651a6d6)."""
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
from memory_tokens import MemoryTokenBank  # noqa: E402

DEV = torch.device("cpu")
_CACHE = {}


def _tiny(arm):
    key = ("tiny", arm)
    if key not in _CACHE:
        m, b, cfg = e10.build_model(arm, tiny=True, seed=e10.SEED, device=DEV)
        _CACHE[key] = (m, b, cfg)
    return _CACHE[key]


def _full(arm):
    key = ("full", arm)
    if key not in _CACHE:
        m, b, cfg = e10.build_model(arm, tiny=False, seed=e10.SEED, device=DEV)
        _CACHE[key] = (m, b, cfg)
    return _CACHE[key]


def _step_inputs():
    if "step" not in _CACHE:
        win = p8.load_windows()
        boundaries = e10._read_json(p8.BOUNDARIES_PATH)["boundaries"]
        book_start = {int(b["book_id"]): int(b["tok_start"]) for b in boundaries}
        mm = np.memmap(p8.TRAIN_BIN, dtype=np.uint16, mode="r")
        plan = e10.load_train_plan()
        _CACHE["step"] = (mm, win["steps_data"][0], book_start, plan,
                          e10.train_tasks_for_step(plan, 0))
    return _CACHE["step"]


class TestConstantsAndSpecs(unittest.TestCase):
    def test_interface_constants(self):
        self.assertEqual(e10.K_TOKENS, 8)
        self.assertEqual(e10.BANK_RANK, 64)
        self.assertEqual(e10.BANK_MAX_POS, 64)
        self.assertEqual(e10.BANK_ADDED_PARAMS, 227840)
        self.assertEqual(e10.EARLY_GAP, 256)
        self.assertEqual(e10.MEM_CTX, 768)
        self.assertAlmostEqual(e10.LAM_FACT, 0.01)
        self.assertEqual(e10.D_MODEL, 384)
        self.assertEqual(e10.CTX, 256)
        self.assertEqual(e10.VOCAB, 8192)

    def test_budgets_and_arms(self):
        self.assertEqual(e10.BUDGETS[e10.FAST]["steps"], 300)
        self.assertEqual(e10.BUDGETS[e10.FAST]["tokens_total"], 1228800)
        self.assertEqual(e10.BUDGETS[e10.FULL]["steps"], 34179)
        self.assertEqual(e10.BUDGETS[e10.FULL]["tokens_total"], 139997184)
        self.assertEqual(e10.BUDGETS[e10.FULL]["ckpt_every"], 250)
        self.assertEqual(len(e10.ARMS), 4)
        self.assertEqual(e10.ARM_SPECS[e10.PRIMARY]["params"], 7014656)
        self.assertEqual(e10.ARM_SPECS[e10.SHUFFLED]["params"], 7014656)
        self.assertEqual(e10.ARM_SPECS[e10.PARAM_PLAIN]["params"], 7014144)
        self.assertEqual(e10.ARM_SPECS[e10.PLAIN]["params"], 6786816)
        self.assertEqual(e10.ARM_SPECS[e10.PRIMARY]["added_params"], 227840)
        self.assertEqual(e10.ARM_SPECS[e10.PARAM_PLAIN]["added_params"], 227328)
        self.assertEqual(e10.ARM_SPECS[e10.PARAM_PLAIN]["added_params"]
                         - e10.ARM_SPECS[e10.PRIMARY]["added_params"], -512)

    def test_objective_spec(self):
        o = e10.OBJECTIVE_SPEC
        self.assertAlmostEqual(o["lam_fact"], 0.01)
        self.assertEqual(o["ntp_targets_per_step"], 2048)
        self.assertEqual(o["earlyfact_tasks_per_step"], 2)
        self.assertFalse(o["episodes_used"])

    def test_stat_rule_constants(self):
        self.assertEqual(e10.HOLM_M_FACT, 5)
        self.assertEqual(e10.HOLM_M_LM, 4)
        self.assertEqual(e10.HOLM_M_HARM, 2)
        self.assertEqual(e10.HOLM_M_RECALL, 3)
        self.assertAlmostEqual(e10.FACT_FLOOR, 0.30)
        self.assertAlmostEqual(e10.LANG_NI_MARGIN_BPB, 0.02)
        self.assertAlmostEqual(e10.ATTN_UNUSED_MASS, 0.02)
        self.assertAlmostEqual(e10.LANG_RECOVERY_BPB_MAX, 1.76955)

    def test_efficiency(self):
        eff = e10.efficiency_spec()
        self.assertEqual(eff["base_flops_per_token_T256"], m2.flops_per_token("2l-p0")["total"])
        self.assertEqual(eff["param_match_added_vs_bank"], -512)
        self.assertGreater(eff["added_flops_per_nominal_token"], 0)
        self.assertLess(eff["added_flops_ratio_vs_base"], 0.001)
        self.assertAlmostEqual(eff["param_match_ratio"], 0.99775, places=5)


class TestTaskbed(unittest.TestCase):
    def test_place_pool_single_token(self):
        tok = e10.tokenizer()
        pid = e10.place_id_list()
        self.assertEqual(len(pid), 22)
        self.assertEqual(len(set(pid)), 22)
        for w in e10.PLACE_POOL:
            ids = tok.encode(" " + w, add_special_tokens=False).ids
            self.assertEqual(len(ids), 1)

    def test_suites_structure(self):
        for suite, n in (("test", 600), ("val", 300)):
            tasks = e10.load_suite(suite)
            self.assertEqual(len(tasks), n)
            kinds = {t["kind"] for t in tasks}
            self.assertEqual(kinds, {"synthetic", "natural"})
        st = e10.suite_stats(e10.load_suite("test"))
        self.assertEqual(st["gap_violations"], 0)
        self.assertEqual(st["truncated_tail_candidate_hits"], 0)
        self.assertEqual(st["gold_in_filler"], 0)
        self.assertGreaterEqual(st["n_clusters"], 100)
        self.assertLessEqual(st["len_a_max"], 60)
        self.assertLessEqual(st["len_q_max"], 32)

    def test_train_task_step0(self):
        mm, row, book_start, plan, tasks = _step_inputs()
        self.assertEqual(len(tasks), 2)
        self.assertEqual([t["kind"] for t in tasks], ["synthetic", "natural"])
        pid = set(e10.place_id_list())
        for t in tasks:
            self.assertEqual(len(t["cand_ids"]), 4)
            self.assertEqual(len(set(t["cand_ids"])), 4)
            for cid in t["cand_ids"]:
                self.assertIn(cid, pid)
            self.assertIn(t["cand_ids"][t["answer"]], t["a_ids"])
            self.assertLessEqual(len(t["a_ids"]), 60)
            self.assertLessEqual(len(t["q_ids"]), 32)
        # synthetic template uses the possessive form, natural uses NAT_QUERY
        self.assertEqual(tasks[1]["q_ids"], e10._enc(e10.NAT_QUERY))
        # filler candidate-free
        for slot, t in enumerate(tasks):
            off = int((plan["syn"] if slot == 0 else plan["nat"])["filler_off"][0])
            b = np.asarray(mm[off:off + e10.EARLY_GAP], dtype=np.int64)
            for c in t["cand_ids"]:
                self.assertFalse(bool((b == c).any()))

    def test_train_plan_sizes(self):
        plan = e10.load_train_plan()
        self.assertEqual(int(plan["steps"]), 34179)
        self.assertEqual(len(plan["syn"]["gold"]), 34179)
        self.assertEqual(plan["nat"]["sent_ids"].shape, (34179, 64))


class TestBankAndInterface(unittest.TestCase):
    def test_bank_params(self):
        bank = MemoryTokenBank(e10.D_MODEL, n_tokens=e10.K_TOKENS, rank=e10.BANK_RANK,
                               max_pos=e10.BANK_MAX_POS)
        self.assertEqual(bank.num_params(), 227840)
        A = torch.randn(2, 20, e10.D_MODEL)
        M = torch.zeros(2, 20, dtype=torch.bool)
        M[:, :12] = True
        mem = bank.write(A, mask=M)
        self.assertEqual(tuple(mem.shape), (2, 8, e10.D_MODEL))
        # pool must run for T > max_pos (streaming 768 tokens)
        A2 = torch.randn(1, 768, e10.D_MODEL)
        mem2 = bank.write(A2, mask=torch.ones(1, 768, dtype=torch.bool))
        self.assertEqual(tuple(mem2.shape), (1, 8, e10.D_MODEL))
        self.assertTrue(torch.isfinite(mem2).all())

    def test_forward_with_memory_shape_and_positions(self):
        m, b, cfg = _tiny(e10.PRIMARY)
        g = torch.Generator().manual_seed(0)
        mem = torch.randn(2, e10.K_TOKENS, cfg["d_model"], generator=g) * 0.1
        q = torch.randint(0, e10.VOCAB, (2, 10), generator=g)
        lg = e10.forward_with_memory(m, mem, q, torch.tensor([10, 10]))
        self.assertEqual(tuple(lg.shape), (2, e10.K_TOKENS + 10, e10.VOCAB))
        # query logits equal a manual concat with query tokens at their plain positions 0..T-1
        with torch.no_grad():
            x = torch.cat([mem + m.pos_emb(torch.arange(e10.K_TOKENS))[None],
                           m.tok_emb(q) + m.pos_emb(torch.arange(10))[None]], dim=1)
            for blk in m.blocks:
                x = blk(x)
            ref = m.head(m.ln_f(x))
        self.assertLess(float((lg - ref).abs().max()), 1e-5)

    def test_no_additive_readout_zero_qkv(self):
        m, b, cfg = _tiny(e10.PRIMARY)
        g = torch.Generator().manual_seed(1)
        m0 = copy.deepcopy(m)
        with torch.no_grad():
            for blk in m0.blocks:
                blk.qkv.weight.zero_()
        mem = torch.randn(2, e10.K_TOKENS, cfg["d_model"], generator=g) * 0.5
        q = torch.randint(0, e10.VOCAB, (2, 10), generator=g)
        with torch.no_grad():
            lg_mem = e10.forward_with_memory(m0, mem, q, torch.tensor([10, 10]))
            lg_plain = m0.forward_chunk(q, state=None)[0]
            d = float((lg_mem[:, e10.K_TOKENS:e10.K_TOKENS + 10] - lg_plain).abs().max())
        self.assertLess(d, 1e-6)

    def test_manual_attention_replica(self):
        m, b, cfg = _tiny(e10.PLAIN)
        g = torch.Generator().manual_seed(2)
        x = torch.randint(0, e10.VOCAB, (2, 12), generator=g)
        with torch.no_grad():
            ref = m.forward_chunk(x, state=None)[0]
            xx = m.drop(m.tok_emb(x) + m.pos_emb(torch.arange(12))[None])
            for blk in m.blocks:
                xx, p = e10.block_with_attn(blk, xx)
            man = m.head(m.ln_f(xx))
        self.assertLess(float((ref - man).abs().max()), 1e-4)
        self.assertEqual(tuple(p.shape), (2, m.blocks[0].n_heads, 12, 12))
        # causal: upper triangle zero
        self.assertEqual(float(p[:, :, 0, 1:].max()), 0.0)

    def test_attn_stats_mass(self):
        m, b, cfg = _tiny(e10.PRIMARY)
        g = torch.Generator().manual_seed(3)
        mem = torch.randn(2, e10.K_TOKENS, cfg["d_model"], generator=g) * 0.1
        q = torch.randint(0, e10.VOCAB, (2, 8), generator=g)
        with torch.no_grad():
            lg, st = e10.forward_with_memory(m, mem, q, torch.tensor([8, 8]), want_attn=True)
        self.assertEqual(len(st), 2)
        for s in st:
            self.assertEqual(tuple(s["last"].shape), (2,))
            self.assertTrue(bool((s["last"] >= 0).all() and (s["last"] <= 1).all()))
            self.assertTrue(bool((s["qmean"] >= 0).all() and (s["qmean"] <= 1).all()))
            # uniform causal baseline mass on 8 memory tokens from the last position is high
            self.assertGreater(float(s["last"].mean()), 0.05)


class TestObjectiveAndGradients(unittest.TestCase):
    def setUp(self):
        self.mm, self.row, self.book_start, self.plan, self.tasks = _step_inputs()

    def test_linearity_and_components(self):
        g = torch.Generator().manual_seed(4)
        x = torch.randint(0, e10.VOCAB, (1, 16), generator=g)
        m, b, cfg = _tiny(e10.PRIMARY)
        for lam in (0.0, 0.01, 0.1, 1.0):
            loss, info = e10.e10_step_loss(m, b, self.mm, self.row, self.book_start, self.tasks,
                                           DEV, "memtoken", lam_fact=lam)
            self.assertAlmostEqual(float(loss), info["ce_ntp"] + lam * info["ce_fact"], places=4)
            self.assertTrue(math.isfinite(info["loss"]))

    def test_plain_ce_ntp_matches_forward_chunk(self):
        m, b, cfg = _tiny(e10.PLAIN)
        loss, info = e10.e10_step_loss(m, b, self.mm, self.row, self.book_start, self.tasks,
                                       DEV, "plain", lam_fact=0.0)
        offs = [int(self.row[j][0]) for j in range(e10.NTP_SLOTS)]
        xs = torch.from_numpy(np.stack([np.asarray(self.mm[o:o + e10.CTX], dtype=np.int64) for o in offs]))
        ys = torch.from_numpy(np.stack([np.asarray(self.mm[o + 1:o + e10.CTX + 1], dtype=np.int64) for o in offs]))
        with torch.no_grad():
            lg = m.forward_chunk(xs, state=None)[0]
            ce = float(torch.nn.functional.cross_entropy(lg.float().reshape(-1, e10.VOCAB), ys.reshape(-1)))
        self.assertAlmostEqual(info["ce_ntp"], ce, places=5)
        self.assertAlmostEqual(float(loss), ce, places=4)

    def test_write_read_separation_gradients(self):
        m, b, cfg = _tiny(e10.PRIMARY)
        # write path is isolated from token embeddings: no gradient from the bank output to tok_emb
        mem = e10.write_memory(m, b, [self.tasks[0]["a_ids"], self.tasks[1]["a_ids"]])
        g_tok = torch.autograd.grad(mem.sum(), m.tok_emb.weight, allow_unused=True)[0]
        self.assertIsNone(g_tok)
        # CE_fact-only: every writer tensor gets gradient; early-segment-only rows get none
        m.zero_grad(set_to_none=True)
        b.zero_grad(set_to_none=True)
        loss_f, info_f = e10.e10_step_loss(m, b, self.mm, self.row, self.book_start, self.tasks,
                                           DEV, "memtoken", lam_fact=1.0, lam_ntp=0.0, want_diag=True)
        loss_f.backward()
        g1 = [float(p.grad.abs().max()) if p.grad is not None else 0.0 for p in b.parameters()]
        gm = [float(p.grad.abs().max()) if p.grad is not None else 0.0 for p in m.parameters()]
        self.assertEqual(len(g1), 7)
        self.assertTrue(all(x > 0 for x in g1))
        self.assertTrue(all(x > 0 for x in gm))
        a_only = [t for t in self.tasks[0]["a_ids"]
                  if t not in set(self.tasks[0]["q_ids"]) and t not in set(self.tasks[0]["cand_ids"])]
        self.assertGreater(len(a_only), 0)
        for t in a_only:
            self.assertEqual(float(m.tok_emb.weight.grad[t].abs().max()), 0.0)
        self.assertIn("mem_norm", info_f)
        self.assertIn("attn_mass_mem_last_L0", info_f)
        self.assertIn("mem_task_diff", info_f)
        # full pre-registered step: NTP memory also trains the writer through the interface
        m.zero_grad(set_to_none=True)
        b.zero_grad(set_to_none=True)
        loss1, info1 = e10.e10_step_loss(m, b, self.mm, self.row, self.book_start, self.tasks,
                                         DEV, "memtoken", lam_fact=e10.LAM_FACT, want_diag=True)
        loss1.backward()
        gb = [float(p.grad.abs().max()) for p in b.parameters()]
        self.assertTrue(all(x > 0 for x in gb))
        self.assertTrue(all(g is not None and float(g.abs().max()) > 0 for g in [p.grad for p in m.parameters()]))

    def test_writer_input_detached(self):
        m, b, cfg = _tiny(e10.PRIMARY)
        A, M = e10._a_embeddings(m, [self.tasks[0]["a_ids"], self.tasks[1]["a_ids"]])
        self.assertFalse(A.requires_grad)
        self.assertTrue(bool(M.any()) and bool((~M).any()))

    def test_shuffled_arm_swaps_memory_source(self):
        m, b, cfg = _tiny(e10.SHUFFLED)
        _, info_sh = e10.e10_step_loss(m, b, self.mm, self.row, self.book_start, self.tasks,
                                       DEV, "memtoken", shuffled=True)
        # manual: memory written from swapped A, scored against each task's own answer
        with torch.no_grad():
            mem_sw = e10.write_memory(m, b, [self.tasks[1]["a_ids"], self.tasks[0]["a_ids"]])
            Q, lens = e10._pad_q([t["q_ids"] for t in self.tasks], DEV)
            lg = e10.forward_with_memory(m, mem_sw, Q, lens)
            ar = torch.arange(2)
            ql = lg[ar, e10.K_TOKENS + lens - 1]
            cands = torch.tensor([t["cand_ids"] for t in self.tasks])
            ans = torch.tensor([t["answer"] for t in self.tasks])
            ce_fact = float(torch.nn.functional.cross_entropy(ql.gather(1, cands), ans))
        self.assertAlmostEqual(info_sh["ce_fact"], ce_fact, places=5)
        self.assertNotAlmostEqual(info_sh["ce_fact"], self._own_fact_ce(m, b), places=5)

    def _own_fact_ce(self, m, b):
        with torch.no_grad():
            mem = e10.write_memory(m, b, [self.tasks[0]["a_ids"], self.tasks[1]["a_ids"]])
            Q, lens = e10._pad_q([t["q_ids"] for t in self.tasks], DEV)
            lg = e10.forward_with_memory(m, mem, Q, lens)
            ar = torch.arange(2)
            ql = lg[ar, e10.K_TOKENS + lens - 1]
            cands = torch.tensor([t["cand_ids"] for t in self.tasks])
            ans = torch.tensor([t["answer"] for t in self.tasks])
            return float(torch.nn.functional.cross_entropy(ql.gather(1, cands), ans))


class TestInitEqualityAndParams(unittest.TestCase):
    def test_tiny_param_counts(self):
        for arm in e10.ARMS:
            m, b, cfg = _tiny(arm)
            n = int(sum(p.numel() for p in m.parameters()) + (sum(p.numel() for p in b.parameters()) if b else 0))
            ab = e10.analytic_param_breakdown(arm, tiny=True)
            self.assertEqual(n, ab["total"])
            self.assertEqual(ab["added_vs_plain"], n - e10.analytic_param_breakdown(e10.PLAIN, tiny=True)["total"])

    def test_full_param_counts(self):
        plain_n = e10.ARM_SPECS[e10.PLAIN]["params"]
        for arm in e10.ARMS:
            m, b, cfg = _full(arm)
            n = int(sum(p.numel() for p in m.parameters()) + (sum(p.numel() for p in b.parameters()) if b else 0))
            ab = e10.analytic_param_breakdown(arm)
            self.assertEqual(n, e10.ARM_SPECS[arm]["params"])
            self.assertEqual(n, ab["total"])
            self.assertEqual(n - plain_n, e10.ARM_SPECS[arm]["added_params"])
            self.assertEqual(n - plain_n, ab["added_vs_plain"])
            self.assertEqual(b.num_params() if b is not None else 0,
                             e10.BANK_ADDED_PARAMS if arm in e10.MEM_ARMS else 0)

    def test_init_equality_backbones_and_bank(self):
        # d_ff-1536 arms share the plain skeleton: bitwise equal init; the param-matched
        # plain control (d_ff 1684) is checked against a direct TwoLLM construction instead
        # (its wider MLP shifts the constructor RNG draws before the shared _init pass).
        ms = {a: _full(a)[0].state_dict() for a in e10.ARMS}
        for a in (e10.PRIMARY, e10.SHUFFLED):
            self.assertEqual(set(ms[a]), set(ms[e10.PLAIN]))
            for k in ms[e10.PLAIN]:
                self.assertTrue(torch.equal(ms[a][k], ms[e10.PLAIN][k]), f"{a} {k}")
        b1 = _full(e10.PRIMARY)[1].state_dict()
        b2 = _full(e10.SHUFFLED)[1].state_dict()
        for k in b1:
            self.assertTrue(torch.equal(b1[k], b2[k]))
        p8.seed_all(e10.SEED)
        direct = m2.TwoLLM(e10.cfg_for_arm(e10.PARAM_PLAIN))
        for k in ms[e10.PARAM_PLAIN]:
            self.assertTrue(torch.equal(ms[e10.PARAM_PLAIN][k], direct.state_dict()[k]), k)

    def test_e10_plain_equals_parent_2l_p0(self):
        m, _, _ = _full(e10.PLAIN)
        ref, _ = m2.build_model("2l-p0", tiny=False, seed=e10.SEED, device=DEV)
        sd, rd = m.state_dict(), ref.state_dict()
        for k in rd:
            self.assertTrue(torch.equal(sd[k], rd[k]), k)

    def test_cfg_dff(self):
        self.assertEqual(e10.cfg_for_arm(e10.PLAIN)["d_ff"], 1536)
        self.assertEqual(e10.cfg_for_arm(e10.PARAM_PLAIN)["d_ff"], 1684)
        self.assertEqual(e10.cfg_for_arm(e10.PRIMARY)["d_ff"], 1536)
        self.assertEqual(e10.cfg_for_arm(e10.PRIMARY)["plastic_kind"], "none")
        self.assertEqual(e10.cfg_for_arm(e10.PRIMARY)["layout_2l"], "plain")


class TestEvalMachinery(unittest.TestCase):
    def test_mode_mapping(self):
        self.assertEqual(e10.ruler_mode_for(e10.PRIMARY, None), "mem")
        self.assertEqual(e10.ruler_mode_for(e10.PRIMARY, "memoff"), "plain")
        self.assertEqual(e10.ruler_mode_for(e10.PRIMARY, "shuffled_mem"), "shuffled")
        self.assertEqual(e10.ruler_mode_for(e10.SHUFFLED, None), "shuffled")
        self.assertEqual(e10.ruler_mode_for(e10.SHUFFLED, "memoff"), "plain")
        self.assertEqual(e10.ruler_mode_for(e10.PLAIN, None), "plain")
        self.assertEqual(e10.ruler_mode_for(e10.PARAM_PLAIN, None), "plain")
        with self.assertRaises(ValueError):
            e10.ruler_mode_for(e10.PLAIN, "memoff")

    def test_ruler_scorer_parity_and_memory_convention(self):
        m, b, cfg = _tiny(e10.PRIMARY)
        tasks, meta, by_fam, tsha = p8.load_dev_tasks()
        t = by_fam["cloze_open"][0]
        sc_plain = p8.StreamScorer(m, DEV, plug=None, use_amp=False)
        sc_e10 = e10.E10RulerScorer(m, None, DEV, mode="plain", use_amp=False)
        pos = [len(t["prompt_ids"]) - 1]
        a = sc_plain.logprobs_at(t["prompt_ids"], pos)[0]
        c = sc_e10.logprobs_at(t["prompt_ids"], pos)[0]
        self.assertLess(float(np.abs(a - c).max()), 1e-5)
        seq = [((i * 37) % (e10.VOCAB - 1)) + 1 for i in range(300)]
        sc_mem = e10.E10RulerScorer(m, b, DEV, mode="mem", use_amp=False)
        p0m = sc_mem.logprobs_at(seq[:200], [10])[0]
        p0p = sc_plain.logprobs_at(seq[:200], [10])[0]
        self.assertLess(float(np.abs(p0m - p0p).max()), 1e-5)
        p1m = sc_mem.logprobs_at(seq, [280])[0]
        p1p = sc_plain.logprobs_at(seq, [280])[0]
        self.assertGreater(float(np.abs(p1m - p1p).max()), 1e-6)
        sc_sh = e10.E10RulerScorer(m, b, DEV, mode="shuffled", use_amp=False)
        p1s = sc_sh.logprobs_at(seq, [280], shuffle_ids=seq)[0]
        self.assertLess(float(np.abs(p1m - p1s).max()), 1e-6)
        # a different shuffle source changes the logprobs
        other = [((i * 53 + 7) % (e10.VOCAB - 1)) + 1 for i in range(300)]
        p1o = sc_sh.logprobs_at(seq, [280], shuffle_ids=other)[0]
        self.assertGreater(float(np.abs(p1m - p1o).max()), 1e-6)

    def test_lm_block_family_with_memory(self):
        m, b, cfg = _tiny(e10.PRIMARY)
        tasks, meta, by_fam, tsha = p8.load_dev_tasks()
        one = by_fam["lm_block"][:1]
        sc_mem = e10.E10RulerScorer(m, b, DEV, mode="mem", use_amp=False)
        ev = e10.eval_family_e10(sc_mem, one, "lm_block", shuffle_sources=None)
        self.assertEqual(ev["summary"]["n_blocks"], 1)
        self.assertEqual(ev["summary"]["n_tokens"], 8192)
        self.assertTrue(math.isfinite(ev["summary"]["bpb"]))
        self.assertEqual(len(sc_mem.attn_acc), 62)   # chunks 1..31 x 2 blocks are memory-conditioned

    def test_fact_eval_modes(self):
        m, b, cfg = _tiny(e10.PRIMARY)
        mp, _, _ = _tiny(e10.PLAIN)
        tok = e10.tokenizer()
        small = e10.load_suite("test")[:8]
        mm_val = np.memmap(p8.VAL_BIN, dtype=np.uint16, mode="r")
        for mode, arm, mm_, bb_ in (("memory", e10.PRIMARY, m, b), ("memoff", e10.PRIMARY, m, b),
                                    ("shuffled_eval", e10.PRIMARY, m, b),
                                    ("learned", e10.SHUFFLED, m, b),
                                    ("truncated", e10.PLAIN, mp, None),
                                    ("note", e10.PLAIN, mp, None)):
            ev = e10._fact_eval_suite(mm_, bb_, small, mode, arm, DEV, tok, mm_val, amp=False)
            self.assertEqual(len(ev["rows"]), 8)
            for r in ev["rows"]:
                self.assertIn(r["correct"], (0, 1))
                self.assertTrue(math.isfinite(r["nll_cand"]))
                self.assertGreaterEqual(r["nll_cand"], -1e-4)
            if mode in ("memory", "learned", "shuffled_eval"):
                self.assertIn("attn_last_L0", ev["diagnostics"])
                self.assertIn("mem_norm", ev["diagnostics"])
                self.assertAlmostEqual(ev["diagnostics"]["attn_last_L0"]["n"], 8, places=0)

    def test_truncated_tail_excludes_early_segment(self):
        mm_val = np.memmap(p8.VAL_BIN, dtype=np.uint16, mode="r")
        for t in e10.load_suite("test")[:50]:
            a = np.asarray(t["a_ids"], dtype=np.int64)
            bb = np.asarray(mm_val[t["filler_off"]:t["filler_off"] + e10.EARLY_GAP], dtype=np.int64)
            q = np.asarray(t["q_ids"], dtype=np.int64)
            full = np.concatenate([a, bb, q])
            tail = full[-e10.CTX:]
            self.assertNotIn(int(t["cand_ids"][t["answer"]]), set(int(x) for x in tail))


class TestCheckpointAndTraining(unittest.TestCase):
    def test_ckpt_roundtrip(self):
        m, b, cfg = _tiny(e10.PRIMARY)
        g = torch.Generator().manual_seed(5)
        q = torch.randint(0, e10.VOCAB, (1, 9), generator=g)
        a = [[1, 2, 3, 4, 5, 6]]
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "ck.pt"
            e10.save_ckpt_e10(p, m, b, None, {"completed": True, "step": 0, "target_steps": 1}, cfg)
            m2_, b2_, c2, ck = e10.load_model_from_ckpt(p, device=DEV)
            with torch.no_grad():
                mem = e10.write_memory(m, b, a)
                l1 = e10.forward_with_memory(m, mem, q, torch.tensor([9]))
                mem2 = e10.write_memory(m2_, b2_, a)
                l2 = e10.forward_with_memory(m2_, mem2, q, torch.tensor([9]))
            self.assertLess(float((l1 - l2).abs().max()), 1e-6)
            self.assertIsNotNone(ck["bank"])
            self.assertEqual(ck["bank_config"]["n_tokens"], e10.K_TOKENS)

    def test_two_step_training_diverges(self):
        mm, row, book_start, plan, tasks = _step_inputs()
        rows = p8.load_windows()["steps_data"]
        res = {}
        for arm in (e10.PRIMARY, e10.SHUFFLED, e10.PLAIN):
            m, b, cfg = _tiny(arm)
            ps = list(m.parameters()) + (list(b.parameters()) if b else [])
            opt = torch.optim.AdamW(ps, lr=p8.LR, betas=(p8.BETA1, p8.BETA2), weight_decay=p8.WD)
            losses = []
            for s in (0, 1):
                opt.zero_grad(set_to_none=True)
                ts = e10.train_tasks_for_step(plan, s)
                loss, info = e10.e10_step_loss(m, b, mm, rows[s], book_start, ts, DEV,
                                               e10.ARM_SPECS[arm]["kind"],
                                               shuffled=(e10.ARM_SPECS[arm]["mode"] == "shuffled"))
                self.assertTrue(math.isfinite(float(loss)))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(ps, p8.GRAD_CLIP)
                opt.step()
                losses.append(float(loss.detach()))
            res[arm] = (m, b, losses)
        self.assertTrue(all(math.isfinite(x) for x in res[e10.PRIMARY][2] + res[e10.PLAIN][2]))
        div = max(float((x.detach() - y.detach()).abs().max())
                  for x, y in zip(res[e10.PRIMARY][1].parameters(), res[e10.SHUFFLED][1].parameters()))
        self.assertGreater(div, 1e-6)

    def test_tiny_train_cmd_smoke(self):
        # end-to-end tiny fast train (2 steps) into a temp dir + val/eval-fact skip guard
        with tempfile.TemporaryDirectory() as td:
            class A:
                arm = e10.PARAM_PLAIN
                budget = e10.FAST
                device = "cpu"
                resume = False
                max_seconds = 0.0
                max_steps = 2
                log_every = 1
                val_every = 0
                out_dir = td
                tiny = True
            out = e10.train_cmd(A())
            self.assertEqual(out["step"], 2)
            self.assertTrue(out["completed"])
            self.assertTrue((Path(td) / "ckpt.pt").exists())


if __name__ == "__main__":
    unittest.main()
