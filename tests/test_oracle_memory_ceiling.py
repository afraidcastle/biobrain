"""CPU unit tests for the E1 oracle-memory ceiling (card t_d0b7cb05)."""
from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import oracle_memory_ceiling as o  # noqa: E402
import plastic_8k as p8  # noqa: E402
import plastic_8k_2l as m2  # noqa: E402


class _TmpPlanMixin:
    """Redirect plan/artifact paths into a temp dir so tests never touch real artifacts."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self._patches = [
            mock.patch.object(o, "ART", self.tmp / "art"),
            mock.patch.object(o, "TRAIN_PLAN_PATH", self.tmp / "train_plan.npz"),
            mock.patch.object(o, "TRAIN_PLAN_META", self.tmp / "train_plan_meta.json"),
            mock.patch.object(o, "DEV_PLAN_PATH", self.tmp / "dev_plan.npz"),
            mock.patch.object(o, "DEV_PLAN_META", self.tmp / "dev_plan_meta.json"),
            mock.patch.object(o, "LEAKAGE_PATH", self.tmp / "leakage.json"),
            mock.patch.object(o, "SMOKE_DIR", self.tmp / "smoke"),
            mock.patch.object(o, "MID_SNAPSHOT_DIR", self.tmp / "mid_snapshot"),
        ]
        for p in self._patches:
            p.start()

    def tearDown(self):
        for p in self._patches:
            p.stop()
        self._tmp.cleanup()


class TestTaskFormat(_TmpPlanMixin, unittest.TestCase):
    def test_marker_ids_absent_from_train_and_dev(self):
        h = o.marker_histogram()
        self.assertEqual(sum(h["train"].values()), 0, h["train"])
        self.assertEqual(sum(h["dev"].values()), 0, h["dev"])
        self.assertEqual(h["train_tokens"], 49219644)
        self.assertEqual(h["dev_tokens"], 6376710)
        self.assertEqual(tuple(o.MARKER_IDS), (149, 150, 151, 152))

    def test_template_lengths_and_positions(self):
        rng = np.random.default_rng(0)
        for L in (1, 2, 3):
            A = rng.integers(300, 8000, size=o.CTX_A_LEN, dtype=np.int64)
            T = rng.integers(300, 8000, size=L, dtype=np.int64)
            prompt = o.compose_prompt(A, T)
            self.assertEqual(len(prompt), 243 + L)
            self.assertEqual(int(prompt[o.CTX_A_LEN]), o.M_KEY)
            self.assertTrue(np.array_equal(prompt[o.CTX_A_LEN + 1: o.CTX_A_LEN + 1 + L], T))
            self.assertEqual(int(prompt[121 + L]), o.M_QUERY)
            self.assertTrue(np.array_equal(prompt[122 + L: 242 + L], A))
            self.assertEqual(int(prompt[242 + L]), o.M_ANS)
            x, pos, g = o.make_train_chunk(prompt, T)
            self.assertEqual(x.shape, (256,))
            self.assertEqual(len(pos), L)
            self.assertEqual(pos, list(range(242 + L, 242 + 2 * L)))
            self.assertEqual(pos[0], len(prompt) - 1)
            for k in range(L):
                self.assertEqual(int(x[pos[k] + 1]), int(T[k]))
                self.assertEqual(g[k], int(T[k]))
            self.assertTrue(np.all(x[243 + 2 * L:] == o.M_PAD))
            ex, epos, eg = o.make_eval_stream(prompt, T)
            self.assertEqual(epos, pos)
            self.assertEqual(eg, g)
            if L == 1:
                self.assertEqual(int(ex[pos[-1]]), o.M_ANS)
            else:
                self.assertEqual(int(ex[pos[-1]]), int(T[L - 2]))

    def test_permutations(self):
        T1 = np.array([5], dtype=np.int64)
        T2 = np.array([5, 7], dtype=np.int64)
        T3 = np.array([5, 7, 9], dtype=np.int64)
        self.assertTrue(np.array_equal(o.apply_perm(T1, 0), T1))
        self.assertTrue(np.array_equal(o.apply_perm(T2, 1), np.array([7, 5])))
        self.assertTrue(np.array_equal(o.apply_perm(T3, 2), np.array([7, 9, 5])))
        for L, T in ((2, T2), (3, T3)):
            P = o.apply_perm(T, o.PERM_CODE[L])
            self.assertFalse(np.array_equal(P, T))
            self.assertEqual(sorted(P.tolist()), sorted(T.tolist()))
        self.assertEqual(o.PERM_CODE, {1: 0, 2: 1, 3: 2})

    def test_slot_conditions_same_positions(self):
        A = np.arange(1000, 1000 + o.CTX_A_LEN, dtype=np.int64)
        rng = np.random.default_rng(1)
        for L in (1, 2, 3):
            T = rng.integers(300, 8000, size=L, dtype=np.int64)
            W = rng.integers(300, 8000, size=L, dtype=np.int64)
            if L >= 2 and np.array_equal(o.apply_perm(T, o.PERM_CODE[L]), T):
                T = T + 1
            prompts = {c: o.compose_prompt(A, o.slot_for(c, T, W, o.PERM_CODE[L])) for c in o.CONDITIONS}
            lens = {c: len(p) for c, p in prompts.items()}
            self.assertEqual(set(lens.values()), {243 + L})
            # same A, same KEY/QUERY/ANS marker positions; slot differs
            for c, p in prompts.items():
                self.assertTrue(np.array_equal(p[:120], A))
                self.assertTrue(np.array_equal(p[122 + L: 242 + L], A))
                self.assertEqual(int(p[242 + L]), o.M_ANS)
                self.assertEqual(int(p[120]), o.M_KEY)
            slot = lambda c: prompts[c][121:121 + L]
            self.assertTrue(np.array_equal(slot("oracle"), T))
            self.assertTrue(np.array_equal(slot("wrong_book"), W))
            self.assertTrue(np.array_equal(slot("shuffled"), o.apply_perm(T, o.PERM_CODE[L])))
            self.assertTrue(np.all(slot("none") == o.M_PAD))
            if L == 1:
                self.assertTrue(np.array_equal(slot("shuffled"), slot("oracle")))  # identity; excluded
            else:
                self.assertFalse(np.array_equal(slot("shuffled"), slot("oracle")))
            # train chunks share the same answer loss positions/alignment
            for c in o.CONDITIONS:
                x, pos, g = o.make_train_chunk(prompts[c], T)
                self.assertEqual(pos, list(range(242 + L, 242 + 2 * L)))
                self.assertEqual(g, [int(t) for t in T])

    def test_train_plan_small_deterministic_prefix_and_clean(self):
        n = 48
        meta1 = o.build_train_plan(n_plan=n, verbose=False)
        a1 = o.load_train_plan()
        meta2 = o.build_train_plan(n_plan=n, verbose=False)
        a2 = o.load_train_plan()
        for k in ("off", "L", "book", "wrong_off", "wrong_book", "perm"):
            self.assertTrue(np.array_equal(a1[k], a2[k]), k)
        self.assertEqual(meta1["marker_histogram"], meta2["marker_histogram"])
        self.assertEqual(int(a1["off"].shape[0]), n)
        self.assertTrue(set(np.unique(a1["L"]).tolist()).issubset({1, 2, 3}))
        # prefix property: entry i depends only on i -> rebuild n=16 equals first 16
        o.build_train_plan(n_plan=16, verbose=False)
        p16 = o.load_train_plan()
        for k in ("off", "L", "book", "wrong_off", "wrong_book", "perm"):
            self.assertTrue(np.array_equal(p16[k], a1[k][:16]), k)
        # rebuild 48 for the rest of the checks
        o.build_train_plan(n_plan=n, verbose=False)
        plan = o.load_train_plan()
        mm = np.memmap(p8.TRAIN_BIN, dtype=np.uint16, mode="r")
        _, boundaries = p8.load_boundaries()
        bmap = {int(b["book_id"]): (int(b["tok_start"]), int(b["tok_end"])) for b in boundaries}
        sh = p8.heldout_shingles()
        for i in range(n):
            off = int(plan["off"][i]); L = int(plan["L"][i])
            bid = int(plan["book"][i]); woff = int(plan["wrong_off"][i]); wbid = int(plan["wrong_book"][i])
            self.assertNotEqual(bid, wbid)
            s, e = bmap[bid]; ws, we = bmap[wbid]
            self.assertGreaterEqual(off, s)
            self.assertLessEqual(off + o.CTX_A_LEN + L, e)
            self.assertGreaterEqual(woff, ws)
            self.assertLessEqual(woff + L, we)
            T = np.asarray(mm[off + o.CTX_A_LEN: off + o.CTX_A_LEN + L], dtype=np.int64)
            W = np.asarray(mm[woff:woff + L], dtype=np.int64)
            self.assertFalse(np.array_equal(T, W))
            self.assertFalse(o._has_marker(T))
            self.assertFalse(o._has_marker(W))
            self.assertEqual(int(plan["perm"][i]), o.PERM_CODE[L])
            if L >= 2:
                self.assertFalse(np.array_equal(o.apply_perm(T, o.PERM_CODE[L]), T))
            conds = o._train_conditions_from(plan, i, mm)
            for c in o.CONDITIONS:
                prompt, gold = conds[c]
                x, pos, g = o.make_train_chunk(prompt, gold)
                self.assertEqual(x.shape, (256,))
                self.assertFalse(p8._has_hit(sh, p8.window_hashes(x.astype(np.uint64), p8.SHINGLE_K)))

    def test_dev_plan_counts_and_hygiene(self):
        meta = o.build_dev_plan(verbose=False)
        plan, meta2 = o.load_dev_plan()
        self.assertEqual(meta["n_examples"], 348)
        self.assertEqual(meta["n_books"], 29)
        self.assertEqual(meta["counts_by_L"], {"1": 116, "2": 116, "3": 116})
        self.assertEqual(meta["counts_by_L_ge2"], 232)
        self.assertEqual(len(plan["L"]), 348)
        self.assertEqual(len(set(plan["book"].tolist())), 29)
        books = p8.load_heldout_books()
        names = meta2["book_names"]
        self.assertEqual(len(names), 29)
        for i in range(len(plan["L"])):
            bi = int(plan["book"][i]); wbi = int(plan["wrong_book"][i])
            self.assertNotEqual(bi, wbi)
            L = int(plan["L"][i])
            arr = books[names[bi]].astype(np.int64); warr = books[names[wbi]].astype(np.int64)
            off = int(plan["off"][i]); woff = int(plan["wrong_off"][i])
            self.assertLessEqual(off + o.CTX_A_LEN + L, len(arr))
            self.assertLessEqual(woff + L, len(warr))
            T = arr[off + o.CTX_A_LEN: off + o.CTX_A_LEN + L]
            W = warr[woff:woff + L]
            self.assertFalse(np.array_equal(T, W))
            self.assertFalse(o._has_marker(T))
            self.assertEqual(int(plan["perm"][i]), o.PERM_CODE[L])
            if L >= 2:
                self.assertFalse(np.array_equal(o.apply_perm(T, o.PERM_CODE[L]), T))
            conds = o._dev_conditions_from(plan, i, books, names)
            for c in o.CONDITIONS:
                prompt, gold = conds[c]
                x, pos, g = o.make_eval_stream(prompt, gold)
                self.assertEqual(x.shape, (256,))
                self.assertEqual(len(pos), L)
        # max example length check
        for L in (1, 2, 3):
            self.assertLessEqual(243 + 2 * L, 256)

    def test_leakage_cmd_small(self):
        o.build_train_plan(n_plan=24, verbose=False)
        o.build_dev_plan(verbose=False)
        leak = o.leakage_cmd(SimpleNamespace(max_episodes=None))
        for name, v in leak["prefixes"].items():
            self.assertEqual(v["total_hits"], 0, (name, v))
        self.assertEqual(leak["n_anchor_boundary_violations"], 0)
        self.assertEqual(leak["n_marker_or_perm_violations"], 0)
        self.assertEqual(leak["dev_plan_checks"]["n_marker_violations"], 0)
        self.assertEqual(leak["dev_plan_checks"]["n_bounds_violations"], 0)
        self.assertEqual(leak["dev_plan_checks"]["n_wrong_equal_or_same_book_violations"], 0)


class TestModelsAndInit(unittest.TestCase):
    def test_param_counts_and_layouts(self):
        self.assertEqual(o.ARM_SPECS["oracle-2l-p0"]["params"], 6786816)
        self.assertEqual(o.ARM_SPECS["oracle-2l-p1"]["params"], 7574800)
        self.assertEqual(o.ARM_SPECS["oracle-2l-p1-replace"]["params"], 6590216)
        self.assertEqual(len(o.ARMS), 3)
        self.assertLessEqual(len(o.ARMS), 3)
        for arm in o.ARMS:
            base = o.base_arm_of(arm)
            self.assertEqual(o.ARM_SPECS[arm]["base"], base)
            ana = m2.analytic_param_breakdown(base)
            self.assertEqual(ana["total"], o.ARM_SPECS[arm]["params"])
            m, cfg = o.build_model(arm)
            self.assertEqual(m.num_params(), ana["total"], arm)
            self.assertEqual(m.num_params(), sum(p.numel() for p in m.parameters()))
            self.assertEqual(cfg["layout_2l"], o.ARM_SPECS[arm]["layout"])
            self.assertEqual(cfg["plastic_kind"], o.ARM_SPECS[arm]["kind"])
            self.assertEqual(cfg["oracle_arm"], arm)
            self.assertEqual(m2.flops_per_token(base)["total"], m2.flops_per_token(base)["total"])
            del m
        self.assertEqual(o.ARM_SPECS["oracle-2l-p0"]["kind"], "none")
        self.assertEqual(o.ARM_SPECS["oracle-2l-p1"]["layout"], "fill")
        self.assertEqual(o.ARM_SPECS["oracle-2l-p1-replace"]["layout"], "replace")

    def test_init_stream_identical_to_parent_arm(self):
        for arm in o.ARMS:
            base = o.base_arm_of(arm)
            p8.seed_all(o.SEED)
            m_ours, _ = o.build_model(arm, seed=o.SEED)
            p8.seed_all(o.SEED)
            m_parent, _ = m2.build_model(base, seed=o.SEED)
            sd_o = m_ours.state_dict(); sd_p = m_parent.state_dict()
            self.assertEqual(set(sd_o.keys()), set(sd_p.keys()), arm)
            for k in sd_o:
                self.assertTrue(torch.equal(sd_o[k], sd_p[k]), f"{arm}:{k}")
            del m_ours, m_parent


class TestScoringAndTraining(_TmpPlanMixin, unittest.TestCase):
    def setUp(self):
        super().setUp()
        o.build_train_plan(n_plan=32, verbose=False)
        o.build_dev_plan(verbose=False)
        self.plan, self.dev_meta = o.load_dev_plan()
        self.dev_books = p8.load_heldout_books()
        self.mm = np.memmap(p8.TRAIN_BIN, dtype=np.uint16, mode="r")

    def test_batched_scoring_matches_streamscorer(self):
        for arm in ("oracle-2l-p0", "oracle-2l-p1"):
            p8.seed_all(1234)
            model, cfg = o.build_model(arm, tiny=True, seed=1234)
            model.eval()
            scorer = p8.StreamScorer(model, torch.device("cpu"), plug=None, use_amp=False)
            streams = []
            prompts = []
            for i in range(6):
                conds = o._dev_conditions_from(self.plan, i, self.dev_books, self.dev_meta["book_names"])
                for cond in ("oracle", "wrong_book", "shuffled"):
                    prompt, gold = conds[cond]
                    x, pos, g = o.make_eval_stream(prompt, gold)
                    streams.append((x, pos, g))
                    prompts.append((prompt, gold))
            rows = o.score_examples(model, streams, torch.device("cpu"), plug=None, batch_size=4, use_amp=False)
            for r, (prompt, gold) in zip(rows, prompts):
                ref = scorer.score_span(prompt, gold)
                self.assertEqual(r["correct"], ref["span_exact_top1"])
                self.assertEqual(r["first_token_top1"], ref["first_token_top1"])
                self.assertAlmostEqual(r["nll"], ref["nll"], places=3)
                self.assertEqual(r["n_tokens"], ref["n_tokens"])
            # plug flag path (gateoff) matches StreamScorer too for the plastic arm
            if arm == "oracle-2l-p1":
                sc_off = p8.StreamScorer(model, torch.device("cpu"), plug="gateoff", use_amp=False)
                rows_off = o.score_examples(model, streams[:3], torch.device("cpu"), plug="gateoff",
                                            batch_size=4, use_amp=False)
                for r, (prompt, gold) in zip(rows_off, prompts[:3]):
                    ref = sc_off.score_span(prompt, gold)
                    self.assertEqual(r["correct"], ref["span_exact_top1"])
                    self.assertAlmostEqual(r["nll"], ref["nll"], places=3)

    def test_train_step_shapes_stats_and_grads(self):
        win = p8.load_windows()
        for arm in ("oracle-2l-p0", "oracle-2l-p1"):
            p8.seed_all(o.SEED)
            model, cfg = o.build_model(arm, tiny=True, seed=o.SEED)
            model.train()
            loss, info = o.oracle_train_step(model, self.mm, win["steps_data"][0], self.plan, 0,
                                             torch.device("cpu"))
            self.assertTrue(math.isfinite(float(loss)))
            self.assertEqual(info["ep_n_scored"], sum(int(self.plan["L"][j]) for j in range(o.EP_SLOTS)))
            self.assertAlmostEqual(info["ce_ep"], info["ce_oracle"], places=6)
            self.assertIn("ce_ntp", info)
            self.assertAlmostEqual(info["loss"], info["ce_ntp"] + o.LOSS_EP_BETA * info["ce_ep"], places=5)
            self.assertIn("stats", info)
            loss.backward()
            if arm == "oracle-2l-p1":
                g = {n: float(p.grad.abs().max()) for n, p in model.named_parameters()
                     if p.grad is not None and ("gate_a" in n or "gate_b" in n)}
                self.assertTrue(g)
                self.assertTrue(all(v > 0 for v in g.values()), g)
                self.assertTrue(any(k.startswith("L0.gate_mean") for k in info["stats"]))
            else:
                self.assertEqual(model.n_added_params(), 0)
            del model

    def test_probe_eval_and_sanity(self):
        p8.seed_all(o.SEED)
        model, cfg = o.build_model("oracle-2l-p1", tiny=True, seed=o.SEED)
        pr = o.probe_eval(model, self.mm, o.load_train_plan(), [0, 1, 2, 3], torch.device("cpu"),
                          batch_size=2, use_amp=False)
        self.assertEqual(set(pr.keys()), set(o.CONDITIONS))
        for c in o.CONDITIONS:
            self.assertEqual(pr[c]["n"], 4)
            self.assertIn("mean_nll_per_token", pr[c])
        del model
        for arm in ("oracle-2l-p0", "oracle-2l-p1"):
            out = o.sanity_cmd(SimpleNamespace(steps=30, arm=arm, device="cpu"))
            self.assertTrue(out[arm]["decreased"], out[arm])
            if arm == "oracle-2l-p1":
                self.assertTrue(out[arm]["gate_grads_step0"])
                self.assertTrue(all(v > 0 for v in out[arm]["gate_grads_step0"].values()))


class TestBudgetsAndConstants(unittest.TestCase):
    def test_budgets_and_labels(self):
        f = o.budget_spec("fast"); m = o.budget_spec("mid")
        self.assertEqual(f["steps"], 300)
        self.assertEqual(f["tokens_total"], 1228800)
        self.assertEqual(f["warmup"], 30)
        self.assertTrue(f["pre_registered"])
        self.assertEqual(m["steps"], 4883)
        self.assertEqual(m["tokens_total"], 20000768)
        self.assertEqual(m["warmup"], 300)
        self.assertFalse(m["pre_registered"])
        self.assertIn("FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE", o.EVIDENCE_LABEL["fast"])
        self.assertIn("EXPLORATORY_MID_NOT_PREREGISTERED", o.EVIDENCE_LABEL["mid"])
        self.assertEqual(o.DEFAULT_BUDGET, "fast")
        self.assertEqual(o.TOKENS_PER_STEP, 4096)
        self.assertEqual(o.NTP_SLOTS + o.EP_SLOTS, 16)
        self.assertEqual(o.N_FAST_EP, 2400)
        self.assertEqual(o.N_TRAIN_EP_MID, 39064)
        self.assertEqual(o.N_TRAIN_EP_PLAN, 39128)
        self.assertEqual(o.N_PROBE_START, 39064)
        self.assertEqual(o.budget_dir("mid").name, "exploratory_mid_snapshot")
        self.assertEqual(o.budget_dir("fast").name, "fast")
        self.assertEqual(len(o.COMPARISONS), 3)
        self.assertEqual(o.HOLM_M, 3)
        self.assertEqual([c[0] for c in o.COMPARISONS], ["P1", "P2", "P3"])
        self.assertEqual(o.COMPARISONS[1][3], "L>=2")


class TestBudgetsLabelsSummary(_TmpPlanMixin, unittest.TestCase):
    def test_parent_and_frozen_assets_unchanged(self):
        # parent 2L arms / constants unchanged
        self.assertEqual(m2.ARMS, ("2l-p0", "2l-p0b", "2l-p1", "2l-p2", "2l-p1-replace", "2l-p2-replace"))
        self.assertEqual(m2.ARM_SPECS["2l-p0"]["params"], 6786816)
        self.assertEqual(m2.ARM_SPECS["2l-p1"]["params"], 7574800)
        self.assertEqual(m2.ARM_SPECS["2l-p1-replace"]["params"], 6590216)
        self.assertEqual(m2.BUDGETS["fast"]["steps"], 300)
        self.assertEqual(p8.TOKENS_PER_STEP, 4096)
        self.assertEqual(p8.EP_BETA, 1.0)
        # frozen 8k dev ruler v1 untouched
        tasks, meta, by_fam, sha = p8.load_dev_tasks()
        self.assertEqual(sha, "013f9f75d411f01fb5218759ef5675bc351937d7bbd8359751aa841fc98c408c")
        self.assertEqual(len(tasks), 696)
        self.assertEqual(meta["n_tasks"], 696)
        # config mirror exists and matches (only checked if the real full plan was built)
        if o.CONFIG_MIRROR.exists():
            cfg = json.loads(o.CONFIG_MIRROR.read_text(encoding="utf-8"))
            self.assertEqual(cfg["task"]["markers"], {"key": 149, "query": 150, "ans": 151, "pad": 152})
            self.assertEqual(cfg["task"]["ctx_a_len"], 120)
            self.assertEqual(cfg["task"]["target_lens"], [1, 2, 3])
            self.assertEqual(cfg["train_plan"]["n_plan"], 39128)
            self.assertEqual(cfg["train_plan"]["n_fast_ep"], 2400)
            self.assertEqual(cfg["train_plan"]["n_train_ep_mid"], 39064)
            self.assertEqual(cfg["train_plan"]["n_probe"], 64)
            self.assertEqual(cfg["dev_plan"]["n_examples"], 348)
            self.assertEqual(cfg["dev_plan"]["n_books"], 29)
            self.assertEqual(cfg["dev_plan"]["shuffled_subset_L_ge2"], 232)
            self.assertEqual(cfg["training"]["tokens_per_step"], 4096)
            self.assertEqual(cfg["training"]["loss_ep_beta"], 1.0)
            self.assertEqual(cfg["training"]["loss"], "CE_ntp + 1.0 * CE_oracle_answer")
            self.assertEqual(cfg["budgets"]["fast"]["tokens_total"], 1228800)
            self.assertEqual(cfg["budgets"]["mid"]["tokens_total"], 20000768)
            self.assertEqual(cfg["primary"]["holm_m"], 3)
            self.assertEqual(cfg["primary"]["comparisons"][1]["task_set"], "L>=2")
            self.assertEqual(cfg["arms"]["oracle-2l-p1"]["params"], 7574800)
            self.assertEqual(cfg["frozen_ruler"]["tasks_sha256"], sha)
            self.assertFalse(cfg["budgets"]["mid"]["pre_registered"])
            self.assertTrue(cfg["budgets"]["fast"]["pre_registered"])

    def test_summarize_synthetic_usable_partial_not_usable(self):
        tmp = self.tmp
        ed = tmp / "fast" / "evals"
        ed.mkdir(parents=True, exist_ok=True)
        books = [f"pg{10000 + b}" for b in range(29)]

        def make_rows(cond, correct_fn):
            rows = []
            for b, bk in enumerate(books):
                for j, L in enumerate(o.DEV_L_PER_BOOK):
                    corr = int(correct_fn(b, j, L))
                    rows.append({"id": f"om:{bk}:{j}:{L}", "book": bk, "L": L, "perm": 0,
                                 "correct": corr, "first_token_top1": corr,
                                 "nll": float(L * (0.5 if corr else 8.0)), "n_tokens": L,
                                 "nll_per_token": float(0.5 if corr else 8.0), "pred_ids": []})
            return rows

        def write_eval(arm, correct_map, plug=None):
            conds = {}
            for c in o.CONDITIONS:
                rows = make_rows(c, correct_map[c])
                by_L = {str(L): o.summarize_rows(rows, L_filter={L}) for L in (1, 2, 3)}
                conds[c] = {"summary": o.summarize_rows(rows), "by_L": by_L, "rows": rows}
            ev = {"arm": arm, "base_arm": "2l-p0", "budget": "fast", "plug": plug,
                  "params": 6786816, "added_params": 0, "checkpoint_sha256": "x", "train_step": 300,
                  "elapsed_s": 0.1,
                  "oracle_memory": {"n_examples": 348, "n_books": 29, "conditions": conds,
                                    "by_L": {str(L): {c: o.summarize_rows(conds[c]["rows"], L_filter={L})
                                                      for c in o.CONDITIONS} for L in (1, 2, 3)}}}
            (ed / f"{o.eval_tag(arm, plug)}.json").write_text(json.dumps(ev), encoding="utf-8")

        # case 1: oracle perfect, all controls zero -> USABLE
        write_eval("oracle-2l-p0", {
            "oracle": lambda b, j, L: 1,
            "wrong_book": lambda b, j, L: 0,
            "shuffled": lambda b, j, L: 0,
            "none": lambda b, j, L: 0,
        })
        captured = {}
        orig_write = Path.write_text

        def fake_write(selfp, data, *a, **k):
            captured[str(selfp)] = data
            return orig_write(selfp, data, *a, **k)

        with mock.patch.object(o, "evals_dir", lambda b: ed), \
             mock.patch.object(o, "train_dir", lambda b, a: tmp / "fast" / a), \
             mock.patch.object(o, "results_paths", lambda b: (tmp / "res.json", tmp / "res.md")), \
             mock.patch.object(o, "parent_baseline_eval", lambda base, b: (None, tmp / "nope.json")), \
             mock.patch.object(o, "LEAKAGE_PATH", tmp / "noleak.json"), \
             mock.patch.object(Path, "write_text", fake_write):
            res = o.summarize_cmd(SimpleNamespace(budget="fast"))
        arm = res["arms"]["oracle-2l-p0"]
        pc = arm["primary_comparisons"]
        self.assertTrue(all(pc["by_id"][c]["cleared"] for c in ("P1", "P2", "P3")), pc["by_id"])
        self.assertEqual(pc["verdict"], "ORACLE_MEMORY_USABLE")
        self.assertEqual(res["falsification"]["verdict"], "FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE")
        self.assertIn("PLAIN_ARM_EXPLOITS_SUPPLIED_MEMORY", res["falsification"]["e1_reading"])
        self.assertEqual(res["falsification"]["directional_reading"],
                         "SUGGESTIVE_ORACLE_SIGNAL_NEEDS_MID_OR_FULL")
        self.assertEqual(pc["by_id"]["P2"]["n_tasks"], 232)
        self.assertEqual(pc["by_id"]["P1"]["n_tasks"], 348)
        self.assertIn("Four-condition dev table", captured[str(tmp / "res.md")])
        self.assertIn("Primary mechanism check", captured[str(tmp / "res.md")])

        # case 2: oracle == controls (all zero) -> NOT_USABLE
        write_eval("oracle-2l-p0", {c: (lambda b, j, L: 0) for c in o.CONDITIONS})
        with mock.patch.object(o, "evals_dir", lambda b: ed), \
             mock.patch.object(o, "train_dir", lambda b, a: tmp / "fast" / a), \
             mock.patch.object(o, "results_paths", lambda b: (tmp / "res.json", tmp / "res.md")), \
             mock.patch.object(o, "parent_baseline_eval", lambda base, b: (None, tmp / "nope.json")), \
             mock.patch.object(o, "LEAKAGE_PATH", tmp / "noleak.json"):
            res = o.summarize_cmd(SimpleNamespace(budget="fast"))
        self.assertEqual(res["arms"]["oracle-2l-p0"]["primary_comparisons"]["verdict"],
                         "ORACLE_MEMORY_NOT_USABLE")
        self.assertIn("PLAIN_ARM_CANNOT_EXPLOIT", res["falsification"]["e1_reading"])
        self.assertEqual(res["falsification"]["directional_reading"], "FAST_UNDERPOWERED_NO_SIGNAL")

        # case 3: oracle correct only for L=1 -> P1/P3 cleared, P2 tie -> PARTIAL
        write_eval("oracle-2l-p0", {
            "oracle": lambda b, j, L: int(L == 1),
            "wrong_book": lambda b, j, L: 0,
            "shuffled": lambda b, j, L: 0,
            "none": lambda b, j, L: 0,
        })
        with mock.patch.object(o, "evals_dir", lambda b: ed), \
             mock.patch.object(o, "train_dir", lambda b, a: tmp / "fast" / a), \
             mock.patch.object(o, "results_paths", lambda b: (tmp / "res.json", tmp / "res.md")), \
             mock.patch.object(o, "parent_baseline_eval", lambda base, b: (None, tmp / "nope.json")), \
             mock.patch.object(o, "LEAKAGE_PATH", tmp / "noleak.json"):
            res = o.summarize_cmd(SimpleNamespace(budget="fast"))
        pc = res["arms"]["oracle-2l-p0"]["primary_comparisons"]
        self.assertTrue(pc["by_id"]["P1"]["cleared"])
        self.assertTrue(pc["by_id"]["P3"]["cleared"])
        self.assertFalse(pc["by_id"]["P2"]["cleared"])
        self.assertEqual(pc["verdict"], "ORACLE_MEMORY_PARTIAL")


if __name__ == "__main__":
    unittest.main(verbosity=2)
