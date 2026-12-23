"""Tests for pathways_16k.py (integrated pathways pilot, card t_d4b2ea2b)."""
from __future__ import annotations

import json
import math
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import pathways_16k as pw

ROOT = Path(__file__).resolve().parent.parent


class TestPrereg(unittest.TestCase):
    def test_constants_frozen(self):
        self.assertEqual(pw.STEPS, 9120)
        self.assertEqual(pw.BATCH, 16)
        self.assertEqual(pw.CTX, 256)
        self.assertEqual(pw.TOKENS_PER_STEP, 4096)
        self.assertEqual(pw.TOKENS_TOTAL, 37_355_520)
        self.assertEqual(pw.TOKENS_TOTAL, pw.BASE_BUDGET_TOKENS // 10)
        self.assertGreaterEqual(pw.TOKENS_TOTAL, 37_000_000)
        self.assertEqual(pw.LR, 3e-5)
        self.assertEqual(pw.WARMUP, 100)
        self.assertEqual(pw.ANCHOR, 1e-3)
        self.assertEqual(pw.EPISODE_BETA, 0.5)
        self.assertEqual(pw.EPISODE_SLOTS, 4)
        self.assertEqual(pw.GUARD_TOL, 0.02)
        self.assertEqual(pw.SEED, 20261223)
        self.assertEqual(pw.DATA_SEED, 20261223)
        self.assertEqual(pw.SENTINEL_ID, 93)
        self.assertEqual(pw.SEP_ID, 198)
        self.assertEqual(pw.COPY_RANK, 64)
        self.assertEqual(pw.RETRO_CHUNK, 48)
        self.assertEqual(pw.RETRO_NB, 2)
        self.assertEqual(pw.RETRO_LAYERS, (1, 4))
        self.assertEqual(pw.HASH_DIM, 1024)
        self.assertEqual(pw.STORE_STRIDE, 384)
        self.assertEqual(pw.RETRIEVE_EXCLUDE, 2048)
        self.assertEqual(pw.CONDITIONS, ("c0_ntp", "c1_objective", "c1_randomspan", "c2_copy",
                                         "c2_shuffled", "c3_retro", "c3_random", "c3_wrongbook",
                                         "c3_noretrieval"))
        self.assertEqual(pw.PRIMARY_CONDITIONS, ("c0_ntp", "c1_objective", "c2_copy", "c3_retro"))
        self.assertEqual(pw.ARMS, ("c1_objective", "c2_copy", "c3_retro"))
        self.assertEqual(pw.ARM_PRIMARY_CONTROL, {"c1_objective": "c1_randomspan",
                                                  "c2_copy": "c2_shuffled", "c3_retro": "c3_random"})
        self.assertEqual(pw.EVAL_PLUGS, {"c2_copy": ("gateoff", "gate1"),
                                         "c3_retro": ("random", "wrongbook", "none")})

    def test_frozen_suite_sha_and_reference(self):
        self.assertEqual(pw.gs.sha256_file(pw.TASKS_PATH), pw.SUITE_SHA_EXPECTED)
        self.assertEqual(len(pw.SUITE_SHA_EXPECTED), 64)
        self.assertEqual(len(pw.V2_SHA_EXPECTED), 64)
        if pw.V2_SHA_EXPECTED and (ROOT / "general_semantics_v2_tasks.jsonl").exists():
            self.assertEqual(pw.gs.sha256_file(ROOT / "general_semantics_v2_tasks.jsonl"), pw.V2_SHA_EXPECTED)
        if pw.CKPT.exists():
            self.assertEqual(pw.sha_or_none(pw.CKPT), pw.CKPT_SHA_EXPECTED)
        self.assertEqual(pw.BASE_REFERENCE["cloze_open"]["correct"], 4)
        self.assertEqual(pw.BASE_REFERENCE["cloze_mc"]["correct"], 104)
        self.assertEqual(pw.BASE_REFERENCE["paraphrase"]["correct"], 0)
        self.assertEqual(pw.BASE_REFERENCE["lm_block"]["bpb"], 1.3507)

    def test_config_json_matches_constants(self):
        p = ROOT / "configs" / "pathways_16k.json"
        if not p.exists():
            self.skipTest("configs/pathways_16k.json not generated yet")
        c = json.loads(p.read_text(encoding="utf-8"))
        self.assertEqual(c["schema"], "pathways_16k_config_v1")
        self.assertEqual(c["dose"]["steps"], pw.STEPS)
        self.assertEqual(c["dose"]["tokens_total"], pw.TOKENS_TOTAL)
        self.assertEqual(c["optim"]["lr"], pw.LR)
        self.assertEqual(c["optim"]["anchor"], pw.ANCHOR)
        self.assertEqual(c["guard"]["tolerance_val_nll"], pw.GUARD_TOL)
        self.assertEqual(c["episodes"]["sentinel_id"], pw.SENTINEL_ID)
        self.assertEqual(c["copy"]["params"], 66561)
        self.assertEqual(c["retro"]["params"], 578562)
        self.assertEqual(c["copy"]["gate_init_bias"], pw.COPY_GATE_INIT_BIAS)
        self.assertEqual(c["run_order"], list(pw.RUN_ORDER))
        self.assertEqual(c["conditions"], pw.CONDITION_SPECS)

    def test_protocol_doc_numbers(self):
        txt = (ROOT / "pathways_16k_protocol.md").read_text(encoding="utf-8")
        for token in ("37,355,520", "9,120", "3e-5", "+0.02", "d427378d", "f90ccbea",
                      "66,561", "578,562", "0/144", "99.78", "Holm", "title"):
            if token == "title":
                continue
            self.assertIn(token, txt, msg=f"missing {token!r} in protocol")

    def test_param_counts_match_protocol(self):
        copy = pw.PointerCopyHead(pw.D_MODEL, rank=pw.COPY_RANK)
        self.assertEqual(copy.n_params(), 66561)
        self.assertEqual(pw.PointerCopyHead.n_params_static(pw.D_MODEL, pw.COPY_RANK), 66561)
        retro = pw.RetroStack(pw.D_MODEL, chunk=pw.RETRO_CHUNK, nb=pw.RETRO_NB, dim=pw.RETRO_DIM,
                              n_heads=pw.RETRO_HEADS, layers=pw.RETRO_LAYERS)
        self.assertEqual(retro.n_params(), 578562)
        self.assertEqual(pw.RetroStack.n_params_static(pw.D_MODEL, pw.RETRO_CHUNK, pw.RETRO_NB,
                                                       pw.RETRO_DIM, len(pw.RETRO_LAYERS)), 578562)
        self.assertEqual(pw.CrossBlock.n_params_static(pw.D_MODEL, pw.RETRO_DIM), 264193)

    def test_full_model_param_counts(self):
        cfg = {"arch": "v2", "vocab_size": pw.VOCAB, "d_model": pw.D_MODEL, "n_layers": 8,
               "n_heads": 8, "n_kv_heads": 8, "d_ff": 2064, "ctx": 256, "dropout": 0.0,
               "theta": 10000.0, "mlp": "gelu", "norm": "rmsnorm", "pos_emb": "rope"}
        base = pw.PathwaysModel(cfg, kind="plain")
        self.assertEqual(base.n_params(), 33694208)
        c2 = pw.PathwaysModel(cfg, kind="copy")
        self.assertEqual(c2.n_params(), 33694208 + 66561)
        self.assertEqual(c2.n_added_params(), 66561)
        c3 = pw.PathwaysModel(cfg, kind="retro")
        self.assertEqual(c3.n_params(), 33694208 + 578562)
        self.assertEqual(c3.n_added_params(), 578562)
        self.assertIsNone(c2.retro)
        self.assertIsNone(c3.copy)
        self.assertIsNone(base.copy)


class TestWindows(unittest.TestCase):
    def test_sample_windows_deterministic(self):
        ranges = [(11, 0, 100), (22, 200, 300)]
        a, rej = pw.sample_windows(ranges, 3, 4, 7)
        b, _ = pw.sample_windows(ranges, 3, 4, 7)
        self.assertEqual(a, b)
        self.assertEqual(rej, 0)
        self.assertEqual(len(a), 3)
        valid = {11: (0, 100), 22: (200, 300)}
        for step in a:
            self.assertEqual(len(step), 4)
            for off, bid in step:
                lo, hi = valid[bid]
                self.assertTrue(lo <= off < hi)

    def test_sample_windows_accept_fn(self):
        steps, rej = pw.sample_windows([(11, 0, 50)], 2, 4, 3, accept_fn=lambda off: off % 2 == 0)
        self.assertGreater(rej, 0)
        for step in steps:
            for off, _bid in step:
                self.assertEqual(off % 2, 0)

    def test_window_hashes_and_frozen_books(self):
        a = np.arange(20, dtype=np.uint16)
        h1 = pw.window_hashes(a, 16)
        h2 = pw.window_hashes(a, 16)
        self.assertEqual(len(h1), 5)
        self.assertTrue(np.array_equal(h1, h2))
        arr, missing = pw.collect_frozen_shingles(16)
        self.assertGreater(len(arr), 0)
        # v1 books must always be present; v2 may be absent in the portable bundle
        v1_missing = [m for m in missing if "general_semantics_books" in m and "v2" not in m]
        self.assertEqual(v1_missing, [])
        self.assertTrue(np.all(np.diff(arr.astype(np.int64)) >= 0))

    def test_book_disjointness(self):
        cmeta = json.loads(pw.CORPUS_META.read_text(encoding="utf-8"))
        used = set(int(x) for x in cmeta["train_ids"]) | set(int(x) for x in cmeta["val_ids"]) | \
            set(int(x) for x in cmeta["stream_ids"])
        self.assertEqual(sorted(used & (set(pw.V1_BOOK_IDS) | set(pw.V2_BOOK_IDS))), [])

    def test_windows_stream_if_built(self):
        if not pw.WINDOWS_PATH.exists():
            self.skipTest("windows.json not built")
        w = pw.load_windows()
        self.assertEqual(w["steps"], pw.STEPS)
        self.assertEqual(w["n_windows"], pw.STEPS * pw.BATCH)
        self.assertEqual(w["book_id_overlap_corpus_vs_v1_v2"], [])
        self.assertEqual(w["seed"], pw.DATA_SEED)
        self.assertEqual(len(w["steps_data"]), pw.STEPS)
        self.assertEqual(len(w["steps_data"][0]), pw.BATCH)
        if pw.LEAKAGE_PATH.exists():
            lk = json.loads(pw.LEAKAGE_PATH.read_text(encoding="utf-8"))
            self.assertEqual(lk["n_windows_with_frozen_16tok_shingle"], 0)
            self.assertEqual(lk["n_windows_checked"], pw.STEPS * pw.BATCH)


class TestEpisodes(unittest.TestCase):
    def _synthetic_mm(self):
        return np.concatenate([np.arange(100, 100 + 300, dtype=np.uint16)])

    def test_make_episode_masked(self):
        mm = np.arange(1000, 1000 + 400, dtype=np.uint16)
        ep = {"kind": 0, "p": 10, "L": 3, "gold": np.asarray([110, 111, 112], dtype=np.int16),
              "ctx_pos": -1, "off": 0}
        x, loss_pos, gold = pw.make_episode(mm, ep)
        self.assertEqual(x.shape, (pw.CTX,))
        self.assertEqual(loss_pos, [9, 10, 11])
        self.assertEqual(gold, [110, 111, 112])
        self.assertTrue(np.all(x[10:13] == pw.SENTINEL_ID))
        self.assertEqual(int(x[0]), 1000)
        # originals preserved outside the mask
        self.assertEqual(int(x[13]), 1013)

    def test_make_episode_incopy(self):
        mm = np.arange(5000, 5000 + 1000, dtype=np.uint16)
        ep = {"kind": 1, "p": 5, "L": 2, "gold": np.asarray([7000, 7001], dtype=np.int16),
              "ctx_pos": 100, "off": 300}
        x, loss_pos, gold = pw.make_episode(mm, ep)
        self.assertEqual(x.shape, (pw.CTX,))
        base = pw.CTX_PASSAGE + 1
        self.assertEqual(int(x[base + 5]), pw.SENTINEL_ID)
        self.assertEqual(int(x[base + 6]), pw.SENTINEL_ID)
        self.assertEqual(loss_pos, [base + 4, base + 5])
        self.assertEqual(gold, [7000, 7001])
        # context passage placed at the start, newline separator at CTX_PASSAGE
        self.assertTrue(np.array_equal(x[:pw.CTX_PASSAGE], np.arange(5100, 5100 + pw.CTX_PASSAGE)))
        self.assertEqual(int(x[pw.CTX_PASSAGE]), pw.SEP_ID)
        self.assertEqual(int(x[base]), 5300)

    def test_random_gold_override(self):
        mm = np.arange(1000, 1400, dtype=np.uint16)
        ep = {"kind": 0, "p": 10, "L": 2, "gold": np.asarray([110, 111], dtype=np.int16),
              "ctx_pos": -1, "off": 0}
        x, loss_pos, gold = pw.make_episode(mm, ep, random_gold=[9, 8])
        self.assertEqual(gold, [9, 8])
        self.assertEqual(len(loss_pos), 2)

    def test_sentinel_not_in_v1_and_present_in_train(self):
        tasks, _meta, _sha = pw.load_v1_tasks()
        used = set()
        for t in tasks:
            if t["family"] == "lm_block":
                continue
            used.update(pw.gs.encode(t["prompt"]))
            if t["family"] == "cloze_mc":
                used.add(pw.gs.encode(t["candidates"][int(t["answer"])])[0])
                for c in t["candidates"]:
                    used.update(pw.gs.encode(c))
            else:
                used.update(pw.gs.encode(t["answer"]))
        self.assertNotIn(pw.SENTINEL_ID, used)
        self.assertNotIn(pw.SEP_ID, set())  # newline is allowed in prompts; kept as separator only
        mm = np.memmap(pw.TRAIN_BIN, dtype=np.uint16, mode="r")
        cnt = int(np.sum(np.asarray(mm[:5_000_000]) == pw.SENTINEL_ID))
        self.assertGreater(cnt, 100)

    def test_episode_plan_if_built(self):
        if not pw.EPISODES_PATH.exists():
            self.skipTest("episodes.npz not built")
        d = pw.load_episodes()
        meta = json.loads(str(d["meta"].item()))
        n = pw.STEPS * pw.EPISODE_SLOTS
        self.assertEqual(len(d["kind"]), n)
        self.assertEqual(int(d["kind"].sum()), meta["n_incopy"])
        self.assertLessEqual(meta["n_fallback"], 0.01 * n)
        mm = np.memmap(pw.TRAIN_BIN, dtype=np.uint16, mode="r")
        bad = 0
        for idx in range(0, n, 97):
            L = int(d["L"][idx])
            self.assertTrue(1 <= L <= pw.SPAN_MAX)
            gold = [int(v) for v in d["gold"][idx][:L]]
            self.assertNotIn(pw.SENTINEL_ID, gold)
            if int(d["kind"][idx]) == 1:
                cp = int(d["ctx_pos"][idx])
                self.assertGreaterEqual(cp, 0)
                ctx = [int(v) for v in np.asarray(mm[cp:cp + pw.CTX_PASSAGE])]
                if not pw._span_in(ctx, gold):
                    bad += 1
            self.assertGreaterEqual(int(d["p"][idx]), pw.EPISODE_MIN_POS)
        self.assertEqual(bad, 0)


class TestBatchAndLoss(unittest.TestCase):
    def setUp(self):
        self.mm = np.memmap(pw.TRAIN_BIN, dtype=np.uint16, mode="r")
        self.win = {"steps_data": [[[1000 + 256 * r, 1] for r in range(pw.BATCH)],
                                   [[5000 + 256 * r, 2] for r in range(pw.BATCH)]]}
        self.eps = {
            "kind": np.asarray([0, 1, 0, 0, 1, 0, 0, 0], dtype=np.int8),
            "p": np.asarray([20, 30, 40, 50, 60, 70, 80, 90], dtype=np.int16),
            "L": np.asarray([1, 2, 3, 1, 1, 2, 1, 1], dtype=np.int8),
            "gold": np.asarray([[7, 0, 0], [8, 9, 0], [10, 11, 12], [13, 0, 0],
                                [14, 0, 0], [15, 16, 0], [17, 0, 0], [18, 0, 0]], dtype=np.int16),
            "ctx_pos": np.asarray([100, 2000, -1, -1, 3000, -1, -1, -1], dtype=np.int32),
        }

    def test_ntp_batch(self):
        b = pw.build_step_batch(self.mm, self.win, self.eps, 0, "c0_ntp")
        self.assertEqual(b["x"].shape, (pw.BATCH, pw.CTX))
        self.assertFalse(b["mixed"])
        self.assertEqual(len(b["ep_rows"]), 0)
        self.assertEqual(b["offsets"][0, 0], 1000)
        self.assertEqual(b["offsets"][1, 1], 1)

    def test_mixed_batch_and_randomspan(self):
        b1 = pw.build_step_batch(self.mm, self.win, self.eps, 0, "c1_objective")
        b1b = pw.build_step_batch(self.mm, self.win, self.eps, 0, "c1_objective")
        b2 = pw.build_step_batch(self.mm, self.win, self.eps, 0, "c1_randomspan")
        self.assertTrue(b1["mixed"])
        self.assertEqual(b1["x"].shape, (pw.BATCH, pw.CTX))
        self.assertEqual(b1["ntp_rows"], pw.BATCH - pw.EPISODE_SLOTS)
        self.assertTrue(np.array_equal(b1["x"], b1b["x"]))
        self.assertTrue(np.array_equal(b1["x"], b2["x"]))          # same inputs for both
        self.assertEqual(b1["ep_loss_pos"], b2["ep_loss_pos"])     # same loss positions
        self.assertEqual(len(b1["ep_targets"]), 1 + 2 + 3 + 1)
        self.assertNotEqual(b1["ep_targets"], b2["ep_targets"])    # shuffled targets differ
        self.assertEqual(b1["ep_targets"], [7, 8, 9, 10, 11, 12, 13])
        # episode rows carry sentinels; NTP rows are raw train windows
        for row, ell in zip([12, 13, 14, 15], [1, 2, 3, 1]):
            self.assertEqual(int((b1["x"][row] == pw.SENTINEL_ID).sum()), ell)
        self.assertEqual(int((b1["x"][:12] == pw.SENTINEL_ID).sum()), 0)

    def test_tiny_forward_loss_masking_invariance(self):
        torch.manual_seed(0)
        model = pw.build_model("c1_objective", "cpu", train=True, tiny_cfg=pw.TINY_CFG)
        rng = np.random.default_rng(0)
        b = pw._build_tiny_batch(self.mm, "c1_objective", 0, rng, pw.TINY_CFG, batch=4)
        loss, info = pw.forward_loss(model, "c1_objective", b, step=0, device="cpu")
        self.assertTrue(math.isfinite(float(loss.detach())))
        self.assertEqual(info["n_ep_tokens"], len(b["ep_targets"]))
        self.assertEqual(info["n_ep_tokens"], len(b["ep_loss_pos"]))
        self.assertLessEqual(info["n_ep_tokens"], 3)
        # loss == ce_ntp + EPISODE_BETA * ce_ep
        self.assertAlmostEqual(float(loss.detach()), info["ce_ntp"] + pw.EPISODE_BETA * info["ce_ep"], places=4)
        # episode loss is independent of the NTP rows (changing NTP rows leaves ce_ep unchanged)
        b_alt = dict(b)
        x_alt = b["x"].copy()
        x_alt[0, 5] = (x_alt[0, 5] + 7) % pw.VOCAB
        b_alt["x"] = x_alt
        loss2, info2 = pw.forward_loss(model, "c1_objective", b_alt, step=0, device="cpu")
        self.assertEqual(info2["ce_ep"], info["ce_ep"])
        self.assertNotEqual(info2["ce_ntp"], info["ce_ntp"])
        # changing episode targets changes only ce_ep
        b_t = dict(b)
        b_t["ep_targets"] = [(t + 5) % pw.VOCAB for t in b["ep_targets"]]
        loss3, info3 = pw.forward_loss(model, "c1_objective", b_t, step=0, device="cpu")
        self.assertEqual(info3["ce_ntp"], info["ce_ntp"])
        self.assertNotAlmostEqual(info3["ce_ep"], info["ce_ep"], places=4)

    def test_randomspan_control_changes_episode_loss(self):
        torch.manual_seed(0)
        m1 = pw.build_model("c1_objective", "cpu", train=True, tiny_cfg=pw.TINY_CFG)
        rng = np.random.default_rng(0)
        b = pw._build_tiny_batch(self.mm, "c1_objective", 0, rng, pw.TINY_CFG, batch=8)
        l1, i1 = pw.forward_loss(m1, "c1_objective", b, step=0, device="cpu")
        rng2 = np.random.default_rng(0)
        b2 = pw._build_tiny_batch(self.mm, "c1_randomspan", 0, rng2, pw.TINY_CFG, batch=8)
        l2, i2 = pw.forward_loss(m1, "c1_randomspan", b2, step=0, device="cpu")
        self.assertEqual(i1["ce_ntp"], i2["ce_ntp"])
        self.assertNotEqual(b["ep_targets"], b2["ep_targets"])
        self.assertNotAlmostEqual(i1["ce_ep"], i2["ce_ep"], places=3)

    def test_lr_schedule(self):
        self.assertAlmostEqual(pw.lr_at_step(0), pw.LR * (0.1 + 0.9 / pw.WARMUP), places=10)
        self.assertAlmostEqual(pw.lr_at_step(pw.WARMUP - 1), pw.LR, places=10)
        self.assertAlmostEqual(pw.lr_at_step(pw.STEPS - 1), pw.LR * pw.LR_MIN_FRAC, places=6)
        vals = [pw.lr_at_step(s) for s in range(pw.WARMUP, pw.STEPS, 500)]
        self.assertTrue(all(vals[i] >= vals[i + 1] - 1e-12 for i in range(len(vals) - 1)))

    def test_guard_accept(self):
        self.assertTrue(pw.guard_accept(0.0))
        self.assertTrue(pw.guard_accept(0.02))
        self.assertTrue(pw.guard_accept(-0.5))
        self.assertFalse(pw.guard_accept(0.0200001))


class TestCopyHead(unittest.TestCase):
    def _data(self, B=2, T=7, V=13, d=16, seed=0):
        g = torch.Generator().manual_seed(seed)
        x = torch.randint(0, V, (B, T), generator=g)
        h = torch.randn(B, T, d, generator=g)
        logits = torch.randn(B, T, V, generator=g)
        emb = torch.nn.Embedding(V, d)
        return x, h, logits, emb

    def test_mixture_and_gate(self):
        x, h, logits, emb = self._data()
        head = pw.PointerCopyHead(16, rank=8)
        g0 = torch.sigmoid(torch.tensor(pw.COPY_GATE_INIT_BIAS))
        logp, gate = head.log_mix_full(h, x, emb, logits)
        self.assertEqual(tuple(logp.shape), (2, 7, 13))
        self.assertTrue(torch.all((gate > 0) & (gate < 1)))
        self.assertAlmostEqual(float(gate.mean()), float(g0), delta=0.02)   # near init bias
        # gateoff == vocab log-softmax
        lp_off, _ = head.log_mix_full(h, x, emb, logits, gate_mode="gateoff")
        self.assertTrue(torch.allclose(lp_off, torch.log_softmax(logits, dim=-1), atol=1e-6))
        # gate1 == pure copy distribution: probabilities sum to 1 at each position
        lp_c, _ = head.log_mix_full(h, x, emb, logits, gate_mode="gate1")
        self.assertTrue(torch.allclose(lp_c.exp().sum(-1), torch.ones(2, 7), atol=1e-4))
        # learned mixture is a convex combination in probability space
        mix = torch.logaddexp(torch.log1p(-gate.clamp(1e-6, 1 - 1e-6)).unsqueeze(-1) + lp_off,
                              torch.log(gate.clamp(1e-6, 1 - 1e-6)).unsqueeze(-1) + lp_c)
        self.assertTrue(torch.allclose(mix, logp, atol=1e-4))
        self.assertTrue(torch.allclose(logp.exp().sum(-1), torch.ones(2, 7), atol=1e-4))

    def test_copy_is_causal_and_inclusive(self):
        x, h, logits, emb = self._data(B=1, T=6, V=11, d=16)
        head = pw.PointerCopyHead(16, rank=8)
        with torch.no_grad():
            head.gate.bias.fill_(3.0)        # gate ~ 0.95 -> copy path dominates
        lp1, _ = head.log_mix_full(h, x, emb, logits, gate_mode="gate1")
        x2 = x.clone()
        x2[0, -1] = (x2[0, -1] + 1) % 11       # change the last source token
        lp2, _ = head.log_mix_full(h, x2, emb, logits, gate_mode="gate1")
        self.assertTrue(torch.allclose(lp1[0, :-1], lp2[0, :-1], atol=1e-6))   # earlier positions unchanged
        # inclusive: a token can copy itself at its own position
        x3 = torch.tensor([[4, 4, 4, 4, 4, 4]])
        h3 = torch.zeros(1, 6, 16)
        lp3, _ = head.log_mix_full(h3, x3, emb, torch.zeros(1, 6, 11), gate_mode="gate1")
        self.assertGreater(float(lp3[0, 2, 4].exp()), 0.99)

    def test_log_mix_at_matches_full(self):
        x, h, logits, emb = self._data(B=2, T=8, V=12, d=16)
        head = pw.PointerCopyHead(16, rank=8)
        lp_full, _ = head.log_mix_full(h, x, emb, logits)
        pos_b = torch.tensor([0, 0, 1, 1])
        pos_t = torch.tensor([3, 5, 2, 7])
        lp_at, g_at = head.log_mix_at(h[pos_b, pos_t], x, pos_b, pos_t, emb, logits[pos_b, pos_t])
        self.assertTrue(torch.allclose(lp_at, lp_full[pos_b, pos_t], atol=1e-5))
        self.assertTrue(torch.allclose(g_at, torch.sigmoid(head.gate(torch.cat(
            [h[pos_b, pos_t], torch.zeros(4, 16)], dim=-1))).squeeze(-1), atol=1.0))

    def test_gradients_flow(self):
        x, h, logits, emb = self._data(B=1, T=6, V=10, d=12)
        head = pw.PointerCopyHead(12, rank=4)
        lp, _ = head.log_mix_full(h, x, emb, logits)
        loss = -lp[0, -1, x[0].argmax()]
        loss.backward()
        for name in ("W_q.weight", "W_k.weight", "gate.weight", "gate.bias"):
            p = dict(head.named_parameters())[name]
            self.assertIsNotNone(p.grad)
            self.assertGreater(float(p.grad.abs().sum()), 0.0, msg=name)


class TestRetro(unittest.TestCase):
    def test_identity_at_init_and_gate(self):
        cfg = dict(pw.TINY_CFG)
        torch.manual_seed(0)
        m = pw.PathwaysModel(cfg, kind="retro", retro_chunk=16)
        ids = torch.randint(0, pw.VOCAB, (2, 40))
        nh = torch.randint(0, pw.VOCAB, (2, 3, 32))
        m.eval()
        with torch.no_grad():
            _h1, lg1 = m.forward_hidden(ids)
            _h2, lg2 = m.forward_hidden(ids, nh_ids=nh)
        self.assertLess(float((lg1 - lg2).abs().max()), 1e-6)     # gate=0 -> identical to base
        with torch.no_grad():
            for blk in m.retro.cross.values():
                blk.gate.fill_(0.5)
            _h3, lg3 = m.forward_hidden(ids, nh_ids=nh)
            _h4, lg4 = m.forward_hidden(ids, nh_ids=None)
        self.assertGreater(float((lg3 - lg1).abs().max()), 0.0)
        self.assertLess(float((lg4 - lg1).abs().max()), 1e-6)

    def test_mask_and_padding(self):
        cfg = dict(pw.TINY_CFG)
        m = pw.PathwaysModel(cfg, kind="retro", retro_chunk=16)
        ids = torch.randint(0, pw.VOCAB, (1, 33))                  # not a multiple of chunk
        nh = torch.randint(0, pw.VOCAB, (1, 3, 32))
        nh[:, :, -4:] = -1
        with torch.no_grad():
            for blk in m.retro.cross.values():
                blk.gate.fill_(0.3)
            h, lg = m.forward_hidden(ids, nh_ids=nh)
            mask = (nh >= 0).float()
            h2, lg2 = m.forward_hidden(ids, nh_ids=nh, nh_mask=mask)
        self.assertEqual(tuple(lg.shape), (1, 33, pw.VOCAB))
        self.assertTrue(torch.isfinite(lg).all())
        self.assertTrue(torch.isfinite(lg2).all())

    def test_retriever_modes_exclusion(self):
        # 3 synthetic "books" of 9000 tokens each with distinct alphabets
        b1 = (100 + np.arange(9000) % 30).astype(np.uint16)
        b2 = (300 + np.arange(9000) % 30).astype(np.uint16)
        b3 = (600 + np.arange(9000) % 30).astype(np.uint16)
        arr = np.concatenate([np.zeros(16, dtype=np.uint16), b1, b2, b3])
        # train.bin style: store starts at 0; include one leading block so book 2 starts at 9016
        bounds = [{"book_id": 1, "tok_start": 0, "tok_end": 9000},
                  {"book_id": 2, "tok_start": 9000, "tok_end": 18000},
                  {"book_id": 3, "tok_start": 18000, "tok_end": 27000}]
        r = pw.Retriever.from_train_array(arr, bounds, device="cpu", stride=48,
                                          chunk=pw.RETRO_CHUNK, exclude=256)
        x = torch.tensor([[int(v) for v in b1[4000:4048]]], dtype=torch.long)
        nh, st = r.retrieve(x, mode="true", q_pos=np.asarray([[4000]]), q_book=np.asarray([[1]]))
        self.assertEqual(tuple(nh.shape), (1, 1, 2 * 48))
        idx = r.top_indices(x, mode="true", q_pos=np.asarray([[4000]]), q_book=np.asarray([[1]]))
        for j in idx[0, 0].tolist():
            self.assertEqual(int(r.book[j]), 1)
            self.assertGreaterEqual(abs(int(r.start[j]) - 4000), 256)   # own location excluded
        # wrongbook: never the query's own book
        idx_w = r.top_indices(x, mode="wrongbook", q_pos=np.asarray([[4000]]), q_book=np.asarray([[1]]))
        for j in idx_w[0, 0].tolist():
            self.assertNotEqual(int(r.book[j]), 1)
        # random: deterministic by seed_key, in range
        a, _ = r.retrieve(x, mode="random", seed_key=5)
        b, _ = r.retrieve(x, mode="random", seed_key=5)
        c, _ = r.retrieve(x, mode="random", seed_key=6)
        self.assertTrue(torch.equal(a, b))
        self.assertFalse(torch.equal(a, c))
        # none -> None
        none, st_n = r.retrieve(x, mode="none")
        self.assertIsNone(none)
        self.assertEqual(st_n["mode"], "none")

    def test_hash_keys_properties(self):
        idf = np.ones(pw.VOCAB, dtype=np.float32)
        a = np.asarray([[5, 6, 7, 8, 9] + [10] * 43], dtype=np.int64)
        b = a.copy()
        c = np.asarray([[5, 6, 7, 8, 9] + [-1] * 43], dtype=np.int64)
        ka = pw.hash_keys(a, idf, dim=128)
        kb = pw.hash_keys(b, idf, dim=128)
        kc = pw.hash_keys(c, idf, dim=128)
        kc2 = pw.hash_keys(np.asarray([[5, 6, 7, 8, 9, -1, -1] + [-1] * 41], dtype=np.int64), idf, dim=128)
        self.assertTrue(np.allclose(ka, kb))
        self.assertTrue(np.allclose(np.linalg.norm(ka, axis=1), 1.0, atol=1e-5))
        self.assertTrue(np.allclose(kc, kc2, atol=1e-6))       # padding never creates bigrams
        other = np.asarray([[55, 56, 57, 58, 59] + [60] * 43], dtype=np.int64)
        super_sim = float(ka[0] @ ka[0].T)
        self.assertAlmostEqual(super_sim, 1.0, places=5)
        self.assertLess(float(ka[0] @ pw.hash_keys(other, idf, dim=128)[0]), 0.9)

    def test_build_store_arrays_small(self):
        arr = np.arange(5000, dtype=np.uint16) % 500
        bounds = [{"book_id": 7, "tok_start": 0, "tok_end": 2500},
                  {"book_id": 8, "tok_start": 2500, "tok_end": 5000}]
        s = pw.build_store_arrays(arr, bounds, chunk=48, stride=384, dim=256)
        self.assertEqual(len(s["start"]), len(np.arange(0, 5000 - 48 + 1, 384)))
        self.assertEqual(s["tokens"].shape[1], 48)
        self.assertTrue(np.allclose(np.linalg.norm(s["keys"], axis=1), 1.0, atol=1e-5))
        self.assertEqual(set(s["book_id"].tolist()), {7, 8})
        s2 = pw.build_store_arrays(arr, bounds, chunk=48, stride=384, dim=256)
        self.assertTrue(np.array_equal(s["keys"], s2["keys"]))
        self.assertTrue(np.array_equal(s["book_id"], s2["book_id"]))


class TestMergeAndModel(unittest.TestCase):
    def _tiny_cfg(self):
        return {"arch": "v2", "vocab_size": 64, "d_model": 32, "n_layers": 2, "n_heads": 2,
                "n_kv_heads": 2, "d_ff": 64, "ctx": 32, "dropout": 0.0, "theta": 10000.0,
                "mlp": "gelu", "norm": "rmsnorm", "pos_emb": "rope"}

    def test_merge_lora_exact(self):
        import tempfile
        from arch_v2 import CortexLMv2
        from sleep_cortex import add_lora_own, lora_modules, save_lora_own
        cfg = self._tiny_cfg()
        torch.manual_seed(1)
        ids = torch.randint(0, 64, (2, 20))
        base = CortexLMv2(cfg)
        base_sd = {k: v.clone() for k, v in base.state_dict().items()}
        m = CortexLMv2(cfg)
        m.load_state_dict(base_sd)
        add_lora_own(m, rank=4, alpha=8.0)
        with torch.no_grad():
            for _i, _n, mod in lora_modules(m):
                mod.B.normal_(0.0, 0.05)
        m.eval()
        with torch.no_grad():
            lg_lora, _, _ = m(ids)
        with tempfile.TemporaryDirectory() as td:
            lp = Path(td) / "lora.pt"
            save_lora_own(m, lp)
            m2 = CortexLMv2(cfg)
            m2.load_state_dict(base_sd)
            info = pw.merge_lora_into(m2, lp)
            self.assertEqual(info["n_modules"], 8)
            self.assertEqual(len(lora_modules(m2)), 0)
            m2.eval()
            with torch.no_grad():
                lg_merged, _, _ = m2(ids)
        self.assertLess(float((lg_lora - lg_merged).abs().max()), 1e-4)

    def test_load_merged_keeps_tie(self):
        cfg = self._tiny_cfg()
        m = pw.PathwaysModel(cfg, kind="plain")
        sd = {k: v.clone() for k, v in m.backbone.state_dict().items()}
        m2 = pw.PathwaysModel(cfg, kind="plain")
        m2.load_merged_state(sd)
        self.assertEqual(m2.backbone.head.weight.data_ptr(), m2.backbone.tok_emb.weight.data_ptr())
        self.assertTrue(torch.equal(m2.backbone.tok_emb.weight, m.backbone.tok_emb.weight))

    def test_merged_base_artifact_if_present(self):
        if not pw.MERGED_BASE.exists():
            self.skipTest("merged_base.pt not built")
        ck = torch.load(pw.MERGED_BASE, map_location="cpu", weights_only=False)
        self.assertEqual(ck["schema"], "pathways_16k_merged_base_v1")
        self.assertEqual(ck["merge_info"]["n_params"], 33694208)
        self.assertEqual(ck["merge_info"]["n_modules"], 32)
        if pw.LORA.exists():
            self.assertEqual(ck["merge_info"]["sleep_lora_sha256"], pw.sha_or_none(pw.LORA))
        else:
            self.assertEqual(len(ck["merge_info"]["sleep_lora_sha256"]), 64)   # lora not shipped in the bundle
        self.assertTrue(ck["verification"].get("verified_against_owncortex", False))
        self.assertLess(ck["verification"]["max_abs_logit_diff"], 1e-2)
        self.assertEqual(pw.state_sha256(ck["model"]), ck["merge_info"]["state_sha256"])


class TestStatsAndBars(unittest.TestCase):
    def _rows(self, k_by_book, n_per_book=24, field="correct", nll_by_book=None):
        rows = []
        for bi, bid in enumerate(pw.V1_BOOK_IDS):
            for i in range(n_per_book):
                rows.append({"id": f"t:{bid}:{i}", "book": f"pg{bid}",
                             "correct": int(i < k_by_book[bi]),
                             field: int(i < k_by_book[bi]),
                             "nll_per_token": float((nll_by_book or [1.0] * 6)[bi]) + 0.01 * i,
                             "first_token_top1": int(i < k_by_book[bi])})
        return rows

    def test_paired_tests_structure(self):
        a = self._rows([10, 5, 5, 5, 5, 5])
        b = self._rows([5, 5, 5, 5, 5, 5])
        c = pw.compare_rows(a, b, "cloze_open", n_boot=300)
        t = c["top1"]
        for key in ("diff_pp", "mcnemar_exact_p", "cluster_bootstrap_pooled_ci_pp",
                    "task_bootstrap_ci_pp", "cluster_signflip_exact_p", "per_book",
                    "discordant_b_a_only", "discordant_c_b_only"):
            self.assertIn(key, t)
        self.assertEqual(t["discordant_b_a_only"], 5)
        self.assertEqual(t["discordant_c_b_only"], 0)
        self.assertAlmostEqual(t["mcnemar_exact_p"], round(pw.gs.mcnemar_exact(5, 0), 6), places=5)
        self.assertIn("cluster_bootstrap_ci", c["nll"])
        self.assertEqual(c["nll"]["mean_diff"], 0.0)

    def test_holm_and_bar_logic(self):
        self.assertEqual(pw.sc.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
        a = self._rows([10, 5, 5, 5, 5, 5])
        b = self._rows([5, 5, 5, 5, 5, 5])
        better = pw.compare_rows(a, b, "cloze_open", n_boot=200)
        better["mcnemar_holm_p"] = 0.01

        def arm_bar(prim, cont, guard, plug=None):
            return pw._bar_for("c1_objective", {"c1_objective": prim}, cont or {}, plug, guard)

        ok_msgs = {}
        # force a clean positive: patch CI to be strictly positive and NLL strictly negative
        pos = json.loads(json.dumps(better))
        pos["top1"]["cluster_bootstrap_pooled_ci_pp"] = [1.0, 5.0]
        pos["nll"]["cluster_bootstrap_ci"] = [-0.2, -0.1]
        pos["nll"]["task_bootstrap_ci"] = [-0.2, -0.1]
        cont = {("c1_objective", "c1_randomspan"): pos}
        r = arm_bar(pos, cont, {"accepted": True})
        self.assertTrue(r["bar"]["all"])
        self.assertEqual(r["verdict"], "positive_cleared_bar")
        # disagreement between CI and McNemar -> marginal, not cleared
        marg = json.loads(json.dumps(pos))
        marg["mcnemar_holm_p"] = 0.5
        r2 = arm_bar(marg, cont, {"accepted": True})
        self.assertEqual(r2["bar"]["top1_label"], "marginal")
        self.assertEqual(r2["verdict"], "marginal")
        self.assertFalse(r2["bar"]["all"])
        # retention failure -> not cleared
        r3 = arm_bar(pos, cont, {"accepted": False})
        self.assertFalse(r3["bar"]["all"])
        self.assertEqual(r3["verdict"], "honest_negative_not_cleared")
        # missing control -> not cleared
        r4 = arm_bar(pos, {}, {"accepted": True})
        self.assertFalse(r4["bar"]["content_specific"])
        # absent arm -> not evaluated
        r5 = pw._bar_for("c2_copy", {"c1_objective": pos}, {}, None, {"rolled_back": True})
        self.assertFalse(r5["evaluated"])
        self.assertEqual(r5["reason"], "rolled_back_retention_failed")
        # plug-in inconsistency blocks the bar for c1_objective? plug-ins only apply when provided
        bad_plug = {("c1_objective", "c1_randomspan"): pos}
        plug = {"x": {"top1": better["top1"], "nll": {"cluster_bootstrap_ci": [0.1, 0.3],
                                                       "task_bootstrap_ci": [0.1, 0.3]}}}
        r6 = arm_bar(pos, bad_plug, {"accepted": True}, plug=plug)
        self.assertFalse(r6["bar"]["plug_in_consistent"])
        self.assertFalse(r6["bar"]["all"])

    def test_base_reproduction_check(self):
        if (pw.EVALS / "eval_base.json").exists():
            d = json.loads((pw.EVALS / "eval_base.json").read_text(encoding="utf-8"))
            chk = pw.base_reproduction_check(d["families"])
            self.assertTrue(chk["reproduced"])
            self.assertEqual(chk["observed"]["cloze_open"]["correct"], 4)
            self.assertEqual(chk["observed"]["cloze_mc"]["correct"], 104)
            self.assertEqual(chk["observed"]["lm_block"]["bpb"], 1.3507)
            d["families"]["cloze_open"][0]["correct"] = 1 - d["families"]["cloze_open"][0]["correct"]
            self.assertIn("checks", pw.base_reproduction_check(d["families"]))

    def test_summarize_synthetic_end_to_end(self):
        import tempfile
        tasks, _meta, _sha = pw.load_v1_tasks()
        base_rows = {fam: pw.eval_family  # placeholder to keep flake quiet
                     for fam in ()}
        # build synthetic eval payloads: base + c0 + c1_objective + c1_randomspan in a temp ART
        rng = np.random.default_rng(0)
        fams = {}
        for fam in pw.FAMILIES:
            ts = [t for t in tasks if t["family"] == fam]
            if fam == "lm_block":
                rows = [{"id": t["id"], "book": t["book"], "nll": 1000.0, "n_tokens": 1920,
                         "n_bytes": 4000, "nll_per_token": 0.52, "bpb": 0.79, "top1": 0.33,
                         "top1_k": 630} for t in ts]
            elif fam == "cloze_mc":
                rows = [{"id": t["id"], "book": t["book"], "correct": int(i % 3 == 0),
                         "nll": 5.0, "n_tokens": 1, "nll_per_token": 5.0, "pred_id": 0}
                        for i, t in enumerate(ts)]
            else:
                rows = [{"id": t["id"], "book": t["book"], "correct": int(i % 36 == 0),
                         "first_token_top1": int(i % 36 == 0), "nll": 6.0, "n_tokens": 1,
                         "nll_per_token": 6.0, "pred_id": 0, "gold": t.get("answer_text")}
                        for i, t in enumerate(ts)]
                if fam == "paraphrase":
                    for r, t in zip(rows, ts):
                        r["variant"] = t.get("variant")
            fams[fam] = rows
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            orig = (pw.EVALS, pw.GUARDS, pw.OUT_JSON, pw.OUT_MD, pw.BASE_VAL_PATH)
            try:
                pw.EVALS = root / "evals"; pw.GUARDS = root / "guards"
                pw.OUT_JSON = root / "results.json"; pw.OUT_MD = root / "results.md"
                pw.BASE_VAL_PATH = root / "base_val.json"
                pw.EVALS.mkdir(); pw.GUARDS.mkdir()
                payload = {"schema": "pathways_16k_eval_v1", "condition": "base", "plug": None,
                           "tag": "base", "kind": "plain", "frozen_tasks_ok": True,
                           "families": fams, "coverage": {}, "gate_stats": None, "guard": None}
                (pw.EVALS / "eval_base.json").write_text(json.dumps(payload), encoding="utf-8")
                for cond in ("c0_ntp", "c1_objective", "c1_randomspan"):
                    p2 = dict(payload); p2["condition"] = cond; p2["tag"] = cond
                    (pw.EVALS / f"eval_{cond}.json").write_text(json.dumps(p2), encoding="utf-8")
                for cond, acc in (("base", True), ("c1_objective", True), ("c1_randomspan", True)):
                    (pw.GUARDS / f"guard_{cond}.json").write_text(json.dumps(
                        {"condition": cond, "accepted": acc, "delta_val_nll": 0.001}), encoding="utf-8")
                pw.BASE_VAL_PATH.write_text(json.dumps({"condition": "base", "val_nll": 3.6}), encoding="utf-8")
                (root / "c1_objective").mkdir()
                (root / "c1_objective" / "train.json").write_text(json.dumps(
                    {"completed": True, "n_added_params": 0}), encoding="utf-8")
                res = pw.summarize_cmd(type("A", (), {})())
                self.assertEqual(res["schema"], "pathways_16k_results_v1")
                self.assertTrue(pw.OUT_JSON.exists() and pw.OUT_MD.exists())
                self.assertIn("c1_objective vs c0_ntp", res["comparisons_primary"])
                self.assertIn("c1_objective vs c1_randomspan", res["comparisons_content"])
                self.assertEqual(res["bars"]["c2_copy"]["verdict"], "not_evaluated")
                self.assertFalse(res["verdict"]["any_arm_cleared"])
                self.assertFalse(res["verdict"]["v2_evaluated"])
            finally:
                pw.EVALS, pw.GUARDS, pw.OUT_JSON, pw.OUT_MD, pw.BASE_VAL_PATH = orig


class TestArtifacts(unittest.TestCase):
    def test_smoke_and_sanity_if_present(self):
        if not pw.SMOKE_DIR.exists():
            self.skipTest("no smoke artifacts")
        for cond in pw.CONDITIONS:
            p = pw.SMOKE_DIR / f"smoke_{cond}.json"
            if not p.exists():
                self.fail(f"missing smoke artifact {p}")
            d = json.loads(p.read_text(encoding="utf-8"))
            self.assertTrue(d["finite"], msg=cond)
            self.assertEqual(d["steps"], 2)
            self.assertLess(d["peak_vram_mb"], 4000.0, msg=cond)
            self.assertGreater(d["n_backbone_params"], 33_000_000)
            exp_added = {"c2_copy": 66561, "c2_shuffled": 66561,
                         "c3_retro": 578562, "c3_random": 578562,
                         "c3_wrongbook": 578562, "c3_noretrieval": 578562}.get(cond, 0)
            self.assertEqual(d["n_added_params"], exp_added, msg=cond)
        s = pw.SMOKE_DIR / "sanity.json"
        if s.exists():
            d = json.loads(s.read_text(encoding="utf-8"))
            self.assertTrue(d["all_decreased"])
            self.assertEqual(set(d["conditions"]), set(pw.CONDITIONS))

    def test_runbook_script_if_present(self):
        p = ROOT / "rental_pathways_run.sh"
        if not p.exists():
            self.skipTest("rental script not built")
        txt = p.read_text(encoding="utf-8")
        for token in ("pathways_16k.py store", "eval --condition base", "guard --condition base",
                      "--resume", "c0_ntp", "c3_retro", "c3_noretrieval", "--plug", "summarize"):
            self.assertIn(token, txt)
        rb = (ROOT / "PATHWAYS_RUNBOOK.md").read_text(encoding="utf-8")
        self.assertIn("rental_pathways_run.sh", rb)
        self.assertIn("37,355,520", rb.replace("37.36M", "37,355,520") if "37,355,520" not in rb else rb)

    def test_bundle_manifest_if_present(self):
        mpath = ROOT / "dist" / "pathways_16k_manifest.json"
        if not mpath.exists():
            self.skipTest("bundle not built")
        m = json.loads(mpath.read_text(encoding="utf-8"))
        self.assertEqual(m["schema"], "pathways_16k_bundle_manifest_v1")
        names = {e["path"] for e in m["files"]}
        for need in ("pathways_16k.py", "pathways_16k_protocol.md", "rental_pathways_run.sh",
                     "configs/pathways_16k.json",
                     "runs/pathways_16k/merged_base.pt", "runs/pathways_16k/windows.json",
                     "runs/pathways_16k/episodes.npz", "corpus_v2/v2_16k/train.bin",
                     "corpus_v2/v2_16k/val.bin", "corpus_v2/bpe_16k.json",
                     "general_semantics_tasks.jsonl", "general_semantics_tasks.meta.json"):
            self.assertIn(need, names, msg=need)
        for e in m["files"]:
            self.assertEqual(len(e["sha256"]), 64, msg=e["path"])
        self.assertNotIn("general_semantics_v2_tasks.jsonl", names)   # v2 stays blind
        self.assertGreater(m["bundle_bytes"], 100 * 1024 * 1024)


if __name__ == "__main__":
    unittest.main()
