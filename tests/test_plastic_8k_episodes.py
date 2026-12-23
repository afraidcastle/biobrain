"""CPU unit tests for the 8k plastic pilot episode extension (card t_b6002d79).

Covers: extension episode plans (mixture, invariants, determinism, leakage audit),
8k development ruler v2 (frozen v1 unchanged, recall_para / recall_role boundary checks),
extension runner wiring (tiny forward step, stats/summarize on synthetic evals).
"""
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

import build_gs_8k_dev as B  # noqa: E402
import build_gs_8k_dev_v2 as B2  # noqa: E402
import episodes_8k_ext as E  # noqa: E402
import plastic_8k as p8  # noqa: E402
import plastic_8k_ext as PX  # noqa: E402
import stats_conventions as sc  # noqa: E402

MM = None
SH = None
WIN = None
PLAN = None
PLAN_R = None


def _mm():
    global MM
    if MM is None:
        MM = np.memmap(p8.TRAIN_BIN, dtype=np.uint16, mode="r")
    return MM


def _sh():
    global SH
    if SH is None:
        SH = p8.heldout_shingles()
    return SH


def _win():
    global WIN
    if WIN is None:
        WIN = p8.load_windows()
    return WIN


def _plan():
    global PLAN
    if PLAN is None:
        PLAN = E.load_plan(E.PLAN_MIXED)
    return PLAN


def _plan_r():
    global PLAN_R
    if PLAN_R is None:
        PLAN_R = E.load_plan(E.PLAN_RANDOM)
    return PLAN_R


def _indices(plan, variant, n, seed=0):
    idx = np.flatnonzero(plan["variant"] == variant)
    rng = np.random.default_rng(seed)
    if len(idx) <= n:
        return idx
    return idx[rng.choice(len(idx), size=n, replace=False)]


class TestExtEpisodePlan(unittest.TestCase):
    def test_mixed_plan_counts_and_shapes(self):
        plan = _plan()
        meta = plan["meta"]
        n = int(meta["n_episodes"])
        self.assertEqual(n, p8.STEPS * p8.EP_SLOTS)
        self.assertEqual(meta["schema"], E.SCHEMA)
        vc = meta["variant_counts"]
        self.assertEqual(vc["random"], 0)
        self.assertEqual(sum(vc.values()), n)
        # stratified target counts; emergency fallbacks (expected ~0) may move a few to literal
        self.assertLessEqual(abs(vc["literal"] - 68360), 25, vc)
        self.assertLessEqual(abs(vc["paraphrase"] - 34180), 25, vc)
        self.assertLessEqual(abs(vc["abstract"] - 34178), 25, vc)
        for k in ("variant", "kind", "off", "q", "p", "L", "gold", "anchor", "aL", "focus", "role",
                  "bpos", "blen", "fallback", "wide"):
            self.assertIn(k, plan)
        self.assertEqual(plan["bpos"].shape, (n, E.K_ROLES))
        self.assertEqual(plan["blen"].shape, (n, E.K_ROLES))
        self.assertEqual(int((plan["kind"] == 0).sum()), p8.STEPS)
        self.assertEqual(int((plan["kind"] == 1).sum()), p8.STEPS)
        self.assertEqual(meta["role_ids"], list(E.ROLE_IDS))
        self.assertEqual(meta["sentinel_id"], p8.SENTINEL_ID)

    def test_stratified_mixture_exact(self):
        plan = _plan()
        ms = plan["meta"]
        n_em = int(ms.get("n_emergency_fallback", 0))
        for slot in (0, 1):
            v = plan["variant"][plan["kind"] == slot]
            u, c = np.unique(v, return_counts=True)
            d = dict(zip(u.tolist(), c.tolist()))
            # per slot: n_steps = 4*q + 3 -> {literal x2, para x1, abstract x1} per block + remainder
            rem = p8.STEPS % 4
            blocks = p8.STEPS // 4
            exp_lit = blocks * 2 + min(rem, 2)
            exp_para = blocks * 1 + (1 if rem >= 3 else 0)
            exp_abs = blocks * 1
            # emergency fallbacks are counted as literal; allow for them (expected 0)
            self.assertGreaterEqual(d.get(E.V_LITERAL, 0), exp_lit)
            self.assertLessEqual(d.get(E.V_LITERAL, 0), exp_lit + n_em)
            self.assertLessEqual(d.get(E.V_PARA, 0), exp_para)
            self.assertLessEqual(d.get(E.V_ABSTRACT, 0), exp_abs)
            self.assertEqual(d.get(E.V_PARA, 0) + d.get(E.V_ABSTRACT, 0) + d.get(E.V_LITERAL, 0), p8.STEPS)

    def test_random_plan_all_random(self):
        plan = _plan_r()
        self.assertTrue((plan["variant"] == E.V_RANDOM).all())
        self.assertEqual(int(plan["meta"]["n_episodes"]), p8.STEPS * p8.EP_SLOTS)
        self.assertEqual(plan["meta"]["variant_counts"]["random"], p8.STEPS * p8.EP_SLOTS)
        self.assertTrue((plan["p"] == -1).all())
        self.assertTrue((plan["role"] == -1).all())

    def test_materialized_streams_basic(self):
        mm = _mm()
        plan = _plan()
        seen = set()
        for v in (E.V_LITERAL, E.V_PARA, E.V_ABSTRACT):
            for i in _indices(plan, v, 12, seed=v):
                x, lpos, gold, kind = E.make_stream_ext(mm, plan, int(i))
                seen.add(kind)
                self.assertEqual(x.shape, (p8.EP_LEN,))
                self.assertEqual(x.dtype, np.int64)
                q, L = int(plan["q"][i]), int(plan["L"][i])
                self.assertEqual(len(lpos), L)
                self.assertEqual(lpos, [q - 1 + j for j in range(L)])
                self.assertTrue(all(p >= (p8.EP_CHUNKS - 1) * p8.CTX for p in lpos))
                self.assertTrue(all(p < p8.EP_LEN for p in lpos))
                self.assertEqual(gold, [int(t) for t in plan["gold"][i][:L]])
                self.assertNotIn(p8.SENTINEL_ID, gold)
                if v != E.V_ABSTRACT:
                    self.assertTrue((x[q:q + L] == p8.SENTINEL_ID).all())
        self.assertEqual(seen, {E.V_LITERAL, E.V_PARA, E.V_ABSTRACT})

    def test_literal_and_paraphrase_invariants(self):
        mm = _mm()
        plan = _plan()
        for i in _indices(plan, E.V_LITERAL, 20, seed=1):
            x, lpos, gold, v = E.make_stream_ext(mm, plan, int(i))
            p, q, L = int(plan["p"][i]), int(plan["q"][i]), int(plan["L"][i])
            self.assertEqual(x[p:p + L].tolist(), gold)
            kind = int(plan["kind"][i])
            if kind == 0:
                self.assertTrue(p8.LONG_DIST[0] <= q - p <= p8.LONG_DIST[1])
            else:
                self.assertGreaterEqual(p, 768)
                self.assertTrue(p8.SHORT_DIST[0] <= q - p <= p8.SHORT_DIST[1])
        n_real = n_deg = 0
        for i in _indices(plan, E.V_PARA, 40, seed=2):
            x, lpos, gold, v = E.make_stream_ext(mm, plan, int(i))
            p, q, L = int(plan["p"][i]), int(plan["q"][i]), int(plan["L"][i])
            kind = int(plan["kind"][i])
            if plan["fallback"][i]:
                n_deg += 1
                self.assertEqual(x[p:p + L].tolist(), gold)   # recorded degenerate literal fallback
                continue
            n_real += 1
            aL = int(plan["aL"][i])
            anchor = [int(t) for t in plan["anchor"][i][:aL]]
            self.assertEqual(x[p:p + aL].tolist(), anchor)
            self.assertNotEqual(anchor, gold)
            self.assertTrue(1 <= aL <= 3)
            # literal copy impossible: gold absent from the memory/attention region
            ab = p8.LONG_DIST[1] if kind == 0 else p8.CTX
            self.assertFalse(E.occurs_in(x, 0, max(0, q - ab), q, gold))
            if kind == 0:
                self.assertGreaterEqual(q - p, p8.LONG_DIST[0])
            else:
                self.assertGreaterEqual(p, 768)
                self.assertTrue(p8.SHORT_DIST[0] <= q - p <= E.PARA_SHORT_BAND[1])
            # the anchor word must be a paraphrase variant of the gold word
            gold_word = E.B.decode(gold).strip()
            anchor_word = E.B.decode(anchor).strip()
            self.assertIn(anchor_word.lower(), {s.lower() for s in E.para_forms(gold_word)})
        self.assertGreater(n_real, 10)
        self.assertLessEqual(n_deg, 25)

    def test_abstract_invariants(self):
        mm = _mm()
        plan = _plan()
        n = 0
        for i in _indices(plan, E.V_ABSTRACT, 25, seed=3):
            x, lpos, gold, v = E.make_stream_ext(mm, plan, int(i))
            q, L = int(plan["q"][i]), int(plan["L"][i])
            tgt = int(plan["role"][i])
            self.assertTrue(0 <= tgt < E.K_ROLES)
            self.assertEqual(int(x[q - 1]), E.ROLE_IDS[tgt])
            self.assertTrue((x[q:q + L] == p8.SENTINEL_ID).all())
            nat = [int(np.count_nonzero(np.asarray(mm[int(plan["off"][i]):int(plan["off"][i]) + p8.EP_LEN],
                                                 dtype=np.int64) == E.ROLE_IDS[r])) for r in range(E.K_ROLES)]
            for r in range(E.K_ROLES):
                want = nat[r] + 1 + (1 if r == tgt else 0)
                self.assertEqual(int(np.count_nonzero(x == E.ROLE_IDS[r])), want)
                b = int(plan["bpos"][i][r])
                bl = int(plan["blen"][i][r])
                self.assertEqual(int(x[b]), E.ROLE_IDS[r])
                self.assertEqual(int(x[b + 1 + bl]), E.SEP_ID)
                self.assertTrue(1 <= bl <= 3)
                if int(plan["kind"][i]) == 0:
                    self.assertGreaterEqual(q - b, E.AB_LONG_BACK)
                else:
                    self.assertGreaterEqual(b, 512 if plan["wide"][i] else 768)
            b = int(plan["bpos"][i][tgt])
            self.assertEqual(x[b + 1:b + 1 + L].tolist(), gold)
            # gold occurs exactly once in the whole stream (unless recorded as relaxed fallback)
            n_occ = sum(1 for h in np.flatnonzero(x == gold[0])
                        if int(h) + L <= p8.EP_LEN and x[int(h):int(h) + L].tolist() == gold)
            if not plan["fallback"][i]:
                self.assertEqual(n_occ, 1)
            else:
                self.assertGreaterEqual(n_occ, 1)
            n += 1
        self.assertEqual(n, 25)

    def test_random_targets_absent_from_stream(self):
        mm = _mm()
        plan = _plan_r()
        for i in _indices(plan, E.V_RANDOM, 25, seed=4):
            x, lpos, gold, v = E.make_stream_ext(mm, plan, int(i))
            self.assertEqual(v, E.V_RANDOM)
            self.assertFalse(E.occurs_in(x, 0, 0, p8.EP_LEN, gold))
            self.assertNotIn(p8.SENTINEL_ID, gold)
            # the natural stream around the mask is untouched train text besides the sentinel
            self.assertEqual(int(plan["p"][i]), -1)

    def test_generator_determinism(self):
        mm = _mm()
        plan = _plan()
        win = _win()
        sh = _sh()
        rng_v = np.random.default_rng(np.random.SeedSequence([E.DATA_SEED_EXT, 0, 0, 9]))
        n_checked = 0
        for s in range(6):
            for slot in (0, 1):
                idx = s * p8.EP_SLOTS + slot
                v = int(plan["variant"][idx])
                off = int(win["steps_data"][s][p8.NTP_SLOTS + slot][0])
                self.assertEqual(off, int(plan["off"][idx]))
                rng = np.random.default_rng(np.random.SeedSequence([E.DATA_SEED_EXT, s, slot, E.DATA_SEED_EXT]))
                if v == E.V_LITERAL:
                    res = E.gen_literal(mm, off, slot, rng, sh)
                elif v == E.V_PARA:
                    res = E.gen_paraphrase(mm, off, slot, rng, sh)
                elif v == E.V_ABSTRACT:
                    res = E.gen_abstract(mm, off, slot, rng, sh)
                else:
                    res = E.gen_random(mm, off, slot, rng, sh, int(len(mm)))
                self.assertIsNotNone(res)
                self.assertEqual(res["q"], int(plan["q"][idx]))
                self.assertEqual(res["L"], int(plan["L"][idx]))
                self.assertEqual(res["gold"], [int(t) for t in plan["gold"][idx][:res["L"]]])
                self.assertEqual(res["p"], int(plan["p"][idx]))
                self.assertEqual(bool(res["fallback"]), bool(plan["fallback"][idx]))
                if v == E.V_ABSTRACT:
                    self.assertEqual(res["bpos"], [int(b) for b in plan["bpos"][idx]])
                    self.assertEqual(res["blen"], [int(b) for b in plan["blen"][idx]])
                    self.assertEqual(res["role"], int(plan["role"][idx]))
                n_checked += 1
        self.assertEqual(n_checked, 12)

    def test_para_relation_helper(self):
        self.assertIn("says", E.para_forms("said"))
        self.assertIn("said", E.para_forms("says"))
        self.assertIn("pleased", E.para_forms("glad"))
        self.assertIn("say", {s.lower() for s in E.para_forms("Said")})
        self.assertNotIn("Said", E.para_forms("Said"))
        # candidate exclusion of the gold itself
        ids = tuple(int(x) for x in B.encode(" said"))
        cands = [c for c, s in E.para_candidates("said", ids)]
        self.assertNotIn(ids, cands)

    def test_leakage_ext_audit(self):
        self.assertTrue(E.LEAK_EXT.exists(), "run episodes_8k_ext.py leakage")
        leak = json.loads(E.LEAK_EXT.read_text(encoding="utf-8"))
        self.assertEqual(leak["schema"], "plastic_8k_leakage_ext_v1")
        self.assertEqual(leak["shingle_k"], 16)
        for mode in ("mixed", "random"):
            rec = leak["plans"][mode]
            self.assertEqual(rec["n_streams_with_heldout_shingle"], 0, mode)
            self.assertEqual(rec["n_anchor_boundary_violations"], 0, mode)
            self.assertEqual(rec["n_bad_anchor"], 0, mode)
            self.assertEqual(rec["n_bad_gold"], 0, mode)
            self.assertEqual(rec["n_bad_integrity"], 0, mode)
            self.assertEqual(rec["plan_sha256"], p8.sha_or_none(E.PLAN_MIXED if mode == "mixed" else E.PLAN_RANDOM))
        td = leak["template_disjoint"]
        self.assertEqual(td["role_ids_total_in_frozen_templates"], 0)
        self.assertEqual(td["ext_template_strings"], [])
        self.assertEqual(len(leak["heldout_books"]), 29)

    def test_template_disjoint_check_live(self):
        td = E.template_disjoint_check()
        self.assertEqual(td["role_ids_total_in_frozen_templates"], 0)
        self.assertEqual(len(E.ROLE_STRS), E.K_ROLES)
        for rid, s in zip(E.ROLE_IDS, E.ROLE_STRS):
            self.assertEqual(B.decode([rid]), s)


class TestDevRulerV2(unittest.TestCase):
    def test_v1_unchanged(self):
        meta = json.loads(B.TASKS_META_PATH.read_text(encoding="utf-8"))
        self.assertEqual(meta["schema"], "general_semantics_8k_dev_v1")
        self.assertEqual(B.sha256_file(B.TASKS_PATH), meta["tasks_sha256"])
        self.assertEqual(meta["tasks_sha256"][:8], "013f9f75")
        self.assertEqual(meta["n_tasks"], 696)

    def test_v2_counts_and_superset(self):
        tasks, meta, by_fam, sha = B2.load_v2()
        self.assertEqual(meta["schema"], "general_semantics_8k_dev_v2")
        self.assertEqual(sha, meta["tasks_sha256"])
        self.assertEqual(meta["families"], {"cloze_open": 174, "cloze_mc": 174, "recall_far": 232,
                                            "recall_near": 87, "lm_block": 29, "recall_para": 232,
                                            "recall_role": 174})
        self.assertEqual(len(tasks), 1102)
        v1_tasks = [json.loads(l) for l in B.TASKS_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
        self.assertEqual([t for t in tasks if t["family"] in B.FAMILIES], v1_tasks)
        self.assertEqual(meta["v1_tasks_sha256"], json.loads(B.TASKS_META_PATH.read_text(encoding="utf-8"))["tasks_sha256"])
        self.assertEqual(sum(meta["para_relation_counts"].values()), 232)
        self.assertIn("recall_para", meta["mde"]["by_family"])
        self.assertIn("recall_role", meta["mde"]["by_family"])

    def test_v2_recall_para_boundaries(self):
        tasks, meta, by_fam, sha = B2.load_v2()
        for t in by_fam["recall_para"]:
            self.assertNotIn(B.SENTINEL_ID, t["answer_ids"])
            self.assertTrue(1 <= len(t["answer_ids"]) == t["answer_tokens"] <= 4)
            self.assertEqual(t["band"], [300, 1000])
            self.assertTrue(300 <= t["distance"] <= 1000)
            self.assertEqual(t["stream_tokens"], len(t["ids"]))
            self.assertLessEqual(len(t["ids"]), B.RECALL_MAX_STREAM)
            self.assertEqual(B.encode(t["answer"]), t["answer_ids"])
            self.assertEqual(t["answer"], " " + t["meta"]["target_word"])
            fo = t["fact_offset"]
            self.assertGreaterEqual(fo, 0)
            self.assertEqual(t["ids"][fo:fo + t["anchor_tokens"]], t["anchor_ids"])
            self.assertNotEqual(t["anchor_ids"], t["answer_ids"])
            self.assertEqual(t["meta"]["p_abs"] - t["meta"]["stream_start_abs"], fo)
            self.assertEqual(t["meta"]["q_abs"] - t["meta"]["stream_start_abs"], len(t["ids"]))
            # literal copy impossible: gold absent from the whole stream
            self.assertFalse(E.occurs_in(np.asarray(t["ids"], dtype=np.int64), 0, 0, len(t["ids"]), t["answer_ids"]))
            # anchor is a paraphrase variant word form
            self.assertIn(t["support_word"][1:].lower(),
                          {s.lower() for s in E.para_forms(t["meta"]["target_word"])})
            self.assertIn(t["relation"], ("morphological", "orthographic_case", "synonym", "other"))
            self.assertEqual(t["book"], t["id"].split(":")[1])

    def test_v2_recall_role_boundaries(self):
        tasks, meta, by_fam, sha = B2.load_v2()
        for t in by_fam["recall_role"]:
            self.assertEqual(len(t["ids"]), B2.ROLE_STREAM)
            x = np.asarray(t["ids"], dtype=np.int64)
            tgt = t["meta"]["role_index"]
            self.assertEqual(int(x[1023]), E.ROLE_IDS[tgt])
            self.assertEqual(t["meta"]["role_glyph_id"], int(E.ROLE_IDS[tgt]))
            for r in range(E.K_ROLES):
                self.assertEqual(int(np.count_nonzero(x == E.ROLE_IDS[r])), 2 if r == tgt else 1)
            bpos = t["meta"]["bind_positions"]
            blen = t["meta"]["value_lengths"]
            for r in range(E.K_ROLES):
                self.assertEqual(int(x[bpos[r]]), E.ROLE_IDS[r])
                self.assertEqual(int(x[bpos[r] + 1 + blen[r]]), E.SEP_ID)
                self.assertTrue(1 <= blen[r] <= 3)
            b = bpos[tgt]
            self.assertEqual(b, t["meta"]["target_binding_pos"])
            self.assertEqual(x[b + 1:b + 1 + len(t["answer_ids"])].tolist(), t["answer_ids"])
            self.assertGreaterEqual(1023 - b, B2.ROLE_MIN_BACK)
            self.assertEqual(t["distance"], 1023 - b)
            n_occ = sum(1 for h in np.flatnonzero(x == t["answer_ids"][0])
                        if int(h) + len(t["answer_ids"]) <= 1024
                        and x[int(h):int(h) + len(t["answer_ids"])].tolist() == t["answer_ids"])
            self.assertEqual(n_occ, 1)
            self.assertEqual(t["answer"], B.decode(t["answer_ids"]))
            self.assertNotIn(B.SENTINEL_ID, t["answer_ids"])
            self.assertEqual(t["family"], "recall_role")
            self.assertEqual(t["book"], t["id"].split(":")[1])


class TestExtRunner(unittest.TestCase):
    def test_arms_and_aliases(self):
        self.assertEqual(set(PX.EXT_ARMS), {"p1_mixed", "p1_random_episodes", "p2_mixed"})
        for name, spec in PX.EXT_ARMS.items():
            self.assertIn(spec["model_arm"], ("p1", "p2"))
            self.assertIn(spec["plan"], ("mixed", "random"))
        self.assertEqual(PX.EXT_ARMS["p1_mixed"]["model_arm"], PX.EXT_ARMS["p1_random_episodes"]["model_arm"])
        # p1_literal_only is the parent p1 checkpoint (reused, not retrained)
        self.assertIn("p1_literal_only", PX.EVAL_ALIASES)
        self.assertEqual(PX.EVAL_ALIASES["p1_literal_only"]["model_arm"], "p1")
        self.assertEqual(PX.EVAL_ALIASES["p1_literal_only"]["ckpt_arm"], "p1")
        dirs = PX.parent_ckpt_dirs("p1")
        self.assertIn(p8.ART / "p1", dirs)
        self.assertIn(PX.ROOT.parent / "plastic_8k" / "runs" / "plastic_8k" / "p1", dirs)
        cp, ma = PX.ckpt_for("p1_literal_only")
        self.assertEqual(ma, "p1")
        self.assertTrue(str(cp).endswith("p1" + "/ckpt.pt") or str(cp).endswith("p1" + "\\ckpt.pt"))
        self.assertEqual(PX.FAMILIES_V2, ("cloze_open", "cloze_mc", "recall_far", "recall_near",
                                          "lm_block", "recall_para", "recall_role"))
        self.assertEqual(PX.EXT_PRIMARY_FAMILY, "recall_para")
        self.assertEqual(len(PX.CONFIRM_COMPARISONS), 4)
        self.assertEqual(set(PX.EXT_ARMS).union(PX.EVAL_ALIASES), set(PX.EVAL_NAMES))
        for a, b, fam, _role in PX.CONFIRM_COMPARISONS:
            self.assertIn(fam, PX.FAMILIES_V2)

    def test_tiny_train_step_with_ext_streams(self):
        mm = _mm()
        plan = _plan()
        win = _win()
        torch.manual_seed(5)
        p8.seed_all(p8.SEED)
        model, cfg = p8.build_model("p1", tiny=True, seed=p8.SEED)
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, betas=(0.9, 0.95), weight_decay=0.0)
        # find a step whose two episodes cover different variants
        step_idx = 0
        for s in range(200):
            vs = [int(plan["variant"][s * 2 + k]) for k in (0, 1)]
            if len(set(vs)) == 2:
                step_idx = s
                break
        streams = E.episodes_for_step(mm, plan, step_idx)
        self.assertEqual(len(streams), 2)
        loss, info = p8.train_step_loss(model, mm, win["steps_data"][step_idx], None, step_idx,
                                        torch.device("cpu"), ep_streams=streams)
        loss.backward()
        self.assertTrue(math.isfinite(float(loss)))
        self.assertEqual(info["ep_n_scored"], sum(len(s[1]) for s in streams))
        self.assertEqual(info["ep_types"], [s[3] for s in streams])
        self.assertEqual(set(info["per_kind"]), {str(s[3]) for s in streams})
        for name, prm in model.named_parameters():
            if any(k in name for k in ("gate_a", "gate_b")):
                self.assertIsNotNone(prm.grad, name)
                self.assertGreater(float(prm.grad.abs().max()), 0.0, name)
        del model, opt

    def test_summarize_missing_evals_raises(self):
        with tempfile.TemporaryDirectory() as td:
            old = PX.EVALS_EXT
            PX.EVALS_EXT = Path(td)
            try:
                with self.assertRaises(FileNotFoundError):
                    PX.summarize_cmd(SimpleNamespace())
            finally:
                PX.EVALS_EXT = old

    def test_summarize_on_synthetic_evals(self):
        tasks, meta, by_fam, tsha = B2.load_v2()

        def _fake_summary(fam, rows):
            if fam == "lm_block":
                nt = sum(r["n_tokens"] for r in rows)
                mn = sum(r["nll"] for r in rows) / max(nt, 1)
                return {"n_blocks": len(rows), "n_tokens": nt, "mean_nll_per_token": round(mn, 5),
                        "bpb": round(mn / math.log(2) / meta["bytes_per_token"], 5), "top1": 0.3}
            c = sum(r["correct"] for r in rows)
            return {"n": len(rows), "correct": c, "acc": round(c / max(len(rows), 1), 4),
                    "first_token_top1": c, "mean_nll_per_token": 1.5}

        def fake_eval(name, acc_para, acc_role, acc_far, acc_cloze, seed):
            rng = np.random.default_rng(seed)
            fams = {}
            for fam in PX.FAMILIES_V2:
                ts = by_fam[fam]
                rows = []
                for t in ts:
                    if fam == "recall_para":
                        p = acc_para
                    elif fam == "recall_role":
                        p = acc_role
                    elif fam == "recall_far":
                        p = acc_far
                    elif fam in ("cloze_open", "cloze_mc", "recall_near"):
                        p = acc_cloze
                    else:
                        p = None
                    if p is None:
                        rows.append({"id": t["id"], "book": t["book"], "n_tokens": 8192,
                                     "nll": float(1.0 + 0.1 * rng.random()),
                                     "nll_per_token": float(1.0), "bpb": float(1.2 + 0.05 * rng.random()),
                                     "top1": 0.3})
                    else:
                        c = int(rng.random() < p)
                        rows.append({"id": t["id"], "book": t["book"], "correct": c,
                                     "nll": float(2.0 - c), "nll_per_token": float(2.0 - c),
                                     "first_token_top1": c, "answer_tokens": 1, "distance": 300,
                                     "pred_id": 1})
                fams[fam] = {"rows": rows, "summary": _fake_summary(fam, rows), "elapsed_s": 0.0}
            return {"schema": "plastic_8k_ext_eval_v2", "arm": name, "config": {}, "params": 1,
                    "added_params": 0, "checkpoint_sha256": "x", "train_step": 1, "families": fams}

        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            old_ev, old_json, old_md, old_val = PX.EVALS_EXT, PX.OUT_JSON, PX.OUT_MD, PX.VAL_EXT
            PX.EVALS_EXT, PX.OUT_JSON, PX.OUT_MD, PX.VAL_EXT = td / "evals", td / "out.json", td / "out.md", td / "val"
            PX.EVALS_EXT.mkdir(parents=True)
            (td / "val").mkdir(parents=True)
            try:
                for name, (ap_, ar, af, ac, sd) in {
                    "p1_literal_only": (0.03, 0.0, 0.05, 0.05, 11),
                    "p1_mixed": (0.20, 0.30, 0.05, 0.05, 12),
                    "p1_random_episodes": (0.03, 0.0, 0.05, 0.05, 13),
                    "p0": (0.02, 0.0, 0.04, 0.05, 14),
                }.items():
                    ev = fake_eval(name, ap_, ar, af, ac, sd)
                    (PX.EVALS_EXT / f"{PX.eval_tag_v2(name)}.json").write_text(json.dumps(ev), encoding="utf-8")
                res = PX.summarize_cmd(SimpleNamespace())
                self.assertTrue(PX.OUT_JSON.exists() and PX.OUT_MD.exists())
                self.assertEqual(res["confirmatory"]["holm_m"], 4)
                for k, rec in res["confirmatory"]["comparisons"].items():
                    self.assertIn("holm_adjusted_p", rec)
                    self.assertIn("cleared_gain", rec)
                self.assertIn(res["bars"]["verdict"], ("PILOT_POSITIVE_PENDING_REPLICATION",
                                                       "PILOT_POSITIVE_WITH_HARM", "HARM", "NULL"))
                # with p1_mixed at 20% vs literal-only 3% on recall_para the gain criterion must clear
                self.assertTrue(res["bars"]["c1_cleared"], res["confirmatory"]["comparisons"].get(
                    "p1_mixed_vs_p1_literal_only_recall_para", {}).get("top1"))
                self.assertIn("recall_para", res["mde_observed_literal_only"])
                self.assertTrue(res["bars"]["h1_paraphrase_reform_beats_literal"])
                # no-harm families are all at equal rates in the synthetic data
                self.assertFalse(res["bars"]["harm_present"])
                self.assertEqual(res["bars"]["verdict"], "PILOT_POSITIVE_PENDING_REPLICATION")
            finally:
                PX.EVALS_EXT, PX.OUT_JSON, PX.OUT_MD, PX.VAL_EXT = old_ev, old_json, old_md, old_val


if __name__ == "__main__":
    unittest.main()
