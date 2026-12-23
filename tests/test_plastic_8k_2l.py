"""CPU unit tests for the 2-layer minimal-cortex 8k plastic pilot (card t_247094ac)."""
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
import plastic_8k_2l as p2  # noqa: E402
from train_cortex import CortexLM  # noqa: E402


class TestLayoutAndBudgets(unittest.TestCase):
    def test_param_budgets_analytic_and_built(self):
        self.assertEqual(p2.N_LAYERS, 2)
        self.assertEqual(p2.D_MODEL, 384)
        self.assertEqual(p2.D_FF, 1536)
        self.assertEqual(p2.D_FF_MATCH, 2049)
        for arm in p2.ARMS:
            ana = p2.analytic_param_breakdown(arm)
            self.assertEqual(ana["total"], p2.ARM_SPECS[arm]["params"], arm)
            self.assertEqual(ana["total"], ana["embedding"] + ana["attention"] + ana["mlp"] + ana["plastic"])
            m, cfg = p2.build_model(arm)
            self.assertEqual(m.num_params(), ana["total"], arm)
            self.assertEqual(m.num_params(), sum(p.numel() for p in m.parameters()))
            self.assertEqual(cfg["layout_2l"], p2.ARM_SPECS[arm]["layout"])
            self.assertEqual(cfg["plastic_kind"], p2.ARM_SPECS[arm]["kind"])
            self.assertEqual(cfg["n_layers"], 2)
            del m
        # pre-registered exact counts
        self.assertEqual(p2.analytic_param_breakdown("2l-p0")["total"], 6786816)
        self.assertEqual(p2.analytic_param_breakdown("2l-p0b")["total"], 7574784)
        self.assertEqual(p2.analytic_param_breakdown("2l-p1")["total"], 7574800)
        self.assertEqual(p2.analytic_param_breakdown("2l-p2")["total"], 7574800)
        self.assertEqual(p2.analytic_param_breakdown("2l-p1-replace")["total"], 6590216)
        self.assertEqual(p2.analytic_param_breakdown("2l-p2-replace")["total"], 6590216)
        # p0b is parameter-matched with p1/p2 (<0.001 %) and p1 == p2 exactly
        d = abs(p2.analytic_param_breakdown("2l-p0b")["total"] - p2.analytic_param_breakdown("2l-p1")["total"])
        self.assertLessEqual(d, 16)
        self.assertLess(d / 7574800, 1e-5)
        self.assertEqual(p2.ARM_SPECS["2l-p1"]["params"], p2.ARM_SPECS["2l-p2"]["params"])
        # replace arms are strictly smaller than 2l-p0 (fewer params than plain baseline)
        self.assertLess(p2.ARM_SPECS["2l-p1-replace"]["params"], p2.ARM_SPECS["2l-p0"]["params"])
        self.assertEqual(p2.ARM_SPECS["2l-p1-replace"]["params"], p2.ARM_SPECS["2l-p2-replace"]["params"])
        # added plastic params
        m, _ = p2.build_model("2l-p1")
        self.assertEqual(m.n_added_params(), 2 * 393992)
        self.assertEqual(len(m.plastic), 2)
        del m
        m, _ = p2.build_model("2l-p1-replace")
        self.assertEqual(m.n_added_params(), 393992)
        self.assertEqual(len(m.plastic), 0)          # held inside HybridBlock2L
        del m
        m, _ = p2.build_model("2l-p0")
        self.assertEqual(m.n_added_params(), 0)
        del m

    def test_layout_structure(self):
        self.assertEqual(tuple(p2.PLASTIC_LAYERS_FILL), (0, 1))
        self.assertEqual(tuple(p2.REPLACE_BLOCKS), (1,))
        self.assertLessEqual(len({p2.ARM_SPECS[a]["layout"] for a in p2.ARMS}), 3)
        fill = p2.arm_layout("2l-p1")
        self.assertEqual(fill["n_attn"], 2)
        self.assertEqual(fill["n_plastic"], 2)
        rep = p2.arm_layout("2l-p1-replace")
        self.assertEqual(rep["n_attn"], 1)
        self.assertEqual(rep["n_plastic"], 1)
        self.assertEqual(rep["replace_blocks"], [1])
        self.assertEqual(p2.BIO_ARMS, ("2l-p1", "2l-p1-replace"))
        self.assertEqual(p2.GEN_ARMS, ("2l-p2", "2l-p2-replace"))
        self.assertEqual(p2.COUNTERPART["2l-p1"], "2l-p2")
        self.assertEqual(p2.COUNTERPART["2l-p1-replace"], "2l-p2-replace")

    def test_flops_per_token(self):
        for arm in p2.ARMS:
            fl = p2.flops_per_token(arm)
            parts = (fl["lm_head"] + fl["attn_proj"] + fl["attn_bilinear"] + fl["mlp"] +
                     fl["plastic_proj"] + fl["plastic_read"] + fl["plastic_state"])
            self.assertEqual(fl["total"], parts, arm)
            self.assertAlmostEqual(fl["keys_eff"], 128.5, places=2)
        self.assertGreater(p2.flops_per_token("2l-p1")["total"], p2.flops_per_token("2l-p0")["total"])
        self.assertGreater(p2.flops_per_token("2l-p1")["plastic_read"],
                           p2.flops_per_token("2l-p2")["plastic_read"])
        self.assertLess(p2.flops_per_token("2l-p1-replace")["attn_proj"],
                        p2.flops_per_token("2l-p0")["attn_proj"])

    def test_budgets_and_lr_schedule(self):
        self.assertEqual(p2.DEFAULT_BUDGET, p2.FAST)
        fast, full = p2.budget_spec("fast"), p2.budget_spec("full")
        self.assertEqual(fast["steps"], 300)
        self.assertEqual(fast["tokens_per_step"], 4096)
        self.assertEqual(fast["tokens_total"], 1228800)
        self.assertEqual(fast["warmup"], 30)
        self.assertEqual(full["steps"], 34179)
        self.assertEqual(full["tokens_total"], 139997184)
        self.assertEqual(full["warmup"], 500)
        self.assertEqual(fast["seed"], 20261224)
        self.assertEqual(full["seed"], 20261224)
        self.assertIn("NOT semantic evidence", fast["evidence_label"])
        self.assertIn("PILOT_POSITIVE_PENDING_REPLICATION", full["evidence_label"])
        # ~20 tok/param for the ~6.9M plain baseline; 18.5 for the 7.57M fill arms
        self.assertAlmostEqual(full["tokens_total"] / 6786816, 20.63, places=2)
        self.assertAlmostEqual(full["tokens_total"] / 7574800, 18.48, places=2)
        # fast budget is far below Chinchilla — labelled smoke only
        self.assertLess(fast["tokens_per_param_2l_p1"], 0.25)
        # lr rule: linear warmup to 5e-4 then cosine to 5e-5; identical across arms
        self.assertAlmostEqual(p2.lr_at_step_2l(0, 300, 30), p8.LR / 30, places=9)
        self.assertAlmostEqual(p2.lr_at_step_2l(29, 300, 30), p8.LR, places=9)
        self.assertAlmostEqual(p2.lr_at_step_2l(299, 300, 30), p8.LR_MIN, places=6)
        self.assertAlmostEqual(p2.lr_at_step_2l(0, 34179, 500), p8.LR / 500, places=9)
        self.assertAlmostEqual(p2.lr_at_step_2l(499, 34179, 500), p8.LR, places=9)
        self.assertAlmostEqual(p2.lr_at_step_2l(34178, 34179, 500), p8.LR_MIN, places=6)
        # monotone decay after warmup
        self.assertGreater(p2.lr_at_step_2l(100, 300, 30), p2.lr_at_step_2l(200, 300, 30))

    def test_mcnemar_min_discordant(self):
        self.assertEqual(p2.mcnemar_min_discordant(0.05, 1), 6)
        self.assertEqual(p2.mcnemar_min_discordant(0.05, 6), 8)
        self.assertLessEqual(p2.sc.mcnemar_exact(8, 0), 0.05 / 6)
        self.assertGreater(p2.sc.mcnemar_exact(7, 0), 0.05 / 6)

    def test_budget_prefix_fits_frozen_plan(self):
        win = p8.load_windows()
        eps = p8.load_episodes()
        for budget in ("fast", "full"):
            steps = p2.BUDGETS[budget]["steps"]
            self.assertLessEqual(steps, len(win["steps_data"]))
            self.assertLessEqual(steps * p8.EP_SLOTS, len(eps["off"]))
        # both budgets are prefixes of the same frozen deterministic plan
        self.assertEqual(p2.BUDGETS["fast"]["steps"], 300)
        self.assertLess(p2.BUDGETS["fast"]["steps"], p2.BUDGETS["full"]["steps"])
        self.assertLess(p2.BUDGETS["full"]["steps"], p8.STEPS)


class TestInitAndArchitecture(unittest.TestCase):
    def test_skeleton_init_matches_cortexlm_and_parent(self):
        for arm in p2.ARMS:
            d_ff = p2.ARM_SPECS[arm]["d_ff"]
            p8.seed_all(p2.SEED)
            ref = CortexLM({"vocab_size": p2.VOCAB, "d_model": p2.D_MODEL, "n_layers": 2,
                            "n_heads": p2.N_HEADS, "d_ff": d_ff, "ctx": p2.CTX, "dropout": 0.0})
            sd_ref = ref.state_dict()
            m, cfg = p2.build_model(arm)
            sd = m.state_dict()
            self.assertTrue(torch.equal(sd["tok_emb.weight"], sd_ref["tok_emb.weight"]), arm)
            self.assertTrue(torch.equal(sd["pos_emb.weight"], sd_ref["pos_emb.weight"]), arm)
            self.assertTrue(torch.equal(sd["ln_f.weight"], sd_ref["ln_f.weight"]), arm)
            for bi in range(2):
                if f"blocks.{bi}.qkv.weight" in sd:
                    for p in ("ln1.weight", "ln1.bias", "qkv.weight", "proj.weight",
                              "ln2.weight", "ln2.bias", "fc1.weight", "fc2.weight"):
                        self.assertTrue(torch.equal(sd[f"blocks.{bi}.{p}"], sd_ref[f"blocks.{bi}.{p}"]),
                                        f"{arm} blocks.{bi}.{p}")
                else:
                    blk = m.blocks[bi]
                    self.assertTrue(isinstance(blk, p2.HybridBlock2L))
                    for p in ("ln2.weight", "ln2.bias", "fc1.weight", "fc2.weight"):
                        self.assertTrue(torch.equal(sd[f"blocks.{bi}.{p}"], sd_ref[f"blocks.{bi}.{p}"]),
                                        f"{arm} blocks.{bi}.{p}")
            del m, ref

    def test_fill_arms_identical_to_parent_plasticlm(self):
        """fill layout IS p8.PlasticLM(n_layers=2, plastic_layers=[0,1]) — same init & forward."""
        for arm in ("2l-p0", "2l-p0b", "2l-p1", "2l-p2"):
            m, cfg = p2.build_model(arm, tiny=True, seed=p2.SEED)
            ref_cfg = {k: cfg[k] for k in ("vocab_size", "d_model", "n_layers", "n_heads", "d_ff",
                                           "ctx", "dropout", "plastic_kind", "plastic_layers",
                                           "plastic_heads", "plastic_dk", "plastic_dv", "plastic_kwta")}
            p8.seed_all(p2.SEED)
            ref = p8.PlasticLM(ref_cfg)
            self.assertEqual(set(m.state_dict().keys()), set(ref.state_dict().keys()))
            for k in m.state_dict():
                self.assertTrue(torch.equal(m.state_dict()[k], ref.state_dict()[k]), f"{arm} {k}")
            m.eval(); ref.eval()
            x = torch.randint(0, 200, (2, 48))
            with torch.no_grad():
                lm, _, stm, _ = m.forward_chunk(x)
                lr_, _, str_, _ = ref.forward_chunk(x)
            self.assertTrue(torch.allclose(lm, lr_, atol=1e-6), arm)
            with torch.no_grad():
                lm2, _, _, _ = m.forward_chunk(x, state=stm)
                lr2, _, _, _ = ref.forward_chunk(x, state=str_)
            self.assertTrue(torch.allclose(lm2, lr2, atol=1e-6), arm)
            del m, ref

    def test_bio_and_generic_counterparts_share_init(self):
        gate_keys = ("gate_a", "gate_b", "lam_logit", "step_logit")
        for bio, gen in (("2l-p1", "2l-p2"), ("2l-p1-replace", "2l-p2-replace")):
            mb, _ = p2.build_model(bio)
            mg, _ = p2.build_model(gen)
            sdb, sdg = mb.state_dict(), mg.state_dict()
            kb = {k for k in sdb if not any(t in k for t in gate_keys)}
            kg = {k for k in sdg if not any(t in k for t in gate_keys)}
            self.assertEqual(kb, kg)
            for k in kb:
                self.assertTrue(torch.equal(sdb[k], sdg[k]), f"{bio}/{gen} init differs at {k}")
            del mb, mg

    def test_replace_block_structure_and_gateoff(self):
        m, cfg = p2.build_model("2l-p1-replace", tiny=True, seed=p2.SEED)
        m.eval()
        self.assertEqual(tuple(m.plastic.keys()), ())
        self.assertTrue(hasattr(m.blocks[0], "qkv"))
        self.assertFalse(hasattr(m.blocks[1], "qkv"))
        self.assertTrue(isinstance(m.blocks[1], p2.HybridBlock2L))
        self.assertTrue(isinstance(m.blocks[1].fw, p8.FastWeightLayer))
        self.assertTrue(hasattr(m.blocks[1], "fc1") and hasattr(m.blocks[1], "fc2"))
        x = torch.randint(0, 200, (1, 48))
        with torch.no_grad():
            l_learned, _, st, _ = m.forward_chunk(x)
            l_off, _, st_off, _ = m.forward_chunk(x, flags={"gate": "off"})
            l_carry, _, _, _ = m.forward_chunk(x, state=st_off, flags={"gate": "off"})
            # manual reference: block 1 is MLP-only when the gate is off
            pos = torch.arange(x.shape[1])
            h = m.tok_emb(x) + m.pos_emb(pos)[None]
            h = m.blocks[0](h)
            blk = m.blocks[1]
            h = h + blk.drop(blk.fc2(F.gelu(blk.fc1(blk.ln2(h)))))
            l_ref = m.head(m.ln_f(h))
        self.assertTrue(torch.allclose(l_off.float(), l_ref.float(), atol=1e-5))
        self.assertTrue(torch.allclose(l_carry.float(), l_ref.float(), atol=1e-5))
        self.assertGreater(float((l_learned - l_off).abs().max()), 1e-5)
        for k in st:
            for v in st[k].values():
                self.assertTrue(torch.isfinite(v).all())

    def test_fill_block_gateoff_silences_plastic(self):
        m, cfg = p2.build_model("2l-p1", tiny=True, seed=p2.SEED)
        m.eval()
        x = torch.randint(0, 200, (1, 48))
        with torch.no_grad():
            l_off, _, st_off, _ = m.forward_chunk(x, flags={"gate": "off"})
            h = m.tok_emb(x) + m.pos_emb(torch.arange(48))[None]
            for blk in m.blocks:
                h = blk(h)
            l_ref = m.head(m.ln_f(h))
        self.assertTrue(torch.allclose(l_off.float(), l_ref.float(), atol=1e-5))
        for k in st_off:
            self.assertEqual(float(st_off[k]["sf"].abs().max()), 0.0)

    def test_cfg_roundtrip_and_checkpoint(self):
        for arm in p2.ARMS:
            m, cfg = p2.build_model(arm, tiny=True, seed=p2.SEED)
            m.eval()
            m2 = p2.build_model_from_cfg(json.loads(json.dumps(cfg)))
            m2.load_state_dict(m.state_dict())
            m2.eval()
            x = torch.randint(0, 100, (1, 40))
            with torch.no_grad():
                l1, _, _, _ = m.forward_chunk(x)
                l2, _, _, _ = m2.forward_chunk(x)
            self.assertTrue(torch.allclose(l1, l2, atol=1e-6), arm)

    def test_param_norms_helper(self):
        m, _ = p2.build_model("2l-p1", tiny=True, seed=p2.SEED)
        norms = p2.param_norms(m)
        self.assertIn("tok_emb", norms)
        self.assertIn("plastic.0.gate_a", norms)
        self.assertIn("blocks.0.fc1", norms)
        self.assertEqual(len(norms["plastic.0.gate_a"]), 2)
        self.assertTrue(all(v > 0 for k, v in norms.items() if isinstance(v, float)))
        del m


class TestTrainingAndEval(unittest.TestCase):
    def _synthetic_episodes(self):
        mm = np.random.default_rng(0).integers(0, 500, size=8192, dtype=np.uint16)
        n_ep = 8
        kind = np.zeros(n_ep, dtype=np.int8); off = np.zeros(n_ep, dtype=np.int32)
        q = np.full(n_ep, 900, dtype=np.int16); p = np.full(n_ep, 400, dtype=np.int16)
        L = np.ones(n_ep, dtype=np.int8); gold = np.zeros((n_ep, 3), dtype=np.int16)
        for i in range(n_ep):
            gold[i, 0] = int(mm[900]); mm[400] = mm[900]
        eps = {"kind": kind, "off": off, "q": q, "p": p, "L": L, "gold": gold}
        return mm, eps

    def test_train_step_loss_tiny_all_arms(self):
        mm, eps = self._synthetic_episodes()
        win = {"steps_data": [[[0, 1]] * 10 for _ in range(4)]}
        for arm in p2.ARMS:
            p8.seed_all(p2.SEED)
            model, cfg = p2.build_model(arm, tiny=True, seed=p2.SEED)
            model.train()
            opt = torch.optim.AdamW(model.parameters(), lr=5e-3, betas=(0.9, 0.95), weight_decay=0.0)
            for s in range(2):
                opt.zero_grad(set_to_none=True)
                loss, info = p8.train_step_loss(model, mm, win["steps_data"][s], eps, s, torch.device("cpu"))
                loss.backward()
                if p2.ARM_SPECS[arm]["kind"] != "none":
                    found = 0
                    for name, prm in model.named_parameters():
                        if any(k in name for k in ("gate_a", "gate_b", "lam_logit", "step_logit")):
                            found += 1
                            self.assertIsNotNone(prm.grad, f"{arm}:{name}")
                            self.assertGreater(float(prm.grad.abs().max()), 0.0, f"{arm}:{name}")
                    self.assertGreater(found, 0, arm)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                self.assertTrue(math.isfinite(float(loss.detach())))
            self.assertEqual(info["ep_n_scored"], 2)
            if p2.ARM_SPECS[arm]["kind"] != "none":
                self.assertGreater(len(info["stats"]), 0, arm)
            del model, opt

    def test_eval_family_end_to_end_tiny(self):
        tasks, meta, by_fam, sha = p8.load_dev_tasks()
        dev = torch.device("cpu")
        for arm in ("2l-p1", "2l-p1-replace", "2l-p2-replace"):
            model, cfg = p2.build_model(arm, tiny=True, seed=p2.SEED)
            model.eval()
            scorer = p8.StreamScorer(model, dev, plug=None, use_amp=False)
            for fam, k in (("cloze_open", 2), ("cloze_mc", 2), ("recall_far", 2),
                           ("recall_near", 2), ("lm_block", 1)):
                res = p8.eval_family(scorer, by_fam[fam][:k], fam)
                self.assertEqual(len(res["rows"]), k)
                for r in res["rows"]:
                    self.assertTrue(math.isfinite(r["nll"]))
                    if fam == "lm_block":
                        self.assertEqual(r["n_tokens"], 8192)
            t = by_fam["recall_far"][0]
            s_on = p8.eval_family(scorer, [t], "recall_far")["rows"][0]
            s_off = p8.eval_family(p8.StreamScorer(model, dev, plug="stateoff", use_amp=False),
                                   [t], "recall_far")["rows"][0]
            self.assertNotAlmostEqual(s_on["nll"], s_off["nll"], places=6)
            for plug in p2.PLUGS[arm]:
                scp = p8.StreamScorer(model, dev, plug=plug, use_amp=False)
                r = p8.eval_family(scp, [t], "recall_far")["rows"][0]
                self.assertTrue(math.isfinite(r["nll"]))
            del model

    def test_tiny_sanity_loss_decrease_and_gate_grads(self):
        old_art = p2.ART2
        with tempfile.TemporaryDirectory() as td:
            p2.ART2 = Path(td)
            try:
                out = p2.sanity_cmd(SimpleNamespace(steps=24, device="cpu"))
            finally:
                p2.ART2 = old_art
        for arm in p2.ARMS:
            self.assertTrue(out[arm]["decreased"], arm)
            self.assertLess(out[arm]["loss_end"], out[arm]["loss_start"])
            if p2.ARM_SPECS[arm]["kind"] != "none":
                self.assertGreater(len(out[arm]["gate_grads_step0"]), 0, arm)
                for k, g in out[arm]["gate_grads_step0"].items():
                    self.assertGreater(g, 0.0, f"{arm}:{k}")
            tiny_layer = 2 * 64 + 4 * 64 * 2 * 8 + 2 * 2
            n_pl = len(p2.ARM_SPECS[arm]["plastic_layers"]) if p2.ARM_SPECS[arm]["kind"] != "none" else 0
            self.assertEqual(out[arm]["added_params"], n_pl * tiny_layer, arm)


class TestSummarize(unittest.TestCase):
    def setUp(self):
        self._old_nboot = p2.N_BOOT
        p2.N_BOOT = 150

    def tearDown(self):
        p2.N_BOOT = self._old_nboot

    def _write_eval(self, base: Path, budget: str, arm, plug=None, rows_override=None):
        evdir = base / budget / "evals"
        evdir.mkdir(parents=True, exist_ok=True)
        fams_rows = rows_override if rows_override is not None else self.fam_rows[arm]
        fams = {}
        for fam in p8.FAMILIES:
            rows = fams_rows[fam]
            if fam != "lm_block":
                corr = sum(r["correct"] for r in rows)
                summ = {"n": len(rows), "correct": int(corr), "acc": corr / len(rows),
                        "first_token_top1": int(corr),
                        "mean_nll_per_token": float(np.mean([r["nll_per_token"] for r in rows]))}
            else:
                summ = {"n_blocks": len(rows), "n_tokens": 64 * len(rows), "bpb": rows[0]["bpb"],
                        "mean_nll_per_token": rows[0]["nll_per_token"], "top1": 0.3}
            fams[fam] = {"rows": rows, "summary": summ}
        ev = {"arm": arm, "budget": budget, "plug": plug, "config": {"arm": arm},
              "params": p2.analytic_param_breakdown(arm)["total"],
              "added_params": p2.analytic_param_breakdown(arm)["plastic"],
              "checkpoint_sha256": "x", "train_step": 10, "families": fams, "elapsed_s": 1.0}
        (evdir / (p2.eval_tag(arm, plug) + ".json")).write_text(json.dumps(ev), encoding="utf-8")

    def _build_rows(self, gain_arm=None):
        n_books, n_items = 8, 12
        rng = np.random.default_rng(11)

        def base(fam):
            rows = []
            for bi in range(n_books):
                for i in range(n_items):
                    id_ = f"{fam}:pg{bi}:{i:02d}"
                    if fam == "lm_block":
                        nll = 4.0
                        rows.append({"id": id_, "book": f"pg{bi}", "n_tokens": 64, "nll": nll * 64,
                                     "nll_per_token": nll, "bpb": nll / math.log(2) / 3.705, "top1": 0.3})
                    else:
                        c = int(rng.random() < 0.4)
                        rows.append({"id": id_, "book": f"pg{bi}", "correct": c,
                                     "nll_per_token": float(4.0 + 0.1 * (1 - c))})
            return rows

        fams = {fam: base(fam) for fam in p8.FAMILIES}
        out = {a: {fam: [dict(r) for r in fams[fam]] for fam in p8.FAMILIES} for a in p2.ARMS}
        if gain_arm is not None:
            for j, r in enumerate(fams["recall_far"]):
                if j % 2 == 0 and r["correct"] == 0:
                    out[gain_arm]["recall_far"][j]["correct"] = 1
                    out[gain_arm]["recall_far"][j]["nll_per_token"] = 3.0
        return out

    def _write_train(self, base: Path, budget: str, arm, gate_mean):
        d = base / budget / arm
        d.mkdir(parents=True, exist_ok=True)
        hist = [{"step": 1, "stats": {"L0.gate_mean": gate_mean, "L0.gate_slow_mean": gate_mean * 0.5,
                                      "L1.gate_mean": gate_mean * 0.8, "L1.gate_slow_mean": gate_mean * 0.4,
                                      "L0.out_rms": 0.1, "L1.out_rms": 0.1}},
                {"step": 300, "stats": {"L0.gate_mean": gate_mean, "L0.gate_slow_mean": gate_mean * 0.5,
                                        "L1.gate_mean": gate_mean * 0.8, "L1.gate_slow_mean": gate_mean * 0.4,
                                        "L0.out_rms": 0.1, "L1.out_rms": 0.1}}]
        tr = {"completed": True, "step": 300, "target_steps": 300, "tokens_seen": 1228800,
              "train_seconds": 99.0, "tok_per_s": 12412.0, "history": hist}
        (d / "train.json").write_text(json.dumps(tr), encoding="utf-8")

    def test_summarize_positive_null_harm_and_budget_labels(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            old = (p2.ART2, p2.SMOKE2, p2.ROOT)
            p2.ART2, p2.SMOKE2, p2.ROOT = tdp, tdp / "smoke", tdp
            try:
                # ---- positive case (fast + full labels)
                self.fam_rows = self._build_rows(gain_arm="2l-p1")
                for budget in ("fast", "full"):
                    for arm in p2.ARMS:
                        self._write_eval(tdp, budget, arm)
                    for arm, plugs in p2.PLUGS.items():
                        for plug in plugs:
                            rows = {fam: [dict(r) for r in self.fam_rows[arm][fam]] for fam in p8.FAMILIES}
                            if arm == "2l-p1":
                                for r in rows["recall_far"]:
                                    if r["correct"] == 1:
                                        r["correct"] = 0
                                        r["nll_per_token"] = 5.0
                            self._write_eval(tdp, budget, arm, plug=plug, rows_override=rows)
                        if arm in p2.BIO_ARMS:
                            self._write_train(tdp, budget, arm, 0.30)
                res = p2.summarize_cmd(SimpleNamespace(budget="fast"))
                self.assertEqual(res["bars"]["verdict"], "FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE")
                self.assertEqual(res["bars"]["scientific_verdict_if_full_budget"],
                                 "PILOT_POSITIVE_PENDING_REPLICATION")
                self.assertEqual(res["primary_recall_far"]["holm_m"], 6)
                ba = res["bars"]["per_bio_arm"]["2l-p1"]
                self.assertTrue(ba["clears_bar"])
                self.assertTrue(ba["vs_p0_top1_cleared"])
                self.assertTrue(ba["vs_generic_top1_cleared"])
                self.assertTrue(ba["no_harm"])
                self.assertEqual(ba["mechanism_status"], "ENGAGED_WITH_STATE_USE")
                self.assertFalse(res["bars"]["per_bio_arm"]["2l-p1-replace"]["clears_bar"])
                self.assertEqual(res["gate_diagnostics"]["2l-p1"]["mechanism_status"],
                                 "ENGAGED_WITH_STATE_USE")
                self.assertGreater(res["gate_diagnostics"]["2l-p1"]["gate_mean_tail"], 0.1)
                self.assertIn("2l-p1@gateoff", res["plugs"])
                pf = res["p0_near_floor"]
                self.assertEqual(pf["near_floor"], pf["recall_far_p0_acc"] < p2.P0_NEAR_FLOOR)
                self.assertAlmostEqual(pf["recall_far_p0_acc"],
                                       res["arms"]["2l-p0"]["summaries"]["recall_far"]["acc"])
                self.assertEqual(res["train_timing"]["max_seconds"], 99.0)
                self.assertTrue(res["train_timing"]["all_arms_under_120s"])
                self.assertTrue((tdp / "plastic_8k_2l_results_fast.json").exists())
                self.assertTrue((tdp / "plastic_8k_2l_results_fast.md").exists())
                self.assertEqual(set(res["arms"].keys()), set(p2.ARMS))
                # full budget label
                res_full = p2.summarize_cmd(SimpleNamespace(budget="full"))
                self.assertEqual(res_full["bars"]["verdict"], "PILOT_POSITIVE_PENDING_REPLICATION")
                self.assertTrue((tdp / "plastic_8k_2l_results_full.json").exists())

                # ---- NULL case: identical rows; gates closed on 2l-p1 -> not engaged
                self.fam_rows = self._build_rows(gain_arm=None)
                for arm in p2.ARMS:
                    self._write_eval(tdp, "full", arm)
                    for plug in p2.PLUGS.get(arm, ()):
                        self._write_eval(tdp, "full", arm, plug=plug)
                self._write_train(tdp, "full", "2l-p1", 0.01)
                self._write_train(tdp, "full", "2l-p1-replace", 0.01)
                res2 = p2.summarize_cmd(SimpleNamespace(budget="full"))
                self.assertEqual(res2["bars"]["verdict"], "NULL")
                self.assertEqual(res2["bars"]["positive_arms"], [])
                self.assertEqual(res2["gate_diagnostics"]["2l-p1"]["mechanism_status"],
                                 "NOT_ENGAGED_GATES_CLOSED")

                # ---- HARM case: 2l-p1-replace hurt on cloze_mc
                self.fam_rows = self._build_rows(gain_arm=None)
                self.fam_rows["2l-p1-replace"]["cloze_mc"] = [
                    {**r, "correct": 0, "nll_per_token": 5.0}
                    for r in self.fam_rows["2l-p1-replace"]["cloze_mc"]]
                for arm in p2.ARMS:
                    self._write_eval(tdp, "full", arm)
                res3 = p2.summarize_cmd(SimpleNamespace(budget="full"))
                self.assertEqual(res3["bars"]["verdict"], "HARM")
                self.assertIn("2l-p1-replace", res3["bars"]["harm_arms"])
            finally:
                p2.ART2, p2.SMOKE2, p2.ROOT = old

    def test_classify_mechanism(self):
        cm = p2.classify_mechanism
        self.assertEqual(cm({"gate_mean_tail": 0.02}, {}), "NOT_ENGAGED_GATES_CLOSED")
        self.assertEqual(cm({"gate_mean_tail": 0.98}, {}), "GATES_SATURATED_NO_SELECTIVITY")
        self.assertEqual(cm({"gate_mean_tail": 0.30}, {}), "INSUFFICIENT_EVIDENCE_NO_PLUGS")
        self.assertEqual(cm({"gate_mean_tail": 0.30}, {"stateoff": {"top1_ci_gain": False, "nll_ci_gain": False}}),
                         "ENGAGED_NO_GAIN_CAPACITY_OR_UNDERPOWERED")
        self.assertEqual(cm({"gate_mean_tail": 0.30}, {"gateoff": {"top1_ci_gain": True, "nll_ci_gain": False}}),
                         "ENGAGED_WITH_STATE_USE")
        self.assertEqual(cm({"gate_mean_tail": None}, {"randomwrite": {"top1_ci_gain": True, "nll_ci_gain": False}}),
                         "ENGAGED_NO_GAIN_CAPACITY_OR_UNDERPOWERED")
        self.assertEqual(cm(None, {"stateoff": {"top1_ci_gain": False, "nll_ci_gain": True}}),
                         "ENGAGED_WITH_STATE_USE")


class TestConfigMirrorAndFrozenAssets(unittest.TestCase):
    def test_parent_and_frozen_assets_untouched(self):
        self.assertEqual(p8.ARMS, ("p0", "p0b", "p1", "p2"))
        self.assertEqual(p8.STEPS, 68359)
        self.assertEqual(p8.TOKENS_TOTAL, 279998464)
        self.assertEqual(p8.PLASTIC_LAYERS, (1, 4))
        self.assertEqual(p2.SEED, 20261224)
        tasks, meta, by_fam, sha = p8.load_dev_tasks()
        self.assertEqual(sha, "013f9f75d411f01fb5218759ef5675bc351937d7bbd8359751aa841fc98c408c")
        self.assertEqual(len(tasks), 696)
        self.assertEqual(meta["families"], {"cloze_open": 174, "cloze_mc": 174, "recall_far": 232,
                                            "recall_near": 87, "lm_block": 29})
        # episode plan is the frozen parent literal plan (not the paraphrase/abstract extension)
        eps = p8.load_episodes()
        self.assertEqual(len(eps["off"]), 136718)
        self.assertTrue(set(int(x) for x in np.unique(eps["kind"])) <= {0, 1})

    def test_config_mirror_matches_constants(self):
        p = p2.CONFIG_MIRROR
        if not p.exists():
            self.skipTest("configs/plastic_8k_2l.json not built yet")
        cfg = json.loads(p.read_text(encoding="utf-8"))
        self.assertEqual(cfg["card"], p2.CARD_2L)
        self.assertEqual(cfg["parent_card"], "t_b68d52d0")
        self.assertEqual(cfg["model"]["n_layers"], 2)
        self.assertEqual(cfg["model"]["d_model"], 384)
        self.assertEqual(cfg["model"]["d_ff_plain"], 1536)
        self.assertEqual(cfg["model"]["d_ff_match"], 2049)
        self.assertEqual(cfg["layouts"]["fill"]["plastic_layers"], list(p2.PLASTIC_LAYERS_FILL))
        self.assertEqual(cfg["layouts"]["replace"]["replace_blocks"], list(p2.REPLACE_BLOCKS))
        self.assertEqual(set(cfg["arms"].keys()), set(p2.ARMS))
        for arm in p2.ARMS:
            self.assertEqual(cfg["arms"][arm]["params"], p2.analytic_param_breakdown(arm)["total"])
            self.assertEqual(cfg["arms"][arm]["layout"], p2.ARM_SPECS[arm]["layout"])
            self.assertEqual(cfg["arms"][arm]["kind"], p2.ARM_SPECS[arm]["kind"])
            self.assertEqual(cfg["flops_per_token"][arm], p2.flops_per_token(arm)["total"])
        for budget in ("fast", "full"):
            self.assertEqual(cfg["budgets"][budget]["steps"], p2.BUDGETS[budget]["steps"])
            self.assertEqual(cfg["budgets"][budget]["warmup"], p2.BUDGETS[budget]["warmup"])
            self.assertEqual(cfg["budgets"][budget]["tokens_total"], p2.budget_spec(budget)["tokens_total"])
        self.assertEqual(cfg["default_budget"], p2.DEFAULT_BUDGET)
        self.assertEqual(cfg["primary_comparisons"], [list(x) for x in p2.PRIMARY_COMPARISONS])
        for arm, plugs in p2.PLUGS.items():
            self.assertEqual(cfg["plugs"][arm], list(plugs))
        self.assertEqual(cfg["dev_ruler"]["tasks_sha256"],
                         json.loads(p8.DEV_META.read_text(encoding="utf-8"))["tasks_sha256"])


if __name__ == "__main__":
    unittest.main()
