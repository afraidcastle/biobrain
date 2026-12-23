"""CPU unit tests for the 8k plastic pilot architecture-reform extension (card t_aba6bdfd)."""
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
import plastic_8k_arch as pa  # noqa: E402
import stats_conventions as sc  # noqa: E402
from train_cortex import Block as CortexBlock, CortexLM  # noqa: E402


class TestLayoutAndBudgets(unittest.TestCase):
    def test_param_budgets_analytic_and_built(self):
        for arm in pa.ARCH_ARMS:
            ana = pa.analytic_param_breakdown(arm)
            self.assertEqual(ana["total"], pa.ARCH_SPECS[arm]["params"], arm)
            delta = abs(ana["total"] - pa.PARAM_BUDGET) / pa.PARAM_BUDGET
            self.assertLess(delta, 2e-4, f"{arm} off the 14,658,832 param envelope by {delta:.5f}")
            m, cfg = pa.build_arch_model(arm)
            self.assertEqual(m.num_params(), ana["total"], arm)
            self.assertEqual(m.num_params(), sum(p.numel() for p in m.parameters()))
            self.assertEqual(cfg["arch_layout"], pa.ARCH_SPECS[arm]["layout"])
            self.assertEqual(cfg["plastic_kind"], pa.ARCH_SPECS[arm]["kind"])
            del m
        # exact expected counts (pre-registered)
        self.assertEqual(pa.analytic_param_breakdown("p1_hybrid_replace")["total"], 14657296)
        self.assertEqual(pa.analytic_param_breakdown("p2_hybrid_replace")["total"], 14657296)
        self.assertEqual(pa.analytic_param_breakdown("p1_attn_min")["total"], 14658864)
        self.assertEqual(pa.analytic_param_breakdown("p2_attn_min")["total"], 14658864)
        # added plastic params: hybrid replaces attention (same 2 plastic blocks as parent p1)
        mh, _ = pa.build_arch_model("p1_hybrid_replace")
        self.assertEqual(mh.n_added_params(), p8.PLASTIC_ADDED_EXPECTED)
        ma, _ = pa.build_arch_model("p1_attn_min")
        self.assertEqual(ma.n_added_params(), 6 * 393992)
        self.assertEqual(len(ma.plastic), 6)
        del mh, ma

    def test_parent_analytic_breakdown_matches_parent_models(self):
        for arm in pa.PARENT_ARMS:
            m, _ = p8.build_model(arm)
            ana = pa.analytic_param_breakdown(arm)
            self.assertEqual(ana["total"], m.num_params(), arm)
            self.assertEqual(ana["total"], ana["embedding"] + ana["attention"] + ana["mlp"] + ana["plastic"])
            del m
        self.assertEqual(pa.analytic_param_breakdown("p0")["total"], p8.P0_PARAMS_EXPECTED)
        self.assertEqual(pa.analytic_param_breakdown("p0b")["total"], p8.P0B_PARAMS_EXPECTED)
        self.assertEqual(pa.analytic_param_breakdown("p1")["total"], p8.P1_PARAMS_EXPECTED)

    def test_layout_structure(self):
        hyb = pa.arm_layout("p1_hybrid_replace")
        self.assertEqual(hyb["n_attn"], 4)
        self.assertEqual(hyb["n_plastic"], 2)
        self.assertEqual(hyb["window"], 0)
        self.assertEqual(hyb["d_ff"], pa.HYB_D_FF)
        amin = pa.arm_layout("p1_attn_min")
        self.assertEqual(amin["n_attn"], 6)
        self.assertEqual(amin["n_plastic"], 6)
        self.assertEqual(amin["window"], pa.AMIN_WINDOW)
        self.assertEqual(amin["d_ff"], pa.AMIN_D_FF)
        self.assertEqual(pa.BIO_ARMS, ("p1_hybrid_replace", "p1_attn_min"))
        self.assertEqual(pa.GEN_ARMS, ("p2_hybrid_replace", "p2_attn_min"))
        # hybrid removes 2 attention sublayers vs parent p1 (same 2 plastic blocks)
        pb_h = pa.analytic_param_breakdown("p1_hybrid_replace")
        pb_p1 = pa.analytic_param_breakdown("p1")
        self.assertEqual(pb_h["plastic"], pb_p1["plastic"])
        self.assertEqual(pb_p1["attention"] - pb_h["attention"], 2 * 590592)
        # attention budget: hybrid 4/6 full-attention layers; attn_min 6 local-window-32 layers
        self.assertEqual(pa.arm_layout("p1")["n_attn"], 6)
        self.assertEqual(pa.ARCH_SPECS["p1_hybrid_replace"]["replace_blocks"], [1, 4])
        self.assertEqual(pa.ARCH_SPECS["p1_hybrid_replace"]["replace_blocks"], list(p8.PLASTIC_LAYERS))

    def test_flops_per_token(self):
        for arm in pa.ALL_ARMS:
            fl = pa.flops_per_token(arm)
            parts = fl["lm_head"] + fl["attn_proj"] + fl["attn_bilinear"] + fl["mlp"] + \
                fl["plastic_proj"] + fl["plastic_read"] + fl["plastic_state"]
            self.assertEqual(fl["total"], parts, arm)
            self.assertGreater(fl["total"], 0)
        full = pa.flops_per_token("p1")["attn_bilinear"]
        win = pa.flops_per_token("p1_attn_min")["attn_bilinear"]
        self.assertLess(win, 0.3 * full)                    # local-window attention bilinear ~76% cheaper
        self.assertAlmostEqual(pa.flops_per_token("p1_attn_min")["keys_eff"], 30.06, places=2)
        self.assertAlmostEqual(pa.flops_per_token("p1")["keys_eff"], 128.5, places=2)
        # hybrid bio removes 2 attention sublayers vs parent p1 -> lower attention projection FLOPs
        self.assertLess(pa.flops_per_token("p1_hybrid_replace")["attn_proj"],
                        pa.flops_per_token("p1")["attn_proj"])
        # generic plastic read is cheaper than bio (one trace instead of two)
        self.assertLess(pa.flops_per_token("p2_hybrid_replace")["plastic_read"],
                        pa.flops_per_token("p1_hybrid_replace")["plastic_read"])
        # attn_min pays for 6 plastic layers: report honestly (total > parent p0 FLOPs)
        self.assertGreater(pa.flops_per_token("p1_attn_min")["total"],
                           pa.flops_per_token("p0")["total"])


class TestInitAndArchitecture(unittest.TestCase):
    def test_skeleton_init_matches_cortexlm(self):
        """Non-plastic weights start from the exact CortexLM(d_ff) init stream of the same seed."""
        for arm in pa.ARCH_ARMS:
            d_ff = pa.ARCH_SPECS[arm]["d_ff"]
            p8.seed_all(p8.SEED)
            ref = CortexLM({"vocab_size": p8.VOCAB, "d_model": p8.D_MODEL, "n_layers": p8.N_LAYERS,
                            "n_heads": p8.N_HEADS, "d_ff": d_ff, "ctx": p8.CTX, "dropout": 0.0})
            sd_ref = ref.state_dict()
            m, cfg = pa.build_arch_model(arm)
            sd = m.state_dict()
            self.assertTrue(torch.equal(sd["tok_emb.weight"], sd_ref["tok_emb.weight"]), arm)
            self.assertTrue(torch.equal(sd["pos_emb.weight"], sd_ref["pos_emb.weight"]), arm)
            self.assertTrue(torch.equal(sd["ln_f.weight"], sd_ref["ln_f.weight"]), arm)
            for bi in range(p8.N_LAYERS):
                if f"blocks.{bi}.qkv.weight" in sd:        # attention kept in this block
                    for p in ("ln1.weight", "ln1.bias", "qkv.weight", "proj.weight"):
                        self.assertTrue(torch.equal(sd[f"blocks.{bi}.{p}"], sd_ref[f"blocks.{bi}.{p}"]),
                                        f"{arm} blocks.{bi}.{p}")
                else:                                       # attention replaced: MLP kept from skeleton
                    blk = m.blocks[bi]
                    self.assertTrue(isinstance(blk, pa.HybridBlock))
                    for p in ("ln2.weight", "ln2.bias", "fc1.weight", "fc2.weight"):
                        self.assertTrue(torch.equal(sd[f"blocks.{bi}.{p}"], sd_ref[f"blocks.{bi}.{p}"]),
                                        f"{arm} blocks.{bi}.{p}")
                for p in ("ln2.weight", "ln2.bias", "fc1.weight", "fc2.weight"):
                    self.assertTrue(torch.equal(sd[f"blocks.{bi}.{p}"], sd_ref[f"blocks.{bi}.{p}"]),
                                    f"{arm} blocks.{bi}.{p}")
            del m, ref

    def test_bio_and_generic_counterparts_share_init(self):
        gate_keys = ("gate_a", "gate_b", "lam_logit", "step_logit")
        for bio, gen in (("p1_hybrid_replace", "p2_hybrid_replace"), ("p1_attn_min", "p2_attn_min")):
            mb, _ = pa.build_arch_model(bio)
            mg, _ = pa.build_arch_model(gen)
            sdb, sdg = mb.state_dict(), mg.state_dict()
            kb = {k for k in sdb if not any(t in k for t in gate_keys)}
            kg = {k for k in sdg if not any(t in k for t in gate_keys)}
            self.assertEqual(kb, kg)
            for k in kb:
                self.assertTrue(torch.equal(sdb[k], sdg[k]), f"{bio}/{gen} init differs at {k}")
            del mb, mg

    def test_plastic_init_stream_matches_parent_plasticlm(self):
        """Replaced/swapped skeleton modules must not advance the RNG: plastic layers init
        exactly as p8.PlasticLM(kind, plastic_layers) with the same cfg under the same seed."""
        keys = ("vocab_size", "d_model", "n_layers", "n_heads", "d_ff", "ctx", "dropout",
                "plastic_kind", "plastic_layers", "plastic_heads", "plastic_dk", "plastic_dv", "plastic_kwta")
        for arm in pa.ARCH_ARMS:
            m, cfg = pa.build_arch_model(arm, tiny=True, seed=p8.SEED)
            ref_cfg = {k: cfg[k] for k in keys}
            p8.seed_all(p8.SEED)
            ref = p8.PlasticLM(ref_cfg)
            for bi in m.plastic_layers if not any(isinstance(b, pa.HybridBlock) for b in m.blocks) else pa.HYB_REPLACE_BLOCKS:
                fw = m.blocks[bi].fw if isinstance(m.blocks[bi], pa.HybridBlock) else m.plastic[str(bi)]
                for k, v in fw.state_dict().items():
                    self.assertTrue(torch.equal(v, ref.plastic[str(bi)].state_dict()[k]),
                                    f"{arm} plastic[{bi}].{k}")
            if arm == "p1_hybrid_replace":
                # the two plastic layers are independent draws (not identical init)
                self.assertFalse(torch.equal(m.blocks[1].fw.w_q.weight, m.blocks[4].fw.w_q.weight))
            del m, ref

    def test_windowed_block_params_and_masking(self):
        torch.manual_seed(0)
        ref = CortexBlock(64, 4, 128)
        wb = pa.WindowedBlock(64, 4, 128, window=8)
        self.assertEqual(set(ref.state_dict().keys()), set(wb.state_dict().keys()))
        wb.load_state_dict(ref.state_dict())
        x = torch.randn(2, 20, 64)
        # window >= T behaves exactly like the plain causal block
        wb_full = pa.WindowedBlock(64, 4, 128, window=256)
        wb_full.load_state_dict(ref.state_dict())
        self.assertTrue(torch.allclose(ref(x), wb_full(x), atol=1e-6))
        # local window: token at position i cannot see positions < i-W+1
        y = wb(x)
        x2 = x.clone()
        x2[:, 0, :] += 5.0
        y2 = wb(x2)
        W = 8
        self.assertTrue(torch.allclose(y[:, W:, :], y2[:, W:, :], atol=1e-6))
        self.assertGreater(float((y[:, :W, :] - y2[:, :W, :]).abs().max()), 1e-4)

    def test_hybrid_block_structure_and_gateoff(self):
        m, cfg = pa.build_arch_model("p1_hybrid_replace", tiny=True, seed=p8.SEED)
        m.eval()
        self.assertEqual(tuple(m.plastic.keys()), ())
        for bi, blk in enumerate(m.blocks):
            if bi in pa.HYB_REPLACE_BLOCKS:
                self.assertTrue(isinstance(blk, pa.HybridBlock), bi)
                self.assertFalse(hasattr(blk, "qkv"), f"block {bi} still has attention")
                self.assertTrue(isinstance(blk.fw, p8.FastWeightLayer))
            else:
                self.assertFalse(hasattr(blk, "is_hybrid"), bi)
                self.assertTrue(hasattr(blk, "qkv"), bi)
            self.assertTrue(hasattr(blk, "fc1") and hasattr(blk, "fc2"), f"MLP missing in block {bi}")
        x = torch.randint(0, 100, (1, 48))
        with torch.no_grad():
            l_learned, _, st, _ = m.forward_chunk(x)
            l_gateoff, _, st_off, _ = m.forward_chunk(x, flags={"gate": "off"})
            l_carry, _, _, _ = m.forward_chunk(x, state=st_off, flags={"gate": "off"})
            # manual reference: blocks 1,4 MLP-only (plastic sublayer contributes zero)
            pos = torch.arange(x.shape[1])
            h = m.tok_emb(x) + m.pos_emb(pos)[None]
            for bi, blk in enumerate(m.blocks):
                if isinstance(blk, pa.HybridBlock):
                    h = h + blk.drop(blk.fc2(F.gelu(blk.fc1(blk.ln2(h)))))
                else:
                    h = blk(h)
            l_ref = m.head(m.ln_f(h))
        self.assertTrue(torch.allclose(l_gateoff.float(), l_ref.float(), atol=1e-5))
        self.assertTrue(torch.allclose(l_carry.float(), l_ref.float(), atol=1e-5))
        self.assertGreater(float((l_learned - l_gateoff).abs().max()), 1e-5)
        for k in st:
            for v in st[k].values():
                self.assertTrue(torch.isfinite(v).all())

    def test_attn_min_block_swap_and_plastic_every_block(self):
        m, cfg = pa.build_arch_model("p1_attn_min", tiny=True, seed=p8.SEED)
        m.eval()
        self.assertEqual(tuple(m.plastic.keys()), ("0", "1", "2", "3", "4", "5"))
        for blk in m.blocks:
            self.assertTrue(isinstance(blk, pa.WindowedBlock))
            self.assertEqual(blk.window, pa.AMIN_WINDOW)
        # streaming state carried; stateoff changes logits
        ids = [int(v) for v in np.random.default_rng(0).integers(0, 200, size=600)]
        sc_l = p8.StreamScorer(m, torch.device("cpu"), plug=None, use_amp=False)
        sc_s = p8.StreamScorer(m, torch.device("cpu"), plug="stateoff", use_amp=False)
        a = sc_l.logprobs_at(ids, [300, 599])
        b = sc_s.logprobs_at(ids, [300, 599])
        self.assertGreater(float(np.abs(a[1] - b[1]).max()), 1e-5)
        # gateoff: plastic side-paths silent -> pure windowed backbone
        with torch.no_grad():
            x = torch.tensor([ids[-64:]], dtype=torch.long)
            l_off, _, st_off, _ = m.forward_chunk(x, flags={"gate": "off"})
            h = m.tok_emb(x) + m.pos_emb(torch.arange(64))[None]
            for blk in m.blocks:
                h = blk(h)
            l_ref = m.head(m.ln_f(h))
        self.assertTrue(torch.allclose(l_off.float(), l_ref.float(), atol=1e-5))
        for k in st_off:
            self.assertEqual(float(st_off[k]["sf"].abs().max()), 0.0)

    def test_archlm_forward_matches_plasticlm_without_reform(self):
        """With window >= ctx (no local mask) and no replaced blocks the ArchLM path is exactly PlasticLM."""
        torch.manual_seed(7)
        cfg = pa.cfg_for_arch_arm("p1_attn_min", tiny=True, seed=p8.SEED)
        cfg["arch_window"] = p8.CTX                      # disable the local mask for this check
        p8.seed_all(p8.SEED)
        arch = pa.ArchLM(cfg)
        p8.seed_all(p8.SEED)
        ref_cfg = dict(cfg)
        for k in ("arch_layout", "arch_replace_blocks", "arch_window", "arch_card", "arch_variant"):
            ref_cfg.pop(k, None)
        ref = p8.PlasticLM(ref_cfg)
        self.assertEqual(set(arch.state_dict().keys()), set(ref.state_dict().keys()))
        for k in arch.state_dict():
            self.assertTrue(torch.equal(arch.state_dict()[k], ref.state_dict()[k]), k)
        arch.eval(); ref.eval()
        x = torch.randint(0, 200, (2, 64))
        with torch.no_grad():
            la, _, sta, _ = arch.forward_chunk(x)
            lr, _, str_, _ = ref.forward_chunk(x)
        self.assertTrue(torch.allclose(la, lr, atol=1e-6))
        with torch.no_grad():
            la2, _, _, _ = arch.forward_chunk(x, state=sta, flags={"gate": "off"})
            lr2, _, _, _ = ref.forward_chunk(x, state=str_, flags={"gate": "off"})
        self.assertTrue(torch.allclose(la2, lr2, atol=1e-6))

    def test_cfg_roundtrip_and_checkpoint(self):
        for arm in pa.ARCH_ARMS:
            m, cfg = pa.build_arch_model(arm, tiny=True, seed=p8.SEED)
            m.eval()
            m2 = pa.build_model_from_cfg(json.loads(json.dumps(cfg)))
            m2.load_state_dict(m.state_dict())
            m2.eval()
            x = torch.randint(0, 100, (1, 40))
            with torch.no_grad():
                l1, _, _, _ = m.forward_chunk(x)
                l2, _, _, _ = m2.forward_chunk(x)
            self.assertTrue(torch.allclose(l1, l2, atol=1e-6), arm)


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

    def test_train_step_loss_tiny_all_arch_arms(self):
        mm, eps = self._synthetic_episodes()
        win = {"steps_data": [[[0, 1]] * 10 for _ in range(4)]}
        for arm in pa.ARCH_ARMS:
            p8.seed_all(p8.SEED)
            model, cfg = pa.build_arch_model(arm, tiny=True, seed=p8.SEED)
            model.train()
            opt = torch.optim.AdamW(model.parameters(), lr=5e-3, betas=(0.9, 0.95), weight_decay=0.0)
            losses = []
            for s in range(3):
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
            self.assertGreater(len(info["stats"]), 0)
            self.assertTrue(model.kind == pa.ARCH_SPECS[arm]["kind"])
            del model, opt

    def test_eval_family_end_to_end_tiny_arch(self):
        tasks, meta, by_fam, sha = p8.load_dev_tasks()
        dev = torch.device("cpu")
        for arm in ("p1_hybrid_replace", "p1_attn_min", "p2_hybrid_replace"):
            model, cfg = pa.build_arch_model(arm, tiny=True, seed=p8.SEED)
            model.eval()
            scorer = p8.StreamScorer(model, dev, plug=None, use_amp=False)
            for fam, k in (("cloze_open", 2), ("cloze_mc", 2), ("recall_far", 2), ("recall_near", 2), ("lm_block", 1)):
                res = p8.eval_family(scorer, by_fam[fam][:k], fam)
                self.assertEqual(len(res["rows"]), k)
                for r in res["rows"]:
                    self.assertTrue(math.isfinite(r["nll"]))
                    if fam == "lm_block":
                        self.assertEqual(r["n_tokens"], 8192)
            t = by_fam["recall_far"][0]
            s_on = p8.eval_family(scorer, [t], "recall_far")["rows"][0]
            s_off = p8.eval_family(p8.StreamScorer(model, dev, plug="stateoff", use_amp=False), [t], "recall_far")["rows"][0]
            self.assertNotAlmostEqual(s_on["nll"], s_off["nll"], places=6)
            del model

    def test_tiny_sanity_loss_decrease_and_gate_grads(self):
        old_art = pa.ARCH_ART
        with tempfile.TemporaryDirectory() as td:
            pa.ARCH_ART = Path(td)
            try:
                out = pa.arch_sanity_cmd(SimpleNamespace(steps=24, device="cpu"))
            finally:
                pa.ARCH_ART = old_art
        for arm in pa.ARCH_ARMS:
            self.assertTrue(out[arm]["decreased"], arm)
            self.assertLess(out[arm]["loss_end"], out[arm]["loss_start"])
            self.assertGreater(len(out[arm]["gate_grads_step0"]), 0, arm)
            for k, g in out[arm]["gate_grads_step0"].items():
                self.assertGreater(g, 0.0, f"{arm}:{k}")
            self.assertGreater(out[arm]["added_params"], 0)
            tiny_layer = 2 * 64 + 4 * 64 * 2 * 8 + 2 * 2      # ln(128) + w_q/k/v/o + 2*H scalars
            n_pl = 2 if pa.ARCH_SPECS[arm]["layout"] == pa.LAYOUT_HYB else 6
            self.assertEqual(out[arm]["added_params"], n_pl * tiny_layer)


class TestSummarize(unittest.TestCase):
    ARMS = pa.ALL_ARMS

    def setUp(self):
        self._old_nboot = pa.N_BOOT
        pa.N_BOOT = 150                                # keep the synthetic summary test fast

    def tearDown(self):
        pa.N_BOOT = self._old_nboot

    def _write_eval(self, evdir, arm, plug=None, rows_override=None):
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
        ev = {"arm": arm, "plug": plug, "config": {"arm": arm}, "params": pa.analytic_param_breakdown(arm)["total"],
              "added_params": pa.analytic_param_breakdown(arm)["plastic"], "checkpoint_sha256": "x",
              "train_step": 10, "families": fams}
        name = pa.eval_tag(arm, plug) + ".json"
        (evdir / name).write_text(json.dumps(ev), encoding="utf-8")

    def _build_rows(self, gain_arm=None):
        """Deterministic synthetic rows: all arms identical except `gain_arm` on recall_far."""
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
        out = {a: {fam: [dict(r) for r in fams[fam]] for fam in p8.FAMILIES} for a in self.ARMS}
        if gain_arm is not None:
            for j, r in enumerate(fams["recall_far"]):
                if j % 2 == 0 and r["correct"] == 0:
                    out[gain_arm]["recall_far"][j]["correct"] = 1
                    out[gain_arm]["recall_far"][j]["nll_per_token"] = 3.0
        return out

    def test_summarize_positive_and_null(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            pdir = tdp / "parent_evals"; pdir.mkdir()
            adir = tdp / "arch_evals"; adir.mkdir()
            old = (pa.PARENT_EVALS, pa.ARCH_EVALS, pa.PARENT_VAL, pa.ARCH_VAL, pa.OUT_JSON, pa.OUT_MD,
                   pa.ARCH_SMOKE, pa.PARENT_SMOKE, pa.ARCH_ART, pa.ARCH_PROTOCOL_NAME)
            pa.PARENT_EVALS, pa.ARCH_EVALS = pdir, adir
            pa.PARENT_VAL, pa.ARCH_VAL = tdp / "pval", tdp / "aval"
            pa.OUT_JSON, pa.OUT_MD = tdp / "res.json", tdp / "res.md"
            pa.ARCH_SMOKE, pa.PARENT_SMOKE = tdp / "asmoke", tdp / "psmoke"
            pa.ARCH_ART = tdp / "archart"
            try:
                # ---- positive case: p1_hybrid_replace gains on recall_far
                self.fam_rows = self._build_rows(gain_arm="p1_hybrid_replace")
                for arm in pa.PARENT_ARMS:
                    self._write_eval(pdir, arm)
                for arm in pa.ARCH_ARMS:
                    self._write_eval(adir, arm)
                for arm in pa.ARCH_ARMS:                      # plugs = weaker recall + worse NLL
                    for plug in pa.ARCH_PLUGS[arm]:
                        rows = {fam: [dict(r) for r in self.fam_rows[arm][fam]] for fam in p8.FAMILIES}
                        for r in rows["recall_far"]:
                            r["correct"] = 0
                            r["nll_per_token"] = 5.0
                        self._write_eval(adir, arm, plug=plug, rows_override=rows)
                res = pa.arch_summarize_cmd()
                self.assertEqual(res["bars"]["verdict"], "ARCH_POSITIVE_PENDING_REPLICATION")
                self.assertIn("p1_hybrid_replace", res["bars"]["positive_arms"])
                ba = res["bars"]["per_arm"]["p1_hybrid_replace"]
                self.assertTrue(ba["clears_bar"])
                self.assertTrue(ba["vs_p0b_top1_cleared"])
                self.assertTrue(ba["vs_generic_top1_cleared"])
                self.assertTrue(ba["no_harm"])
                self.assertTrue(ba["mechanism_ok"])
                self.assertFalse(res["bars"]["per_arm"]["p1_attn_min"]["clears_bar"])
                self.assertIn("p1_hybrid_replace@gateoff", res["plugs"])
                self.assertEqual(res["primary_recall_far"]["holm_m"], 4)
                self.assertEqual(len(res["secondary_recall_far"]["comparisons"]), 4)
                self.assertIn("vs_p0b", res["other_families_vs_p0b_and_p0"]["cloze_open"])
                self.assertTrue((tdp / "res.md").exists())
                self.assertEqual(set(res["arms"].keys()), set(pa.ALL_ARMS))
                for arm in pa.ARCH_ARMS:
                    self.assertEqual(res["arms"][arm]["flops_per_token"]["total"],
                                     pa.flops_per_token(arm)["total"])
                # ---- NULL case: identical rows everywhere
                self.fam_rows = self._build_rows(gain_arm=None)
                for arm in pa.PARENT_ARMS:
                    self._write_eval(pdir, arm)
                for arm in pa.ARCH_ARMS:
                    self._write_eval(adir, arm)
                res2 = pa.arch_summarize_cmd()
                self.assertEqual(res2["bars"]["verdict"], "NULL")
                self.assertEqual(res2["bars"]["positive_arms"], [])
                # ---- HARM case: p1_attn_min is hurt on cloze_mc while p1_hybrid_replace is unchanged
                self.fam_rows = self._build_rows(gain_arm=None)
                self.fam_rows["p1_attn_min"]["cloze_mc"] = [
                    {**r, "correct": 0, "nll_per_token": 5.0} for r in self.fam_rows["p1_attn_min"]["cloze_mc"]]
                for arm in pa.ARCH_ARMS:
                    self._write_eval(adir, arm)
                res3 = pa.arch_summarize_cmd()
                self.assertEqual(res3["bars"]["verdict"], "HARM")
                self.assertIn("p1_attn_min", res3["bars"]["harm_arms"])
            finally:
                (pa.PARENT_EVALS, pa.ARCH_EVALS, pa.PARENT_VAL, pa.ARCH_VAL, pa.OUT_JSON, pa.OUT_MD,
                 pa.ARCH_SMOKE, pa.PARENT_SMOKE, pa.ARCH_ART, pa.ARCH_PROTOCOL_NAME) = old


class TestConfigMirrorAndParentUntouched(unittest.TestCase):
    def test_parent_module_untouched(self):
        self.assertEqual(p8.ARMS, ("p0", "p0b", "p1", "p2"))
        self.assertEqual(p8.PLASTIC_LAYERS, (1, 4))
        self.assertEqual(p8.P0_PARAMS_EXPECTED, 13870848)
        self.assertEqual(p8.P1_PARAMS_EXPECTED, 14658832)
        self.assertEqual(p8.TOKENS_TOTAL, 279998464)
        self.assertEqual(p8.SEED, 20261224)
        self.assertEqual(p8.STEPS, 68359)
        self.assertEqual(pa.PARAM_BUDGET, 14658832)
        # frozen 8k dev ruler loads and its sha matches the meta
        tasks, meta, by_fam, sha = p8.load_dev_tasks()
        self.assertEqual(sha, meta["tasks_sha256"])
        self.assertEqual(len(tasks), 696)
        self.assertEqual(meta["families"], {"cloze_open": 174, "cloze_mc": 174, "recall_far": 232,
                                            "recall_near": 87, "lm_block": 29})

    def test_config_mirror_matches_constants(self):
        p = ROOT / "configs" / "plastic_8k_arch.json"
        if not p.exists():
            self.skipTest("configs/plastic_8k_arch.json not built yet")
        cfg = json.loads(p.read_text(encoding="utf-8"))
        self.assertEqual(cfg["card"], pa.ARCH_CARD)
        self.assertEqual(cfg["parent_card"], "t_b68d52d0")
        self.assertEqual(cfg["param_budget"], pa.PARAM_BUDGET)
        self.assertEqual(cfg["layouts"]["hybrid_replace"]["replace_blocks"], list(pa.HYB_REPLACE_BLOCKS))
        self.assertEqual(cfg["layouts"]["hybrid_replace"]["d_ff"], pa.HYB_D_FF)
        self.assertEqual(cfg["layouts"]["attn_min"]["window"], pa.AMIN_WINDOW)
        self.assertEqual(cfg["layouts"]["attn_min"]["d_ff"], pa.AMIN_D_FF)
        self.assertEqual(set(cfg["arms"].keys()), set(pa.ARCH_ARMS))
        for arm in pa.ARCH_ARMS:
            self.assertEqual(cfg["arms"][arm]["params"], pa.analytic_param_breakdown(arm)["total"])
            self.assertEqual(cfg["arms"][arm]["layout"], pa.ARCH_SPECS[arm]["layout"])
            self.assertEqual(cfg["arms"][arm]["kind"], pa.ARCH_SPECS[arm]["kind"])
            self.assertEqual(cfg["flops_per_token"][arm], pa.flops_per_token(arm)["total"])
        self.assertEqual(cfg["primary_comparisons"], [list(x) for x in pa.PRIMARY_COMPARISONS])
        self.assertEqual(cfg["secondary_opponents"], list(pa.SECONDARY_OPPONENTS))
        for arm in pa.ARCH_ARMS:
            self.assertEqual(cfg["plugs"][arm], list(pa.ARCH_PLUGS[arm]))
        self.assertEqual(cfg["dev_ruler"]["tasks_sha256"], json.loads(p8.DEV_META.read_text(encoding="utf-8"))["tasks_sha256"])


if __name__ == "__main__":
    unittest.main()
