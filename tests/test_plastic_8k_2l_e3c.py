"""CPU unit tests for E3c capture-gated engram consolidation (card t_c4f1e540)."""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import plastic_8k as p8  # noqa: E402
import plastic_8k_2l as m2  # noqa: E402
import plastic_8k_2l_e3 as e3  # noqa: E402
import plastic_8k_2l_e3b as e3b  # noqa: E402
import plastic_8k_2l_e3c as e3c  # noqa: E402


def _fake_rows(acc_pattern, n_ep=64):
    rows = {"id": [], "book": [], "top1": [], "correct": []}
    k = 0
    for ep in range(n_ep):
        for j in range(8):
            rows["id"].append(f"{ep:04d}_{j}")
            rows["book"].append(str(ep))
            v = int(bool(acc_pattern[k]))
            rows["top1"].append(v)
            rows["correct"].append(v)
            k += 1
    return rows


def _fake_eval(patterns, n_ep=64):
    conds = {}
    for c, pat in patterns.items():
        conds[c] = {"condition": c, "rows": _fake_rows(pat, n_ep),
                    "summary": {"top1_acc": float(np.mean(pat))}}
    return {"conditions": conds}


ALL_CONDS = ("true", "wrong_value", "noisy_key", "mask_key", "shuffled_memory",
             "random_write", "no_write", "slow_only", "fast_only", "gateoff",
             "slow_only_matched")


class TestLayoutRefsConfig(unittest.TestCase):
    def test_layout_identical_to_e3(self):
        self.assertTrue(e3._assert_layout())
        self.assertEqual(e3c.EP_LEN, 512)
        self.assertEqual(e3c.EP_CHUNKS, 2)
        self.assertEqual(e3c.TOKENS_PER_STEP, 4096)
        self.assertEqual(e3c.LOSS_LOCAL, [1, 4, 7, 10, 13, 16, 19, 22])
        self.assertAlmostEqual(e3c.CHANCE_TOP1, 0.125)
        self.assertEqual(e3c.HOLM_M, 2)
        self.assertEqual(e3c.NI_MARGIN_PP, -2.0)
        ts = e3c.taskbed_spec()
        self.assertTrue(ts["identical_to_e3"])
        for k in ("ep_len", "ep_chunks", "ctx", "episodes_per_step", "tokens_per_step",
                  "n_pairs", "pair_len", "q_per_ep", "q_len", "key_symbols", "value_symbols",
                  "write_mark_pos", "write_start", "write_end", "cue_start", "cue_end",
                  "filler_gap_tokens", "gap_distance", "loss_global", "loss_local",
                  "dev_episodes", "train_seed", "dev_seed", "chance_top1",
                  "supervised_tokens_per_step", "cue_train_probs", "cue_modes"):
            self.assertEqual(ts[k], e3.taskbed_spec()[k], k)

    def test_capture_geometry(self):
        cs = e3c.capture_spec()
        self.assertEqual(cs["boundary_pos"], 256)
        self.assertEqual(cs["write_positions"], [2, 4, 6, 8, 10, 12, 14, 16])
        self.assertEqual(cs["write_to_boundary_lags"], [254, 252, 250, 248, 246, 244, 242, 240])
        self.assertEqual(cs["window"], float(e3c.CTX))
        self.assertTrue(all(0.36 <= d <= 0.40 for d in cs["boundary_tag_decay"]))
        self.assertEqual(cs["slow_read_amp"], 1.0)
        self.assertFalse(cs["inner_replay_used"])
        self.assertEqual(cs["nov_threshold"], e3c.EN_TAU_ALLOC)

    def test_budgets_labels_and_lr(self):
        bf, bm = e3c.budget_spec("fast"), e3c.budget_spec("mid")
        self.assertEqual(bf["steps"], 300)
        self.assertEqual(bf["tokens_total"], 1228800)
        self.assertTrue(bf["pre_registered"])
        self.assertIn("FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE", bf["evidence_label"])
        self.assertEqual(bm["steps"], 4883)
        self.assertEqual(bm["tokens_total"], 20000768)
        self.assertFalse(bm["pre_registered"])
        self.assertIn("EXPLORATORY_MID_NOT_PREREGISTERED", bm["evidence_label"])
        self.assertEqual(e3c.lr_at_step(0, 300, 30), p8.LR / 30.0)
        self.assertAlmostEqual(e3c.lr_at_step(30, 300, 30), p8.LR, places=7)
        self.assertAlmostEqual(e3c.lr_at_step(300, 300, 30), p8.LR_MIN, places=7)

    def test_efficiency_numbers(self):
        eff = e3c.efficiency_spec()
        self.assertEqual(eff["engram_added_params"], 280106)
        self.assertEqual(eff["new_params_vs_e3"], 0)
        self.assertEqual(eff["dense_parent_added_params"], 787984)
        self.assertEqual(eff["engram_flops_per_token_amortized"], 31982)
        self.assertEqual(eff["e3_engram_added_flops_per_token"], 32712)
        self.assertEqual(eff["engram_flops_breakdown_per_token"]["capture_cascade"], 422.0)
        self.assertEqual(eff["engram_flops_breakdown_per_token"]["encode"], 19200.0)
        self.assertEqual(eff["engram_flops_breakdown_per_token"]["read_cleanup"], 12360.0)
        cb = eff["engram_flops_breakdown_per_token"]["capture_breakdown"]
        self.assertAlmostEqual(sum(cb.values()), 422.0, places=6)
        self.assertEqual(eff["engram_cascade_state_floats_per_episode"], 2048)
        self.assertEqual(eff["engram_total_slow_state_floats_per_episode"], 3072)
        self.assertLess(eff["engram_added_flops_ratio_vs_dense_plastic"], 0.1)
        fl = e3c.flops_per_token("e3c-capture-slow")
        self.assertEqual(fl["total"], 13764096 + 31982)
        self.assertEqual(fl["total"], e3c.flops_per_token("e3c-capture-learned")["total"])
        self.assertEqual(fl["total"], e3c.flops_per_token("e3c-capture-off")["total"])
        for arm in e3c.E3_REFS:
            self.assertEqual(e3c.analytic_param_breakdown(arm)["total"],
                             e3.analytic_param_breakdown(arm)["total"])
        for arm in e3c.E3B_REFS:
            self.assertEqual(e3c.analytic_param_breakdown(arm)["total"],
                             e3b.analytic_param_breakdown(arm)["total"])

    def test_config_mirror_matches_module(self):
        cfg = json.loads(e3c.CONFIG_MIRROR.read_text(encoding="utf-8"))
        self.assertEqual(cfg["card"], e3c.CARD)
        self.assertEqual(cfg["schema"], "plastic_8k_2l_e3c_config_v1")
        self.assertEqual(cfg["protocol"], e3c.PROTOCOL)
        self.assertEqual(cfg["module"], "plastic_8k_2l_e3c.py")
        for arm in e3c.ARMS:
            self.assertEqual(cfg["arms"][arm]["params"],
                             e3c.analytic_param_breakdown(arm)["total"], arm)
            self.assertEqual(cfg["arms"][arm]["layout"], e3c.arm_layout(arm)["layout"], arm)
        for arm in e3c.NEW_ARMS:
            self.assertEqual(cfg["arms"][arm]["status"], "NEW_E3C_ARM")
            self.assertEqual(cfg["arms"][arm]["added"], 280106)
            self.assertEqual(cfg["arms"][arm]["added_params_vs_e3"], 0)
            v = e3c.ARM_ENGRAM[arm]
            cv = cfg["variants"][arm]
            self.assertEqual(cv["capture_mode"], v["capture_mode"], arm)
            self.assertEqual(cv["variant"], v["variant"], arm)
            self.assertEqual(cv["role"], e3c.VARIANT_CARDS[v["variant"]]["role"])
            self.assertFalse(cv["replay_used"])
            self.assertEqual(cv["slow_term_gradient_reaches"], [])
        for arm in e3c.E3_REFS:
            self.assertEqual(cfg["arms"][arm]["status"], "REUSED_E3_REF_READ_ONLY")
        for arm in e3c.E3B_REFS:
            self.assertEqual(cfg["arms"][arm]["status"], "REUSED_E3B_REF_READ_ONLY")
        self.assertEqual(cfg["budgets"]["fast"]["steps"], 300)
        self.assertEqual(cfg["budgets"]["mid"]["steps"], 4883)
        self.assertEqual(cfg["budgets"]["mid"]["tokens_total"], 20000768)
        self.assertEqual(cfg["primary_endpoint"]["holm_m"], e3c.HOLM_M)
        self.assertEqual(cfg["primary_endpoint"]["primary_arm"], e3c.PRIMARY)
        self.assertEqual(cfg["primary_endpoint"]["non_inferiority_margin_pp"], -2.0)
        got = [list(x) for x in cfg["primary_endpoint"]["comparisons"]]
        want = [[a, b, c] for a, b, c, _ in e3c.PRIMARY_COMPARISONS]
        self.assertEqual(got, want)
        self.assertEqual(got[0][1], e3c.REF_DETACH)
        self.assertEqual(got[1][1], e3c.REF_MATCHED)
        self.assertEqual(cfg["audit"]["e3_parent_sha256"], e3c.E3_EXPECTED_SHA256)
        self.assertEqual(cfg["audit"]["e3b_parent_sha256"], e3c.E3B_EXPECTED_SHA256)
        self.assertEqual(cfg["capture"]["window"], e3c.CS_WINDOW)
        self.assertEqual(cfg["capture"]["boundary_pos"], e3c.BOUNDARY_POS)
        for k, v in e3c.E3_REF_EVAL_SHA256.items():
            self.assertEqual(cfg["audit"]["e3_ref_eval_sha256"][k], v)
            self.assertEqual(len(v), 64)
        for k, v in e3c.E3B_REF_EVAL_SHA256.items():
            self.assertEqual(cfg["audit"]["e3b_ref_eval_sha256"][k], v)
            self.assertEqual(len(v), 64)

    def test_refs_check_ok(self):
        out = e3c.check_refs()
        self.assertTrue(out["ok"], out["problems"])
        self.assertEqual(len(out["ref_evals"]), 14)
        for k, rec in out["ref_evals"].items():
            self.assertTrue(rec["match"], k)
        for rel, rec in out["e3_parent_hashes"].items():
            self.assertTrue(rec["match"], rel)
        for rel, rec in out["e3b_parent_hashes"].items():
            self.assertTrue(rec["match"], rel)

    def test_frozen_ruler_meta_unchanged(self):
        meta = json.loads(p8.DEV_META.read_text(encoding="utf-8"))
        self.assertTrue(meta["tasks_sha256"].startswith("013f9f75d411f01f"))

    def test_compare_with_parent_constants(self):
        sha = e3c._sha_or_none(ROOT / "plastic_8k_2l_e3.py")
        self.assertEqual(sha, e3c.E3_EXPECTED_SHA256["plastic_8k_2l_e3.py"])
        sha_b = e3c._sha_or_none(ROOT / "plastic_8k_2l_e3b.py")
        self.assertEqual(sha_b, e3c.E3B_EXPECTED_SHA256["plastic_8k_2l_e3b.py"])
        self.assertEqual(e3c.efficiency_spec()["engram_added_params"],
                         e3.efficiency_spec()["engram_added_params"])


class TestArmsAndModels(unittest.TestCase):
    def test_arm_specs_and_params(self):
        self.assertEqual(tuple(e3c.NEW_ARMS),
                         ("e3c-capture-slow", "e3c-capture-learned", "e3c-capture-off"))
        self.assertEqual(tuple(e3c.E3_REFS),
                         ("2l-p0", "2l-p1", "e3-engram-replay", "e3-engram-matched"))
        self.assertEqual(tuple(e3c.E3B_REFS),
                         ("e3b-replay-detach", "e3b-replay-frozen-fast", "e3b-replay-signal"))
        self.assertEqual(tuple(e3c.ARMS), e3c.E3_REFS + e3c.E3B_REFS + e3c.NEW_ARMS)
        for arm in e3c.NEW_ARMS:
            b = e3c.analytic_param_breakdown(arm)
            self.assertEqual(b["total"], 7066922)
            self.assertEqual(b["engram"], 280106)
            self.assertEqual(b["layout"], "engram")
        m, cfg = e3c.build_model("e3c-capture-slow", seed=e3c.SEED)
        self.assertEqual(m.num_params(), 7066922)
        self.assertEqual(m.n_added_params(), 280106)
        self.assertEqual(cfg["engram"]["variant"], "capture_slow")
        with self.assertRaises(ValueError):
            e3c.build_model("e3-engram-replay", seed=e3c.SEED)
        with self.assertRaises(ValueError):
            e3c.build_model("e3b-replay-detach", seed=e3c.SEED)
        with self.assertRaises(ValueError):
            e3c.cfg_for_arm("2l-p0")
        del m

    def test_init_bitwise_equal_to_e3_engram_arms(self):
        ref, _ = e3.build_model("e3-engram-replay", seed=e3c.SEED)
        sref = ref.state_dict()
        for arm in e3c.NEW_ARMS:
            m, _ = e3c.build_model(arm, seed=e3c.SEED)
            sm = m.state_dict()
            self.assertEqual(set(sm.keys()), set(sref.keys()))
            for k in sref:
                self.assertTrue(torch.equal(sref[k], sm[k]), f"{arm} init differs at {k}")
            self.assertAlmostEqual(float(sm["engram.slow_scale"]), e3c.SLOW_SCALE_INIT, places=6)
            del m
        del ref

    def _episode_out(self, arm, ep, **kw):
        m, _ = e3c.build_model(arm, tiny=True, seed=e3c.SEED)
        m.eval()
        xs = torch.from_numpy(ep["x"]).long().unsqueeze(0)
        with torch.no_grad():
            l0, _h0, st0, ls0 = m.forward_chunk(xs[:, :e3.CTX], state=None, **kw)
            l1, _h1, st1, ls1 = m.forward_chunk(xs[:, e3.CTX:], state=st0, **kw)
        return m, (l0, l1, st0["engram"], st1["engram"], ls0["engram"], ls1["engram"])

    def test_capture_modes_and_bank_invariance_in_episode(self):
        ep = e3.make_episode("dev", 0, "true")
        outs = {}
        for arm in e3c.NEW_ARMS:
            m, o = self._episode_out(arm, ep)
            outs[arm] = o
            _l0, _l1, s0, s1, e0, e1 = o
            self.assertEqual(e0["n_writes"], 8)
            self.assertEqual(s0["n_writes"], 8)
            for k in ("keys", "vals", "occ", "util"):
                self.assertTrue(torch.equal(s0[k], s1[k]), f"{arm} bank {k} changed in read chunk")
            mode = e3c.ARM_ENGRAM[arm]["capture_mode"]
            if mode == "boundary":
                self.assertEqual(int(e0["n_captures"]), 0)
                self.assertEqual(int(e1["n_captures"]), 1)
                self.assertEqual(float(s0["w2"].norm()), 0.0)
                self.assertGreater(float(s1["w2"].norm()), 0.0)
                self.assertGreater(e1["cap_tag_norm"], 0.0)
                self.assertTrue(0.30 <= e1["cap_decay"] <= 0.45, e1["cap_decay"])
            elif mode == "novelty":
                self.assertGreaterEqual(int(e0["n_captures"]), 1)
                self.assertGreater(float(s0["w2"].norm()), 0.0)
                self.assertEqual(int(e1["n_captures"]), int(e0["n_captures"]))
            else:
                self.assertEqual(int(e0["n_captures"]), 0)
                self.assertEqual(int(e1["n_captures"]), 0)
                self.assertEqual(float(s0["w2"].norm()), 0.0)
                self.assertEqual(float(s1["w2"].norm()), 0.0)
                self.assertEqual(e1.get("slow_r_norm", 0.0), 0.0)
            self.assertIn("write_key_pair_cos", e0)
            self.assertIn("bank_key_pair_cos", e0)
            del m
        # bank tensors bitwise equal across all three arms at identical init
        for a in e3c.NEW_ARMS:
            for b in e3c.NEW_ARMS:
                for k in ("keys", "vals", "occ", "util"):
                    self.assertTrue(torch.equal(outs[a][3][k], outs[b][3][k]), f"{a}/{b}/{k}")

    def test_boundary_capture_timing_exact(self):
        ep = e3.make_episode("dev", 1, "true")
        m, _ = e3c.build_model("e3c-capture-slow", tiny=True, seed=e3c.SEED)
        m.eval()
        xs = torch.from_numpy(ep["x"]).long().unsqueeze(0)
        with torch.no_grad():
            _l, _h, st0, _ls = m.forward_chunk(xs[:, :e3.CTX], state=None)
            s0 = st0["engram"]
            tau0 = s0["tau"].clone()
            t_t = s0["t_t"].clone()
            t_w = s0["t_w"].clone()
            w2_0 = s0["w2"].clone()
            _l, _h, st1, ls1 = m.forward_chunk(xs[:, e3.CTX:], state=st0)
            s1 = st1["engram"]
        dt_t = (256.0 - t_t).clamp(min=0.0)
        dt_w = (256.0 - t_w).clamp(min=0.0)
        expected = w2_0 * torch.exp(-dt_w / e3c.CS_TAU_SLOW).view(-1, 1, 1) + \
            e3c.CS_ETA_CAPTURE * tau0 * torch.exp(-dt_t / e3c.CS_WINDOW).view(-1, 1, 1)
        self.assertTrue(torch.allclose(s1["w2"], expected, atol=1e-6, rtol=1e-5))
        self.assertEqual(float(s1["tau"].abs().max()), 0.0)   # capture consumes the tag
        self.assertEqual(float((s1["t_t"] - 256.0).abs().max()), 0.0)
        self.assertEqual(int(s1["n_captures"]), 1)
        # slow readout nonzero and aligned with stored values at the true cues
        self.assertGreater(ls1["engram"]["slow_r_norm"], 0.0)
        self.assertGreater(ls1["engram"]["total_r_norm"], 0.0)
        del m

    def test_no_write_no_capture(self):
        ep = e3.make_no_write_episode(e3.make_episode("dev", 2, "true"))
        for arm in e3c.NEW_ARMS:
            m, o = self._episode_out(arm, ep)
            _l0, _l1, s0, s1, e0, e1 = o
            self.assertEqual(int(e0["n_writes"]), 0)
            self.assertEqual(int(e1["n_captures"]), 0)
            self.assertEqual(float(s1["w2"].norm()), 0.0)
            del m

    def test_plugs(self):
        ep = e3.make_episode("dev", 3, "true")
        m, _ = e3c.build_model("e3c-capture-slow", tiny=True, seed=e3c.SEED)
        m.eval()
        xs = torch.from_numpy(ep["x"]).long().unsqueeze(0)
        with torch.no_grad():
            _l, _h, st0, _ = m.forward_chunk(xs[:, :e3.CTX], state=None)
            _l, _h, _s, ls_s = m.forward_chunk(xs[:, e3.CTX:], state=st0,
                                               flags={"fast": "off"})
            _l, _h, _s, ls_f = m.forward_chunk(xs[:, e3.CTX:], state=st0,
                                               flags={"slow": "off"})
            _l, _h, _s, ls_g = m.forward_chunk(xs[:, e3.CTX:], state=st0,
                                               flags={"gate": "off"})
            _l, _h, _s, ls_m = m.forward_chunk(xs[:, e3.CTX:], state=st0,
                                               flags={"fast": "off", "slow_amp": "match"})
        self.assertGreater(ls_s["engram"]["slow_r_norm"], 0.0)
        self.assertGreater(ls_s["engram"]["total_r_norm"], 0.0)
        self.assertEqual(ls_f["engram"]["slow_r_norm"], 0.0)
        self.assertEqual(ls_g["engram"]["total_r_norm"], 0.0)
        self.assertGreater(ls_m["engram"]["slow_r_norm"], 0.0)
        del m

    def test_capture_off_forward_equals_fast_only(self):
        ep = e3.make_episode("dev", 4, "true")
        xs = torch.from_numpy(ep["x"]).long().unsqueeze(0)
        l_on = {}
        for arm in ("e3c-capture-slow", "e3c-capture-off"):
            m, _ = e3c.build_model(arm, tiny=True, seed=e3c.SEED)
            m.eval()
            with torch.no_grad():
                _l0, _h0, st0, _ = m.forward_chunk(xs[:, :e3.CTX], state=None)
                l1_fast, _h1, _s, _ = m.forward_chunk(xs[:, e3.CTX:], state=st0,
                                                      flags={"slow": "off"})
            l_on[arm] = l1_fast
            del m
        self.assertTrue(torch.allclose(l_on["e3c-capture-slow"], l_on["e3c-capture-off"],
                                       atol=1e-6, rtol=1e-6))
        # capture-off: slow-on logits equal slow-off logits exactly
        m, _ = e3c.build_model("e3c-capture-off", tiny=True, seed=e3c.SEED)
        m.eval()
        with torch.no_grad():
            _l0, _h0, st0, _ = m.forward_chunk(xs[:, :e3.CTX], state=None)
            l1_full, _h1, _s, _ = m.forward_chunk(xs[:, e3.CTX:], state=st0)
        self.assertTrue(torch.equal(l1_full, l_on["e3c-capture-off"]))
        del m

    def test_capture_and_readout_audits_all_arms(self):
        for arm in e3c.NEW_ARMS:
            rec = e3c.capture_bank_invariance(arm)
            self.assertTrue(rec["pass"], f"{arm}: {json.dumps(rec)}")
            self.assertTrue(rec["bank_untouched"], arm)
            self.assertTrue(rec["bank_bitwise_equal_to_capture_off"], arm)
            self.assertFalse(rec["w2_requires_grad"], arm)
            self.assertFalse(rec["tag_requires_grad"], arm)
            sr = e3c.slow_readout_detach_audit(arm)
            self.assertTrue(sr["pass"], f"{arm}: {sr}")
            self.assertFalse(sr["r_slow_requires_grad"], arm)


class TestGradientPaths(unittest.TestCase):
    def test_gradient_path_audit_all_arms(self):
        for arm in e3c.NEW_ARMS:
            gp = e3c.gradient_path_audit(arm)
            self.assertTrue(gp["pass"], f"{arm}: {gp['slow_term_engram_nonzero']} "
                                        f"coupled={gp['slow_term_coupled_tensors']}")
            self.assertEqual(gp["slow_term_engram_nonzero"], [], arm)
            self.assertEqual(gp["slow_term_coupled_tensors"], [], arm)
            self.assertTrue(gp["logits_identical_out_detach"], arm)
            self.assertTrue(gp["slow_term_zero_for_all_engram_tensors"][
                                "engram.w_out.weight"], arm)
            self.assertTrue(gp["slow_term_zero_for_all_engram_tensors"][
                                "engram.gate_mlp.2.weight"], arm)
            self.assertTrue(gp["slow_term_zero_for_all_engram_tensors"][
                                "engram.w_k.weight"], arm)
            self.assertTrue(gp["slow_term_zero_for_all_engram_tensors"][
                                "engram.slow_scale"], arm)
            for k in e3c.FAST_GRAD_NONZERO_ENGRAM:
                self.assertIn(k, gp["fast_term_engram_nonzero"], f"{arm} {k}")
            self.assertEqual(gp["fast_term_grad_abs_sum"].get("engram.slow_scale", 0.0), 0.0, arm)

    def test_training_step_all_arms(self):
        x_np, gold_np, _eps = e3.build_train_batch(0)
        for arm in e3c.NEW_ARMS:
            model, _cfg = e3c.build_model(arm, tiny=True, seed=e3c.SEED)
            model.train()
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
            opt.zero_grad(set_to_none=True)
            loss, info = e3c.e3c_step_loss(model, x_np[:2], gold_np[:2], torch.device("cpu"))
            self.assertTrue(np.isfinite(float(info["ce_task"])))
            self.assertTrue(np.isfinite(float(loss.detach())))
            loss.backward()
            named = dict(model.named_parameters())
            for k in ("engram.w_k.weight", "engram.w_v.weight", "engram.w_out.weight",
                      "engram.gate_mlp.2.weight"):
                self.assertIsNotNone(named[k].grad, k)
                self.assertGreater(float(named[k].grad.abs().sum()), 0.0, f"{arm} {k}")
            ss = named["engram.slow_scale"].grad
            self.assertTrue(ss is None or float(ss.abs().sum()) == 0.0, arm)
            self.assertNotIn("sep_loss", info)
            opt.step()
            model.eval()
            with torch.no_grad():
                xb = torch.from_numpy(x_np[:2]).long()
                l0, _h0, state, _ = model.forward_chunk(xb[:, :e3.CTX], state=None)
                l1, _h1, _s, ls1 = model.forward_chunk(xb[:, e3.CTX:], state=state)
            self.assertEqual(tuple(l1.shape), (2, e3.CTX, e3.VOCAB))
            st = ls1["engram"]
            self.assertIn("n_writes", st)
            self.assertIn("n_captures", st)
            del model, opt

    def test_capture_slow_learns_without_replay_gradient(self):
        # 8 tiny steps: capture-slow loss decreases; w_out/w_k grads come only from the fast path
        x_np, gold_np, _eps = e3.build_train_batch(0)
        model, _cfg = e3c.build_model("e3c-capture-slow", tiny=True, seed=e3c.SEED)
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        losses = []
        for _ in range(8):
            opt.zero_grad(set_to_none=True)
            loss, info = e3c.e3c_step_loss(model, x_np[:2], gold_np[:2], torch.device("cpu"))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(float(info["ce_task"]))
        self.assertLess(losses[-1], losses[0])
        del model, opt


class _Pat:
    """Deterministic 512-query (64 episodes x 8) patterns with episode-spread extras."""

    def __init__(self, seed=0, p=0.125):
        rng = np.random.default_rng(seed)
        self.base = rng.random(512) < p

    def add(self, pat, count):
        out = pat.copy()
        cand = [ep * 8 + s for s in range(8) for ep in range(64) if not out[ep * 8 + s]]
        for i in cand[:count]:
            out[i] = True
        return out

    def drop(self, pat, count):
        out = pat.copy()
        cand = [ep * 8 + s for s in range(8) for ep in range(64) if out[ep * 8 + s]]
        for i in cand[:count]:
            out[i] = False
        return out


class TestEvalAndSummary(unittest.TestCase):
    def test_eval_conditions_tiny(self):
        model, _ = e3c.build_model("e3c-capture-slow", tiny=True, seed=e3c.SEED)
        dev = torch.device("cpu")
        for cond in ("true", "shuffled_memory", "random_write", "no_write",
                     "noisy_key", "mask_key"):
            out = e3._run_condition(model, dev, cond, plug=None, batch=4,
                                    use_amp=False, n_episodes=8)
            self.assertEqual(out["n_queries"], 8 * e3.Q_PER_EP)
            self.assertEqual(len(out["rows"]["id"]), 8 * e3.Q_PER_EP)
            st = out["engram_stats_eval"]
            if cond != "no_write":
                self.assertIn("engram.write_key_pair_cos", st)
                self.assertIn("engram.bank_key_pair_cos", st)
                self.assertIn("engram.n_captures", st)
            if cond == "true":
                self.assertIn("wrong_value_control", out)
        out = e3._run_condition(model, dev, "true", plug="fast_off", batch=4,
                                use_amp=False, n_episodes=8)
        self.assertEqual(out["plug"], "fast_off")
        self.assertIn("engram.slow_r_norm", out["engram_stats_eval"])
        self.assertGreater(out["engram_stats_eval"]["engram.slow_r_norm"], 0.0)
        out2 = e3._run_condition(model, dev, "true", plug="slow_only_matched", batch=4,
                                 use_amp=False, n_episodes=8)
        self.assertEqual(out2["plug"], "slow_only_matched")
        del model

    def _make_fake_evs(self, pt, primary_true, primary_slow, learn="e3c-capture-learned",
                       off_slow=None):
        base = pt.base
        p_ref_true = pt.add(base, 374)          # ~85.5%
        p_ref_slow = pt.add(base, 90)           # ~30%
        common = {c: base for c in ("shuffled_memory", "no_write", "mask_key", "noisy_key",
                                    "random_write", "gateoff", "wrong_value")}
        evs = {
            "2l-p0": _fake_eval({**common, "true": base}),
            "2l-p1": _fake_eval({**common, "true": base}),
            "e3-engram-replay": _fake_eval({**common, "true": p_ref_true, "slow_only": p_ref_slow,
                                            "fast_only": p_ref_true,
                                            "slow_only_matched": p_ref_slow}),
            "e3-engram-matched": _fake_eval({**common, "true": np.ones(512, dtype=bool),
                                             "slow_only": base, "fast_only": np.ones(512, dtype=bool),
                                             "slow_only_matched": base}),
            "e3b-replay-detach": _fake_eval({**common, "true": np.ones(512, dtype=bool),
                                             "slow_only": base,
                                             "fast_only": np.ones(512, dtype=bool),
                                             "slow_only_matched": np.ones(512, dtype=bool)}),
            "e3b-replay-frozen-fast": _fake_eval({**common, "true": np.ones(512, dtype=bool),
                                                  "slow_only": base,
                                                  "fast_only": np.ones(512, dtype=bool),
                                                  "slow_only_matched": np.ones(512, dtype=bool)}),
            "e3b-replay-signal": _fake_eval({**common, "true": np.ones(512, dtype=bool),
                                             "slow_only": base,
                                             "fast_only": np.ones(512, dtype=bool),
                                             "slow_only_matched": base}),
            "e3c-capture-slow": _fake_eval({**common, "true": primary_true,
                                            "slow_only": primary_slow,
                                            "fast_only": primary_true,
                                            "slow_only_matched": primary_slow}),
            "e3c-capture-learned": _fake_eval({**common, "true": primary_true,
                                               "slow_only": primary_slow,
                                               "fast_only": primary_true,
                                               "slow_only_matched": primary_slow}),
            "e3c-capture-off": _fake_eval({**common, "true": primary_true,
                                           "slow_only": base if off_slow is None else off_slow,
                                           "fast_only": primary_true,
                                           "slow_only_matched": base}),
        }
        _ = learn
        return evs

    def test_family_and_reading_rules(self):
        pt = _Pat(0)
        base = pt.base
        all_true = np.ones(512, dtype=bool)
        slow_good = pt.add(base, 430)           # ~84%
        slow_floor = pt.add(base, 43)           # ~21% (<25% floor)
        evs = self._make_fake_evs(pt, all_true, slow_good)
        prim = e3c.primary_family(evs, e3c.PRIMARY)
        self.assertEqual(len(prim), 2)
        ea = prim[f"{e3c.PRIMARY}_vs_{e3c.REF_DETACH}__true"]
        eb = prim[f"{e3c.PRIMARY}_vs_{e3c.REF_MATCHED}__slow_only"]
        self.assertEqual(ea["kind"], "non_inferiority")
        self.assertEqual(ea["holm_m"], 2)
        self.assertTrue(ea["cleared_non_inferior"])
        self.assertTrue(ea["informative_gain"])
        self.assertEqual(ea["margin_pp"], -2.0)
        self.assertLess(ea["ni_cluster_bootstrap_p"], 0.05)
        self.assertTrue(eb["informative_gain"])
        self.assertTrue(eb["above_floor_2x_chance"])
        g = e3c.learnability_gate(evs, {a: {"history": [{"ce_task": 0.5}, {"ce_task": 0.4}]}
                                        for a in e3c.NEW_ARMS})
        self.assertTrue(g["any_learnable"])
        self.assertTrue(g["crit_iv_plain_ref_at_floor"])
        rets = e3c.retention_guard(evs, e3c.PRIMARY)
        self.assertTrue(rets["healthy"])
        ctrl = e3c.control_ablation_check(evs)
        self.assertTrue(ctrl["e3c-capture-off"]["ok"])
        self.assertEqual(e3c.arm_reading(prim, True, True, e3c.PRIMARY),
                         "CAPTURE_SEPARATION_SUPPORTED")
        self.assertEqual(e3c.arm_reading(prim, False, True, e3c.PRIMARY),
                         "TASK_NOT_LEARNED_AT_MID")
        # E-A harm: ours true 95% vs detach 100% -> beyond -2 pp margin -> FAST_DELIVERY_LOST
        harm_true = pt.drop(all_true, 205)
        self.assertLess(float(harm_true.mean()), 0.97)
        evs_h = self._make_fake_evs(pt, harm_true, slow_good)
        prim_h = e3c.primary_family(evs_h, e3c.PRIMARY)
        self.assertFalse(prim_h[f"{e3c.PRIMARY}_vs_{e3c.REF_DETACH}__true"]["cleared_non_inferior"])
        self.assertEqual(e3c.arm_reading(prim_h, True, True, e3c.PRIMARY), "FAST_DELIVERY_LOST")
        # E-B at floor: formally cleared, below 25%
        evs_f = self._make_fake_evs(pt, all_true, slow_floor)
        prim_f = e3c.primary_family(evs_f, e3c.PRIMARY)
        eb_f = prim_f[f"{e3c.PRIMARY}_vs_{e3c.REF_MATCHED}__slow_only"]
        self.assertTrue(eb_f["cleared_gain"])
        self.assertFalse(eb_f["informative_gain"])
        self.assertEqual(e3c.arm_reading(prim_f, True, True, e3c.PRIMARY),
                         "CAPTURE_CONSOLIDATION_AT_FLOOR")
        # E-B not cleared: slow ~ matched
        evs_l = self._make_fake_evs(pt, all_true, base)
        prim_l = e3c.primary_family(evs_l, e3c.PRIMARY)
        self.assertFalse(prim_l[f"{e3c.PRIMARY}_vs_{e3c.REF_MATCHED}__slow_only"]["cleared_gain"])
        self.assertEqual(e3c.arm_reading(prim_l, True, True, e3c.PRIMARY),
                         "CAPTURE_CONSOLIDATION_LOST")
        self.assertEqual(e3c.classify_fast_reading(False), "TASK_NOT_LEARNED_AT_FAST")
        self.assertEqual(e3c.classify_fast_reading(True), "LEARNABLE_RUN_MID")
        # retention guard unhealthy -> BOTH_CLEARED_RETENTION_GUARD_UNHEALTHY
        self.assertEqual(e3c.arm_reading(prim, True, False, e3c.PRIMARY),
                         "BOTH_CLEARED_RETENTION_GUARD_UNHEALTHY")
        # capture-off at chance -> ablation ok; if capture-off slow_only 60% -> not ok
        evs_c = self._make_fake_evs(pt, all_true, slow_good, off_slow=pt.add(base, 300))
        self.assertFalse(e3c.control_ablation_check(evs_c)["e3c-capture-off"]["ok"])

    def test_summarize_cmd_evidence_paths(self):
        pt = _Pat(3)
        base = pt.base
        all_true = np.ones(512, dtype=bool)
        slow_good = pt.add(base, 430)
        evs = self._make_fake_evs(pt, all_true, slow_good)
        tmp = Path(tempfile.mkdtemp())
        old = (e3c.evals_dir, e3c.ref_eval_path, e3c.results_paths, e3c.check_refs)
        old_train, old_train_new = e3c._load_ref_train, e3c._load_train
        try:
            ed = tmp / "evals"
            rd = tmp / "refevals"
            ed.mkdir(parents=True, exist_ok=True)
            rd.mkdir(parents=True, exist_ok=True)
            for arm, ev in evs.items():
                p = (rd if e3c.ref_kind(arm) != "new" else ed) / f"eval_{arm}.json"
                p.write_text(json.dumps(ev), encoding="utf-8")
            e3c.evals_dir = lambda budget: ed
            e3c.ref_eval_path = lambda budget, arm: (
                (rd if e3c.ref_kind(arm) != "new" else ed) / f"eval_{arm}.json")
            e3c.results_paths = lambda budget: (tmp / f"res_{budget}.json",
                                                tmp / f"res_{budget}.md")
            e3c.check_refs = lambda: {"ok": True, "ref_evals": {}, "e3_parent_hashes": {},
                                      "e3b_parent_hashes": {}, "problems": []}
            e3c._load_ref_train = lambda budget, arm: {"history": [{"ce_task": 0.5},
                                                                    {"ce_task": 0.4}]}
            e3c._load_train = lambda budget, arm: {
                "completed": True, "step": 4883, "target_steps": 4883, "tokens_seen": 20000768,
                "train_seconds": 100.0, "tok_per_s": 1.0, "peak_vram_mib": 300.0,
                "history": [{"ce_task": 0.5}, {"ce_task": 0.4}]}
            res = e3c.summarize_cmd(SimpleNamespace(budget="mid", arms=None))
            self.assertEqual(res["verdict"]["reading"], "CAPTURE_SEPARATION_SUPPORTED")
            self.assertTrue((tmp / "res_mid.json").exists())
            md = (tmp / "res_mid.md").read_text(encoding="utf-8")
            self.assertIn("CAPTURE_SEPARATION_SUPPORTED", md)
            self.assertIn("e3c-capture-slow", md)
            self.assertEqual(res["primary_family"]["holm_m"], 2)
            self.assertEqual(len(res["arms"]), 10)
            self.assertTrue(res["retention_guard"][e3c.PRIMARY]["healthy"])
            self.assertTrue(res["control_ablation"]["e3c-capture-off"]["ok"])
            # fast budget: reading is the fast learnability gate only
            res_f = e3c.summarize_cmd(SimpleNamespace(budget="fast", arms=None))
            self.assertEqual(res_f["verdict"]["reading"], "LEARNABLE_RUN_MID")
            # secondary arm clears both while primary fails -> needs replication
            evs2 = self._make_fake_evs(pt, all_true, slow_good)
            evs2[e3c.PRIMARY] = _fake_eval({
                **{c: base for c in ("shuffled_memory", "no_write", "mask_key", "noisy_key",
                                     "random_write", "gateoff", "wrong_value")},
                "true": all_true, "slow_only": base,
                "fast_only": all_true, "slow_only_matched": base})
            evs2["e3c-capture-learned"] = _fake_eval({
                **{c: base for c in ("shuffled_memory", "no_write", "mask_key", "noisy_key",
                                     "random_write", "gateoff", "wrong_value")},
                "true": all_true, "slow_only": slow_good,
                "fast_only": all_true, "slow_only_matched": slow_good})
            ed2 = tmp / "b" / "evals"
            rd2 = tmp / "b" / "refevals"
            ed2.mkdir(parents=True, exist_ok=True)
            rd2.mkdir(parents=True, exist_ok=True)
            for arm, ev in evs2.items():
                p = (rd2 if e3c.ref_kind(arm) != "new" else ed2) / f"eval_{arm}.json"
                p.write_text(json.dumps(ev), encoding="utf-8")
            e3c.evals_dir = lambda budget: ed2
            e3c.ref_eval_path = lambda budget, arm: (
                (rd2 if e3c.ref_kind(arm) != "new" else ed2) / f"eval_{arm}.json")
            res2 = e3c.summarize_cmd(SimpleNamespace(budget="mid", arms=None))
            self.assertEqual(res2["verdict"]["reading"],
                             "SECONDARY_ARM_CLEARS_BOTH_NEEDS_REPLICATION")
        finally:
            e3c.evals_dir, e3c.ref_eval_path, e3c.results_paths, e3c.check_refs = old
            e3c._load_ref_train = old_train
            e3c._load_train = old_train_new
            shutil.rmtree(tmp, ignore_errors=True)

    def test_snapshot_mid_isolation(self):
        tmp = Path(tempfile.mkdtemp())
        old = e3c.MID_DIR
        try:
            e3c.MID_DIR = tmp / "snap"
            man = e3c.snapshot_mid_cmd(SimpleNamespace(force=False))
            self.assertTrue((tmp / "snap" / "snapshot_manifest.json").exists())
            self.assertTrue((tmp / "snap" / man["code_snapshot"]).exists())
            self.assertEqual(man["module_sha256"], e3c._sha_or_none(Path(e3c.__file__)))
            self.assertIn("EXPLORATORY_MID_NOT_PREREGISTERED", man["label"])
            self.assertEqual(man["arms_trained"], list(e3c.NEW_ARMS))
            self.assertEqual(man["arms_reference_read_only"],
                             list(e3c.E3_REFS + e3c.E3B_REFS))
            chk = e3c.check_mid_snapshot()
            self.assertEqual(chk["card_e3c"], e3c.CARD)
            p = tmp / "snap" / "snapshot_manifest.json"
            m2_ = json.loads(p.read_text(encoding="utf-8"))
            m2_["module_sha256"] = "0" * 64
            p.write_text(json.dumps(m2_), encoding="utf-8")
            with self.assertRaises(RuntimeError):
                e3c.check_mid_snapshot()
        finally:
            e3c.MID_DIR = old
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
