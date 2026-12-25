"""CPU unit tests for E3d capture-signal ablation (card t_383c9c26)."""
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
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import plastic_8k as p8  # noqa: E402
import plastic_8k_2l_e3 as e3  # noqa: E402
import plastic_8k_2l_e3b as e3b  # noqa: E402
import plastic_8k_2l_e3c as e3c  # noqa: E402
import plastic_8k_2l_e3d as e3d  # noqa: E402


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
    def test_layout_identical_to_e3c(self):
        self.assertTrue(e3._assert_layout())
        self.assertEqual(e3d.EP_LEN, 512)
        self.assertEqual(e3d.EP_CHUNKS, 2)
        self.assertEqual(e3d.TOKENS_PER_STEP, 4096)
        self.assertEqual(e3d.LOSS_LOCAL, [1, 4, 7, 10, 13, 16, 19, 22])
        self.assertAlmostEqual(e3d.CHANCE_TOP1, 0.125)
        self.assertEqual(e3d.HOLM_M, 2)
        self.assertEqual(e3d.HOLM_M_SPEC, 2)
        self.assertEqual(e3d.NI_MARGIN_PP, -2.0)
        ts = e3d.taskbed_spec()
        self.assertTrue(ts["identical_to_e3"])
        self.assertTrue(ts["identical_to_e3c"])
        for k in ("ep_len", "ep_chunks", "ctx", "episodes_per_step", "tokens_per_step",
                  "n_pairs", "pair_len", "q_per_ep", "q_len", "key_symbols", "value_symbols",
                  "write_mark_pos", "write_start", "write_end", "cue_start", "cue_end",
                  "filler_gap_tokens", "gap_distance", "loss_global", "loss_local",
                  "dev_episodes", "train_seed", "dev_seed", "chance_top1",
                  "supervised_tokens_per_step", "cue_train_probs", "cue_modes"):
            self.assertEqual(ts[k], e3.taskbed_spec()[k], k)

    def test_signal_calibration_constants_frozen(self):
        cal = e3d.calibration_spec()
        self.assertEqual(cal["tau_pe"], -0.02126455307006836)
        self.assertEqual(cal["tau_utility"], -0.0026026107370853424)
        self.assertEqual(cal["pe_cal_fraction"], 0.5)
        self.assertEqual(cal["utility_cal_fraction"], 0.5)
        self.assertEqual(cal["random_k_per_episode"], 4)
        self.assertEqual(cal["random_density"], 0.5)
        self.assertEqual(e3d.RANDOM_K_PER_EPISODE, 4)
        self.assertEqual(e3d.WRITE_KEY_POSITIONS, [1, 3, 5, 7, 9, 11, 13, 15])
        self.assertEqual(e3d.WRITE_POSITIONS, [2, 4, 6, 8, 10, 12, 14, 16])
        cs = e3d.capture_spec()
        self.assertEqual(cs["window"], 256.0)
        self.assertEqual(cs["tau_slow"], 4096.0)
        self.assertEqual(cs["tau_e"], 4.0)
        self.assertFalse(cs["inner_replay_used"])
        self.assertIn("pe", cs["capture_signals"])
        self.assertIn("utility", cs["capture_signals"])
        self.assertIn("random", cs["capture_signals"])

    def test_budgets_labels_and_lr(self):
        bf, bm = e3d.budget_spec("fast"), e3d.budget_spec("mid")
        self.assertEqual(bf["steps"], 300)
        self.assertEqual(bf["tokens_total"], 1228800)
        self.assertTrue(bf["pre_registered"])
        self.assertIn("FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE", bf["evidence_label"])
        self.assertEqual(bm["steps"], 4883)
        self.assertEqual(bm["tokens_total"], 20000768)
        self.assertFalse(bm["pre_registered"])
        self.assertIn("EXPLORATORY_MID_NOT_PREREGISTERED", bm["evidence_label"])
        self.assertEqual(e3d.lr_at_step(0, 300, 30), p8.LR / 30.0)
        self.assertAlmostEqual(e3d.lr_at_step(30, 300, 30), p8.LR, places=7)
        self.assertAlmostEqual(e3d.lr_at_step(300, 300, 30), p8.LR_MIN, places=7)

    def test_efficiency_numbers(self):
        eff = e3d.efficiency_spec()
        self.assertEqual(eff["engram_added_params"], 280106)
        self.assertEqual(eff["new_params_vs_e3"], 0)
        self.assertEqual(eff["new_params_vs_e3c"], 0)
        self.assertEqual(eff["dense_parent_added_params"], 787984)
        self.assertEqual(eff["engram_base_flops_per_token"], 32000)
        self.assertEqual(eff["signal_flops_per_token"],
                         {"e3d-capture-pe": 98328, "e3d-capture-utility": 48,
                          "e3d-capture-random": 0})
        self.assertEqual(eff["engram_flops_per_token_amortized_by_arm"],
                         {"e3d-capture-pe": 130328, "e3d-capture-utility": 32048,
                          "e3d-capture-random": 32000})
        self.assertEqual(eff["engram_flops_breakdown_per_token"]["capture_cascade"], 440.0)
        self.assertEqual(eff["engram_total_flops_per_token_by_arm"]["e3d-capture-pe"], 13894424)
        self.assertEqual(eff["engram_total_flops_per_token_by_arm"]["e3d-capture-utility"], 13796144)
        self.assertEqual(eff["engram_total_flops_per_token_by_arm"]["e3d-capture-random"], 13796096)
        self.assertEqual(eff["engram_cascade_state_floats_per_episode"], 2048)
        self.assertEqual(eff["engram_total_slow_state_floats_per_episode"], 3072)
        self.assertEqual(eff["e3d_transient_write_snapshot_floats_per_episode"], 8224)
        fl = e3d.flops_per_token("e3d-capture-pe")
        self.assertEqual(fl["total"], 13764096 + 32000 + 98328)
        self.assertEqual(fl["signal_flops"], 98328)
        for arm in e3d.E3_REFS:
            self.assertEqual(e3d.analytic_param_breakdown(arm)["total"],
                             e3.analytic_param_breakdown(arm)["total"])
        for arm in e3d.E3B_REFS:
            self.assertEqual(e3d.analytic_param_breakdown(arm)["total"],
                             e3b.analytic_param_breakdown(arm)["total"])
        for arm in e3d.E3C_REFS:
            self.assertEqual(e3d.analytic_param_breakdown(arm)["total"],
                             e3c.analytic_param_breakdown(arm)["total"])
            self.assertEqual(e3d.flops_per_token(arm)["total"],
                             e3c.flops_per_token(arm)["total"])

    def test_config_mirror_matches_module(self):
        cfg = json.loads(e3d.CONFIG_MIRROR.read_text(encoding="utf-8"))
        self.assertEqual(cfg["card"], e3d.CARD)
        self.assertEqual(cfg["schema"], "plastic_8k_2l_e3d_config_v1")
        self.assertEqual(cfg["protocol"], e3d.PROTOCOL)
        self.assertEqual(cfg["module"], "plastic_8k_2l_e3d.py")
        self.assertEqual(len(cfg["arms"]), len(e3d.ARMS))
        for arm in e3d.ARMS:
            self.assertEqual(cfg["arms"][arm]["params"],
                             e3d.analytic_param_breakdown(arm)["total"], arm)
            self.assertEqual(cfg["arms"][arm]["layout"], e3d.arm_layout(arm)["layout"], arm)
        for arm in e3d.NEW_ARMS:
            self.assertEqual(cfg["arms"][arm]["status"], "NEW_E3D_ARM")
            self.assertEqual(cfg["arms"][arm]["added"], 280106)
            self.assertEqual(cfg["arms"][arm]["added_params_vs_e3"], 0)
            self.assertEqual(cfg["arms"][arm]["added_params_vs_e3c"], 0)
            v = e3d.ARM_ENGRAM[arm]
            cv = cfg["variants"][arm]
            self.assertEqual(cv["capture_mode"], v["capture_mode"], arm)
            self.assertEqual(cv["variant"], v["variant"], arm)
            self.assertEqual(cv["role"], e3d.VARIANT_CARDS[v["variant"]]["role"])
            self.assertFalse(cv["replay_used"])
            self.assertEqual(cv["slow_term_gradient_reaches"], [])
        for arm in e3d.E3_REFS:
            self.assertEqual(cfg["arms"][arm]["status"], "REUSED_E3_REF_READ_ONLY")
        for arm in e3d.E3B_REFS:
            self.assertEqual(cfg["arms"][arm]["status"], "REUSED_E3B_REF_READ_ONLY")
        for arm in e3d.E3C_REFS:
            self.assertEqual(cfg["arms"][arm]["status"], "REUSED_E3C_REF_READ_ONLY")
        self.assertEqual(cfg["budgets"]["fast"]["steps"], 300)
        self.assertEqual(cfg["budgets"]["mid"]["steps"], 4883)
        self.assertEqual(cfg["budgets"]["mid"]["tokens_total"], 20000768)
        self.assertEqual(cfg["primary_endpoint"]["holm_m"], e3d.HOLM_M)
        self.assertEqual(cfg["primary_endpoint"]["primary_arm"], e3d.PRIMARY)
        self.assertEqual(cfg["primary_endpoint"]["non_inferiority_margin_pp"], -2.0)
        got = [list(x) for x in cfg["primary_endpoint"]["comparisons"]]
        want = [[a, b, c] for a, b, c, _ in e3d.PRIMARY_COMPARISONS]
        self.assertEqual(got, want)
        self.assertEqual(got[0][1], e3d.REF_BOUNDARY)
        self.assertEqual(got[1][1], e3d.REF_MATCHED)
        self.assertEqual(cfg["audit"]["e3_parent_sha256"], e3d.E3_EXPECTED_SHA256)
        self.assertEqual(cfg["audit"]["e3b_parent_sha256"], e3d.E3B_EXPECTED_SHA256)
        self.assertEqual(cfg["audit"]["e3c_parent_sha256"], e3d.E3C_EXPECTED_SHA256)
        for k, v in e3d.E3C_REF_EVAL_SHA256.items():
            self.assertEqual(cfg["audit"]["e3c_ref_eval_sha256"][k], v)
            self.assertEqual(len(v), 64)
        self.assertEqual(cfg["calibration"]["tau_pe"], e3d.TAU_PE)
        self.assertEqual(cfg["calibration"]["tau_utility"], e3d.TAU_UTIL)
        self.assertEqual([list(x) for x in cfg["signal_specificity_endpoint"]["comparisons"]],
                         [[a, b, c] for a, b, c, _ in e3d.SIGNAL_SPEC_COMPARISONS])

    def test_refs_check_ok(self):
        out = e3d.check_refs()
        self.assertTrue(out["ok"], out["problems"])
        self.assertEqual(len(out["ref_evals"]), 20)
        for k, rec in out["ref_evals"].items():
            self.assertTrue(rec["match"], k)
        for key in ("e3_parent_hashes", "e3b_parent_hashes", "e3c_parent_hashes"):
            for rel, rec in out[key].items():
                self.assertTrue(rec["match"], rel)

    def test_frozen_ruler_meta_unchanged(self):
        meta = json.loads(p8.DEV_META.read_text(encoding="utf-8"))
        self.assertTrue(meta["tasks_sha256"].startswith("013f9f75d411f01f"))

    def test_parent_hashes_unchanged(self):
        for rel, want in e3d.E3C_EXPECTED_SHA256.items():
            self.assertEqual(e3d._sha_or_none(ROOT / rel), want, rel)
        for rel, want in e3d.E3_EXPECTED_SHA256.items():
            self.assertEqual(e3d._sha_or_none(ROOT / rel), want, rel)
        for rel, want in e3d.E3B_EXPECTED_SHA256.items():
            self.assertEqual(e3d._sha_or_none(ROOT / rel), want, rel)


class TestArmsAndModels(unittest.TestCase):
    def test_arm_specs_and_params(self):
        self.assertEqual(tuple(e3d.NEW_ARMS),
                         ("e3d-capture-pe", "e3d-capture-utility", "e3d-capture-random"))
        self.assertEqual(tuple(e3d.E3C_REFS),
                         ("e3c-capture-slow", "e3c-capture-learned", "e3c-capture-off"))
        self.assertEqual(tuple(e3d.ARMS),
                         e3d.E3_REFS + e3d.E3B_REFS + e3d.E3C_REFS + e3d.NEW_ARMS)
        for arm in e3d.NEW_ARMS:
            b = e3d.analytic_param_breakdown(arm)
            self.assertEqual(b["total"], 7066922)
            self.assertEqual(b["engram"], 280106)
            self.assertEqual(b["layout"], "engram")
        m, cfg = e3d.build_model("e3d-capture-pe", seed=e3d.SEED)
        self.assertEqual(m.num_params(), 7066922)
        self.assertEqual(m.n_added_params(), 280106)
        self.assertEqual(cfg["engram"]["variant"], "capture_pe")
        with self.assertRaises(ValueError):
            e3d.build_model("e3-engram-replay", seed=e3d.SEED)
        with self.assertRaises(ValueError):
            e3d.build_model("e3c-capture-slow", seed=e3d.SEED)
        with self.assertRaises(ValueError):
            e3d.cfg_for_arm("2l-p0")
        del m

    def test_init_bitwise_equal_to_e3_engram_arms(self):
        ref, _ = e3.build_model("e3-engram-replay", seed=e3d.SEED)
        sref = ref.state_dict()
        for arm in e3d.NEW_ARMS:
            m, _ = e3d.build_model(arm, seed=e3d.SEED)
            sm = m.state_dict()
            self.assertEqual(set(sm.keys()), set(sref.keys()))
            for k in sref:
                self.assertTrue(torch.equal(sref[k], sm[k]), f"{arm} init differs at {k}")
            del m
        del ref

    def _episode_out(self, arm, ep, **kw):
        m, _ = e3d.build_model(arm, tiny=True, seed=e3d.SEED)
        m.eval()
        xs = torch.from_numpy(ep["x"]).long().unsqueeze(0)
        with torch.no_grad():
            l0, _h0, st0, ls0 = m.forward_chunk(xs[:, :e3.CTX], state=None, **kw)
            l1, _h1, st1, ls1 = m.forward_chunk(xs[:, e3.CTX:], state=st0, **kw)
        return m, (l0, l1, st0["engram"], st1["engram"], ls0["engram"], ls1["engram"])

    def test_capture_counts_and_bank_invariance_in_episode(self):
        ep = e3.make_episode("dev", 0, "true")
        outs = {}
        for arm in e3d.NEW_ARMS:
            m, o = self._episode_out(arm, ep)
            outs[arm] = o
            _l0, _l1, s0, s1, e0, e1 = o
            self.assertEqual(e0["n_writes"], 8)
            self.assertEqual(int(e0["write_events"]), 8)
            self.assertGreaterEqual(int(e0["cap_events"]), 1)
            self.assertEqual(int(s0["n_captures"]), int(e0["cap_events"]))
            self.assertGreater(float(s0["w2"].norm()), 0.0)
            for k in ("keys", "vals", "occ", "util"):
                self.assertTrue(torch.equal(s0[k], s1[k]), f"{arm} bank {k} changed in read chunk")
            self.assertGreater(float(s0["w2"].norm()), 0.0)
            if arm == "e3d-capture-random":
                self.assertEqual(int(e0["cap_events"]), e3d.RANDOM_K_PER_EPISODE)
            self.assertIn("write_key_pair_cos", e0)
            self.assertIn("cap_signal", e0)
            del m
        for a in e3d.NEW_ARMS:
            for b in e3d.NEW_ARMS:
                for k in ("keys", "vals", "occ", "util"):
                    self.assertTrue(torch.equal(outs[a][3][k], outs[b][3][k]), f"{a}/{b}/{k}")

    def test_bank_equal_to_e3c_capture_off(self):
        ep = e3.make_episode("dev", 2, "true")
        xs = torch.from_numpy(ep["x"]).long().unsqueeze(0)
        p8.seed_all(e3d.SEED)
        m_off, _ = e3c.build_model("e3c-capture-off", tiny=True, seed=e3d.SEED)
        m_off.eval()
        with torch.no_grad():
            _l, _h, so0, _ = m_off.forward_chunk(xs[:, :e3.CTX], state=None)
            _l, _h, so1, _ = m_off.forward_chunk(xs[:, e3.CTX:], state=so0)
        for arm in e3d.NEW_ARMS:
            m, o = self._episode_out(arm, ep)
            for k in ("keys", "vals", "occ", "util"):
                self.assertTrue(torch.equal(o[3][k], so1["engram"][k]), f"{arm}/{k}")
            del m
        del m_off

    def test_no_write_no_capture(self):
        ep = e3.make_no_write_episode(e3.make_episode("dev", 2, "true"))
        for arm in e3d.NEW_ARMS:
            m, o = self._episode_out(arm, ep)
            _l0, _l1, s0, s1, e0, e1 = o
            self.assertEqual(int(e0["n_writes"]), 0)
            self.assertEqual(int(s1["n_captures"]), 0)
            self.assertEqual(float(s1["w2"].norm()), 0.0)
            del m

    def test_random_mask_deterministic_and_exact_k(self):
        ep0 = e3.make_episode("dev", 0, "true")
        ep1 = e3.make_episode("dev", 1, "true")
        ids = torch.from_numpy(np.stack([ep0["x"], ep1["x"]])).long()
        a = e3d.random_capture_mask(ids)
        b = e3d.random_capture_mask(ids)
        self.assertTrue(torch.equal(a, b))
        self.assertEqual(list(a.shape), [2, e3d.N_PAIRS])
        self.assertEqual([int(v) for v in a.sum(1)], [e3d.RANDOM_K_PER_EPISODE] * 2)
        c = e3d.random_capture_mask(ids[1:2])
        self.assertTrue(torch.equal(c[0], a[1]))

    def test_replay_equivalence_to_e3c_capture_learned(self):
        out = e3d.replay_equivalence_audit()
        self.assertTrue(out["all_pass"], json.dumps(out))
        for k, v in out.items():
            if isinstance(v, dict):
                self.assertTrue(v["bank_bitwise_equal"], k)
                self.assertEqual(v["w2_max_abs_diff"], 0.0, k)

    def test_pe_signal_definition_matches_estats(self):
        ep = e3.make_episode("dev", 0, "true")
        xs = torch.from_numpy(ep["x"]).long().unsqueeze(0)
        p8.seed_all(e3d.SEED)
        m, _ = e3d.build_model("e3d-capture-pe", tiny=True, seed=e3d.SEED)
        m.eval()
        with torch.no_grad():
            _l, _h, st0, ls0 = m.forward_chunk(xs[:, :e3.CTX], state=None)
            tp = torch.tensor(e3d.WRITE_KEY_POSITIONS, dtype=torch.long)
            x = m.drop(m.tok_emb(xs[:, :e3.CTX]) + m.pos_emb(torch.arange(e3d.CTX))[None, :, :])
            for blk in m.blocks:
                x = blk(x)
            x_pre = x.float()
            with torch.autocast(device_type="cpu", enabled=False):
                lp = m.head(m.ln_f(x_pre[:, tp, :])).float()
                logp = F.log_softmax(lp, dim=-1)
                gold = xs[:, [t + 1 for t in e3d.WRITE_KEY_POSITIONS]]
                pe_raw = -logp.gather(-1, gold.unsqueeze(-1)).squeeze(-1)
                val_nll = -logp[:, :, torch.tensor(e3d.VALUE_IDS)]
                pe_rel = pe_raw - val_nll.mean(-1)
        est = ls0["engram"]
        self.assertAlmostEqual(float(est["sig_pe_raw_all"]), float(pe_raw.mean()), places=4)
        self.assertAlmostEqual(float(est["sig_pe_rel_all"]), float(pe_rel.mean()), places=4)
        n_expect = int((pe_rel >= e3d.TAU_PE).sum().item())
        self.assertEqual(int(est["cap_events"]), n_expect)
        if n_expect > 0:
            self.assertAlmostEqual(float(est["cap_pe_rel"]), float(pe_rel[pe_rel >= e3d.TAU_PE].mean()),
                                   places=5)
        self.assertIsNotNone(est["cap_pe_raw"])
        del m

    def test_utility_signal_definition_matches_estats(self):
        ep = e3.make_episode("dev", 1, "true")
        xs = torch.from_numpy(ep["x"]).long().unsqueeze(0)
        p8.seed_all(e3d.SEED)
        m, _ = e3d.build_model("e3d-capture-utility", tiny=True, seed=e3d.SEED)
        m.eval()
        with torch.no_grad():
            _l, _h, st0, ls0 = m.forward_chunk(xs[:, :e3.CTX], state=None)
            eng = m.engram
            u = torch.stack([(eng.encode_key(xs[:, t]) @ eng.slow_w1.detach()).norm(dim=-1)
                             for t in e3d.WRITE_KEY_POSITIONS], dim=1)
            u_rel = u - u.mean(-1, keepdim=True)
        est = ls0["engram"]
        self.assertAlmostEqual(float(est["sig_util_rel_all"]), float(u_rel.mean()), places=5)
        n_expect = int((u_rel >= e3d.TAU_UTIL).sum().item())
        self.assertEqual(int(est["cap_events"]), n_expect)
        self.assertEqual(int(st0["engram"]["n_captures"]), n_expect)
        del m

    def test_signal_audit_and_capture_audits_all_arms(self):
        for arm in e3d.NEW_ARMS:
            rec = e3d.capture_bank_invariance(arm)
            self.assertTrue(rec["pass"], f"{arm}: {json.dumps(rec)}")
            self.assertTrue(rec["bank_untouched"], arm)
            self.assertTrue(rec["bank_bitwise_equal_to_e3c_capture_off"], arm)
            self.assertFalse(rec["w2_requires_grad"], arm)
            self.assertFalse(rec["tag_requires_grad"], arm)
            sr = e3d.slow_readout_detach_audit(arm)
            self.assertTrue(sr["pass"], f"{arm}: {sr}")
            self.assertFalse(sr["r_slow_requires_grad"], arm)
        sig = e3d.signal_audit()
        self.assertTrue(sig["pass"], json.dumps(sig))
        self.assertTrue(sig["random_exact_k"])

    def test_calibration_reproduces_thresholds(self):
        p8.seed_all(e3d.SEED)
        model, _ = e3d.build_model(e3d.PRIMARY, seed=e3d.SEED)
        cal = e3d.compute_calibration(model, n_episodes=8, batch=8, device="cpu")
        # a small prefix is noisy, but the full calibration mean PE at init is ~9 nats and the
        # frozen thresholds are medians (checked exactly by the audit/calibrate command)
        self.assertGreater(cal["pe_raw"]["mean"], 7.0)
        self.assertEqual(cal["n_write_events"], 64)
        self.assertLess(cal["utility"]["mean"], 0.2)
        del model


class TestGradientPaths(unittest.TestCase):
    def test_gradient_path_audit_all_arms(self):
        for arm in e3d.NEW_ARMS:
            gp = e3d.gradient_path_audit(arm)
            self.assertTrue(gp["pass"], f"{arm}: {gp['slow_term_engram_nonzero']} "
                                        f"coupled={gp['slow_term_coupled_tensors']}")
            self.assertEqual(gp["slow_term_engram_nonzero"], [], arm)
            self.assertEqual(gp["slow_term_coupled_tensors"], [], arm)
            self.assertTrue(gp["logits_identical_out_detach"], arm)
            for k in e3d.FAST_GRAD_NONZERO_ENGRAM:
                self.assertIn(k, gp["fast_term_engram_nonzero"], f"{arm} {k}")
            self.assertEqual(gp["fast_term_grad_abs_sum"].get("engram.slow_scale", 0.0), 0.0, arm)

    def test_training_step_all_arms(self):
        x_np, gold_np, _eps = e3.build_train_batch(0)
        for arm in e3d.NEW_ARMS:
            model, _cfg = e3d.build_model(arm, tiny=True, seed=e3d.SEED)
            model.train()
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
            opt.zero_grad(set_to_none=True)
            loss, info = e3d.e3d_step_loss(model, x_np[:2], gold_np[:2], torch.device("cpu"))
            self.assertTrue(np.isfinite(float(info["ce_task"])))
            self.assertTrue(np.isfinite(float(loss.detach())))
            self.assertIn("engram.cap_events", info["stats"])
            self.assertIn("engram.write_events", info["stats"])
            loss.backward()
            named = dict(model.named_parameters())
            for k in ("engram.w_k.weight", "engram.w_v.weight", "engram.w_out.weight",
                      "engram.gate_mlp.2.weight"):
                self.assertIsNotNone(named[k].grad, k)
                self.assertGreater(float(named[k].grad.abs().sum()), 0.0, f"{arm} {k}")
            ss = named["engram.slow_scale"].grad
            self.assertTrue(ss is None or float(ss.abs().sum()) == 0.0, arm)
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

    def test_pe_learns_without_replay_gradient(self):
        x_np, gold_np, _eps = e3.build_train_batch(0)
        model, _cfg = e3d.build_model("e3d-capture-pe", tiny=True, seed=e3d.SEED)
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        losses = []
        for _ in range(8):
            opt.zero_grad(set_to_none=True)
            loss, info = e3d.e3d_step_loss(model, x_np[:2], gold_np[:2], torch.device("cpu"))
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
        model, _ = e3d.build_model("e3d-capture-pe", tiny=True, seed=e3d.SEED)
        dev = torch.device("cpu")
        for cond in ("true", "no_write", "shuffled_memory"):
            out = e3._run_condition(model, dev, cond, plug=None, batch=4,
                                    use_amp=False, n_episodes=8)
            self.assertEqual(out["n_queries"], 8 * e3.Q_PER_EP)
            st = out["engram_stats_eval"]
            self.assertIn("engram.n_captures", st)
            if cond != "no_write":
                self.assertIn("engram.cap_events", st)
                self.assertIn("engram.write_events", st)
            if cond == "true":
                self.assertIn("wrong_value_control", out)
                self.assertGreater(st["engram.sig_pe_rel_all"], -5.0)
            if cond == "no_write":
                self.assertEqual(st.get("engram.cap_events", 0.0), 0.0)
        out = e3._run_condition(model, dev, "true", plug="fast_off", batch=4,
                                use_amp=False, n_episodes=8)
        self.assertGreater(out["engram_stats_eval"]["engram.slow_r_norm"], 0.0)
        del model

    def _make_fake_evs(self, pt, pe_true, pe_slow, util_slow=None, rand_slow=None,
                       off_slow=None):
        base = pt.base
        p_ref_true = pt.add(base, 374)
        p_ref_slow = pt.add(base, 90)
        common = {c: base for c in ("shuffled_memory", "no_write", "mask_key", "noisy_key",
                                    "random_write", "gateoff", "wrong_value")}
        all_true = np.ones(512, dtype=bool)
        util_slow = pe_slow if util_slow is None else util_slow
        rand_slow = base if rand_slow is None else rand_slow
        evs = {
            "2l-p0": _fake_eval({**common, "true": base}),
            "2l-p1": _fake_eval({**common, "true": base}),
            "e3-engram-replay": _fake_eval({**common, "true": p_ref_true, "slow_only": p_ref_slow,
                                            "fast_only": p_ref_true, "slow_only_matched": p_ref_slow}),
            "e3-engram-matched": _fake_eval({**common, "true": all_true, "slow_only": base,
                                             "fast_only": all_true, "slow_only_matched": base}),
            "e3b-replay-detach": _fake_eval({**common, "true": all_true, "slow_only": base,
                                             "fast_only": all_true, "slow_only_matched": all_true}),
            "e3b-replay-frozen-fast": _fake_eval({**common, "true": all_true, "slow_only": base,
                                                  "fast_only": all_true, "slow_only_matched": all_true}),
            "e3b-replay-signal": _fake_eval({**common, "true": all_true, "slow_only": base,
                                             "fast_only": all_true, "slow_only_matched": base}),
            "e3c-capture-slow": _fake_eval({**common, "true": all_true, "slow_only": pt.add(base, 430),
                                            "fast_only": all_true, "slow_only_matched": pt.add(base, 430)}),
            "e3c-capture-learned": _fake_eval({**common, "true": all_true,
                                               "slow_only": pt.add(base, 430),
                                               "fast_only": all_true,
                                               "slow_only_matched": pt.add(base, 430)}),
            "e3c-capture-off": _fake_eval({**common, "true": all_true,
                                           "slow_only": base if off_slow is None else off_slow,
                                           "fast_only": all_true, "slow_only_matched": base}),
            "e3d-capture-pe": _fake_eval({**common, "true": pe_true, "slow_only": pe_slow,
                                          "fast_only": all_true, "slow_only_matched": pe_slow}),
            "e3d-capture-utility": _fake_eval({**common, "true": pe_true, "slow_only": util_slow,
                                               "fast_only": all_true, "slow_only_matched": util_slow}),
            "e3d-capture-random": _fake_eval({**common, "true": pe_true, "slow_only": rand_slow,
                                              "fast_only": all_true, "slow_only_matched": rand_slow}),
        }
        return evs

    def test_family_reading_specificity_and_falsification(self):
        pt = _Pat(0)
        base = pt.base
        all_true = np.ones(512, dtype=bool)
        slow_good = pt.add(base, 430)     # ~84%
        slow_floor = pt.add(base, 43)     # ~21% (<25%)
        # PE slow_only ~50% (density 0.5) ; utility ~50% ; random at chance
        slow_half = pt.add(base, 190)     # ~50%
        evs = self._make_fake_evs(pt, all_true, slow_half, util_slow=slow_half, rand_slow=base)
        prim = e3d.primary_family(evs, e3d.PRIMARY)
        self.assertEqual(len(prim), 2)
        ea = prim[f"{e3d.PRIMARY}_vs_{e3d.REF_BOUNDARY}__true"]
        eb = prim[f"{e3d.PRIMARY}_vs_{e3d.REF_MATCHED}__slow_only"]
        self.assertEqual(ea["kind"], "non_inferiority")
        self.assertEqual(ea["holm_m"], 2)
        self.assertTrue(ea["cleared_non_inferior"])
        self.assertEqual(ea["margin_pp"], -2.0)
        self.assertTrue(eb["informative_gain"])
        self.assertGreater(eb["a_acc"], 0.25)
        spec = e3d.signal_specificity_family(evs)
        self.assertEqual(len(spec), 2)
        sa = spec[f"{e3d.PRIMARY}_vs_e3d-capture-random__slow_only"]
        sb = spec["e3d-capture-utility_vs_e3d-capture-random__slow_only"]
        self.assertTrue(sa["cleared_gain"])
        self.assertTrue(sa["informative_gain"])
        self.assertTrue(sb["cleared_gain"])
        g = e3d.learnability_gate(evs, {a: {"history": [{"ce_task": 0.5}, {"ce_task": 0.4}]}
                                        for a in e3d.NEW_ARMS})
        self.assertTrue(g["any_learnable"])
        self.assertTrue(g["crit_iv_plain_ref_at_floor"])
        rets = e3d.retention_guard(evs, e3d.PRIMARY)
        self.assertTrue(rets["healthy"])
        self.assertTrue(e3d.control_ablation_check(evs)["e3c-capture-off"]["ok"])
        self.assertEqual(e3d.arm_reading(prim, True, True, e3d.PRIMARY, "PE_"),
                         "PE_CAPTURE_SEPARATION_SUPPORTED")
        self.assertEqual(e3d.arm_reading(prim, False, True, e3d.PRIMARY, "PE_"),
                         "TASK_NOT_LEARNED_AT_MID")
        self.assertEqual(e3d.classify_fast_reading(False), "TASK_NOT_LEARNED_AT_FAST")
        self.assertEqual(e3d.classify_fast_reading(True), "LEARNABLE_RUN_MID")
        # E-B at floor: formally cleared, below 25%
        evs_f = self._make_fake_evs(pt, all_true, slow_floor, util_slow=slow_floor,
                                    rand_slow=base)
        prim_f = e3d.primary_family(evs_f, e3d.PRIMARY)
        eb_f = prim_f[f"{e3d.PRIMARY}_vs_{e3d.REF_MATCHED}__slow_only"]
        self.assertTrue(eb_f["cleared_gain"])
        self.assertFalse(eb_f["informative_gain"])
        self.assertEqual(e3d.arm_reading(prim_f, True, True, e3d.PRIMARY, "PE_"),
                         "PE_CAPTURE_CONSOLIDATION_AT_FLOOR")
        # E-B lost
        evs_l = self._make_fake_evs(pt, all_true, base, util_slow=base, rand_slow=base)
        prim_l = e3d.primary_family(evs_l, e3d.PRIMARY)
        self.assertEqual(e3d.arm_reading(prim_l, True, True, e3d.PRIMARY, "PE_"),
                         "PE_CAPTURE_CONSOLIDATION_LOST")
        # E-A harm: PE true 95% vs boundary 100% -> FAST_DELIVERY_LOST
        harm_true = pt.drop(all_true, 205)
        evs_h = self._make_fake_evs(pt, harm_true, slow_half, rand_slow=base)
        prim_h = e3d.primary_family(evs_h, e3d.PRIMARY)
        self.assertFalse(prim_h[f"{e3d.PRIMARY}_vs_{e3d.REF_BOUNDARY}__true"]["cleared_non_inferior"])
        self.assertEqual(e3d.arm_reading(prim_h, True, True, e3d.PRIMARY, "PE_"),
                         "FAST_DELIVERY_LOST")

    def test_summarize_cmd_reading_and_falsification(self):
        pt = _Pat(3)
        base = pt.base
        all_true = np.ones(512, dtype=bool)
        slow_half = pt.add(base, 190)      # ~50%
        # case 1: PE beats random (random at chance) -> signal-specific
        evs = self._make_fake_evs(pt, all_true, slow_half, util_slow=slow_half, rand_slow=base)
        tmp = Path(tempfile.mkdtemp())
        old = (e3d.evals_dir, e3d.ref_eval_path, e3d.results_paths, e3d.check_refs)
        old_train, old_train_new = e3d._load_ref_train, e3d._load_train
        try:
            ed = tmp / "evals"
            rd = tmp / "refevals"
            ed.mkdir(parents=True, exist_ok=True)
            rd.mkdir(parents=True, exist_ok=True)
            for arm, ev in evs.items():
                p = (rd if e3d.ref_kind(arm) != "new" else ed) / f"eval_{arm}.json"
                p.write_text(json.dumps(ev), encoding="utf-8")
            e3d.evals_dir = lambda budget: ed
            e3d.ref_eval_path = lambda budget, arm: (
                (rd if e3d.ref_kind(arm) != "new" else ed) / f"eval_{arm}.json")
            e3d.results_paths = lambda budget: (tmp / f"res_{budget}.json",
                                                tmp / f"res_{budget}.md")
            e3d.check_refs = lambda: {"ok": True, "ref_evals": {}, "e3_parent_hashes": {},
                                      "e3b_parent_hashes": {}, "e3c_parent_hashes": {},
                                      "problems": []}
            e3d._load_ref_train = lambda budget, arm: {"history": [{"ce_task": 0.5},
                                                                    {"ce_task": 0.4}]}
            e3d._load_train = lambda budget, arm: {
                "completed": True, "step": 4883, "target_steps": 4883, "tokens_seen": 20000768,
                "train_seconds": 100.0, "tok_per_s": 1.0, "peak_vram_mib": 300.0,
                "history": [{"ce_task": 0.5, "stats": {"engram.cap_events": 32.0,
                                                       "engram.write_events": 64.0}},
                            {"ce_task": 0.4, "stats": {"engram.cap_events": 32.0,
                                                       "engram.write_events": 64.0}}]}
            res = e3d.summarize_cmd(SimpleNamespace(budget="mid", arms=None))
            self.assertEqual(res["verdict"]["reading"], "PE_CAPTURE_SEPARATION_SUPPORTED")
            self.assertEqual(res["falsification"]["reading"], "ENDOGENOUS_SIGNAL_SPECIFIC")
            self.assertEqual(res["falsification"]["signal_specificity_reading"],
                             "BOTH_SIGNALS_SPECIFIC")
            self.assertEqual(res["primary_family"]["holm_m"], 2)
            self.assertEqual(res["signal_specificity_family"]["holm_m"], 2)
            self.assertEqual(len(res["arms"]), 13)
            self.assertTrue(res["retention_guard"][e3d.PRIMARY]["healthy"])
            self.assertTrue((tmp / "res_mid.json").exists())
            md = (tmp / "res_mid.md").read_text(encoding="utf-8")
            self.assertIn("PE_CAPTURE_SEPARATION_SUPPORTED", md)
            self.assertIn("e3d-capture-pe", md)
            self.assertIn("e3c-capture-slow", md)
            res_f = e3d.summarize_cmd(SimpleNamespace(budget="fast", arms=None))
            self.assertEqual(res_f["verdict"]["reading"], "LEARNABLE_RUN_MID")
            self.assertEqual(res_f["falsification"]["reading"], "NOT_READ_AT_FAST")
            # case 2: random matches PE (random slow_only same 50%) -> random-matches falsification
            evs2 = self._make_fake_evs(pt, all_true, slow_half, util_slow=slow_half,
                                       rand_slow=slow_half.copy())
            ed2 = tmp / "b" / "evals"
            rd2 = tmp / "b" / "refevals"
            ed2.mkdir(parents=True, exist_ok=True)
            rd2.mkdir(parents=True, exist_ok=True)
            for arm, ev in evs2.items():
                p = (rd2 if e3d.ref_kind(arm) != "new" else ed2) / f"eval_{arm}.json"
                p.write_text(json.dumps(ev), encoding="utf-8")
            e3d.evals_dir = lambda budget: ed2
            e3d.ref_eval_path = lambda budget, arm: (
                (rd2 if e3d.ref_kind(arm) != "new" else ed2) / f"eval_{arm}.json")
            res2 = e3d.summarize_cmd(SimpleNamespace(budget="mid", arms=None))
            self.assertEqual(res2["falsification"]["reading"],
                             "ENDOGENOUS_CLEARS_BUT_RANDOM_MATCHES")
            self.assertEqual(res2["falsification"]["signal_specificity_reading"],
                             "RANDOM_MATCHES_ENDOGENOUS")
        finally:
            e3d.evals_dir, e3d.ref_eval_path, e3d.results_paths, e3d.check_refs = old
            e3d._load_ref_train = old_train
            e3d._load_train = old_train_new
            shutil.rmtree(tmp, ignore_errors=True)

    def test_snapshot_mid_isolation(self):
        tmp = Path(tempfile.mkdtemp())
        old = e3d.MID_DIR
        try:
            e3d.MID_DIR = tmp / "snap"
            man = e3d.snapshot_mid_cmd(SimpleNamespace(force=False))
            self.assertTrue((tmp / "snap" / "snapshot_manifest.json").exists())
            self.assertTrue((tmp / "snap" / man["code_snapshot"]).exists())
            self.assertEqual(man["module_sha256"], e3d._sha_or_none(Path(e3d.__file__)))
            self.assertIn("EXPLORATORY_MID_NOT_PREREGISTERED", man["label"])
            self.assertEqual(man["arms_trained"], list(e3d.NEW_ARMS))
            self.assertEqual(man["arms_reference_read_only"],
                             list(e3d.E3_REFS + e3d.E3B_REFS + e3d.E3C_REFS))
            chk = e3d.check_mid_snapshot()
            self.assertEqual(chk["card_e3d"], e3d.CARD)
            p = tmp / "snap" / "snapshot_manifest.json"
            m2_ = json.loads(p.read_text(encoding="utf-8"))
            m2_["module_sha256"] = "0" * 64
            p.write_text(json.dumps(m2_), encoding="utf-8")
            with self.assertRaises(RuntimeError):
                e3d.check_mid_snapshot()
        finally:
            e3d.MID_DIR = old
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
