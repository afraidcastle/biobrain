"""CPU unit tests for E6 bidirectional consolidation + capture-on-replay + metaplasticity
(card t_b8deb988)."""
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
import plastic_8k_2l_e6 as e6  # noqa: E402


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
        self.assertEqual(e6.EP_LEN, 512)
        self.assertEqual(e6.EP_CHUNKS, 2)
        self.assertEqual(e6.TOKENS_PER_STEP, 4096)
        self.assertEqual(e6.LOSS_LOCAL, [1, 4, 7, 10, 13, 16, 19, 22])
        self.assertAlmostEqual(e6.CHANCE_TOP1, 0.125)
        self.assertEqual(e6.HOLM_M, 2)
        self.assertEqual(e6.HOLM_M_MECH, 3)
        self.assertEqual(e6.NI_MARGIN_PP, -2.0)
        ts = e6.taskbed_spec()
        self.assertTrue(ts["identical_to_e3"])
        self.assertTrue(ts["identical_to_e3c"])
        for k in ("ep_len", "ep_chunks", "ctx", "episodes_per_step", "tokens_per_step",
                  "n_pairs", "pair_len", "q_per_ep", "q_len", "key_symbols", "value_symbols",
                  "write_mark_pos", "write_start", "write_end", "cue_start", "cue_end",
                  "filler_gap_tokens", "gap_distance", "loss_global", "loss_local",
                  "dev_episodes", "train_seed", "dev_seed", "chance_top1",
                  "supervised_tokens_per_step", "cue_train_probs", "cue_modes"):
            self.assertEqual(ts[k], e3.taskbed_spec()[k], k)

    def test_mechanism_constants_frozen(self):
        m = e6.mechanism_spec()
        self.assertTrue(m["no_new_parameters"])
        self.assertTrue(m["all_mechanisms_forward_time_detached"])
        self.assertEqual(e6.BETA_FB, 0.5)
        self.assertEqual(e6.RHO_REPLAY, 0.90)
        self.assertEqual(e6.GATE_REPLAY, 0.25)
        self.assertEqual(e6.REPLAY_K_MAX, 8)
        self.assertEqual(e6.REPLAY_UTIL_FLOOR, 0.05)
        self.assertEqual(e6.THETA0, 0.25)
        self.assertEqual(e6.ALPHA_META, 0.5)
        self.assertEqual(e6.META_C_REF, 7)
        self.assertEqual(e6.META_RANDOM_TAG, 619)
        self.assertEqual(m["metaplastic"]["theta_range"], [0.25, 0.375])
        self.assertEqual(m["delayed"]["status"], "DEFERRED")
        self.assertEqual(e6.WRITE_KEY_POSITIONS, [1, 3, 5, 7, 9, 11, 13, 15])
        self.assertEqual(e6.WRITE_POSITIONS, [2, 4, 6, 8, 10, 12, 14, 16])
        cs = e6.capture_spec()
        self.assertEqual(cs["window"], 256.0)
        self.assertEqual(cs["tau_slow"], 4096.0)
        self.assertEqual(cs["tau_e"], 4.0)
        self.assertFalse(cs["inner_replay_used"])
        for k in ("boundary", "novelty", "novelty_meta", "replay", "off"):
            self.assertIn(k, cs["capture_signals"])
        self.assertEqual(e6.EXTRA_PLUG_FLAGS["replay_no_capture"], {"replay_capture": "off"})
        self.assertEqual(e6.EXTRA_PLUG_FLAGS["capture_no_replay"], {"replay": "off"})
        self.assertEqual(e6.EXTRA_PLUG_FLAGS["meta_random"], {"meta": "random"})
        self.assertEqual(e6.EXTRA_PLUG_FLAGS["fb_off"], {"fb": "off"})

    def test_budgets_labels_and_lr(self):
        bf, bm = e6.budget_spec("fast"), e6.budget_spec("mid")
        self.assertEqual(bf["steps"], 300)
        self.assertEqual(bf["tokens_total"], 1228800)
        self.assertTrue(bf["pre_registered"])
        self.assertIn("FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE", bf["evidence_label"])
        self.assertEqual(bm["steps"], 4883)
        self.assertEqual(bm["tokens_total"], 20000768)
        self.assertFalse(bm["pre_registered"])
        self.assertIn("EXPLORATORY_MID_NOT_PREREGISTERED", bm["evidence_label"])
        self.assertEqual(e6.lr_at_step(0, 300, 30), p8.LR / 30.0)
        self.assertAlmostEqual(e6.lr_at_step(30, 300, 30), p8.LR, places=7)
        self.assertAlmostEqual(e6.lr_at_step(300, 300, 30), p8.LR_MIN, places=7)

    def test_efficiency_numbers(self):
        eff = e6.efficiency_spec()
        self.assertEqual(eff["engram_added_params"], 280106)
        self.assertEqual(eff["new_params_vs_e3"], 0)
        self.assertEqual(eff["new_params_vs_e3c"], 0)
        self.assertEqual(eff["new_params_vs_e3d"], 0)
        self.assertEqual(eff["engram_total_params"], 7066922)
        self.assertEqual(eff["engram_new_persistent_state_floats"], 0)
        self.assertEqual(eff["dense_parent_added_params"], 787984)
        self.assertEqual(eff["mechanism_flops_per_token"],
                         {"e6-bidir": 2, "e6-bidir-off": 0, "e6-capture-on-replay": 464,
                          "e6-metaplastic": 32})
        self.assertEqual(eff["engram_base_flops_per_token_by_arm"],
                         {"e6-bidir": 31982, "e6-bidir-off": 31982,
                          "e6-capture-on-replay": 32024, "e6-metaplastic": 32024})
        self.assertEqual(eff["engram_flops_per_token_amortized_by_arm"],
                         {"e6-bidir": 31984, "e6-bidir-off": 31982,
                          "e6-capture-on-replay": 32488, "e6-metaplastic": 32056})
        self.assertEqual(eff["engram_total_flops_per_token_by_arm"],
                         {"e6-bidir": 13796080, "e6-bidir-off": 13796078,
                          "e6-capture-on-replay": 13796584, "e6-metaplastic": 13796152})
        self.assertEqual(eff["engram_cascade_state_floats_per_episode"], 2048)
        self.assertEqual(eff["engram_total_slow_state_floats_per_episode"], 3072)
        fl = e6.flops_per_token("e6-bidir")
        self.assertEqual(fl["total"], 13764096 + 31984)
        self.assertEqual(fl["mechanism_flops"], 2)
        for arm in e6.E3_REFS:
            self.assertEqual(e6.analytic_param_breakdown(arm)["total"],
                             e3.analytic_param_breakdown(arm)["total"])
        for arm in e6.E3B_REFS:
            self.assertEqual(e6.analytic_param_breakdown(arm)["total"],
                             e3b.analytic_param_breakdown(arm)["total"])
        for arm in e6.E3C_REFS:
            self.assertEqual(e6.analytic_param_breakdown(arm)["total"],
                             e3c.analytic_param_breakdown(arm)["total"])
            self.assertEqual(e6.flops_per_token(arm)["total"],
                             e3c.flops_per_token(arm)["total"])

    def test_config_mirror_matches_module(self):
        cfg = json.loads(e6.CONFIG_MIRROR.read_text(encoding="utf-8"))
        self.assertEqual(cfg["card"], e6.CARD)
        self.assertEqual(cfg["schema"], "plastic_8k_2l_e6_config_v1")
        self.assertEqual(cfg["protocol"], e6.PROTOCOL)
        self.assertEqual(cfg["module"], "plastic_8k_2l_e6.py")
        self.assertEqual(cfg["status"], "PRE_REGISTERED_BEFORE_ANY_RUN")
        self.assertEqual(len(cfg["arms"]), len(e6.ARMS))
        for arm in e6.ARMS:
            self.assertEqual(cfg["arms"][arm]["params"],
                             e6.analytic_param_breakdown(arm)["total"], arm)
            self.assertEqual(cfg["arms"][arm]["layout"], e6.arm_layout(arm)["layout"], arm)
            self.assertEqual(cfg["arms"][arm]["flops_per_token"], e6.flops_per_token(arm)["total"], arm)
        for arm in e6.NEW_ARMS:
            self.assertEqual(cfg["arms"][arm]["status"], "NEW_E6_ARM")
            self.assertEqual(cfg["arms"][arm]["added"], 280106)
            self.assertEqual(cfg["arms"][arm]["added_params_vs_e3"], 0)
            self.assertEqual(cfg["arms"][arm]["added_params_vs_e3c"], 0)
            v = e6.ARM_ENGRAM[arm]
            cv = cfg["variants"][arm]
            self.assertEqual(cv["capture_mode"], v["capture_mode"], arm)
            self.assertEqual(cv["variant"], v["variant"], arm)
            self.assertEqual(cv["role"], e6.VARIANT_CARDS[v["variant"]]["role"])
            self.assertEqual(cv["slow_term_gradient_reaches"], [])
        for arm in e6.E3_REFS:
            self.assertEqual(cfg["arms"][arm]["status"], "REUSED_E3_REF_READ_ONLY")
        for arm in e6.E3B_REFS:
            self.assertEqual(cfg["arms"][arm]["status"], "REUSED_E3B_REF_READ_ONLY")
        for arm in e6.E3C_REFS:
            self.assertEqual(cfg["arms"][arm]["status"], "REUSED_E3C_REF_READ_ONLY")
        self.assertEqual(cfg["budgets"]["fast"]["steps"], 300)
        self.assertEqual(cfg["budgets"]["mid"]["steps"], 4883)
        self.assertEqual(cfg["budgets"]["mid"]["tokens_total"], 20000768)
        self.assertEqual(cfg["primary_endpoint"]["holm_m"], e6.HOLM_M)
        self.assertEqual(cfg["primary_endpoint"]["primary_arm"], e6.PRIMARY)
        self.assertEqual(cfg["primary_endpoint"]["non_inferiority_margin_pp"], -2.0)
        got = [list(x) for x in cfg["primary_endpoint"]["comparisons"]]
        want = [[a, b, c] for a, b, c, _ in e6.PRIMARY_COMPARISONS]
        self.assertEqual(got, want)
        self.assertEqual(got[0][1], e6.REF_BOUNDARY)
        self.assertEqual(got[1][1], e6.REF_MATCHED)
        self.assertEqual(cfg["mechanism_endpoint"]["holm_m"], e6.HOLM_M_MECH)
        gotm = [list(x) for x in cfg["mechanism_endpoint"]["comparisons"]]
        self.assertEqual(gotm, [[a, b, c] for a, b, c, _, _ in e6.MECH_COMPARISONS])
        self.assertEqual(cfg["audit"]["e3_parent_sha256"], e6.E3_EXPECTED_SHA256)
        self.assertEqual(cfg["audit"]["e3b_parent_sha256"], e6.E3B_EXPECTED_SHA256)
        self.assertEqual(cfg["audit"]["e3c_parent_sha256"], e6.E3C_EXPECTED_SHA256)
        self.assertEqual(cfg["audit"]["e3d_parent_sha256"], e6.E3D_EXPECTED_SHA256)
        self.assertEqual(cfg["audit"]["e4_parent_sha256"], e6.E4_EXPECTED_SHA256)
        for k, v in e6.E3C_REF_EVAL_SHA256.items():
            self.assertEqual(cfg["audit"]["e3c_ref_eval_sha256"][k], v)
            self.assertEqual(len(v), 64)
        self.assertEqual(cfg["mechanism_constants"]["beta_fb"], e6.BETA_FB)
        self.assertEqual(cfg["mechanism_constants"]["alpha_meta"], e6.ALPHA_META)
        self.assertEqual(cfg["delayed"]["status"], "DEFERRED")

    def test_refs_check_ok(self):
        out = e6.check_refs()
        self.assertTrue(out["ok"], out["problems"])
        self.assertEqual(len(out["ref_evals"]), 20)
        for k, rec in out["ref_evals"].items():
            self.assertTrue(rec["match"], k)
        for key in ("e3_parent_hashes", "e3b_parent_hashes", "e3c_parent_hashes",
                    "e3d_parent_hashes", "e4_parent_hashes"):
            for rel, rec in out[key].items():
                self.assertTrue(rec["match"], rel)

    def test_frozen_ruler_meta_unchanged(self):
        meta = json.loads(p8.DEV_META.read_text(encoding="utf-8"))
        self.assertTrue(meta["tasks_sha256"].startswith("013f9f75d411f01f"))

    def test_parent_hashes_unchanged(self):
        for sha_map in (e6.E3_EXPECTED_SHA256, e6.E3B_EXPECTED_SHA256, e6.E3C_EXPECTED_SHA256,
                        e6.E3D_EXPECTED_SHA256, e6.E4_EXPECTED_SHA256):
            for rel, want in sha_map.items():
                self.assertEqual(e6._sha_or_none(ROOT / rel), want, rel)


class TestArmsAndModels(unittest.TestCase):
    def test_arm_specs_and_params(self):
        self.assertEqual(tuple(e6.NEW_ARMS),
                         ("e6-bidir", "e6-bidir-off", "e6-capture-on-replay", "e6-metaplastic"))
        self.assertEqual(tuple(e6.E3C_REFS),
                         ("e3c-capture-slow", "e3c-capture-learned", "e3c-capture-off"))
        self.assertEqual(tuple(e6.ARMS),
                         e6.E3_REFS + e6.E3B_REFS + e6.E3C_REFS + e6.NEW_ARMS)
        for arm in e6.NEW_ARMS:
            b = e6.analytic_param_breakdown(arm)
            self.assertEqual(b["total"], 7066922)
            self.assertEqual(b["engram"], 280106)
            self.assertEqual(b["layout"], "engram")
        for arm, var in (("e6-bidir", "bidir"), ("e6-bidir-off", "bidir_off"),
                         ("e6-capture-on-replay", "capture_on_replay"),
                         ("e6-metaplastic", "metaplastic")):
            m, cfg = e6.build_model(arm, seed=e6.SEED)
            self.assertEqual(m.num_params(), 7066922)
            self.assertEqual(m.n_added_params(), 280106)
            self.assertEqual(cfg["engram"]["variant"], var)
            del m
        with self.assertRaises(ValueError):
            e6.build_model("e3-engram-replay", seed=e6.SEED)
        with self.assertRaises(ValueError):
            e6.build_model("e3c-capture-slow", seed=e6.SEED)
        with self.assertRaises(ValueError):
            e6.cfg_for_arm("2l-p0")

    def test_init_bitwise_equal_to_e3_engram_arms(self):
        ref, _ = e3.build_model("e3-engram-replay", seed=e6.SEED)
        sref = ref.state_dict()
        for arm in e6.NEW_ARMS:
            m, _ = e6.build_model(arm, seed=e6.SEED)
            sm = m.state_dict()
            self.assertEqual(set(sm.keys()), set(sref.keys()))
            for k in sref:
                self.assertTrue(torch.equal(sref[k], sm[k]), f"{arm} init differs at {k}")
            del m
        del ref

    def _episode_out(self, arm, ep, flags=None):
        m, _ = e6.build_model(arm, tiny=True, seed=e6.SEED)
        m.eval()
        xs = torch.from_numpy(ep["x"]).long().unsqueeze(0)
        with torch.no_grad():
            l0, _h0, st0, ls0 = m.forward_chunk(xs[:, :e3.CTX], state=None, flags=flags)
            l1, _h1, st1, ls1 = m.forward_chunk(xs[:, e3.CTX:], state=st0, flags=flags)
        return m, (l0, l1, st0["engram"], st1["engram"], ls0["engram"], ls1["engram"])

    def test_episode_mechanism_behaviour_and_bank_invariance(self):
        ep = e3.make_episode("dev", 0, "true")
        outs = {}
        for arm in e6.NEW_ARMS:
            m, o = self._episode_out(arm, ep)
            outs[arm] = o
            _l0, _l1, s0, s1, e0, e1 = o
            self.assertEqual(e0["n_writes"], 8)
            self.assertEqual(int(e0["write_events"]), 8)
            for k in ("keys", "vals", "occ", "util"):
                self.assertTrue(torch.equal(s0[k], s1[k]), f"{arm} bank {k} changed in read chunk")
            self.assertGreater(float(s1["w2"].norm()), 0.0)
            if arm in ("e6-bidir", "e6-bidir-off"):
                self.assertEqual(int(s0["n_captures"]), 0)
                self.assertEqual(int(s1["n_captures"]), 1)
                self.assertTrue(bool(s0["pending"].any()))
                if arm == "e6-bidir":
                    self.assertGreater(float(e1["fb_norm"]), 0.0)
                else:
                    self.assertEqual(float(e1["fb_norm"]), 0.0)
            elif arm == "e6-capture-on-replay":
                self.assertEqual(int(s0["n_captures"]), 0)
                self.assertEqual(float(s0["w2"].norm()), 0.0)
                self.assertTrue(bool(s0["pending"].any()))
                self.assertGreaterEqual(int(s1["n_captures"]), 1)
                self.assertLessEqual(int(s1["n_captures"]), e6.REPLAY_K_MAX)
                self.assertGreater(float(e1["rep_events_total"]), 0.0)
            else:
                self.assertGreaterEqual(int(s0["n_captures"]), 1)
                self.assertGreater(float(s0["w2"].norm()), 0.0)
                self.assertEqual(int(s1["n_captures"]), int(s0["n_captures"]))
                self.assertTrue(e6.THETA0 <= float(e0["cap_e6_theta"]) <=
                                e6.THETA0 * (1 + e6.ALPHA_META))
            del m
        for a in e6.NEW_ARMS:
            for b in e6.NEW_ARMS:
                for k in ("keys", "vals", "occ", "util"):
                    self.assertTrue(torch.equal(outs[a][3][k], outs[b][3][k]), f"{a}/{b}/{k}")

    def test_bank_equal_to_e3c_capture_off(self):
        ep = e3.make_episode("dev", 2, "true")
        xs = torch.from_numpy(ep["x"]).long().unsqueeze(0)
        p8.seed_all(e6.SEED)
        m_off, _ = e3c.build_model("e3c-capture-off", tiny=True, seed=e6.SEED)
        m_off.eval()
        with torch.no_grad():
            _l, _h, so0, _ = m_off.forward_chunk(xs[:, :e3.CTX], state=None)
            _l, _h, so1, _ = m_off.forward_chunk(xs[:, e3.CTX:], state=so0)
        for arm in e6.NEW_ARMS:
            m, o = self._episode_out(arm, ep)
            for k in ("keys", "vals", "occ", "util"):
                self.assertTrue(torch.equal(o[3][k], so1["engram"][k]), f"{arm}/{k}")
            del m
        del m_off

    def test_no_write_no_capture_all_arms(self):
        ep = e3.make_no_write_episode(e3.make_episode("dev", 2, "true"))
        for arm in e6.NEW_ARMS:
            m, o = self._episode_out(arm, ep)
            _l0, _l1, s0, s1, e0, e1 = o
            self.assertEqual(int(e0["n_writes"]), 0)
            self.assertEqual(int(s1["n_captures"]), 0)
            self.assertEqual(float(s1["w2"].norm()), 0.0)
            if arm == "e6-capture-on-replay":
                self.assertEqual(float(e1.get("rep_events_total", 0.0)), 0.0)
            del m

    def test_meta_random_perm_deterministic(self):
        ep0 = e3.make_episode("dev", 0, "true")
        ep1 = e3.make_episode("dev", 1, "true")
        ids = torch.from_numpy(np.stack([ep0["x"], ep1["x"]])).long()[:, :e3.CTX]
        a = e6.meta_random_perm(ids, e6.N_PAIRS)
        b = e6.meta_random_perm(ids, e6.N_PAIRS)
        self.assertTrue(torch.equal(a, b))
        self.assertEqual(list(a.shape), [2, e6.N_PAIRS])
        for r in range(2):
            self.assertEqual(sorted(a[r].tolist()), list(range(e6.N_PAIRS)))
        c = e6.meta_random_perm(ids[1:2], e6.N_PAIRS)
        self.assertTrue(torch.equal(c[0], a[1]))

    def test_mechanism_audit_all_pass(self):
        out = e6.mechanism_audit()
        self.assertTrue(out["all_pass"], json.dumps(out, default=str))
        self.assertLessEqual(out["bidir"]["off_vs_e3c_boundary/ep0"]["w2_max_abs_diff"], 1e-6)
        self.assertEqual(out["bidir"]["off_vs_e3c_boundary/ep0"]["w2_max_abs_diff"], 0.0)
        self.assertTrue(out["bidir"]["feedback"]["fb_active"])
        self.assertEqual(out["replay"]["capture_no_replay_w2_max_abs_diff_vs_e3c_boundary"], 0.0)
        self.assertEqual(out["replay"]["replay_no_capture_w2_norm"], 0.0)
        self.assertGreaterEqual(out["replay"]["replay_no_capture_events"], 1)
        self.assertEqual(out["meta"]["meta_fixed_w2_max_abs_diff_vs_e3c_novelty"], 0.0)
        self.assertTrue(out["meta"]["random_perm_is_permutation"])

    def test_training_trajectory_audit(self):
        out = e6.training_trajectory_audit()
        self.assertTrue(out["pass"], json.dumps(out))
        self.assertTrue(out["bidir_off_equals_e3c_boundary"])
        self.assertEqual(out["arms"]["e6-bidir-off"]["params_max_abs_diff_vs_e3c_capture_slow"], 0.0)
        for arm in e6.NEW_ARMS:
            self.assertTrue(out["arms"][arm]["same_key_set"], arm)
            self.assertTrue(np.isfinite(out["arms"][arm]["params_max_abs_diff_vs_e3c_capture_slow"]))


class TestGradientPaths(unittest.TestCase):
    def test_gradient_path_audit_all_arms(self):
        for arm in e6.NEW_ARMS:
            gp = e6.gradient_path_audit(arm)
            self.assertTrue(gp["pass"], f"{arm}: {gp['slow_term_engram_nonzero']} "
                                        f"coupled={gp['slow_term_coupled_tensors']}")
            self.assertEqual(gp["slow_term_engram_nonzero"], [], arm)
            self.assertEqual(gp["slow_term_coupled_tensors"], [], arm)
            self.assertTrue(gp["logits_identical_out_detach"], arm)
            for k in e6.FAST_GRAD_NONZERO_ENGRAM:
                self.assertIn(k, gp["fast_term_engram_nonzero"], f"{arm} {k}")
            self.assertEqual(gp["fast_term_grad_abs_sum"].get("engram.slow_scale", 0.0), 0.0, arm)

    def test_capture_and_readout_audits_all_arms(self):
        for arm in e6.NEW_ARMS:
            rec = e6.capture_bank_invariance(arm)
            self.assertTrue(rec["pass"], f"{arm}: {json.dumps(rec)}")
            self.assertTrue(rec["bank_untouched"], arm)
            self.assertTrue(rec["bank_bitwise_equal_to_e3c_capture_off"], arm)
            self.assertFalse(rec["w2_requires_grad"], arm)
            self.assertFalse(rec["tag_requires_grad"], arm)
            sr = e6.slow_readout_detach_audit(arm)
            self.assertTrue(sr["pass"], f"{arm}: {sr}")
            self.assertFalse(sr["r_slow_requires_grad"], arm)

    def test_training_step_all_arms(self):
        x_np, gold_np, _eps = e3.build_train_batch(0)
        for arm in e6.NEW_ARMS:
            model, _cfg = e6.build_model(arm, tiny=True, seed=e6.SEED)
            model.train()
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
            opt.zero_grad(set_to_none=True)
            loss, info = e6.e6_step_loss(model, x_np[:2], gold_np[:2], torch.device("cpu"))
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
        model, _ = e6.build_model("e6-capture-on-replay", tiny=True, seed=e6.SEED)
        dev = torch.device("cpu")
        for cond in ("true", "no_write", "shuffled_memory"):
            out = e6.run_condition(model, dev, cond, plug=None, batch=4,
                                   use_amp=False, n_episodes=8)
            self.assertEqual(out["n_queries"], 8 * e3.Q_PER_EP)
            st = out["engram_stats_eval"]
            self.assertIn("engram.n_captures", st)
            if cond == "true":
                self.assertIn("wrong_value_control", out)
            if cond == "no_write":
                self.assertEqual(st.get("engram.cap_events", 0.0), 0.0)
        out = e6.run_condition(model, dev, "true", plug="replay_no_capture", batch=4,
                               use_amp=False, n_episodes=4)
        self.assertEqual(out["engram_stats_eval"].get("engram.slow_w2_norm", 0.0), 0.0)
        out = e6.run_condition(model, dev, "true", plug="capture_no_replay", batch=4,
                               use_amp=False, n_episodes=4)
        self.assertGreater(out["engram_stats_eval"].get("engram.slow_w2_norm", 0.0), 0.0)
        del model
        mm, _ = e6.build_model("e6-metaplastic", tiny=True, seed=e6.SEED)
        out = e6.run_condition(mm, dev, "true", plug="meta_random_slow_only", batch=4,
                               use_amp=False, n_episodes=4)
        self.assertIn("engram.slow_w2_norm", out["engram_stats_eval"])
        del mm
        mb, _ = e6.build_model("e6-bidir", tiny=True, seed=e6.SEED)
        out = e6.run_condition(mb, dev, "true", plug="fb_off", batch=4, use_amp=False, n_episodes=4)
        self.assertEqual(out["engram_stats_eval"].get("engram.fb_norm", 0.0), 0.0)
        out2 = e6.run_condition(mb, dev, "true", plug=None, batch=4, use_amp=False, n_episodes=4)
        self.assertGreater(out2["engram_stats_eval"].get("engram.fb_norm", 0.0), 0.0)
        del mb

    def _make_evs(self, pt, slow_boundary, slow_primary, slow_off, slow_replay, slow_meta,
                  meta_random, bidir_true=None, bidir_off_true=None, replay_true=None):
        base = pt.base
        all_true = np.ones(512, dtype=bool)
        common = {c: base for c in ("shuffled_memory", "no_write", "mask_key", "noisy_key",
                                    "random_write", "gateoff", "wrong_value")}
        bidir_true = all_true if bidir_true is None else bidir_true
        bidir_off_true = all_true if bidir_off_true is None else bidir_off_true
        replay_true = all_true if replay_true is None else replay_true
        p_ref_true = pt.add(base, 374)
        evs = {
            "2l-p0": _fake_eval({**common, "true": base}),
            "2l-p1": _fake_eval({**common, "true": base}),
            "e3-engram-replay": _fake_eval({**common, "true": p_ref_true,
                                            "slow_only": pt.add(base, 90),
                                            "fast_only": p_ref_true,
                                            "slow_only_matched": pt.add(base, 90)}),
            "e3-engram-matched": _fake_eval({**common, "true": all_true, "slow_only": base,
                                             "fast_only": all_true, "slow_only_matched": base}),
            "e3b-replay-detach": _fake_eval({**common, "true": all_true, "slow_only": base,
                                             "fast_only": all_true, "slow_only_matched": all_true}),
            "e3b-replay-frozen-fast": _fake_eval({**common, "true": all_true, "slow_only": base,
                                                  "fast_only": all_true,
                                                  "slow_only_matched": all_true}),
            "e3b-replay-signal": _fake_eval({**common, "true": all_true, "slow_only": base,
                                             "fast_only": all_true, "slow_only_matched": base}),
            "e3c-capture-slow": _fake_eval({**common, "true": all_true,
                                            "slow_only": slow_boundary,
                                            "fast_only": all_true,
                                            "slow_only_matched": slow_boundary}),
            "e3c-capture-learned": _fake_eval({**common, "true": all_true,
                                               "slow_only": slow_boundary,
                                               "fast_only": all_true,
                                               "slow_only_matched": slow_boundary}),
            "e3c-capture-off": _fake_eval({**common, "true": all_true, "slow_only": base,
                                           "fast_only": all_true, "slow_only_matched": base}),
            "e6-bidir": _fake_eval({**common, "true": bidir_true, "slow_only": slow_primary,
                                    "fast_only": all_true, "slow_only_matched": slow_primary,
                                    "fb_off_true": bidir_true,
                                    "fb_off_slow_only": slow_primary}),
            "e6-bidir-off": _fake_eval({**common, "true": bidir_off_true, "slow_only": slow_off,
                                        "fast_only": all_true, "slow_only_matched": slow_off}),
            "e6-capture-on-replay": _fake_eval({
                **common, "true": replay_true, "slow_only": slow_replay,
                "fast_only": all_true, "slow_only_matched": slow_replay,
                "replay_no_capture_true": all_true, "replay_no_capture_slow_only": base,
                "capture_no_replay_true": all_true, "capture_no_replay_slow_only": slow_boundary}),
            "e6-metaplastic": _fake_eval({
                **common, "true": all_true, "slow_only": slow_meta, "fast_only": all_true,
                "slow_only_matched": slow_meta, "meta_random_true": all_true,
                "meta_random_slow_only": meta_random}),
        }
        return evs

    def test_mechanism_family_and_readings(self):
        pt = _Pat(0)
        base = pt.base
        slow_ref = pt.add(base, 400)       # ~90.6%
        slow_off = pt.add(base, 395)       # ~89.6%
        slow_primary = pt.add(base, 400)
        slow_replay = pt.add(base, 450)    # beats boundary
        slow_meta = pt.add(base, 440)
        meta_random = pt.add(base, 390)    # lower than adaptive
        evs = self._make_evs(pt, slow_ref, slow_primary, slow_off, slow_replay, slow_meta,
                             meta_random)
        mech = e6.mechanism_family(evs)
        self.assertEqual(len(mech), 3)
        m1 = mech["e6-bidir_vs_e6-bidir-off__true"]
        m2 = mech["e6-capture-on-replay_vs_e3c-capture-slow__slow_only"]
        m3 = mech["e6-metaplastic_vs_e6-metaplastic@meta_random__slow_only"]
        self.assertEqual(m1["holm_m"], 3)
        self.assertTrue(m1["cleared_non_inferior"])
        self.assertFalse(m1["cleared_gain"])
        self.assertTrue(m2["informative_gain"])
        self.assertTrue(m3["informative_gain"])
        for arm in e6.NEW_ARMS:
            fam = e6.primary_family(evs, arm)
            self.assertEqual(len(fam), 2)
            self.assertEqual(fam[f"{arm}_vs_{e6.REF_BOUNDARY}__true"]["kind"], "non_inferiority")
        # supported secondary mechanisms detected only at mid (here via helper logic)
        self.assertTrue(e6.retention_guard(evs, "e6-capture-on-replay")["healthy"])
        self.assertTrue(e6.control_ablation_check(evs)["e3c-capture-off"]["ok"])

    def _run_summary(self, evs, budget="mid"):
        tmp = Path(tempfile.mkdtemp())
        old = (e6.evals_dir, e6.ref_eval_path, e6.results_paths, e6.check_refs)
        old_train, old_train_new = e6._load_ref_train, e6._load_train
        ed = tmp / "evals"
        rd = tmp / "refevals"
        ed.mkdir(parents=True, exist_ok=True)
        rd.mkdir(parents=True, exist_ok=True)
        for arm, ev in evs.items():
            p = (rd if e6.ref_kind(arm) != "new" else ed) / f"eval_{arm}.json"
            p.write_text(json.dumps(ev), encoding="utf-8")
        e6.evals_dir = lambda b: ed
        e6.ref_eval_path = lambda b, arm: ((rd if e6.ref_kind(arm) != "new" else ed)
                                           / f"eval_{arm}.json")
        e6.results_paths = lambda b: (tmp / f"res_{b}.json", tmp / f"res_{b}.md")
        e6.check_refs = lambda: {"ok": True, "ref_evals": {}, "e3_parent_hashes": {},
                                 "e3b_parent_hashes": {}, "e3c_parent_hashes": {},
                                 "e3d_parent_hashes": {}, "e4_parent_hashes": {},
                                 "problems": []}
        e6._load_ref_train = lambda b, arm: {"history": [{"ce_task": 0.5}, {"ce_task": 0.4}]}
        e6._load_train = lambda b, arm: {
            "completed": True, "step": 4883, "target_steps": 4883, "tokens_seen": 20000768,
            "train_seconds": 100.0, "tok_per_s": 1.0, "peak_vram_mib": 300.0,
            "history": [{"ce_task": 0.5, "stats": {"engram.n_captures": 8.0}},
                        {"ce_task": 0.4, "stats": {"engram.n_captures": 8.0}}]}
        try:
            res = e6.summarize_cmd(SimpleNamespace(budget=budget, arms=None))
            md = (tmp / f"res_{budget}.md").read_text(encoding="utf-8")
            return res, md
        finally:
            (e6.evals_dir, e6.ref_eval_path, e6.results_paths, e6.check_refs) = old
            e6._load_ref_train, e6._load_train = old_train, old_train_new
            shutil.rmtree(tmp, ignore_errors=True)

    def test_summarize_fast_and_mid_readings(self):
        pt = _Pat(3)
        base = pt.base
        all_true = np.ones(512, dtype=bool)
        slow_ref = pt.add(base, 400)
        evs = self._make_evs(pt, slow_ref, pt.add(base, 405), pt.add(base, 400),
                             pt.add(base, 450), pt.add(base, 440), pt.add(base, 390))
        res_f, md_f = self._run_summary(evs, "fast")
        self.assertEqual(res_f["verdict"]["reading"], "LEARNABLE_RUN_MID")
        self.assertEqual(res_f["falsification"]["reading"], "NOT_READ_AT_FAST")
        self.assertEqual(res_f["mechanism_readings"]["M1"], "NOT_READ_AT_FAST")
        self.assertEqual(len(res_f["arms"]), 14)
        self.assertIn("e6-bidir", md_f)
        self.assertIn("e6-capture-on-replay", md_f)
        res_m, md_m = self._run_summary(evs, "mid")
        self.assertEqual(res_m["verdict"]["reading"], "BIDIRECTIONAL_NONINFERIOR_NO_GAIN")
        self.assertEqual(res_m["mechanism_readings"]["M1"], "M1_BIDIR_NONINFERIOR_NO_GAIN")
        self.assertEqual(res_m["mechanism_readings"]["M2"], "M2_REPLAY_CAPTURE_WINS")
        self.assertEqual(res_m["mechanism_readings"]["M3"], "M3_META_HISTORY_SPECIFIC")
        self.assertIn("e6-capture-on-replay", res_m["mechanism_readings"]["supported_mechanisms"])
        self.assertIn("e6-metaplastic", res_m["mechanism_readings"]["supported_mechanisms"])
        self.assertIn("BIDIRECTIONAL_NONINFERIOR_NO_GAIN", md_m)
        # M1 gain scenario: bidir true beats bidir-off true -> supported primary
        evs2 = self._make_evs(pt, slow_ref, pt.add(base, 405), pt.add(base, 400),
                              pt.add(base, 450), pt.add(base, 440), pt.add(base, 390),
                              bidir_true=all_true, bidir_off_true=pt.drop(all_true, 60))
        res2, _ = self._run_summary(evs2, "mid")
        self.assertEqual(res2["mechanism_readings"]["M1"], "M1_BIDIR_GAIN")
        self.assertEqual(res2["verdict"]["reading"], "BIDIRECTIONAL_CONSOLIDATION_SUPPORTED")
        # interference scenario: bidir true drops vs boundary
        evs3 = self._make_evs(pt, slow_ref, pt.add(base, 405), pt.add(base, 400),
                              pt.add(base, 450), pt.add(base, 440), pt.add(base, 390),
                              bidir_true=pt.drop(all_true, 60))
        res3, _ = self._run_summary(evs3, "mid")
        self.assertEqual(res3["verdict"]["reading"],
                         "BIDIRECTIONAL_INTERFERENCE_FAST_DELIVERY_LOST")
        self.assertEqual(res3["mechanism_readings"]["M1"], "M1_BIDIR_INTERFERENCE")


if __name__ == "__main__":
    unittest.main()
