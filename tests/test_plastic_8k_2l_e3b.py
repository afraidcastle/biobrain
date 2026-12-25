"""CPU unit tests for E3b stabilize engram replay (card t_ec1f5139)."""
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


class TestLayoutRefsConfig(unittest.TestCase):
    def test_layout_identical_to_e3(self):
        self.assertTrue(e3._assert_layout())
        self.assertEqual(e3b.EP_LEN, 512)
        self.assertEqual(e3b.EP_CHUNKS, 2)
        self.assertEqual(e3b.TOKENS_PER_STEP, 4096)
        self.assertEqual(e3b.LOSS_LOCAL, [1, 4, 7, 10, 13, 16, 19, 22])
        self.assertAlmostEqual(e3b.CHANCE_TOP1, 0.125)
        self.assertEqual(e3b.HOLM_M, 2)
        ts = e3b.taskbed_spec()
        self.assertTrue(ts["identical_to_e3"])
        for k in ("ep_len", "ep_chunks", "ctx", "episodes_per_step", "tokens_per_step",
                  "n_pairs", "pair_len", "q_per_ep", "q_len", "key_symbols", "value_symbols",
                  "write_mark_pos", "write_start", "write_end", "cue_start", "cue_end",
                  "filler_gap_tokens", "gap_distance", "loss_global", "loss_local",
                  "dev_episodes", "train_seed", "dev_seed", "chance_top1",
                  "supervised_tokens_per_step", "cue_train_probs", "cue_modes"):
            self.assertEqual(ts[k], e3.taskbed_spec()[k], k)

    def test_budgets_labels_and_lr(self):
        bf, bm = e3b.budget_spec("fast"), e3b.budget_spec("mid")
        self.assertEqual(bf["steps"], 300)
        self.assertEqual(bf["tokens_total"], 1228800)
        self.assertTrue(bf["pre_registered"])
        self.assertIn("FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE", bf["evidence_label"])
        self.assertEqual(bm["steps"], 4883)
        self.assertEqual(bm["tokens_total"], 20000768)
        self.assertFalse(bm["pre_registered"])
        self.assertIn("EXPLORATORY_MID_NOT_PREREGISTERED", bm["evidence_label"])
        self.assertEqual(e3b.lr_at_step(0, 300, 30), p8.LR / 30.0)
        self.assertAlmostEqual(e3b.lr_at_step(30, 300, 30), p8.LR, places=7)
        self.assertAlmostEqual(e3b.lr_at_step(300, 300, 30), p8.LR_MIN, places=7)

    def test_efficiency_numbers(self):
        eff = e3b.efficiency_spec()
        self.assertEqual(eff["engram_added_params"], 280106)
        self.assertEqual(eff["dense_parent_added_params"], 787984)
        self.assertEqual(eff["new_params_vs_e3"], 0)
        self.assertEqual(eff["sep_added_flops_per_token_signal"], 6256)
        self.assertEqual(eff["signal_total_flops_per_token"],
                         eff["engram_total_flops_per_token"] + 6256)
        self.assertLess(eff["engram_added_flops_ratio_vs_dense_plastic"], 0.1)
        # signal arm reports sep FLOPs separately
        fl_sig = e3b.flops_per_token("e3b-replay-signal")
        self.assertEqual(fl_sig["signal_sep_flops_per_token"], 6256)
        self.assertEqual(fl_sig["total_with_sep"], fl_sig["total"] + 6256)
        fl_det = e3b.flops_per_token("e3b-replay-detach")
        self.assertNotIn("signal_sep_flops_per_token", fl_det)
        self.assertEqual(fl_det["total"], e3b.flops_per_token("e3-engram-replay")["total"])

    def test_config_mirror_matches_module(self):
        cfg = json.loads(e3b.CONFIG_MIRROR.read_text(encoding="utf-8"))
        self.assertEqual(cfg["card"], e3b.CARD)
        self.assertEqual(cfg["schema"], "plastic_8k_2l_e3b_config_v1")
        self.assertEqual(cfg["protocol"], e3b.PROTOCOL)
        self.assertEqual(cfg["module"], "plastic_8k_2l_e3b.py")
        for arm in e3b.ARMS:
            self.assertEqual(cfg["arms"][arm]["params"],
                             e3b.analytic_param_breakdown(arm)["total"], arm)
            self.assertEqual(cfg["arms"][arm]["layout"], e3b.arm_layout(arm)["layout"], arm)
        for arm in e3b.NEW_ARMS:
            self.assertEqual(cfg["arms"][arm]["status"], "NEW_E3B_ARM")
            self.assertEqual(cfg["arms"][arm]["added"], 280106)
            self.assertEqual(cfg["arms"][arm]["added_params_vs_e3"], 0)
            v = e3b.ARM_ENGRAM[arm]
            cv = cfg["variants"][arm]
            self.assertEqual(cv["sep_lambda"], v["sep_lambda"], arm)
            self.assertEqual(cv["sep_margin"], v["sep_margin"], arm)
            self.assertEqual(cv["role"], e3b.VARIANT_CARDS[v["variant"]]["role"])
        for arm in e3b.E3_REFS:
            self.assertEqual(cfg["arms"][arm]["status"], "REUSED_E3_REF_READ_ONLY")
        self.assertEqual(cfg["budgets"]["fast"]["steps"], 300)
        self.assertEqual(cfg["budgets"]["mid"]["steps"], 4883)
        self.assertEqual(cfg["budgets"]["mid"]["tokens_total"], 20000768)
        self.assertEqual(cfg["primary_endpoint"]["holm_m"], e3b.HOLM_M)
        self.assertEqual(cfg["primary_endpoint"]["primary_arm"], e3b.PRIMARY)
        got = [list(x) for x in cfg["primary_endpoint"]["comparisons"]]
        want = [[a, b, c] for a, b, c, _ in e3b.PRIMARY_COMPARISONS]
        self.assertEqual(got, want)
        self.assertEqual(cfg["audit"]["e3_module_sha256"],
                         e3b.E3_EXPECTED_SHA256["plastic_8k_2l_e3.py"])
        for k, v in e3b.REF_EVAL_SHA256.items():
            b, arm = k.split("/", 1)
            self.assertEqual(cfg["reference_evals"]["read_only"], True)
            self.assertEqual(e3b.REF_EVAL_SHA256[k], v)
            self.assertEqual(len(v), 64)

    def test_refs_check_ok(self):
        out = e3b.check_refs()
        self.assertTrue(out["ok"], out["problems"])
        self.assertEqual(len(out["ref_evals"]), 8)
        for k, rec in out["ref_evals"].items():
            self.assertTrue(rec["match"], k)
        for rel, rec in out["e3_parent_hashes"].items():
            self.assertTrue(rec["match"], rel)

    def test_frozen_ruler_meta_unchanged(self):
        meta = json.loads(p8.DEV_META.read_text(encoding="utf-8"))
        self.assertTrue(meta["tasks_sha256"].startswith("013f9f75d411f01f"))

    def test_compare_with_e3_constants(self):
        # E3 module itself is untouched (hash matches pre-registration)
        sha = e3b._sha_or_none(ROOT / "plastic_8k_2l_e3.py")
        self.assertEqual(sha, e3b.E3_EXPECTED_SHA256["plastic_8k_2l_e3.py"])
        self.assertEqual(e3b.efficiency_spec()["engram_added_params"],
                         e3.efficiency_spec()["engram_added_params"])


class TestArmsAndModels(unittest.TestCase):
    def test_arm_specs_and_params(self):
        self.assertEqual(tuple(e3b.NEW_ARMS),
                         ("e3b-replay-detach", "e3b-replay-frozen-fast", "e3b-replay-signal"))
        self.assertEqual(tuple(e3b.E3_REFS),
                         ("2l-p0", "2l-p1", "e3-engram-replay", "e3-engram-matched"))
        self.assertEqual(tuple(e3b.ARMS), e3b.E3_REFS + e3b.NEW_ARMS)
        for arm in e3b.NEW_ARMS:
            b = e3b.analytic_param_breakdown(arm)
            self.assertEqual(b["total"], 7066922)
            self.assertEqual(b["engram"], 280106)
            self.assertEqual(b["layout"], "engram")
        for arm in e3b.E3_REFS:
            self.assertEqual(e3b.analytic_param_breakdown(arm)["total"],
                             e3.analytic_param_breakdown(arm)["total"])
        m, cfg = e3b.build_model("e3b-replay-detach", seed=e3b.SEED)
        self.assertEqual(m.num_params(), 7066922)
        self.assertEqual(m.n_added_params(), 280106)
        self.assertEqual(cfg["engram"]["variant"], "detach")
        with self.assertRaises(ValueError):
            e3b.build_model("e3-engram-replay", seed=e3b.SEED)
        with self.assertRaises(ValueError):
            e3b.cfg_for_arm("2l-p0")
        del m

    def test_init_bitwise_equal_to_e3_engram_arms(self):
        ref, _ = e3.build_model("e3-engram-replay", seed=e3b.SEED)
        sref = ref.state_dict()
        for arm in e3b.NEW_ARMS:
            m, _ = e3b.build_model(arm, seed=e3b.SEED)
            sm = m.state_dict()
            self.assertEqual(set(sm.keys()), set(sref.keys()))
            for k in sref:
                self.assertTrue(torch.equal(sref[k], sm[k]), f"{arm} init differs at {k}")
            del m
        mch, _ = e3.build_model("e3-engram-matched", seed=e3b.SEED)
        sm = mch.state_dict()
        for k in sref:
            self.assertTrue(torch.equal(sref[k], sm[k]), f"E3 matched init differs at {k}")
        del ref, mch

    def test_forward_equivalence_detach_frozen_and_signal(self):
        ep = e3.make_episode("dev", 2, "true")
        xs = torch.from_numpy(ep["x"]).long().unsqueeze(0)
        md, _ = e3b.build_model("e3b-replay-detach", tiny=True, seed=e3b.SEED)
        mf, _ = e3b.build_model("e3b-replay-frozen-fast", tiny=True, seed=e3b.SEED)
        ms, _ = e3b.build_model("e3b-replay-signal", tiny=True, seed=e3b.SEED)
        me, _ = e3.build_model("e3-engram-replay", tiny=True, seed=e3b.SEED)
        for m in (md, mf, ms, me):
            m.eval()
        outs = {}
        with torch.no_grad():
            for tag, m in (("det", md), ("frz", mf), ("sig", ms), ("e3", me)):
                l0, _h0, st, ls0 = m.forward_chunk(xs[:, :e3.CTX], state=None)
                l1, _h1, st1, ls1 = m.forward_chunk(xs[:, e3.CTX:], state=st)
                outs[tag] = (l0, l1, st1["engram"], ls0["engram"], ls1["engram"])
        # I4: detach and frozen_fast forward values identical (differ only in backward)
        self.assertTrue(torch.allclose(outs["det"][0], outs["frz"][0], atol=1e-6, rtol=1e-6))
        self.assertTrue(torch.allclose(outs["det"][1], outs["frz"][1], atol=1e-6, rtol=1e-6))
        # signal forward == E3 forward
        self.assertTrue(torch.allclose(outs["sig"][0], outs["e3"][0], atol=1e-6, rtol=1e-6))
        self.assertTrue(torch.allclose(outs["sig"][1], outs["e3"][1], atol=1e-6, rtol=1e-6))
        # bank state equal across variants at init
        for tag in ("frz", "sig", "e3"):
            for k in ("keys", "vals", "occ", "util", "w2"):
                self.assertTrue(torch.allclose(outs["det"][2][k], outs[tag][2][k],
                                               atol=1e-6, rtol=1e-6), f"bank {k} {tag}")
        # new separation diagnostics present for all E3b variants
        for tag in ("det", "frz", "sig"):
            self.assertIn("write_key_pair_cos", outs[tag][3])
            self.assertIn("bank_key_pair_cos", outs[tag][3])
            self.assertGreaterEqual(outs[tag][3]["n_writes"], 8)

    def test_bank_geometry_replay_and_slow_readout_e3b(self):
        model, cfg = e3b.build_model("e3b-replay-detach", tiny=True, seed=e3b.SEED)
        model.eval()
        ep = e3.make_episode("dev", 1, "true")
        xs = torch.from_numpy(ep["x"]).long().unsqueeze(0)
        with torch.no_grad():
            _l, _h, st, ls = model.forward_chunk(xs[:, :e3.CTX], state=None)
            _l, _h, stm, lsm = model.forward_chunk(xs[:, e3.CTX:], state=st)
        est = ls["engram"]
        self.assertEqual(est["n_writes"], 8)
        self.assertEqual(est["n_alloc"] + est["n_overwrite"], 8)
        self.assertGreaterEqual(est["n_alloc"], 6)
        self.assertGreater(est["replay_cos"], 0.25)
        self.assertLess(est["replay_mse"], 1.0)
        engr = st["engram"]
        occ_mask = engr["occ"][0] > 0.5
        n_act = int(occ_mask.sum())
        keys = engr["keys"][0][occ_mask]
        supp = (keys.abs() > 1e-8).float().sum(-1)
        self.assertTrue(all(int(s) == cfg["engram"]["kwta"] for s in supp))
        self.assertTrue(torch.allclose(keys.norm(dim=-1), torch.ones(n_act), atol=1e-4))
        w2 = engr["w2"][0]
        feat = engr["keys"][0] @ model.engram.slow_w1
        pred = feat @ w2
        coslv = ((pred * engr["vals"][0]).sum(-1) /
                 (pred.norm(dim=-1) * engr["vals"][0].norm(dim=-1) + 1e-8))
        self.assertGreater(float(coslv.mean()), 0.25)
        # slow_only readout nonzero; slow_off -> slow_r_norm exactly 0; gateoff -> zero out
        with torch.no_grad():
            _l, _h, st_a, _ = model.forward_chunk(xs[:, :e3.CTX], state=None)
            _l, _h, _s, ls_s = model.forward_chunk(xs[:, e3.CTX:], state=st_a,
                                                   flags={"fast": "off"})
            _l, _h, _s, ls_f = model.forward_chunk(xs[:, e3.CTX:], state=st_a,
                                                   flags={"slow": "off"})
            _l, _h, _s, ls_g = model.forward_chunk(xs[:, e3.CTX:], state=st_a,
                                                   flags={"gate": "off"})
        self.assertGreater(ls_s["engram"]["total_r_norm"], 0.0)
        self.assertGreater(ls_s["engram"]["slow_r_norm"], 0.0)
        self.assertAlmostEqual(ls_f["engram"]["slow_r_norm"], 0.0, places=6)
        self.assertAlmostEqual(ls_g["engram"]["total_r_norm"], 0.0, places=6)

    def test_replay_invariance_all_arms(self):
        for arm in e3b.NEW_ARMS:
            rec = e3b.replay_invariance(arm)
            self.assertTrue(rec["called"], arm)
            self.assertTrue(rec["pass"], arm)
            for k in ("keys_bitwise_equal", "vals_bitwise_equal", "occ_bitwise_equal",
                      "util_bitwise_equal"):
                self.assertTrue(rec[k], f"{arm} {k}")
            self.assertTrue(rec["w2_changed"], arm)
            self.assertFalse(rec["bank_state_changed"], arm)


class TestGradientPaths(unittest.TestCase):
    def test_gradient_path_audit_all_arms(self):
        for arm in e3b.NEW_ARMS:
            gp = e3b.gradient_path_audit(arm)
            self.assertTrue(gp["pass"], f"{arm}: {gp['slow_term_engram_nonzero']}")
            v = e3b.ARM_ENGRAM[arm]["variant"]
            self.assertEqual(gp["slow_term_engram_nonzero"],
                             sorted(e3b.SLOW_GRAD_NONZERO[v]), arm)
            nz = set(gp["slow_term_engram_nonzero"])
            self.assertTrue(gp["slow_term_coupling_is_exact"], arm)
            self.assertTrue(gp["logits_identical_out_detach"], arm)
            if v in ("detach", "frozen_fast"):
                for k in ("engram.w_k.weight", "engram.ln_k.weight", "engram.ln_v.weight",
                          "engram.w_v.weight", "engram.cleanup.weight",
                          "engram.gate_mlp.0.weight", "engram.gate_mlp.2.weight"):
                    self.assertNotIn(k, nz, f"{arm} {k}")
                    self.assertTrue(gp["slow_term_zero_for_detached_tensors"][k], f"{arm} {k}")
                self.assertNotIn("tok_emb.weight", gp["slow_term_coupled_tensors"], arm)
                self.assertNotIn("block0", gp["slow_term_coupled_tensors"], arm)
            if v == "detach":
                self.assertIn("engram.w_out.weight", nz)
                self.assertIn("engram.slow_scale", nz)
                self.assertEqual(gp["slow_term_coupled_tensors"],
                                 ["engram.slow_scale", "engram.w_out.weight"])
            if v == "frozen_fast":
                self.assertNotIn("engram.w_out.weight", nz)
                self.assertIn("engram.slow_scale", nz)
                self.assertEqual(gp["slow_term_coupled_tensors"], ["engram.slow_scale"])
            if v == "signal":
                for k in ("engram.w_k.weight", "engram.ln_k.weight", "engram.gate_mlp.2.weight",
                          "engram.gate_mlp.0.weight", "engram.w_out.weight",
                          "engram.slow_scale", "engram.cleanup.weight", "engram.w_v.weight"):
                    self.assertIn(k, nz, f"signal {k}")
                for k in ("tok_emb.weight",):
                    self.assertIn(k, gp["slow_term_coupled_tensors"], f"signal {k}")
                self.assertGreater(gp["slow_term_exact_grad_diff"]["tok_emb.weight"], 0.0)
            # fast-term-only gradients identical across variants
            self.assertEqual(gp["fast_term_engram_nonzero"],
                             sorted(e3b.FAST_GRAD_NONZERO_ENGRAM), arm)
            self.assertEqual(gp["fast_term_grad_abs_sum"].get("engram.slow_scale", 0.0), 0.0, arm)

    def test_training_step_all_arms_and_signal_sep_loss(self):
        x_np, gold_np, _eps = e3.build_train_batch(0)
        for arm in e3b.NEW_ARMS:
            model, _cfg = e3b.build_model(arm, tiny=True, seed=e3b.SEED)
            model.train()
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
            opt.zero_grad(set_to_none=True)
            loss, info = e3b.e3b_step_loss(model, x_np[:2], gold_np[:2], torch.device("cpu"))
            self.assertTrue(np.isfinite(float(info["ce_task"])))
            self.assertTrue(np.isfinite(float(loss.detach())))
            loss.backward()
            named = dict(model.named_parameters())
            for k in ("engram.w_k.weight", "engram.w_v.weight", "engram.w_out.weight",
                      "engram.gate_mlp.2.weight"):
                self.assertIsNotNone(named[k].grad, k)
                self.assertGreater(float(named[k].grad.abs().sum()), 0.0, f"{arm} {k}")
            if arm == "e3b-replay-signal":
                self.assertIn("sep_loss", info)
                self.assertIn("engram.sep_loss", info["stats"])
                self.assertGreater(float(info["sep_loss"]), 0.0)
                self.assertGreaterEqual(float(info["ce_total"]), float(info["ce_task"]))
            else:
                self.assertNotIn("sep_loss", info)
                self.assertAlmostEqual(float(info["ce_total"]), float(info["ce_task"]), places=6)
            opt.step()
            model.eval()
            with torch.no_grad():
                xb = torch.from_numpy(x_np[:2]).long()
                l0, _h0, state, _ = model.forward_chunk(xb[:, :e3.CTX], state=None)
                l1, _h1, _s, _ = model.forward_chunk(xb[:, e3.CTX:], state=state)
            self.assertEqual(tuple(l1.shape), (2, e3.CTX, e3.VOCAB))
            del model, opt

    def test_signal_anchor_trains_key_separation(self):
        # 20 steps on tiny model: signal's write_key_pair_cos should drop vs detach at same steps
        x_np, gold_np, _eps = e3.build_train_batch(0)
        vals = {}
        for arm in ("e3b-replay-detach", "e3b-replay-signal"):
            model, _cfg = e3b.build_model(arm, tiny=True, seed=e3b.SEED)
            model.train()
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
            for s in range(20):
                opt.zero_grad(set_to_none=True)
                loss, info = e3b.e3b_step_loss(model, x_np[:2], gold_np[:2], torch.device("cpu"))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            model.eval()
            with torch.no_grad():
                xb = torch.from_numpy(x_np[:2]).long()
                _l, _h, _st, ls = model.forward_chunk(xb[:, :e3.CTX], state=None)
            vals[arm] = ls["engram"]["write_key_pair_cos"]
            del model, opt
        self.assertLessEqual(vals["e3b-replay-signal"], vals["e3b-replay-detach"] + 1e-6)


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
        model, _ = e3b.build_model("e3b-replay-detach", tiny=True, seed=e3b.SEED)
        dev = torch.device("cpu")
        for cond in ("true", "shuffled_memory", "random_write", "no_write", "noisy_key",
                     "mask_key"):
            out = e3._run_condition(model, dev, cond, plug=None, batch=4,
                                    use_amp=False, n_episodes=8)
            self.assertEqual(out["n_queries"], 8 * e3.Q_PER_EP)
            self.assertEqual(len(out["rows"]["id"]), 8 * e3.Q_PER_EP)
            st = out["engram_stats_eval"]
            if cond != "no_write":
                self.assertIn("engram.write_key_pair_cos", st)
                self.assertIn("engram.bank_key_pair_cos", st)
            if cond == "true":
                self.assertIn("wrong_value_control", out)
        out = e3._run_condition(model, dev, "true", plug="fast_off", batch=4,
                                use_amp=False, n_episodes=8)
        self.assertEqual(out["plug"], "fast_off")
        self.assertIn("engram.slow_r_norm", out["engram_stats_eval"])
        out2 = e3._run_condition(model, dev, "true", plug="slow_only_matched", batch=4,
                                 use_amp=False, n_episodes=8)
        self.assertEqual(out2["plug"], "slow_only_matched")

    def test_learnability_gate_and_reading_rules(self):
        pt = _Pat(0)
        base = pt.base
        p_match_slow = base.copy()
        p_match_true = np.ones(512, dtype=bool)
        p_ref_true = pt.add(base, 374)                 # ~85%
        p_ref_slow = pt.add(base, 90)                  # ~30%
        p_det_true = pt.add(p_ref_true, 40)            # ~93% (extra 40 spread)
        p_det_slow = pt.add(p_ref_slow, 40)            # ~38%
        p_det_fast = p_det_true.copy()
        common = {"shuffled_memory": base, "no_write": base, "mask_key": base,
                  "noisy_key": base, "random_write": base, "gateoff": base}
        evs = {
            "2l-p0": _fake_eval({**common, "true": base}),
            "2l-p1": _fake_eval({**common, "true": base}),
            "e3-engram-replay": _fake_eval({**common, "true": p_ref_true,
                                            "slow_only": p_ref_slow, "fast_only": p_ref_true}),
            "e3-engram-matched": _fake_eval({**common, "true": p_match_true,
                                             "slow_only": p_match_slow,
                                             "fast_only": p_match_true}),
            "e3b-replay-detach": _fake_eval({**common, "true": p_det_true,
                                             "slow_only": p_det_slow, "fast_only": p_det_fast}),
        }
        # secondary arms at floor
        for a in e3b.SECONDARY_ARMS:
            evs[a] = _fake_eval({**common, "true": p_ref_true, "slow_only": p_ref_slow,
                                 "fast_only": p_ref_true})
        trains = {a: {"history": [{"ce_task": 0.5}, {"ce_task": 0.4}]} for a in e3b.NEW_ARMS}
        prim = e3b.primary_family(evs, e3b.PRIMARY)
        self.assertEqual(len(prim), 2)
        self.assertEqual(prim[f"{e3b.PRIMARY}_vs_{e3b.REF_REPLAY}__true"]["holm_m"], 2)
        self.assertTrue(prim[f"{e3b.PRIMARY}_vs_{e3b.REF_REPLAY}__true"]["informative_gain"])
        self.assertTrue(prim[f"{e3b.PRIMARY}_vs_{e3b.REF_MATCHED}__slow_only"]["informative_gain"])
        gate = e3b.learnability_gate(evs, trains)
        self.assertTrue(gate["any_learnable"])
        self.assertTrue(gate["crit_iv_plain_ref_at_floor"])
        rets = e3b.retention_guard(evs, e3b.PRIMARY)
        self.assertTrue(rets["healthy"])
        self.assertEqual(e3b.arm_reading(prim, True, True, e3b.PRIMARY), "DETACH_RESTORES_BOTH")
        self.assertEqual(e3b.arm_reading(prim, False, True, e3b.PRIMARY), "TASK_NOT_LEARNED_AT_MID")
        # E-B at floor: slow_only ~21% vs 12.5% -> formally cleared, below 25% floor
        p_floor_slow = pt.add(p_match_slow, 43)
        self.assertLess(float(p_floor_slow.mean()), 0.25)
        evs2 = dict(evs)
        evs2[e3b.PRIMARY] = _fake_eval({**common, "true": p_det_true,
                                        "slow_only": p_floor_slow, "fast_only": p_det_fast})
        prim2 = e3b.primary_family(evs2, e3b.PRIMARY)
        rec_b = prim2[f"{e3b.PRIMARY}_vs_{e3b.REF_MATCHED}__slow_only"]
        self.assertTrue(rec_b["cleared_gain"])
        self.assertFalse(rec_b["informative_gain"])
        self.assertEqual(e3b.arm_reading(prim2, True, True, e3b.PRIMARY),
                         "HARM_REMOVED_CONSOLIDATION_AT_FLOOR")
        # E-A cleared, E-B not cleared -> trade-off
        evs3 = dict(evs)
        evs3[e3b.PRIMARY] = _fake_eval({**common, "true": p_det_true,
                                        "slow_only": p_match_slow, "fast_only": p_det_true})
        prim3 = e3b.primary_family(evs3, e3b.PRIMARY)
        self.assertEqual(e3b.arm_reading(prim3, True, True, e3b.PRIMARY),
                         "HARM_REMOVED_CONSOLIDATION_LOST")
        # E-A not cleared -> harm persists
        evs4 = dict(evs)
        evs4[e3b.PRIMARY] = _fake_eval({**common, "true": p_ref_true,
                                        "slow_only": p_det_slow, "fast_only": p_det_true})
        prim4 = e3b.primary_family(evs4, e3b.PRIMARY)
        self.assertEqual(e3b.arm_reading(prim4, True, True, e3b.PRIMARY), "HARM_PERSISTS")
        self.assertEqual(e3b.classify_fast_reading(False), "TASK_NOT_LEARNED_AT_FAST")
        self.assertEqual(e3b.classify_fast_reading(True), "LEARNABLE_RUN_MID")

    def _write_fake_tree(self, tmp, evs_by_arm, budget="mid"):
        ed = tmp / "evals"
        rd = tmp / "refevals"
        ed.mkdir(parents=True, exist_ok=True)
        rd.mkdir(parents=True, exist_ok=True)
        for arm, ev in evs_by_arm.items():
            p = (rd if arm in e3b.E3_REFS else ed) / f"eval_{arm}.json"
            p.write_text(json.dumps(ev), encoding="utf-8")
        return ed, rd

    def test_summarize_cmd_evidence_paths(self):
        pt = _Pat(3)
        base = pt.base
        p_match_slow = base.copy()
        p_match_true = np.ones(512, dtype=bool)
        p_ref_true = pt.add(base, 374)
        p_ref_slow = pt.add(base, 90)
        p_det_true = pt.add(p_ref_true, 40)
        p_det_slow = pt.add(p_ref_slow, 40)
        common = {"shuffled_memory": base, "no_write": base, "mask_key": base,
                  "noisy_key": base, "random_write": base, "gateoff": base,
                  "wrong_value": base}
        evs = {
            "2l-p0": _fake_eval({**common, "true": base}),
            "2l-p1": _fake_eval({**common, "true": base}),
            "e3-engram-replay": _fake_eval({**common, "true": p_ref_true,
                                            "slow_only": p_ref_slow, "fast_only": p_ref_true}),
            "e3-engram-matched": _fake_eval({**common, "true": p_match_true,
                                             "slow_only": p_match_slow,
                                             "fast_only": p_match_true}),
            "e3b-replay-detach": _fake_eval({**common, "true": p_det_true,
                                             "slow_only": p_det_slow,
                                             "fast_only": p_det_true}),
        }
        for a in e3b.SECONDARY_ARMS:
            evs[a] = _fake_eval({**common, "true": p_ref_true, "slow_only": p_ref_slow,
                                 "fast_only": p_ref_true})
        tmp = Path(tempfile.mkdtemp())
        old = (e3b.evals_dir, e3b.ref_eval_path, e3b.results_paths, e3b.check_refs)
        old_train, old_train_new = e3b._load_ref_train, e3b._load_train
        try:
            ed, rd = self._write_fake_tree(tmp, evs)
            e3b.evals_dir = lambda budget: ed
            e3b.ref_eval_path = lambda budget, arm: rd / f"eval_{arm}.json"
            e3b.results_paths = lambda budget: (tmp / f"res_{budget}.json",
                                                tmp / f"res_{budget}.md")
            e3b.check_refs = lambda: {"ok": True, "ref_evals": {}, "e3_parent_hashes": {},
                                      "problems": []}
            e3b._load_ref_train = lambda budget, arm: {"history": [{"ce_task": 0.5},
                                                                    {"ce_task": 0.4}]}
            e3b._load_train = lambda budget, arm: {"completed": True, "step": 4883,
                                                   "target_steps": 4883, "tokens_seen": 20000768,
                                                   "train_seconds": 100.0, "tok_per_s": 1.0,
                                                   "peak_vram_mib": 300.0,
                                                   "history": [{"ce_task": 0.5},
                                                               {"ce_task": 0.4}]}
            res = e3b.summarize_cmd(SimpleNamespace(budget="mid", arms=None))
            self.assertEqual(res["verdict"]["reading"], "DETACH_RESTORES_BOTH")
            self.assertTrue((tmp / "res_mid.json").exists())
            md = (tmp / "res_mid.md").read_text(encoding="utf-8")
            self.assertIn("DETACH_RESTORES_BOTH", md)
            self.assertIn("e3b-replay-signal", md)
            self.assertEqual(res["primary_family"]["holm_m"], 2)
            self.assertEqual(len(res["arms"]), 7)
            self.assertTrue(res["retention_guard"][e3b.PRIMARY]["healthy"])
            # fast budget: reading is the fast learnability gate only
            res_f = e3b.summarize_cmd(SimpleNamespace(budget="fast", arms=None))
            self.assertEqual(res_f["verdict"]["reading"], "LEARNABLE_RUN_MID")
            # secondary arm clears both while primary fails -> needs replication
            evs2 = dict(evs)
            evs2[e3b.PRIMARY] = _fake_eval({**common, "true": p_ref_true,
                                            "slow_only": p_match_slow,
                                            "fast_only": p_ref_true})
            evs2["e3b-replay-signal"] = _fake_eval({**common, "true": p_det_true,
                                                    "slow_only": p_det_slow,
                                                    "fast_only": p_det_true})
            ed2, rd2 = self._write_fake_tree(tmp / "b", evs2)
            e3b.evals_dir = lambda budget: ed2
            e3b.ref_eval_path = lambda budget, arm: rd2 / f"eval_{arm}.json"
            res2 = e3b.summarize_cmd(SimpleNamespace(budget="mid", arms=None))
            self.assertEqual(res2["verdict"]["reading"],
                             "SECONDARY_ARM_CLEARS_BOTH_NEEDS_REPLICATION")
        finally:
            e3b.evals_dir, e3b.ref_eval_path, e3b.results_paths, e3b.check_refs = old
            e3b._load_ref_train = old_train
            e3b._load_train = old_train_new
            shutil.rmtree(tmp, ignore_errors=True)

    def test_snapshot_mid_isolation(self):
        tmp = Path(tempfile.mkdtemp())
        old = e3b.MID_DIR
        try:
            e3b.MID_DIR = tmp / "snap"
            man = e3b.snapshot_mid_cmd(SimpleNamespace(force=False))
            self.assertTrue((tmp / "snap" / "snapshot_manifest.json").exists())
            self.assertTrue((tmp / "snap" / man["code_snapshot"]).exists())
            self.assertEqual(man["module_sha256"], e3b._sha_or_none(Path(e3b.__file__)))
            self.assertIn("EXPLORATORY_MID_NOT_PREREGISTERED", man["label"])
            self.assertEqual(man["arms_trained"], list(e3b.NEW_ARMS))
            self.assertEqual(man["arms_reference_read_only"], list(e3b.E3_REFS))
            chk = e3b.check_mid_snapshot()
            self.assertEqual(chk["card_e3b"], e3b.CARD)
            p = tmp / "snap" / "snapshot_manifest.json"
            m2_ = json.loads(p.read_text(encoding="utf-8"))
            m2_["module_sha256"] = "0" * 64
            p.write_text(json.dumps(m2_), encoding="utf-8")
            with self.assertRaises(RuntimeError):
                e3b.check_mid_snapshot()
        finally:
            e3b.MID_DIR = old
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
