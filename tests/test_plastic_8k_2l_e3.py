"""CPU unit tests for E3 engram two-system replay-consolidation loop (card t_ae000ebd)."""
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


def _fake_rows(acc_pattern):
    """acc_pattern: list of 512 bools (64 episodes x 8 queries)."""
    rows = {"id": [], "book": [], "top1": [], "correct": []}
    k = 0
    for ep in range(64):
        for j in range(8):
            rows["id"].append(f"{ep:04d}_{j}")
            rows["book"].append(str(ep))
            v = int(bool(acc_pattern[k]))
            rows["top1"].append(v)
            rows["correct"].append(v)
            k += 1
    return rows


def _fake_eval(patterns, extra_plug=False):
    conds = {}
    for c, pat in patterns.items():
        conds[c] = {"condition": c, "rows": _fake_rows(pat),
                    "summary": {"top1_acc": float(np.mean(pat))}}
    return {"conditions": conds}


class TestLayoutAndTaskbed(unittest.TestCase):
    def test_layout_constants_and_gap(self):
        self.assertEqual(e3.EP_LEN, 512)
        self.assertEqual(e3.EP_CHUNKS, 2)
        self.assertEqual(e3.CTX, 256)
        self.assertEqual(e3.WRITE_END, 16)
        self.assertEqual(e3.CUE_START, 256)
        self.assertEqual(e3.CUE_END, 279)
        self.assertEqual(e3.FILLER_GAP_TOKENS, 239)
        self.assertEqual(e3.GAP_DISTANCE, 241)
        self.assertTrue(e3.WRITE_END < e3.CTX <= e3.CUE_START)
        self.assertEqual(e3.TOKENS_PER_STEP, 4096)
        self.assertTrue(e3._assert_layout())
        self.assertEqual(len(e3.LOSS_LOCAL), 8)
        self.assertEqual(e3.LOSS_LOCAL, [1, 4, 7, 10, 13, 16, 19, 22])
        all_ids = list(e3.KEY_IDS) + list(e3.VALUE_IDS) + [
            e3.FILL_ID, e3.WRITE_MARK_ID, e3.CUE_MARK_ID, e3.ASK_MARK_ID,
            e3.MASK_PARTIAL_ID, e3.SENT_ID]
        self.assertEqual(len(all_ids), len(set(all_ids)))
        self.assertTrue(all(0 <= i < e3.VOCAB for i in all_ids))
        self.assertEqual(len(e3.KEY_IDS), 8)
        self.assertEqual(len(e3.VALUE_IDS), 8)
        self.assertAlmostEqual(e3.CHANCE_TOP1, 0.125)

    def test_episode_structure_and_determinism(self):
        ep = e3.make_episode("train", 7, "true")
        ep2 = e3.make_episode("train", 7, "true")
        self.assertTrue(np.array_equal(ep["x"], ep2["x"]))
        self.assertTrue(np.array_equal(ep["gold"], ep2["gold"]))
        self.assertEqual(ep["x"].shape, (512,))
        self.assertEqual(int(ep["x"][0]), e3.WRITE_MARK_ID)
        # write pairs: [key, value] x 8, keys distinct, values in value ids
        keys = []
        for i in range(8):
            base = 1 + 2 * i
            k, v = int(ep["x"][base]), int(ep["x"][base + 1])
            self.assertIn(k, e3.KEY_IDS)
            self.assertIn(v, e3.VALUE_IDS)
            keys.append(k)
            self.assertEqual(v, int(e3.VALUE_IDS[int(ep["values"][i])]))
        self.assertEqual(len(set(keys)), 8)
        # filler gap between write phase and cue chunk
        self.assertTrue(all(int(t) == e3.FILL_ID for t in ep["x"][17:256]))
        # cue queries [CUE, key, SENT], gold = value of queried pair
        for j in range(8):
            q0 = e3.CUE_START + 3 * j
            self.assertEqual(int(ep["x"][q0]), e3.CUE_MARK_ID)
            self.assertEqual(int(ep["x"][q0 + 2]), e3.SENT_ID)
            p = int(ep["query_pairs"][j])
            self.assertEqual(int(ep["x"][q0 + 1]), e3.KEY_IDS[int(ep["keys"][p])])
            self.assertEqual(int(ep["gold"][j]), e3.VALUE_IDS[int(ep["values"][p])])
        # no value tokens in the cue chunk
        self.assertTrue(all(int(t) not in e3.VALUE_IDS for t in ep["x"][256:]))
        # fresh mapping across episodes (not identical)
        other = e3.make_episode("train", 8, "train_mix")
        self.assertFalse(np.array_equal(ep["values"], other["values"]))

    def test_cue_modes_and_variants(self):
        ep = e3.make_episode("dev", 3, "true")
        noisy = e3.make_episode("dev", 3, "noisy_key")
        mask = e3.make_episode("dev", 3, "mask_key")
        self.assertTrue(np.array_equal(ep["gold"], noisy["gold"]))
        self.assertTrue(np.array_equal(ep["gold"], mask["gold"]))
        # noisy: cue key is a different key symbol; mask: MASK_PARTIAL
        for j in range(8):
            q0 = e3.CUE_START + 3 * j
            self.assertEqual(int(ep["x"][q0 + 1]), e3.KEY_IDS[int(ep["keys"][int(ep["query_pairs"][j])])])
            self.assertIn(int(noisy["x"][q0 + 1]), e3.KEY_IDS)
            self.assertNotEqual(int(noisy["x"][q0 + 1]), int(ep["x"][q0 + 1]))
            self.assertEqual(int(mask["x"][q0 + 1]), e3.MASK_PARTIAL_ID)
        sm = e3.make_shuffled_memory_episode(ep)
        for i in range(8):
            base = 1 + 2 * i
            self.assertEqual(int(sm["x"][base]), int(ep["x"][base]))
            self.assertEqual(int(sm["x"][base + 1]),
                             e3.VALUE_IDS[int(ep["values"][(i + 1) % 8])])
        rw = e3.make_random_write_episode(ep)
        self.assertTrue(np.array_equal(rw["gold"], ep["gold"]))
        nw = e3.make_no_write_episode(ep)
        self.assertTrue(all(int(t) == e3.FILL_ID for t in nw["x"][:256]))
        self.assertTrue(np.array_equal(nw["gold"], ep["gold"]))
        self.assertTrue(np.array_equal(nw["x"][256:], ep["x"][256:]))

    def test_train_dev_split_disjoint_and_probe(self):
        train_d = {e3.make_episode("train", i, "train_mix")["x"].tobytes() for i in range(200)}
        dev_d = {e3.make_episode("dev", i, "true")["x"].tobytes() for i in range(64)}
        self.assertEqual(len(train_d & dev_d), 0)
        probe = e3.compute_probe()
        self.assertEqual(probe["chunk1_value_tokens"], 0)
        self.assertLess(probe["cue_lookup_top1_acc_half_split"], 2 * e3.CHANCE_TOP1)
        self.assertLess(probe["chunk1_markov_order2_top1_acc"], 2 * e3.CHANCE_TOP1)


class TestArmsAndModels(unittest.TestCase):
    def test_arms_params_and_breakdown(self):
        self.assertEqual(tuple(e3.ARMS), ("2l-p0", "2l-p1", "e3-engram-replay",
                                          "e3-engram-matched"))
        self.assertEqual(len(e3.NEW_ARMS), 2)
        b = e3.analytic_param_breakdown("e3-engram-replay")
        self.assertEqual(b["total"], 7066922)
        self.assertEqual(b["engram"], 280106)
        self.assertEqual(b["total"], e3.efficiency_spec()["engram_total_params"])
        self.assertEqual(e3.analytic_param_breakdown("2l-p0")["total"], 6786816)
        self.assertEqual(e3.analytic_param_breakdown("2l-p1")["total"], 7574800)
        self.assertEqual(e3.analytic_param_breakdown("2l-p1")["plastic"], 787984)
        # full-size engram model matches analytic count; 2l-p0 too
        m, _ = e3.build_model("e3-engram-replay", seed=e3.SEED)
        self.assertEqual(m.num_params(), b["total"])
        self.assertEqual(m.n_added_params(), b["engram"])
        p0, _ = e3.build_model("2l-p0", seed=e3.SEED)
        self.assertEqual(p0.num_params(), 6786816)
        p1, _ = e3.build_model("2l-p1", seed=e3.SEED)
        self.assertEqual(p1.num_params(), 7574800)
        self.assertEqual(p1.n_added_params(), 787984)
        del m, p0, p1

    def test_backbone_init_bitwise_equal_to_plain(self):
        p0, _ = e3.build_model("2l-p0", tiny=True, seed=e3.SEED)
        en, _ = e3.build_model("e3-engram-replay", tiny=True, seed=e3.SEED)
        s0, s1 = p0.state_dict(), en.state_dict()
        n_common = 0
        for k, v in s0.items():
            self.assertIn(k, s1)
            self.assertTrue(torch.equal(v, s1[k]), f"backbone param {k} differs")
            n_common += 1
        self.assertGreater(n_common, 10)
        self.assertTrue(any(k.startswith("engram.") for k in s1))
        # engram params identical between replay and matched arms (same init)
        mch, _ = e3.build_model("e3-engram-matched", tiny=True, seed=e3.SEED)
        sm = mch.state_dict()
        for k, v in s1.items():
            if k.startswith("engram."):
                self.assertTrue(torch.equal(v, sm[k]), f"engram init differs {k}")
        # tiny params < full params
        self.assertLess(en.num_params(), 7066922)

    def test_engram_bank_novelty_and_sparse_geometry(self):
        model, cfg = e3.build_model("e3-engram-replay", tiny=True, seed=e3.SEED)
        model.eval()
        ep = e3.make_episode("dev", 0, "true")
        xs = torch.from_numpy(ep["x"]).long().unsqueeze(0)
        with torch.no_grad():
            _l0, _h0, st0, ls0 = model.forward_chunk(xs[:, :e3.CTX], state=None)
            est0 = ls0["engram"]
            _l1, _h1, st1, ls1 = model.forward_chunk(xs[:, e3.CTX:], state=st0)
            est1 = ls1["engram"]
        self.assertEqual(est0["n_writes"], 8)
        self.assertGreaterEqual(est0["n_alloc"], 6)
        self.assertEqual(est0["n_alloc"] + est0["n_overwrite"], 8)
        engr = st0["engram"]
        self.assertEqual(float(engr["occ"].sum()), float(est0["n_alloc"]))
        occ_mask = engr["occ"][0] > 0.5
        keys = engr["keys"][0][occ_mask]
        n_act = int(occ_mask.sum())
        supp = (keys.abs() > 1e-8).float().sum(-1)
        self.assertTrue(all(int(s) == cfg["engram"]["kwta"] for s in supp))
        self.assertTrue(torch.allclose(keys.norm(dim=-1), torch.ones(n_act), atol=1e-4))
        cos = keys @ keys.T
        off = cos[~torch.eye(n_act, dtype=torch.bool)]
        self.assertLess(float(off.mean()), 0.6)
        # value codes unit norm
        vals = engr["vals"][0][occ_mask]
        self.assertTrue(torch.allclose(vals.norm(dim=-1), torch.ones(n_act), atol=1e-4))
        # retrieval at true cue positions: high s_max (exact content match) and open gate
        self.assertGreater(est1["read_s_max"], 0.9)
        self.assertGreater(est1["read_gate"], 0.2)
        self.assertLessEqual(est1["read_gate"], 1.0)
        # nonzero readout injected
        self.assertGreater(est1["total_r_norm"], 1e-4)
        # gate off => engram contributes exactly zero (matches plain backbone outputs)
        p0, _ = e3.build_model("2l-p0", tiny=True, seed=e3.SEED)
        p0.eval()
        with torch.no_grad():
            _a, h0, _s, _ = p0.forward_chunk(xs[:, :e3.CTX], state=None)
            _b, h1p, _s, _ = p0.forward_chunk(xs[:, e3.CTX:], state=None)
            _c, _h, stg, _ = model.forward_chunk(xs[:, :e3.CTX], state=None,
                                                 flags={"gate": "off"})
            lg1, h1g, _st, _ = model.forward_chunk(xs[:, e3.CTX:], state=stg,
                                                   flags={"gate": "off"})
        self.assertTrue(torch.allclose(h1g, h1p, atol=1e-5, rtol=1e-4))

    def test_replay_consolidation_and_matched_control(self):
        model, cfg = e3.build_model("e3-engram-replay", tiny=True, seed=e3.SEED)
        mch, _ = e3.build_model("e3-engram-matched", tiny=True, seed=e3.SEED)
        model.eval()
        mch.eval()
        ep = e3.make_episode("dev", 1, "true")
        xs = torch.from_numpy(ep["x"]).long().unsqueeze(0)
        with torch.no_grad():
            _l, _h, st, ls = model.forward_chunk(xs[:, :e3.CTX], state=None)
            _l, _h, stm, lsm = mch.forward_chunk(xs[:, :e3.CTX], state=None)
        est = ls["engram"]
        self.assertGreater(est["replay_cos"], 0.25)
        self.assertLess(est["replay_mse"], 1.0)
        engr = st["engram"]
        engrm = stm["engram"]
        self.assertGreater(float(engr["w2"].norm()), 0.0)
        self.assertGreater(float(engrm["w2"].norm()), 0.0)
        # slow consolidated readout matches stored values for replay arm, not matched arm
        def _slow_cos(st_):
            e = st_["engram"]
            q = e["keys"][0]
            feat = q @ model.engram.slow_w1
            pred = feat @ e["w2"][0]
            return float(((pred * e["vals"][0]).sum(-1) /
                          (pred.norm(dim=-1) * e["vals"][0].norm(dim=-1) + 1e-8)).mean())
        c_en = _slow_cos(st)
        c_m = _slow_cos(stm)
        self.assertGreater(c_en, 0.25)
        self.assertGreater(c_en - c_m, 0.2)
        # flags change outputs accordingly: slow_only (fast off) still nonzero readout;
        # slow_off (fast only) nonzero; gateoff zero (checked above)
        with torch.no_grad():
            _l, _h, st_a, _ = model.forward_chunk(xs[:, :e3.CTX], state=None)
            _l, _h, st_s, ls_s = model.forward_chunk(xs[:, e3.CTX:], state=st_a,
                                                     flags={"fast": "off"})
            _l, _h, st_f, ls_f = model.forward_chunk(xs[:, e3.CTX:], state=st_a,
                                                     flags={"slow": "off"})
        self.assertGreater(ls_s["engram"]["total_r_norm"], 0.0)
        self.assertGreater(ls_f["engram"]["total_r_norm"], 0.0)
        self.assertGreater(ls_s["engram"]["slow_r_norm"], 0.0)
        self.assertAlmostEqual(ls_f["engram"]["slow_r_norm"], 0.0, places=6)

    def test_forward_backward_tiny_all_arms(self):
        x_np, gold_np, _eps = e3.build_train_batch(0)
        for arm in e3.ARMS:
            model, cfg = e3.build_model(arm, tiny=True, seed=e3.SEED)
            model.train()
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
            opt.zero_grad(set_to_none=True)
            loss, info = e3.e3_step_loss(model, x_np[:2], gold_np[:2], torch.device("cpu"))
            self.assertTrue(np.isfinite(float(info["ce_task"])))
            loss.backward()
            named = dict(model.named_parameters())
            if arm in e3.ENGRAM_ARMS:
                for k in ("engram.w_k.weight", "engram.w_v.weight", "engram.w_out.weight",
                          "engram.gate_mlp.2.weight"):
                    self.assertIsNotNone(named[k].grad, k)
                    self.assertGreater(float(named[k].grad.abs().sum()), 0.0, k)
            opt.step()
            # two-chunk forward with state works
            model.eval()
            with torch.no_grad():
                xb = torch.from_numpy(x_np[:2]).long()
                l0, _h0, state, _ = model.forward_chunk(xb[:, :e3.CTX], state=None)
                l1, _h1, _s, _ = model.forward_chunk(xb[:, e3.CTX:], state=state)
            self.assertEqual(tuple(l1.shape), (2, e3.CTX, e3.VOCAB))

    def test_eval_conditions_tiny(self):
        model, _ = e3.build_model("e3-engram-replay", tiny=True, seed=e3.SEED)
        dev = torch.device("cpu")
        for cond in ("true", "shuffled_memory", "random_write", "no_write", "noisy_key",
                     "mask_key"):
            out = e3._run_condition(model, dev, cond, plug=None, batch=4,
                                    use_amp=False, n_episodes=8)
            self.assertEqual(out["n_queries"], 8 * e3.Q_PER_EP)
            self.assertEqual(len(out["rows"]["id"]), 8 * e3.Q_PER_EP)
            if cond == "true":
                self.assertIn("wrong_value_control", out)
                self.assertEqual(len(out["wrong_value_control"]["rows"]["id"]), 64)
        out = e3._run_condition(model, dev, "true", plug="fast_off", batch=4,
                                use_amp=False, n_episodes=8)
        self.assertEqual(out["plug"], "fast_off")
        self.assertIn("engram.slow_r_norm", out["engram_stats_eval"])


class TestBudgetsRulesConfig(unittest.TestCase):
    def test_budgets_labels_and_lr(self):
        bf, bm = e3.budget_spec("fast"), e3.budget_spec("mid")
        self.assertEqual(bf["steps"], 300)
        self.assertEqual(bf["tokens_total"], 1228800)
        self.assertTrue(bf["pre_registered"])
        self.assertIn("FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE", bf["evidence_label"])
        self.assertEqual(bm["steps"], 4883)
        self.assertEqual(bm["tokens_total"], 20000768)
        self.assertFalse(bm["pre_registered"])
        self.assertIn("EXPLORATORY_MID_NOT_PREREGISTERED", bm["evidence_label"])
        self.assertEqual(e3.lr_at_step(0, 300, 30), p8.LR / 30.0)
        self.assertAlmostEqual(e3.lr_at_step(30, 300, 30), p8.LR, places=7)
        self.assertAlmostEqual(e3.lr_at_step(300, 300, 30), p8.LR_MIN, places=7)

    def test_efficiency_numbers(self):
        eff = e3.efficiency_spec()
        self.assertEqual(eff["engram_added_params"], 280106)
        self.assertEqual(eff["dense_parent_added_params"], 787984)
        self.assertLess(eff["engram_added_params"], eff["dense_parent_added_params"])
        self.assertLess(eff["engram_flops_per_token_amortized"],
                        eff["dense_parent_plastic_flops_per_token"])
        self.assertLess(eff["engram_total_flops_per_token"],
                        eff["dense_parent_total_flops_per_token"])
        self.assertLess(eff["engram_added_flops_ratio_vs_dense_plastic"], 0.1)
        self.assertEqual(eff["engram_fast_bank_state_floats_active_8slots"], 640)
        self.assertEqual(eff["engram_slow_state_floats_per_episode"], 1024)
        self.assertEqual(eff["dense_parent_fast_state_floats"], 32768)

    def test_reading_rules_and_retention(self):
        # fabricate 64-episode x 8-query = 512 row patterns
        n = 64 * 8
        rng = np.random.default_rng(0)
        pat_A_true = rng.random(n) < 0.90
        pat_plain = rng.random(n) < 0.125
        pat_B_true = pat_A_true & (rng.random(n) < 0.95)   # matched control slightly worse
        pat_B_slow = rng.random(n) < 0.125
        pat_A_slow = pat_A_true & (rng.random(n) < 0.85)
        pat_A_fast = pat_A_true & (rng.random(n) < 0.90)
        pat_shuf = rng.random(n) < 0.125
        pat_no = rng.random(n) < 0.125
        pat_mask = rng.random(n) < 0.125
        pat_noisy = rng.random(n) < 0.15
        common = {"shuffled_memory": pat_shuf, "no_write": pat_no, "mask_key": pat_mask,
                  "noisy_key": pat_noisy, "random_write": pat_shuf}
        evs = {
            "2l-p0": _fake_eval({**common, "true": pat_plain}),
            "2l-p1": _fake_eval({**common, "true": pat_plain}),
            "e3-engram-replay": _fake_eval({**common, "true": pat_A_true,
                                            "slow_only": pat_A_slow,
                                            "fast_only": pat_A_fast}),
            "e3-engram-matched": _fake_eval({**common, "true": pat_B_true,
                                             "slow_only": pat_B_slow,
                                             "fast_only": pat_B_true}),
        }
        trains = {"e3-engram-replay": {"history": [{"ce_task": 0.5}, {"ce_task": 0.4}]},
                  "e3-engram-matched": {"history": [{"ce_task": 0.5}, {"ce_task": 0.4}]}}
        prim = e3.primary_family(evs)
        self.assertEqual(len(prim), 4)
        for rec in prim.values():
            self.assertTrue(rec["cleared_gain"], rec["comparison"])
        gate = e3.learnability_gate(evs, trains)
        self.assertTrue(gate["any_learnable"])
        ret = e3.retention_guard(evs)
        self.assertTrue(ret["healthy"])
        reading = e3.classify_reading(prim, True, retention_ok=True)
        self.assertEqual(reading, "ENGRAM_REPLAY_CONSOLIDATION_PRIMARY_SUPPORTED")
        self.assertEqual(e3.classify_fast_reading(False), "TASK_NOT_LEARNED_AT_FAST")
        self.assertEqual(e3.classify_reading(prim, False), "TASK_NOT_LEARNED_AT_MID")
        # a floor arm does not pass the gate
        evs_floor = {
            "e3-engram-replay": _fake_eval({"true": pat_plain,
                                            "shuffled_memory": pat_plain,
                                            "no_write": pat_plain}),
            "e3-engram-matched": _fake_eval({"true": pat_plain,
                                             "shuffled_memory": pat_plain,
                                             "no_write": pat_plain}),
        }
        gate2 = e3.learnability_gate(evs_floor, {})
        self.assertFalse(gate2["any_learnable"])
        # floor guard: formally cleared but both arms near chance -> informative False,
        # reading reports consolidation at floor (delivery still informative)
        prim_floor_cons = {
            f"{e3.PRIMARY}_vs_{e3.PLAIN_REF}__true": {"cleared_gain": True,
                                                       "informative_gain": True,
                                                       "above_floor_2x_chance": True,
                                                       "direction": "gain",
                                                       "ci_cluster_excludes_zero": True,
                                                       "holm_adjusted_p": 0.0},
            f"{e3.PRIMARY}_vs_{e3.DENSE_REF}__true": {"cleared_gain": True,
                                                       "informative_gain": True,
                                                       "above_floor_2x_chance": True,
                                                       "direction": "gain",
                                                       "ci_cluster_excludes_zero": True,
                                                       "holm_adjusted_p": 0.0},
            f"{e3.PRIMARY}_vs_{e3.MATCHED}__slow_only": {"cleared_gain": True,
                                                          "informative_gain": False,
                                                          "above_floor_2x_chance": False,
                                                          "direction": "gain",
                                                          "ci_cluster_excludes_zero": True,
                                                          "holm_adjusted_p": 0.0},
            f"{e3.PRIMARY}_vs_{e3.MATCHED}__true": {"cleared_gain": False,
                                                     "informative_gain": False,
                                                     "above_floor_2x_chance": True,
                                                     "direction": "tie",
                                                     "ci_cluster_excludes_zero": False,
                                                     "holm_adjusted_p": 1.0},
        }
        self.assertEqual(e3.classify_reading(prim_floor_cons, True, retention_ok=True),
                         "ENGRAM_DELIVERY_SUPPORTED_CONSOLIDATION_AT_FLOOR_UNINFORMATIVE")
        self.assertEqual(e3._eval_flags("slow_only_matched"),
                         {"fast": "off", "slow_amp": "match"})
        self.assertEqual(e3._eval_flags("fast_off"), {"fast": "off"})

    def test_config_mirror_matches_module(self):
        cfg = json.loads(e3.CONFIG_MIRROR.read_text(encoding="utf-8"))
        self.assertEqual(cfg["card"], e3.CARD)
        self.assertEqual(cfg["schema"], "plastic_8k_2l_e3_config_v1")
        tb = cfg["taskbed"]
        ts = e3.taskbed_spec()
        for k in ("ep_len", "ep_chunks", "ctx", "episodes_per_step", "tokens_per_step",
                  "n_pairs", "pair_len", "q_per_ep", "q_len", "key_symbols", "value_symbols",
                  "write_mark_pos", "write_start", "write_end", "cue_start", "cue_end",
                  "filler_gap_tokens", "gap_distance", "loss_global", "loss_local",
                  "dev_episodes", "train_seed", "dev_seed", "chance_top1",
                  "supervised_tokens_per_step"):
            self.assertEqual(tb[k], ts[k], k)
        self.assertEqual(tb["cue_modes"], list(e3.CUE_MODES))
        self.assertEqual(tb["cue_train_probs"], list(e3.CUE_TRAIN_PROBS))
        en = cfg["engram"]
        es = e3.engram_spec()
        self.assertEqual(en["d_k"], es["dk"])
        self.assertEqual(en["kwta"], es["kwta"])
        self.assertEqual(en["d_v"], es["dv"])
        self.assertEqual(en["n_slots"], es["n_slots"])
        for k in ("cleanup_k", "topk_read", "temp", "gate_hidden", "slow_rank",
                  "replay_steps", "replay_lr", "slow_w1_std", "tau_alloc",
                  "tau_overwrite", "slow_scale_init"):
            self.assertEqual(en[k], es[k], k)
        for arm in e3.ARMS:
            self.assertEqual(cfg["arms"][arm]["params"],
                             e3.analytic_param_breakdown(arm)["total"], arm)
            self.assertEqual(cfg["arms"][arm]["layout"], e3.ARM_SPECS[arm]["layout"], arm)
        self.assertEqual(cfg["budgets"]["fast"]["steps"], 300)
        self.assertEqual(cfg["budgets"]["mid"]["steps"], 4883)
        self.assertEqual(cfg["budgets"]["fast"]["label"],
                         cfg["budgets"]["fast"]["label"])
        self.assertEqual(cfg["primary_endpoint"]["holm_m"], e3.HOLM_M)
        got = [list(x) for x in cfg["primary_endpoint"]["comparisons"]]
        want = [[a, b, c] for a, b, c, _ in e3.PRIMARY_COMPARISONS]
        self.assertEqual(got, want)
        eff = cfg["efficiency_claim_pre_registered"]
        self.assertEqual(eff["engram_added_params"], 280106)
        self.assertEqual(eff["dense_parent_added_params"], 787984)
        self.assertEqual(eff["engram_added_flops_per_token_amortized"],
                         e3.efficiency_spec()["engram_flops_per_token_amortized"])

    def test_frozen_ruler_unchanged(self):
        meta = json.loads(p8.DEV_META.read_text(encoding="utf-8"))
        self.assertTrue(meta["tasks_sha256"].startswith("013f9f75d411f01f"))

    def test_snapshot_mid_isolation(self):
        tmp = Path(tempfile.mkdtemp())
        old = e3.MID_DIR
        try:
            e3.MID_DIR = tmp / "snap"
            man = e3.snapshot_mid_cmd(SimpleNamespace(force=False))
            self.assertTrue((tmp / "snap" / "snapshot_manifest.json").exists())
            self.assertTrue((tmp / "snap" / man["code_snapshot"]).exists())
            self.assertEqual(man["module_sha256"], e3.sha_or_none(Path(e3.__file__)))
            self.assertIn("EXPLORATORY_MID_NOT_PREREGISTERED", man["label"])
            chk = e3.check_mid_snapshot()
            self.assertEqual(chk["card"], e3.CARD)
            # tampered manifest -> module mismatch raises
            p = tmp / "snap" / "snapshot_manifest.json"
            m2_ = json.loads(p.read_text(encoding="utf-8"))
            m2_["module_sha256"] = "0" * 64
            p.write_text(json.dumps(m2_), encoding="utf-8")
            with self.assertRaises(RuntimeError):
                e3.check_mid_snapshot()
        finally:
            e3.MID_DIR = old
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
