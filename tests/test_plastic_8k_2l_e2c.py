"""CPU unit tests for E2c in-model associative recall bridge (card t_7da4e6d9)."""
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
import plastic_8k_2l_e2 as e2  # noqa: E402
import plastic_8k_2l_e2c as e2c  # noqa: E402
import stats_conventions as sc  # noqa: E402


class TestLayoutAndTaskbed(unittest.TestCase):
    def test_layout_constants_and_gap(self):
        self.assertEqual(e2c.EP_LEN, 512)
        self.assertEqual(e2c.EP_CHUNKS, 2)
        self.assertEqual(e2c.CTX, 256)
        self.assertEqual(e2c.WRITE_END, 32)
        self.assertEqual(e2c.CUE_START, 344)
        self.assertEqual(e2c.CUE_END, 391)
        self.assertEqual(e2c.FILLER_GAP_TOKENS, 311)
        self.assertEqual(e2c.GAP_DISTANCE, 313)
        self.assertGreater(e2c.FILLER_GAP_TOKENS, e2c.CTX)
        self.assertGreater(e2c.GAP_DISTANCE, e2c.CTX)
        self.assertEqual(len(e2c.LOSS_LOCAL), 16)
        self.assertEqual(e2c.LOSS_LOCAL[:4], [91, 92, 97, 98])
        self.assertEqual(e2c.LOSS_LOCAL[-2:], [133, 134])
        self.assertEqual(e2c.TOKENS_PER_STEP, 4096)
        self.assertTrue(e2c._assert_layout())
        # symbol table disjoint + inside vocab
        all_ids = list(e2c.KEY_IDS) + list(e2c.VALUE_IDS) + [
            e2c.FILL_ID, e2c.WRITE_MARK_ID, e2c.CUE_MARK_ID, e2c.ASK_MARK_ID,
            e2c.MASK_PARTIAL_ID, e2c.SENT_ID]
        self.assertEqual(len(all_ids), len(set(all_ids)))
        self.assertTrue(all(0 <= i < e2c.VOCAB for i in all_ids))
        self.assertEqual(len(e2c.KEY_IDS), 8)
        self.assertEqual(len(e2c.VALUE_IDS), 16)

    def test_episode_structure_and_determinism(self):
        ep = e2c.make_episode("train", 7, "train_mix")
        self.assertEqual(ep["x"].shape, (512,))
        self.assertEqual(ep["x"].dtype, np.int64)
        self.assertEqual(int(ep["x"][0]), e2c.WRITE_MARK_ID)
        # write pairs: k0 k1 v0 v1 x 8, keys distinct
        keys_seen = set()
        for i in range(8):
            base = 1 + 4 * i
            k0, k1 = int(ep["x"][base]), int(ep["x"][base + 1])
            self.assertIn(k0, e2c.KEY_IDS)
            self.assertIn(k1, e2c.KEY_IDS)
            keys_seen.add((k0, k1))
            self.assertIn(int(ep["x"][base + 2]), e2c.VALUE_IDS)
            self.assertIn(int(ep["x"][base + 3]), e2c.VALUE_IDS)
        self.assertEqual(len(keys_seen), 8)
        # filler gap between write end (32) and cue start (344)
        gap = ep["x"][33:344]
        self.assertEqual(len(gap), 311)
        self.assertTrue(np.all(gap == e2c.FILL_ID))
        # cue chunk contains zero value tokens and zero gold leaks
        chunk1 = ep["x"][256:]
        self.assertFalse(any(int(t) in set(e2c.VALUE_IDS) for t in chunk1))
        self.assertEqual(ep["x"][344], e2c.CUE_MARK_ID)
        # 8 queries, one per written pair
        self.assertEqual(sorted(int(p) for p in ep["query_pairs"]), list(range(8)))
        self.assertEqual(len(ep["gold"]), 16)
        for j in range(8):
            q0 = 344 + 6 * j
            self.assertEqual(int(ep["x"][q0 + 1 + 2]), e2c.ASK_MARK_ID)
            self.assertEqual(int(ep["x"][q0 + 4]), e2c.SENT_ID)
            self.assertEqual(int(ep["x"][q0 + 5]), e2c.SENT_ID)
            self.assertIn(int(ep["x"][q0 + 1]), e2c.KEY_IDS + [e2c.MASK_PARTIAL_ID])
            p = int(ep["query_pairs"][j])
            self.assertEqual(ep["gold"][2 * j], int(e2c.VALUE_IDS[ep["values"][p][0]]))
            self.assertEqual(ep["gold"][2 * j + 1], int(e2c.VALUE_IDS[ep["values"][p][1]]))
        # determinism
        ep2 = e2c.make_episode("train", 7, "train_mix")
        self.assertTrue(np.array_equal(ep["x"], ep2["x"]))
        self.assertEqual(ep["gold"], ep2["gold"])

    def test_cue_modes(self):
        for mode, ct in (("true", 0), ("partial", 1), ("noisy", 2)):
            ep = e2c.make_episode("dev", 3, mode)
            self.assertTrue(np.all(ep["cue_types"] == ct))
            for j in range(8):
                q0 = 344 + 6 * j
                p = int(ep["query_pairs"][j])
                ck = [int(ep["x"][q0 + 1]), int(ep["x"][q0 + 2])]
                ok = [int(e2c.KEY_IDS[ep["keys"][p][0]]), int(e2c.KEY_IDS[ep["keys"][p][1]])]
                if mode == "true":
                    self.assertEqual(ck, ok)
                elif mode == "partial":
                    self.assertEqual(ck.count(e2c.MASK_PARTIAL_ID), 1)
                    self.assertEqual(sum(a == b for a, b in zip(ck, ok)), 1)
                else:
                    self.assertEqual(sum(a == b for a, b in zip(ck, ok)), 1)
                    self.assertNotIn(e2c.MASK_PARTIAL_ID, ck)
        # train_mix uses all three types over a sample
        types = set()
        for i in range(40):
            types |= set(int(t) for t in e2c.make_episode("train", i, "train_mix")["cue_types"])
        self.assertEqual(types, {0, 1, 2})

    def test_shuffled_memory_derangement(self):
        ep = e2c.make_episode("dev", 5, "true")
        sh = e2c.make_shuffled_memory_episode(ep)
        self.assertEqual(sh["gold"], ep["gold"])
        self.assertTrue(np.array_equal(sh["x"][:33], sh["x"][:33]))
        # cue chunk unchanged
        self.assertTrue(np.array_equal(sh["x"][256:], ep["x"][256:]))
        for i in range(8):
            base = 1 + 4 * i
            self.assertTrue(np.array_equal(sh["x"][base:base + 2], ep["x"][base:base + 2]))
            self.assertFalse(np.array_equal(sh["x"][base + 2:base + 4], ep["x"][base + 2:base + 4]))
            src = ep["values"][(i + 1) % 8]
            self.assertEqual([int(t) for t in sh["x"][base + 2:base + 4]],
                             [int(e2c.VALUE_IDS[src[0]]), int(e2c.VALUE_IDS[src[1]])])

    def test_train_dev_split_disjoint_and_probe(self):
        tr = {e2c.make_episode("train", i, "train_mix")["x"].tobytes() for i in range(200)}
        dv = {e2c.make_episode("dev", i, "true")["x"].tobytes() for i in range(200)}
        self.assertEqual(len(tr & dv), 0)
        probe = e2c.compute_probe()
        self.assertEqual(probe["chunk1_value_tokens"], 0)
        self.assertLess(probe["cue_lookup_top1_acc_half_split"], 2 * e2c.CHANCE_TOP1)
        self.assertLess(probe["chunk1_markov_order2_top1_acc"], 2 * e2c.CHANCE_TOP1)
        self.assertAlmostEqual(e2c.CHANCE_TOP1, 1 / 16)
        self.assertAlmostEqual(e2c.CHANCE_FULL, 1 / 256)


class TestArmsBudgetsRules(unittest.TestCase):
    def test_arms_and_params(self):
        self.assertEqual(e2c.NEW_ARMS, ("2l-p1-e2-d512k16", "2l-p1-e2-d256k16"))
        self.assertLessEqual(len(e2c.NEW_ARMS), 3)
        self.assertEqual(e2c.REUSED_DEFS, ("2l-p0", "2l-p0-wide", "2l-p1"))
        self.assertEqual(set(e2c.ARMS), set(e2c.NEW_ARMS) | set(e2c.REUSED_DEFS))
        self.assertEqual(e2c.PRIMARY_COMPARISONS,
                         (("2l-p1-e2-d512k16", "2l-p1"), ("2l-p1-e2-d512k16", "2l-p0-wide")))
        # parent defs match E2b/parent definitions unchanged
        for arm in e2c.REUSED_DEFS:
            for k in ("layout", "kind", "d_ff", "params"):
                self.assertEqual(e2c.ARM_SPECS[arm][k], e2.ARM_SPECS[arm][k], (arm, k))
        for arm in e2c.ARMS:
            self.assertEqual(e2c.analytic_param_breakdown(arm)["total"], e2c.ARM_SPECS[arm]["params"])
        d512 = e2c.ARM_SPECS["2l-p1-e2-d512k16"]["params"]
        wide = e2c.ARM_SPECS["2l-p0-wide"]["params"]
        self.assertEqual(d512 - wide, 16)
        # geometry ratios
        L = e2c.arm_layout("2l-p1-e2-d512k16")
        self.assertEqual((L["dk"], L["kwta"]), (512, 16))
        L = e2c.arm_layout("2l-p1-e2-d256k16")
        self.assertEqual((L["dk"], L["kwta"]), (256, 16))
        L = e2c.arm_layout("2l-p1")
        self.assertEqual((L["dk"], L["kwta"]), (64, 32))

    def test_build_model_and_geo(self):
        for arm in e2c.ARMS:
            m, cfg = e2c.build_model(arm)
            self.assertEqual(m.num_params(), e2c.ARM_SPECS[arm]["params"], arm)
            self.assertEqual(m.head.weight.data_ptr(), m.tok_emb.weight.data_ptr())
            if e2c.ARM_SPECS[arm]["kind"] == "bio":
                self.assertEqual(cfg["plastic_dk"], e2c.ARM_SPECS[arm]["dk"])
                self.assertEqual(cfg["plastic_kwta"], e2c.ARM_SPECS[arm]["kwta"])
                self.assertEqual(len(m.plastic), 2)
            del m
        # reused defs bitwise equal to parent E2b build
        for arm in e2c.REUSED_DEFS:
            m, _ = e2c.build_model(arm)
            mp, _ = e2.build_model(arm)
            for (na, pa), (nb, pb) in zip(m.named_parameters(), mp.named_parameters()):
                self.assertEqual(na, nb)
                self.assertTrue(torch.equal(pa.detach(), pb.detach()), (arm, na))
            del m, mp
        # new-arm backbones bitwise equal to parent 2l-p1 skeleton
        m_ref, _ = m2.build_model("2l-p1")
        ref = {k: v.detach().clone() for k, v in m_ref.named_parameters()}
        del m_ref
        for arm in e2c.NEW_ARMS:
            m, _ = e2c.build_model(arm)
            for name, p in m.named_parameters():
                if "plastic." in name:
                    continue
                self.assertTrue(torch.equal(p.detach(), ref[name]), (arm, name))
            del m

    def test_budgets_labels_and_lr(self):
        self.assertEqual(e2c.DEFAULT_BUDGET, "fast")
        f, mid = e2c.budget_spec("fast"), e2c.budget_spec("mid")
        self.assertEqual((f["steps"], f["tokens_total"], f["warmup"]), (300, 1228800, 30))
        self.assertTrue(f["pre_registered"])
        self.assertIn("FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE", f["evidence_label"])
        self.assertEqual((mid["steps"], mid["tokens_total"], mid["warmup"]),
                         (4883, 20000768, 300))
        self.assertFalse(mid["pre_registered"])
        self.assertIn("EXPLORATORY_MID_NOT_PREREGISTERED", mid["evidence_label"])
        self.assertEqual(mid["seed"], 20261224)
        self.assertAlmostEqual(e2c.lr_at_step(0, 4883, 300), p8.LR / 300, places=9)
        self.assertAlmostEqual(e2c.lr_at_step(299, 4883, 300), p8.LR, places=9)
        self.assertAlmostEqual(e2c.lr_at_step(4882, 4883, 300), p8.LR_MIN, places=5)

    def test_reading_rules_and_mid_snapshot(self):
        self.assertEqual(e2c.classify_fast_reading(True), "LEARNABLE_RUN_MID")
        self.assertEqual(e2c.classify_fast_reading(False), "TASK_NOT_LEARNED_AT_FAST")
        self.assertEqual(e2c.relabel_post_gate(
            "SPARSE_KEY_GEOMETRY_SUPPORTED_IN_MODEL_CANDIDATE_FOR_E3", False),
            "POST_GATE_MID_GEOMETRY_GAIN_DIAGNOSTIC_ONLY")
        self.assertEqual(e2c.relabel_post_gate("CODE_GEOMETRY_NO_GAIN_IN_MODEL", False),
                         "CODE_GEOMETRY_NO_GAIN_IN_MODEL_POST_GATE_DIAGNOSTIC")
        self.assertEqual(e2c.relabel_post_gate("CODE_GEOMETRY_NO_GAIN_IN_MODEL", True),
                         "CODE_GEOMETRY_NO_GAIN_IN_MODEL")
        self.assertEqual(e2c.relabel_post_gate("TASK_NOT_LEARNED_AT_MID", False),
                         "TASK_NOT_LEARNED_AT_MID")
        cm = e2c.classify_mid_reading
        self.assertEqual(cm(True, False, True, True),
                         "SPARSE_KEY_GEOMETRY_SUPPORTED_IN_MODEL_CANDIDATE_FOR_E3")
        self.assertEqual(cm(False, True, True, True), "HARM_REGRESSION")
        self.assertEqual(cm(False, False, True, True), "CODE_GEOMETRY_NO_GAIN_IN_MODEL")
        self.assertEqual(cm(False, False, False, True), "TASK_NOT_LEARNED_AT_MID")
        # mid snapshot isolation
        orig_mid, orig_cfg = e2c.MID_DIR, e2c.CONFIG_MIRROR
        tmp = Path(tempfile.mkdtemp())
        try:
            e2c.MID_DIR = tmp / "snap"
            with self.assertRaises(RuntimeError):
                e2c.check_mid_snapshot()
            man = e2c.snapshot_mid_cmd(SimpleNamespace(force=True))
            self.assertEqual(man["schema"], "plastic_8k_2l_e2c_mid_snapshot_v1")
            self.assertTrue((tmp / "snap" / man["code_snapshot"]).exists())
            self.assertEqual(man["budget_spec"]["steps"], 4883)
            self.assertEqual(man["module_sha256"], e2c.sha_or_none(Path(e2c.__file__)))
            self.assertIn("EXPLORATORY_MID_NOT_PREREGISTERED", man["label"])
            self.assertEqual(man["taskbed_spec"]["filler_gap_tokens"], 311)
            self.assertEqual(e2c.check_mid_snapshot()["module_sha256"], man["module_sha256"])
        finally:
            e2c.MID_DIR, e2c.CONFIG_MIRROR = orig_mid, orig_cfg
            shutil.rmtree(tmp, ignore_errors=True)

    def test_config_mirror_matches_module(self):
        cfg = json.loads(e2c.CONFIG_MIRROR.read_text(encoding="utf-8"))
        self.assertEqual(cfg["card"], e2c.CARD)
        self.assertEqual(cfg["protocol"], e2c.PROTOCOL)
        self.assertTrue((ROOT / cfg["protocol"]).exists())
        self.assertTrue((ROOT / cfg["module"]).exists())
        for arm in e2c.ARMS:
            c = cfg["arms"][arm]
            self.assertEqual(c["params"], e2c.ARM_SPECS[arm]["params"], arm)
            self.assertEqual(c["layout"], e2c.ARM_SPECS[arm]["layout"], arm)
            if e2c.ARM_SPECS[arm]["dk"] is not None:
                self.assertEqual(c["dk"], e2c.ARM_SPECS[arm]["dk"], arm)
                self.assertEqual(c["kwta"], e2c.ARM_SPECS[arm]["kwta"], arm)
        ts = e2c.taskbed_spec()
        for k in ("ep_len", "n_pairs", "lk", "lv", "q_per_ep", "key_symbols",
                  "value_symbols", "write_end", "cue_start", "cue_end", "filler_gap_tokens",
                  "gap_distance", "dev_episodes", "train_seed", "dev_seed"):
            self.assertEqual(cfg["taskbed"][k], ts[k], k)
        self.assertEqual(cfg["taskbed"]["loss_local"], ts["loss_local"])
        self.assertEqual(tuple(tuple(x) for x in cfg["primary_endpoint"]["comparisons"]),
                         e2c.PRIMARY_COMPARISONS)
        self.assertEqual(cfg["primary_endpoint"]["holm_m"], 2)
        self.assertEqual(cfg["budgets"]["fast"]["steps"], 300)
        self.assertEqual(cfg["budgets"]["mid"]["steps"], 4883)
        self.assertEqual(cfg["budgets"]["mid"]["tokens_total"], 20000768)
        self.assertFalse(cfg["budgets"]["mid"]["pre_registered"])
        self.assertTrue(cfg["codes_learned_end_to_end"])
        self.assertEqual(cfg["constraints"]["chunk_seconds"], 150)

    def test_fast_paired_test_and_safe_mcnemar(self):
        # equivalence with stats_conventions on small data (structure + mcnemar p)
        rng = np.random.default_rng(3)
        rows_a, rows_b = [], []
        for i in range(160):
            p = float(rng.random())
            rows_a.append({"id": f"{i // 4}_{i % 4}", "book": str(i // 4),
                           "correct": int(rng.random() < p)})
            rows_b.append({"id": f"{i // 4}_{i % 4}", "book": str(i // 4),
                           "correct": int(rng.random() < 0.35)})
        r_sc = sc.paired_primary_test(rows_a, rows_b, field="correct", cluster_key="book",
                                      n_boot=120, seed=1234)
        r_fast = e2c.paired_primary_test_fast(rows_a, rows_b, field="correct",
                                              cluster_key="book", n_boot=120, seed=1234)
        for k in ("n", "a_k", "b_k", "diff_pp", "discordant_b_a_only",
                  "discordant_c_b_only", "mcnemar_exact_p"):
            self.assertEqual(r_sc[k], r_fast[k], k)
        self.assertEqual(set(r_sc["per_book"]), set(r_fast["per_book"]))
        for k in ("task_bootstrap_ci_pp", "cluster_bootstrap_pooled_ci_pp"):
            self.assertEqual(len(r_sc[k]), 2)
            self.assertEqual(len(r_fast[k]), 2)
        # safe exact McNemar matches sc for n<=900 and does not overflow above 1023
        self.assertEqual(e2c.mcnemar_exact_safe(5, 2), sc.mcnemar_exact(5, 2))
        self.assertEqual(e2c.mcnemar_exact_safe(0, 0), 1.0)
        p_bal = e2c.mcnemar_exact_safe(800, 700)
        self.assertGreater(p_bal, 0.005)
        self.assertLess(p_bal, 0.02)
        p_strong = e2c.mcnemar_exact_safe(1200, 700)
        self.assertLess(p_strong, 1e-20)
        self.assertEqual(e2c.mcnemar_exact_safe(700, 700), 1.0)

    def test_frozen_ruler_unchanged(self):
        meta = json.loads(p8.DEV_META.read_text(encoding="utf-8"))
        self.assertEqual(meta["tasks_sha256"][:16], "013f9f75d411f01f")


class TestTrainEvalTiny(unittest.TestCase):
    def test_bridge_step_loss_and_gate_grads(self):
        for arm in ("2l-p1", "2l-p1-e2-d512k16", "2l-p0-wide"):
            p8.seed_all(e2c.SEED)
            m, cfg = e2c.build_model(arm, tiny=True, seed=e2c.SEED)
            m.train()
            x_np, gold_np, eps = e2c.build_train_batch(0)
            self.assertEqual(x_np.shape, (8, 512))
            self.assertEqual(gold_np.shape, (8, 16))
            ce, info = e2c.bridge_step_loss(m, x_np, gold_np, torch.device("cpu"))
            self.assertTrue(np.isfinite(float(ce.detach())))
            ce.backward()
            if e2c.ARM_SPECS[arm]["kind"] == "bio":
                for name, p in m.named_parameters():
                    if "gate_a" in name or "gate_b" in name:
                        self.assertIsNotNone(p.grad, (arm, name))
                        self.assertGreater(float(p.grad.abs().sum()), 0.0, (arm, name))
            self.assertIn("train_top1", info)
            del m

    def test_eval_conditions_geometry_plugs_tiny(self):
        orig_dev, orig_boot = e2c.DEV_EPISODES, e2c.N_BOOT
        e2c.DEV_EPISODES = 8
        try:
            for arm in ("2l-p1", "2l-p1-e2-d512k16", "2l-p0-wide"):
                p8.seed_all(e2c.SEED)
                m, cfg = e2c.build_model(arm, tiny=True, seed=e2c.SEED)
                m.eval()
                # note: with DEV_EPISODES patched, make_episode still fine
                res = e2c._run_condition(m, torch.device("cpu"), "true", plug=None,
                                         batch=4, use_amp=False)
                self.assertEqual(res["n_queries"], 64)
                self.assertEqual(len(res["rows"]["id"]), 64)
                self.assertIn("wrong_value_control", res)
                self.assertEqual(res["rows"]["id"][0], "0000_0")
                self.assertEqual(res["rows"]["id"][-1], "0007_7")
                if e2c.ARM_SPECS[arm]["kind"] == "bio":
                    res_p = e2c._run_condition(m, torch.device("cpu"), "true", plug="stateoff",
                                               batch=4, use_amp=False)
                    self.assertEqual(res_p["n_queries"], 64)
                    g = e2c.geometry_eval(m, torch.device("cpu"), arm, n_episodes=8, batch=4)
                    self.assertEqual(g["kind"], "bio")
                    self.assertEqual(set(g["layers"].keys()), {"0", "1"})
                    for lk, rec in g["layers"].items():
                        self.assertIn(rec["dk"], (8, 32, 64))
                        c = rec["value_pos"]["pairwise_cos"]["mean"]
                        self.assertTrue(-1.0 <= c <= 1.0)
                        expect = max(0.0, (8 * rec["kwta"] / rec["dk"] - 1.0) / 7.0)
                        self.assertAlmostEqual(rec["pigeonhole_support_floor"],
                                               round(expect, 5), places=4)
                else:
                    g = e2c.geometry_eval(m, torch.device("cpu"), arm, n_episodes=8, batch=4)
                    self.assertEqual(g["kind"], "none")
                del m
        finally:
            e2c.DEV_EPISODES, e2c.N_BOOT = orig_dev, orig_boot

    def test_summarize_tiny_end_to_end(self):
        orig_dev, orig_boot = e2c.DEV_EPISODES, e2c.N_BOOT
        orig_ed, orig_td, orig_rp = e2c.evals_dir, e2c.train_dir, e2c.results_paths
        tmp = Path(tempfile.mkdtemp())
        e2c.DEV_EPISODES = 8
        e2c.N_BOOT = 80
        try:
            arms = ["2l-p1", "2l-p1-e2-d512k16", "2l-p0-wide"]
            evd = tmp / "evals"
            evd.mkdir()
            e2c.evals_dir = lambda budget: evd
            e2c.train_dir = lambda budget, arm: tmp / arm
            e2c.results_paths = lambda budget: (tmp / "res.json", tmp / "res.md")
            for arm in arms:
                p8.seed_all(e2c.SEED)
                m, cfg = e2c.build_model(arm, tiny=True, seed=e2c.SEED)
                m.eval()
                conds = {}
                for cond in ("true", "partial", "noisy", "shuffled_memory"):
                    r = e2c._run_condition(m, torch.device("cpu"), cond, plug=None,
                                           batch=4, use_amp=False)
                    conds[cond] = r
                    if cond == "true":
                        conds["wrong_value"] = r["wrong_value_control"]
                ev = {"schema": "plastic_8k_2l_e2c_eval_v1", "card_e2c": e2c.CARD,
                      "arm": arm, "budget": "fast", "plug": None, "config": cfg,
                      "layout_2l": cfg.get("layout_2l"), "params": m.num_params(),
                      "added_params": m2.TwoLLM.n_added_params(m),
                      "checkpoint_sha256": "x", "train_step": 4,
                      "conditions": conds, "geometry": None, "elapsed_s": 0.1,
                      "evidence_label": e2c.EVIDENCE_LABEL["fast"]}
                (evd / f"{e2c.eval_tag(arm)}.json").write_text(json.dumps(ev), encoding="utf-8")
                td = tmp / arm
                td.mkdir(parents=True, exist_ok=True)
                tr = {"arm": arm, "budget": "fast", "completed": True, "step": 4,
                      "target_steps": 4, "tokens_seen": 16384, "train_seconds": 1.0,
                      "tok_per_s": 1000.0,
                      "history": [{"step": 2, "ce_task": 0.5, "stats": {}},
                                  {"step": 4, "ce_task": 0.4, "stats": {}}]}
                (td / "train.json").write_text(json.dumps(tr), encoding="utf-8")
                del m
            res = e2c.summarize_cmd(SimpleNamespace(budget="fast", arms=",".join(arms)))
            self.assertIn(res["reading"]["verdict"],
                          ("LEARNABLE_RUN_MID", "TASK_NOT_LEARNED_AT_FAST"))
            self.assertTrue((tmp / "res.json").exists() and (tmp / "res.md").exists())
            self.assertIn("2l-p1-e2-d512k16_vs_2l-p1",
                          res["primary_true_cue"]["full_pattern_exact"]["comparisons"])
            self.assertIn("2l-p1", res["controls"])
            self.assertEqual(res["mde_floor"]["mcnemar_min_discordant_holm_m2"], 7)
            md = (tmp / "res.md").read_text(encoding="utf-8")
            self.assertIn("E2c — in-model associative recall bridge", md)
            self.assertIn("Learned-key geometry", md)
        finally:
            e2c.DEV_EPISODES, e2c.N_BOOT = orig_dev, orig_boot
            e2c.evals_dir, e2c.train_dir, e2c.results_paths = orig_ed, orig_td, orig_rp
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
