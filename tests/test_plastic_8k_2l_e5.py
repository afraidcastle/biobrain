"""CPU unit tests for E5 cross-episode systems consolidation + sleep replay + schema (card t_16687479)."""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import plastic_8k as p8  # noqa: E402
import plastic_8k_2l_e3 as e3  # noqa: E402
import plastic_8k_2l_e3b as e3b  # noqa: E402
import plastic_8k_2l_e3c as e3c  # noqa: E402
import plastic_8k_2l_e3d as e3d  # noqa: E402
import plastic_8k_2l_e5 as e5  # noqa: E402


class TestLayoutConfigRefs(unittest.TestCase):
    def test_layout_and_schema_constants(self):
        self.assertTrue(e3._assert_layout())
        self.assertEqual(e5.EP_LEN, 512)
        self.assertEqual(e5.EP_CHUNKS, 2)
        self.assertEqual(e5.TOKENS_PER_STEP, 4096)
        self.assertEqual(e5.LOSS_LOCAL, [1, 4, 7, 10, 13, 16, 19, 22])
        self.assertAlmostEqual(e5.CHANCE_TOP1, 0.125)
        self.assertEqual(e5.HOLM_M, 2)
        self.assertEqual(e5.NI_MARGIN_PP, -2.0)
        self.assertEqual(sorted(e5.SCHEMA_PERM), list(range(8)))
        self.assertEqual(len(set(e5.SCHEMA_PERM)), 8)
        self.assertEqual(e5.SCHEMA_BLOCK_TAG, 777)
        self.assertEqual(sorted(e5.block_mapping(5, "train").tolist()), list(range(8)))
        self.assertFalse(np.array_equal(e5.block_mapping(5, "train"),
                                        e5.block_mapping(6, "train")))
        self.assertEqual(e5.BLOCK_EPISODES, 8)
        self.assertAlmostEqual(e5.EP_DECAY, np.exp(-512.0 / 4096.0), places=10)
        self.assertEqual(e5.SLEEP_DECAY, 0.9)
        self.assertEqual(e5.R_REPLAY, 16)
        self.assertAlmostEqual(e5.REPLAY_ETA, 1.0 / 16.0)
        self.assertEqual(e5.BUF_CAP, 256)
        self.assertEqual(len(e5.POLICIES), 10)
        self.assertEqual(len(set(e5.POLICIES)), 10)
        self.assertIn("off", e5.POLICIES)
        self.assertIn("consistency", e5.POLICIES)
        self.assertIn("oldnew", e5.POLICIES)
        self.assertIn("matched_deranged", e5.POLICIES)
        ts = e5.taskbed_spec()
        self.assertTrue(ts["identical_to_e3_layout"])
        self.assertTrue(ts["identical_to_e3c_layout"])
        self.assertFalse(ts["identical_to_e3_stream"])
        ss = e5.schema_spec()
        self.assertTrue(ss["matched_pair"])
        self.assertEqual(ss["example_block_maps"][0], list(e5.SCHEMA_PERM))
        self.assertIn("block = step - 1", ss["probe_rule"])
        sp = e5.sleep_spec()
        self.assertEqual(sp["block_episodes"], 8)
        self.assertEqual(sp["replay_entries_per_sleep"], 16)
        self.assertEqual(sp["buffer_capacity"], 256)
        self.assertTrue(sp["policy_replay"]["consistency"])
        self.assertFalse(sp["policy_replay"]["off"])
        self.assertTrue(sp["policy_downscale"]["consistency"])
        self.assertFalse(sp["policy_downscale"]["consistency_nodecay"])

    def test_arms_and_budgets(self):
        self.assertEqual(tuple(e5.NEW_ARMS),
                         ("e5-cross-consistent", "e5-replay-uniform", "e5-replay-off",
                          "e5-cross-inconsistent"))
        self.assertEqual(e5.PRIMARY, "e5-cross-consistent")
        self.assertEqual(len(e5.ARMS), 4 + 3 + 3 + 4)
        for arm in e5.NEW_ARMS:
            b = e5.analytic_param_breakdown(arm)
            self.assertEqual(b["total"], 7066922)
            self.assertEqual(b["engram"], 280106)
            self.assertEqual(b["layout"], "engram")
        self.assertEqual(e5.ARM_ENGRAM["e5-cross-consistent"]["policy"], "consistency")
        self.assertEqual(e5.ARM_ENGRAM["e5-replay-uniform"]["policy"], "uniform")
        self.assertEqual(e5.ARM_ENGRAM["e5-replay-off"]["policy"], "off")
        self.assertEqual(e5.ARM_ENGRAM["e5-cross-inconsistent"]["stream"], "inconsistent")
        bf, bm = e5.budget_spec("fast"), e5.budget_spec("mid")
        self.assertEqual(bf["steps"], 300)
        self.assertEqual(bf["tokens_total"], 1228800)
        self.assertTrue(bf["pre_registered"])
        self.assertIn("FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE", bf["evidence_label"])
        self.assertEqual(bm["steps"], 4883)
        self.assertEqual(bm["tokens_total"], 20000768)
        self.assertFalse(bm["pre_registered"])
        self.assertIn("EXPLORATORY_MID_NOT_PREREGISTERED", bm["evidence_label"])
        self.assertEqual(bf["early_step"], 100)
        self.assertEqual(bm["early_step"], 1000)
        self.assertIn(1000, e5.CURVE_STEPS["mid"])
        self.assertEqual(e5.lr_at_step(0, 300, 30), p8.LR / 30.0)
        self.assertAlmostEqual(e5.lr_at_step(30, 300, 30), p8.LR, places=7)
        self.assertAlmostEqual(e5.lr_at_step(300, 300, 30), p8.LR_MIN, places=7)

    def test_efficiency_numbers(self):
        eff = e5.efficiency_spec()
        self.assertEqual(eff["engram_added_params"], 280106)
        self.assertEqual(eff["new_params_vs_e3"], 0)
        self.assertEqual(eff["new_params_vs_e3c"], 0)
        self.assertEqual(eff["new_params_vs_e3d"], 0)
        self.assertEqual(eff["dense_parent_added_params"], 787984)
        self.assertEqual(eff["e3c_engram_added_flops_per_token"], 31982)
        self.assertEqual(eff["replay_flops_per_token_by_arm"],
                         {"e5-cross-consistent": 148, "e5-replay-uniform": 8,
                          "e5-replay-off": 8, "e5-cross-inconsistent": 148})
        self.assertEqual(eff["engram_total_flops_per_token_by_arm"],
                         {"e5-cross-consistent": 13796226, "e5-replay-uniform": 13796086,
                          "e5-replay-off": 13796086, "e5-cross-inconsistent": 13796226})
        self.assertEqual(eff["engram_slow_store_floats"], 1024)
        self.assertEqual(eff["engram_sweep_simulator_stores_floats"], 10240)
        self.assertEqual(eff["engram_replay_buffer_floats"], 22272)
        self.assertEqual(eff["engram_total_persistent_state_floats_arm"], 23296)
        self.assertEqual(e5.flops_per_token("e5-cross-consistent")["total"], 13796226)
        for arm in e5.E3_REFS:
            self.assertEqual(e5.analytic_param_breakdown(arm)["total"],
                             e3.analytic_param_breakdown(arm)["total"])
        for arm in e5.E3C_REFS:
            self.assertEqual(e5.flops_per_token(arm)["total"], e3c.flops_per_token(arm)["total"])

    def test_config_mirror(self):
        cfg = json.loads(e5.CONFIG_MIRROR.read_text(encoding="utf-8"))
        self.assertEqual(cfg["schema"], "plastic_8k_2l_e5_config_v1")
        self.assertEqual(cfg["card"], e5.CARD)
        self.assertEqual(cfg["protocol"], e5.PROTOCOL)
        self.assertEqual(cfg["module"], "plastic_8k_2l_e5.py")
        self.assertEqual(len(cfg["arms"]), len(e5.ARMS))
        for arm in e5.ARMS:
            self.assertEqual(cfg["arms"][arm]["params"],
                             e5.analytic_param_breakdown(arm)["total"], arm)
            self.assertEqual(cfg["arms"][arm]["layout"], e5.arm_layout(arm)["layout"], arm)
        for arm in e5.NEW_ARMS:
            self.assertEqual(cfg["arms"][arm]["status"], "NEW_E5_ARM")
            self.assertEqual(cfg["arms"][arm]["added"], 280106)
            self.assertEqual(cfg["variants"][arm]["policy"], e5.ARM_ENGRAM[arm]["policy"])
            self.assertEqual(cfg["variants"][arm]["stream"], e5.ARM_ENGRAM[arm]["stream"])
            self.assertEqual(cfg["variants"][arm]["slow_term_gradient_reaches"], [])
        for arm in e5.E3C_REFS:
            self.assertEqual(cfg["arms"][arm]["status"], "REUSED_E3C_REF_READ_ONLY")
        self.assertEqual(cfg["budgets"]["fast"]["steps"], 300)
        self.assertEqual(cfg["budgets"]["mid"]["tokens_total"], 20000768)
        self.assertEqual(cfg["primary_endpoint"]["primary_arm"], e5.PRIMARY)
        self.assertEqual(cfg["primary_endpoint"]["holm_m"], 2)
        got = [list(x) for x in cfg["primary_endpoint"]["comparisons"]]
        want = [[a, b, c] for a, b, c, _p, _l in e5.PRIMARY_COMPARISONS]
        self.assertEqual(got, want)
        self.assertEqual(cfg["retention_family"]["non_inferiority_margin_pp"], -2.0)
        self.assertEqual(cfg["retention_blocks"], list(e5.RETENTION_BLOCKS))
        self.assertEqual(cfg["constants"]["r_replay"], 16)
        self.assertEqual(cfg["constants"]["buf_cap"], 256)
        self.assertEqual(cfg["audit"]["e3d_parent_sha256"], e5.E3D_EXPECTED_SHA256)
        self.assertEqual(cfg["audit"]["e3c_parent_sha256"], e5.E3C_EXPECTED_SHA256)
        self.assertEqual(cfg["schema_spec"]["schema_block_tag"], e5.SCHEMA_BLOCK_TAG)
        self.assertEqual(cfg["schema_spec"]["example_block_maps"][0], list(e5.SCHEMA_PERM))
        self.assertIn("block = step - 1", cfg["schema_spec"]["probe_rule"])
        for k, v in e5.E3C_REF_EVAL_SHA256.items():
            self.assertEqual(cfg["audit"]["e3c_ref_eval_sha256"][k], v)

    def test_refs_and_parents(self):
        out = e5.check_refs()
        self.assertTrue(out["ok"], out["problems"])
        self.assertEqual(len(out["ref_evals"]), 20)
        for k, rec in out["ref_evals"].items():
            self.assertTrue(rec["match"], k)
        for key in ("e3_parent_hashes", "e3b_parent_hashes", "e3c_parent_hashes",
                    "e3d_parent_hashes"):
            for rel, rec in out[key].items():
                self.assertTrue(rec["match"], rel)
        for rel, want in e5.E3D_EXPECTED_SHA256.items():
            self.assertEqual(e5._sha_or_none(ROOT / rel), want, rel)
        meta = json.loads(p8.DEV_META.read_text(encoding="utf-8"))
        self.assertTrue(meta["tasks_sha256"].startswith("013f9f75d411f01f"))


class TestEpisodes(unittest.TestCase):
    def test_matched_pair_invariant(self):
        for i in (0, 1, 7, 13, 100):
            ec = e5.make_episode("train", i, "consistent", "train_mix")
            ei = e5.make_episode("train", i, "inconsistent", "train_mix")
            self.assertEqual(ec["x"].shape, (512,))
            self.assertEqual(ec["gold"].shape, (8,))
            self.assertTrue(np.array_equal(ec["keys"], ei["keys"]))
            self.assertTrue(np.array_equal(ec["query_pairs"], ei["query_pairs"]))
            self.assertTrue(np.array_equal(ec["cue_types"], ei["cue_types"]))
            self.assertTrue(np.array_equal(ec["noise_sym"], ei["noise_sym"]))
            vm = np.isin(ec["x"], np.asarray(e5.VALUE_IDS))
            self.assertTrue(np.array_equal(ec["x"][~vm], ei["x"][~vm]))
            self.assertTrue(np.array_equal(ec["mapping"],
                                           e5.block_mapping(i // 8, "train")))
            self.assertEqual(sorted(ei["mapping"].tolist()), list(range(8)))
            # consistent gold equals mapping[key] for each queried key
            for j in range(8):
                p = int(ec["query_pairs"][j])
                ks = int(ec["keys"][p])
                self.assertEqual(int(ec["gold"][j]) - e5.VALUE_IDS[0], int(ec["mapping"][ks]))
            if i not in (0, 1, 7):  # chance a random bijection equals the block map is 1/40320
                self.assertFalse(np.array_equal(ec["gold"], ei["gold"]))
            # write layout: 8 distinct keys in chunk 0, values in 6100..6107, cues in chunk 1
            self.assertEqual(ec["x"][0], e3.WRITE_MARK_ID)
            keys_written = [int(ec["x"][1 + 2 * k]) for k in range(8)]
            self.assertEqual(sorted(keys_written), list(e5.KEY_IDS))
            vals_written = [int(ec["x"][2 + 2 * k]) for k in range(8)]
            self.assertEqual(sorted(vals_written), list(e5.VALUE_IDS))
            self.assertEqual(int(np.isin(ec["x"][256:], e5.VALUE_IDS).sum()), 0)

    def test_schema_consistency_across_episodes(self):
        # consistent: same block -> same mapping; different block -> different mapping
        maps = [e5.make_episode("train", i, "consistent", "train_mix")["mapping"] for i in range(6)]
        self.assertTrue(all(np.array_equal(maps[0], x) for x in maps[1:]))
        self.assertTrue(np.array_equal(maps[0], e5.block_mapping(0, "train")))
        m1 = [e5.make_episode("train", 8 + i, "consistent")["mapping"] for i in range(4)]
        self.assertTrue(all(np.array_equal(m1[0], x) for x in m1[1:]))
        self.assertTrue(np.array_equal(m1[0], e5.block_mapping(1, "train")))
        self.assertFalse(np.array_equal(maps[0], m1[0]))
        # inconsistent: fresh mapping per episode even inside one block
        mi = [e5.make_episode("train", i, "inconsistent", "train_mix")["mapping"]
              for i in range(6)]
        self.assertFalse(all(np.array_equal(mi[0], x) for x in mi[1:]))
        # schema_probe uses the target block's mapping; identical rows/gold across calls
        p0 = e5.probe_episodes("schema_probe", "true", n=4, block=0)
        p1 = e5.probe_episodes("schema_probe", "true", n=4, block=0)
        p2 = e5.probe_episodes("schema_probe", "true", n=4, block=1)
        self.assertTrue(all(np.array_equal(p0[k]["mapping"], e5.block_mapping(0, "train"))
                            for k in range(4)))
        self.assertTrue(np.array_equal(p0[1]["gold"], p1[1]["gold"]))
        self.assertFalse(np.array_equal(p0[1]["mapping"], p2[1]["mapping"]))
        self.assertTrue(np.array_equal(p0[1]["keys"], p2[1]["keys"]))
        self.assertTrue(np.array_equal(p0[1]["query_pairs"], p2[1]["query_pairs"]))

    def test_probe_conditions_and_retention_probe(self):
        for probe in e5.ALLOWED_PROBES:
            eps = e5.probe_episodes(probe, "true", n=8)
            self.assertEqual(len(eps), 8)
            for cond in ("noisy_key", "mask_key", "shuffled_memory", "random_write", "no_write"):
                e2 = e5.probe_episodes(probe, cond, n=4)
                self.assertEqual(len(e2), 4)
            nw = e5.probe_episodes(probe, "no_write", n=2)
            self.assertEqual(int(np.isin(nw[0]["x"][:20], e5.VALUE_IDS).sum()), 0)
            sh = e5.probe_episodes(probe, "shuffled_memory", n=2)
            self.assertFalse(np.array_equal(sh[0]["x"], eps[0]["x"]))
        rp = e5.retention_probe_episodes(4, "consistent")
        self.assertEqual(len(rp), 8)
        base = e5.make_episode("train", 4 * 8, "consistent", "train_mix")
        self.assertTrue(np.array_equal(rp[0]["mapping"], base["mapping"]))
        self.assertEqual(rp[0]["book"], "b0004e00")
        for k in (0, 1, 7):
            self.assertTrue(np.array_equal(
                rp[k]["mapping"], e5.make_episode("train", 4 * 8 + k, "consistent")["mapping"]))
        rpi = e5.retention_probe_episodes(4, "inconsistent")
        self.assertTrue(np.array_equal(rpi[0]["mapping"],
                                       e5.make_episode("train", 32, "inconsistent")["mapping"]))

    def test_probe_command_values(self):
        pr = e5.compute_probe()
        self.assertEqual(pr["probes"]["schema_probe"]["cue_lookup_top1_acc_half_split"], 1.0)
        self.assertLessEqual(pr["probes"]["violation_probe"]["cue_lookup_top1_acc_half_split"], 0.20)
        self.assertEqual(pr["probes"]["violation_probe"]["chunk1_value_tokens"], 0)


class TestModelAndAudits(unittest.TestCase):
    def test_model_params_and_init_equality(self):
        m, cfg = e5.build_model(e5.PRIMARY, seed=e5.SEED)
        self.assertEqual(m.num_params(), 7066922)
        self.assertEqual(m.n_added_params(), 280106)
        self.assertEqual(cfg["engram"]["variant"], "e5_cross")
        self.assertEqual(cfg["engram"]["policy"], "consistency")
        self.assertEqual(cfg["engram"]["stream"], "consistent")
        with self.assertRaises(ValueError):
            e5.build_model("e3-engram-replay", seed=e5.SEED)
        with self.assertRaises(ValueError):
            e5.cfg_for_arm("2l-p0")
        del m
        ie = e5.init_equality_audit()
        self.assertTrue(ie["all_equal"])
        for arm in e5.NEW_ARMS:
            self.assertTrue(ie[arm]["params_bitwise_equal_to_e3_engram"])
            self.assertTrue(ie[arm]["common_buffers_equal"])
            self.assertTrue(ie[arm]["extra_buffers_zero"])
            self.assertEqual(sorted(ie[arm]["extra_buffer_keys"]),
                             ["engram.replay_count", "engram.replay_f", "engram.replay_meta",
                              "engram.replay_ptr", "engram.replay_v", "engram.sim_stores"])

    def test_gradient_path_isolation(self):
        gp = e5.gradient_path_audit(e5.PRIMARY, device="cpu")
        self.assertTrue(gp["pass"])
        self.assertEqual(gp["slow_term_engram_nonzero"], [])
        self.assertTrue(gp["slow_term_coupling_is_exact"])
        self.assertTrue(all(gp["slow_term_zero_for_all_engram_tensors"].values()))
        self.assertTrue(gp["fast_term_matches_expectation"])
        det = e5.slow_readout_detach_audit(e5.PRIMARY)
        self.assertTrue(det["pass"])
        self.assertFalse(det["r_slow_requires_grad"])

    def test_capture_invariance_and_store_audit(self):
        cap = e5.capture_bank_invariance(e5.PRIMARY)
        self.assertTrue(cap["pass"], cap)
        sr = e5.store_replay_audit()
        self.assertTrue(sr["pass"], sr["checks"])
        self.assertTrue(sr["checks"]["sequential_recurrence_off"])
        self.assertTrue(sr["checks"]["equal_replay_budget_16"])
        self.assertEqual(sr["checks"]["replay_realized"]["off"], 0)
        self.assertTrue(sr["checks"]["sleep_deterministic"])

    def test_eval_freeze_and_capture_off_equals_fast_only(self):
        p8.seed_all(e5.SEED)
        m, _ = e5.build_model(e5.PRIMARY, tiny=True, seed=e5.SEED)
        m.train()
        ep = e5.make_episode("dev", 0, "consistent", "true")
        xs = torch.from_numpy(ep["x"]).long().unsqueeze(0)
        with torch.no_grad():
            m.forward_chunk(xs[:, :e5.CTX], state=None, flags={"step": 0})
            m.forward_chunk(xs[:, e5.CTX:], state=None, flags={"step": 0})
        # ensure a nonzero store by running a full step
        xb, gb, _ = e5.build_train_batch_e5(0, "consistent")
        m.train()
        opt = torch.optim.AdamW(m.parameters(), lr=1e-4)
        opt.zero_grad()
        loss, _info = e5.e5_step_loss(m, xb, gb, torch.device("cpu"), step=0)
        loss.backward()
        opt.step()
        m.sleep_step(0)
        self.assertGreater(float(m.engram.sim_stores.norm()), 0.0)
        m.eval()
        with torch.no_grad():
            _l, _h, st0, _ = m.forward_chunk(xs[:, :e5.CTX], state=None,
                                             flags={"capture": "off", "freeze_store": True})
            l_cap_off, _h, st1, _ = m.forward_chunk(xs[:, e5.CTX:], state=st0,
                                                    flags={"capture": "off", "freeze_store": True})
            _l, _h, st2, _ = m.forward_chunk(xs[:, :e5.CTX], state=None,
                                             flags={"slow": "off", "freeze_store": True})
            l_slow_off, _h, st3, _ = m.forward_chunk(xs[:, e5.CTX:], state=st2,
                                                     flags={"slow": "off", "freeze_store": True})
        self.assertTrue(torch.equal(l_cap_off, l_slow_off))
        # prior_only uses the persistent store (different from zero-store capture-off)
        with torch.no_grad():
            _l, _h, st4, _ = m.forward_chunk(xs[:, :e5.CTX], state=None, flags={"freeze_store": True})
            l_prior, _h, st5, _ = m.forward_chunk(xs[:, e5.CTX:], state=st4,
                                                  flags={"fast": "off", "prior_only": True,
                                                         "freeze_store": True})
        self.assertGreater(float(st5["engram"]["w2"].norm()), 0.0)
        self.assertFalse(torch.equal(l_prior, l_slow_off))

    def test_sanity_tiny_step_store_persists(self):
        p8.seed_all(e5.SEED)
        m, _ = e5.build_model(e5.PRIMARY, tiny=True, seed=e5.SEED)
        m.train()
        xb, gb, _ = e5.build_train_batch_e5(0, "consistent")
        loss, info = e5.e5_step_loss(m, xb, gb, torch.device("cpu"), step=0)
        loss.backward()
        self.assertTrue(np.isfinite(float(info["ce_task"])))
        self.assertGreater(float(m.engram.sim_stores.norm()), 0.0)
        self.assertEqual(int(m.engram.replay_count.item()), 64)
        s0 = m.engram.sim_stores.clone()
        si = m.sleep_step(0)
        self.assertEqual(si["replay_realized"]["off"], 0)
        self.assertTrue(torch.equal(s0[e5.POLICY_INDEX["off"]],
                                    m.engram.sim_stores[e5.POLICY_INDEX["off"]]))


class TestProbeCacheAndCurves(unittest.TestCase):
    def test_collect_cache_and_code_scores(self):
        p8.seed_all(e5.SEED)
        m, _ = e5.build_model(e5.PRIMARY, tiny=True, seed=e5.SEED)
        m.train()
        xb, gb, _ = e5.build_train_batch_e5(0, "consistent")
        loss, _ = e5.e5_step_loss(m, xb, gb, torch.device("cpu"), step=0)
        loss.backward()
        m.sleep_step(0)
        eps = e5.probe_episodes("schema_probe", "true", n=4)
        cache = e5.collect_probe_cache(m, torch.device("cpu"), eps, batch=2)
        self.assertEqual(cache["n_rows"], 4 * 8)
        self.assertEqual(tuple(cache["q"].shape), (32, m.engram.dk))
        self.assertEqual(tuple(cache["tau_now"].shape), (4, m.engram.slow_rank, m.engram.dv))
        sc = e5.score_stores_code(m, cache)
        self.assertEqual(set(sc.keys()), set(e5.POLICIES))
        for pol, d in sc.items():
            self.assertTrue(0.0 <= d["prior"] <= 1.0)
            self.assertTrue(0.0 <= d["capture"] <= 1.0)
        # capture readout must differ from prior when the prior store is zero
        zeros = torch.zeros_like(m.engram.sim_stores)
        sc0 = e5.score_stores_code(m, cache, stores=zeros)
        self.assertNotEqual(sc0["uniform"]["prior"], sc0["uniform"]["capture"])

    def test_curve_probe_structure(self):
        p8.seed_all(e5.SEED)
        m, _ = e5.build_model(e5.PRIMARY, tiny=True, seed=e5.SEED)
        m.train()
        xb, gb, _ = e5.build_train_batch_e5(0, "consistent")
        loss, _ = e5.e5_step_loss(m, xb, gb, torch.device("cpu"), step=0)
        loss.backward()
        m.sleep_step(0)
        cp = e5._curve_probe(m, torch.device("cpu"), "consistent", "fast", 25)
        for probe in e5.ALLOWED_PROBES:
            self.assertIn("slow_only_prior", cp[probe])
            self.assertIn("fast_only", cp[probe])
            self.assertIn("true", cp[probe])
            self.assertEqual(len(cp[probe]["prior_bits"]), e5.ASSIM_EPISODES * 8)
            self.assertIn(f"{probe}_code", cp)
            self.assertEqual(set(cp[f"{probe}_code"].keys()), set(e5.POLICIES))
        cr = e5._curve_retention_probe(m, torch.device("cpu"), "consistent", "fast", 25,
                                       list(e5.CURVE_STEPS["fast"]))
        self.assertIn("b0000", cr["exact"])
        self.assertIn("b0019", cr["exact"])
        self.assertIn("b0023", cr["exact"])
        self.assertEqual(len(cr["exact"]["b0000"]["bits"]), 64)
        self.assertIn("b0000", cr["code"])


def _fake_rows(n_books=32, per_book=8, acc=1.0):
    rows = {"id": [], "book": [], "top1": [], "correct": []}
    n = n_books * per_book
    k_ok = int(round(acc * n))
    k = 0
    for b in range(n_books):
        for j in range(per_book):
            rows["id"].append(f"{b:04d}_{j}")
            rows["book"].append(f"{b:04d}")
            v = 1 if k < k_ok else 0
            rows["top1"].append(v)
            rows["correct"].append(v)
            k += 1
    return rows


def _fake_ret_rows(block, acc, n_ep=8):
    rows = {"id": [], "book": [], "top1": [], "correct": []}
    n = n_ep * 8
    k_ok = int(round(acc * n))
    k = 0
    for slot in range(n_ep):
        bk = f"b{block:04d}e{slot:02d}"
        for j in range(8):
            rows["id"].append(f"{bk}_{j}")
            rows["book"].append(bk)
            v = 1 if k < k_ok else 0
            rows["top1"].append(v)
            rows["correct"].append(v)
            k += 1
    return rows


def _fake_eval(acc_map, block_accs=None, include_retention=True):
    """acc_map: {(probe, cond): acc}; builds a minimal eval JSON structure."""
    conds = {p: {} for p in e5.ALLOWED_PROBES}
    for probe in e5.ALLOWED_PROBES:
        for cond in ("true", "noisy_key", "mask_key", "shuffled_memory", "random_write",
                     "no_write", "wrong_value", "slow_only", "slow_only_prior", "fast_only",
                     "gateoff", "slow_only_matched", "capture_off"):
            acc = acc_map.get((probe, cond), 0.0)
            rows = _fake_rows(acc=acc)
            conds[probe][cond] = {"condition": cond, "rows": rows,
                                  "summary": {"top1_acc": acc, "chance_top1": 0.125}}
    ev = {"probes": {p: {"conditions": conds[p]} for p in e5.ALLOWED_PROBES},
          "retention": {}, "policy_sweep": {}}
    if include_retention and block_accs is not None:
        for b, acc in block_accs.items():
            key = f"b{int(b):04d}"
            ev["retention"][key] = {
                "prior": {"summary": {"top1_acc": acc}, "rows": _fake_ret_rows(int(b), acc)},
                "capture": {"summary": {"top1_acc": acc}, "rows": _fake_ret_rows(int(b), acc)}}
    return ev


def _bits(n, acc):
    k = int(round(acc * n))
    return "1" * k + "0" * (n - k)


def _fake_train(blocks_curve, retention_bits, acc_prior, fast_acc=1.0, true_acc=1.0,
                target_steps=300, tail_ce=0.8):
    curve = []
    steps = sorted(blocks_curve)
    for s in steps:
        ret_exact = {k: {"acc": float(np.mean([int(c) for c in v])), "bits": v, "n_rows": len(v)}
                     for k, v in retention_bits.items() if int(k[1:]) < s}
        curve.append({
            "step": int(s), "episodes": int(s) * 8,
            "schema_probe": {"slow_only_prior": acc_prior, "fast_only": fast_acc, "true": true_acc,
                             "prior_bits": _bits(e5.ASSIM_EPISODES * 8, acc_prior),
                             "n_rows": e5.ASSIM_EPISODES * 8},
            "violation_probe": {"slow_only_prior": 0.0, "fast_only": fast_acc, "true": true_acc,
                                "prior_bits": _bits(e5.ASSIM_EPISODES * 8, 0.0),
                                "n_rows": e5.ASSIM_EPISODES * 8},
            "retention": {"exact": ret_exact, "code": {}},
        })
    return {"completed": True, "target_steps": int(target_steps),
            "history": [{"step": target_steps - 2, "ce_task": tail_ce},
                        {"step": target_steps, "ce_task": tail_ce}],
            "curve": curve}


class TestSummarizeRules(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="e5_test_"))
        self._orig = {k: getattr(e5, k) for k in
                      ("ART", "MID_DIR", "PROBE_PATH", "evals_dir", "train_dir", "results_paths",
                       "CONFIG_MIRROR")}
        e5.ART = self.tmp
        e5.PROBE_PATH = self.tmp / "probe_e5.json"
        e5.PROBE_PATH.write_text(json.dumps(e5.compute_probe()), encoding="utf-8")

    def tearDown(self):
        for k, v in self._orig.items():
            setattr(e5, k, v)
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _run_summary(self, budget, evals, trains):
        ed = self.tmp / "evals"
        ed.mkdir(parents=True, exist_ok=True)
        td = self.tmp / "trains"
        td.mkdir(parents=True, exist_ok=True)
        for arm, ev in evals.items():
            (ed / f"eval_{arm}.json").write_text(json.dumps(ev), encoding="utf-8")
        for arm, tr in trains.items():
            d = td / arm
            d.mkdir(parents=True, exist_ok=True)
            (d / "train.json").write_text(json.dumps(tr), encoding="utf-8")
        e5.evals_dir = lambda b: ed
        e5.train_dir = lambda b, a: td / a
        e5.results_paths = lambda b: (self.tmp / f"res_{b}.json", self.tmp / f"res_{b}.md")
        args = type("A", (), {"budget": budget})()
        return e5.summarize_cmd(args)

    def _mid_data(self, primary_prior=1.0, incons_prior=0.0, ret_primary=1.0, ret_off=0.0,
                  early_primary=1.0, early_incons=0.0):
        base_good = {("schema_probe", "true"): 1.0, ("schema_probe", "fast_only"): 1.0,
                     ("schema_probe", "slow_only"): 1.0,
                     ("schema_probe", "slow_only_prior"): primary_prior,
                     ("schema_probe", "mask_key"): 0.0, ("schema_probe", "no_write"): 1.0,
                     ("schema_probe", "shuffled_memory"): 1.0,
                     ("violation_probe", "true"): 1.0, ("violation_probe", "fast_only"): 1.0,
                     ("violation_probe", "mask_key"): 0.0, ("violation_probe", "no_write"): 0.0,
                     ("violation_probe", "shuffled_memory"): 0.0,
                     ("violation_probe", "random_write"): 0.0,
                     ("violation_probe", "wrong_value"): 0.0,
                     ("violation_probe", "slow_only_prior"): 0.0,
                     ("violation_probe", "slow_only"): 0.0}
        incons = dict(base_good)
        incons[("schema_probe", "slow_only_prior")] = incons_prior
        incons[("schema_probe", "slow_only")] = 0.0
        uniform = dict(base_good)
        off = dict(base_good)
        mid_steps = list(e5.CURVE_STEPS["mid"])
        blocks = [s - 2 for s in mid_steps]
        ev = {"e5-cross-consistent": _fake_eval(base_good, {b: ret_primary for b in blocks}),
              "e5-cross-inconsistent": _fake_eval(incons, {b: 0.0 for b in blocks}),
              "e5-replay-uniform": _fake_eval(uniform, {b: ret_primary for b in blocks}),
              "e5-replay-off": _fake_eval(off, {b: ret_off for b in blocks})}
        def bits_map(acc):
            return {f"b{b:04d}": _bits(64, acc) for b in blocks}
        tr_primary = _fake_train(mid_steps, bits_map(ret_primary), early_primary, target_steps=4883)
        tr_incons = _fake_train(mid_steps, bits_map(0.0), early_incons, target_steps=4883)
        tr_off = _fake_train(mid_steps, bits_map(ret_off), primary_prior, target_steps=4883)
        tr_uniform = _fake_train(mid_steps, bits_map(ret_primary), primary_prior, target_steps=4883)
        trains = {"e5-cross-consistent": tr_primary, "e5-cross-inconsistent": tr_incons,
                  "e5-replay-off": tr_off, "e5-replay-uniform": tr_uniform}
        return ev, trains

    def test_reading_good_both(self):
        ev, tr = self._mid_data()
        res = self._run_summary("mid", ev, tr)
        self.assertEqual(res["reading"], "CROSS_EPISODE_CONSOLIDATION_AND_REPLAY_SUPPORTED")
        self.assertTrue(res["family_S_schema"]["S1"]["cleared"])
        self.assertTrue(res["family_S_schema"]["S2"]["cleared"])
        self.assertTrue(res["family_R_sleep"]["R1"]["cleared"])
        self.assertTrue(res["family_R_sleep"]["R2"]["cleared"])
        self.assertTrue(res["retention_guard"][e5.PRIMARY]["healthy"])

    def test_reading_replay_neutral(self):
        ev, tr = self._mid_data(ret_off=1.0)
        res = self._run_summary("mid", ev, tr)
        self.assertFalse(res["family_R_sleep"]["R1"]["cleared"])
        self.assertTrue(res["family_R_sleep"]["R2"]["cleared"])
        self.assertEqual(res["reading"], "CROSS_EPISODE_SCHEMA_SUPPORTED_REPLAY_NEUTRAL")

    def test_reading_no_schema_acceleration(self):
        ev, tr = self._mid_data(incons_prior=1.0, early_incons=1.0)
        res = self._run_summary("mid", ev, tr)
        self.assertFalse(res["family_S_schema"]["S1"]["cleared"])
        self.assertEqual(res["reading"], "NO_SCHEMA_ACCELERATION")

    def test_reading_steady_only_and_replay_harm(self):
        ev, tr = self._mid_data(early_incons=1.0)
        res = self._run_summary("mid", ev, tr)
        self.assertTrue(res["family_S_schema"]["S1"]["cleared"])
        self.assertFalse(res["family_S_schema"]["S2"]["cleared"])
        self.assertEqual(res["reading"], "SCHEMA_STEADY_STATE_ONLY_NO_SPEEDUP")
        ev, tr = self._mid_data(ret_off=1.0)
        # sleep harm: primary final prior 0.5 vs replay-off 1.0 (diff -50pp -> R2 fails)
        ev["e5-cross-consistent"]["probes"]["schema_probe"]["conditions"]["slow_only_prior"] = {
            "condition": "slow_only_prior", "rows": _fake_rows(acc=0.5),
            "summary": {"top1_acc": 0.5, "chance_top1": 0.125}}
        res = self._run_summary("mid", ev, tr)
        self.assertTrue(res["family_S_schema"]["S1"]["cleared"])
        self.assertFalse(res["family_R_sleep"]["R2"]["cleared"])
        self.assertEqual(res["reading"], "REPLAY_OR_HOMEOSTASIS_HARM")

    def test_fast_reading_and_gate(self):
        ev, tr = self._mid_data()
        # fast budget: only gate is read
        base_good = {("schema_probe", "true"): 1.0, ("schema_probe", "fast_only"): 1.0,
                     ("schema_probe", "slow_only"): 1.0,
                     ("schema_probe", "slow_only_prior"): 1.0,
                     ("violation_probe", "true"): 1.0, ("violation_probe", "mask_key"): 0.0,
                     ("violation_probe", "shuffled_memory"): 0.0,
                     ("violation_probe", "no_write"): 0.0,
                     ("violation_probe", "slow_only_prior"): 0.0}
        fblocks = [s - 2 for s in e5.CURVE_STEPS["fast"]]
        fev = {arm: _fake_eval(base_good, {b: 1.0 for b in fblocks}) for arm in e5.NEW_ARMS}
        ftr = {arm: _fake_train(list(e5.CURVE_STEPS["fast"]),
                                {f"b{b:04d}": _bits(64, 1.0) for b in fblocks},
                                1.0, target_steps=300) for arm in e5.NEW_ARMS}
        res = self._run_summary("fast", fev, ftr)
        self.assertEqual(res["reading"], "LEARNABLE_RUN_MID")
        self.assertTrue(res["gate_passed"])

    def test_holm_and_fisher(self):
        adj = e5._holm({"a": 0.01, "b": 0.04})
        self.assertAlmostEqual(adj["a"], 0.02, places=6)
        self.assertAlmostEqual(adj["b"], 0.04, places=6)
        p = e5._fisher_exact_p(10, 10, 0, 10)
        self.assertLess(p, 0.01)
        self.assertAlmostEqual(e5._fisher_exact_p(5, 10, 5, 10), 1.0, places=6)

    def test_snapshot_mid_manifest(self):
        tmp_mid = self.tmp / "mid_snap"
        orig = e5.MID_DIR
        e5.MID_DIR = tmp_mid
        try:
            m = e5.snapshot_mid_cmd()
            self.assertEqual(m["label"], "EXPLORATORY_MID_NOT_PREREGISTERED")
            self.assertEqual(m["budget_spec"]["steps"], 4883)
            self.assertEqual(m["sha256"]["plastic_8k_2l_e5.py"],
                             e5._sha_or_none(Path(e5.__file__).resolve()))
            got = e5.check_mid_snapshot()
            self.assertEqual(got["schema"], "plastic_8k_2l_e5_mid_snapshot_v1")
            (tmp_mid / "snapshot_manifest.json").unlink()
            with self.assertRaises(RuntimeError):
                e5.check_mid_snapshot()
        finally:
            e5.MID_DIR = orig


if __name__ == "__main__":
    unittest.main()
