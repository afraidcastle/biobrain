"""CPU unit tests for E4 tag-and-capture synaptic cascade (card t_9ed5e777)."""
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
import plastic_8k_2l_e4 as e4  # noqa: E402


def _fake_rows(acc_pattern, cap="A", n_ep=64):
    rows = {"id": [], "book": [], "cap": [], "top1": [], "correct": []}
    k = 0
    for ep in range(n_ep):
        for j in range(8):
            rows["id"].append(f"{ep:04d}_{j}")
            rows["book"].append(str(ep))
            rows["cap"].append(cap if n_ep <= 64 else ("A" if ep % 2 == 0 else "B"))
            v = int(bool(acc_pattern[k]))
            rows["top1"].append(v)
            rows["correct"].append(v)
            k += 1
    return rows


def _fake_true_rows(pattern_a, pattern_b):
    """256 cap_A episodes (even books) + 256 cap_B episodes (odd books) = 512 eps x 8."""
    rows = {"id": [], "book": [], "cap": [], "top1": [], "correct": []}
    k = 0
    for ep in range(512):
        cap = "A" if ep % 2 == 0 else "B"
        pat = pattern_a if cap == "A" else pattern_b
        for j in range(8):
            rows["id"].append(f"{ep:04d}_{j}")
            rows["book"].append(str(ep))
            rows["cap"].append(cap)
            v = int(bool(pat[k]))
            rows["top1"].append(v)
            rows["correct"].append(v)
            k += 1
    return rows


def _fake_eval(conds_rows):
    conds = {}
    for c, rows in conds_rows.items():
        acc = float(np.mean(rows["top1"]))
        conds[c] = {"condition": c, "rows": rows,
                    "summary": {"top1_acc": acc, "nll_per_token": 0.5,
                                "n_queries": len(rows["id"])}}
    return {"conditions": conds}


class TestLayoutAndTaskbed(unittest.TestCase):
    def test_layout_constants_and_gaps(self):
        self.assertEqual(e4.EP_LEN, 768)
        self.assertEqual(e4.EP_CHUNKS, 3)
        self.assertEqual(e4.CTX, 256)
        self.assertEqual(e4.TOKENS_PER_STEP, 6144)
        self.assertEqual(e4.BLOCK_A_START, 1)
        self.assertEqual(e4.BLOCK_A_END, 16)
        self.assertEqual(e4.CAP_A_POS, 25)
        self.assertEqual(e4.BLOCK_B_START, 65)
        self.assertEqual(e4.BLOCK_B_END, 80)
        self.assertEqual(e4.CAP_B_POS, 89)
        self.assertEqual(e4.PROBE_START, 512)
        self.assertEqual(e4.PROBE_END, 535)
        self.assertEqual(e4.LOSS_LOCAL, [1, 4, 7, 10, 13, 16, 19, 22])
        self.assertEqual(e4.LOSS_GLOBAL, [513, 516, 519, 522, 525, 528, 531, 534])
        self.assertGreater(e4.GAP_STUDY_A_TO_PROBE, e4.CTX)
        self.assertGreater(e4.GAP_STUDY_B_TO_PROBE, e4.CTX)
        self.assertGreater(e4.GAP_CAP_A_TO_PROBE, e4.CTX)
        self.assertGreater(e4.GAP_CAP_B_TO_PROBE, e4.CTX)
        self.assertEqual(e4.GAP_STUDY_A_TO_PROBE, 497)
        self.assertEqual(e4.GAP_STUDY_B_TO_PROBE, 433)
        self.assertEqual(e4.GAP_CAP_A_TO_PROBE, 488)
        self.assertEqual(e4.GAP_CAP_B_TO_PROBE, 424)
        self.assertTrue(e4._assert_layout())
        all_ids = list(e4.KEY_IDS) + list(e4.VALUE_IDS) + [
            e4.FILL_ID, e4.STUDY_MARK_ID, e4.CUE_MARK_ID, e4.CAP_MARK_ID,
            e4.MASK_PARTIAL_ID, e4.SENT_ID]
        self.assertEqual(len(all_ids), len(set(all_ids)))
        self.assertTrue(all(0 <= i < e4.VOCAB for i in all_ids))
        # disjoint from E3 symbol ids
        e3_ids = set(range(6000, 6008)) | set(range(6100, 6108)) | {6200, 6300, 6301, 6302,
                                                                    6303, 6304}
        self.assertEqual(len(set(all_ids) & e3_ids), 0)
        self.assertAlmostEqual(e4.CHANCE_TOP1, 0.125)
        # capture lags: in-window vs old-block (well decayed: >= 3*W => <= 5%)
        for i in range(e4.N_PAIRS):
            lag_a = e4.CAP_A_POS - (e4.BLOCK_A_START + 2 * i + 1)
            lag_b = e4.CAP_B_POS - (e4.BLOCK_B_START + 2 * i + 1)
            old = e4.CAP_B_POS - (e4.BLOCK_A_START + 2 * i + 1)
            self.assertGreaterEqual(lag_a, 2)
            self.assertLessEqual(lag_a, e4.CS_WINDOW)
            self.assertGreaterEqual(lag_b, 2)
            self.assertLessEqual(lag_b, e4.CS_WINDOW)
            self.assertGreaterEqual(old, 3 * e4.CS_WINDOW)

    def test_episode_structure_and_conflicting_blocks(self):
        ep = e4.make_episode("train", 7, capture="A", cue_mode="true")
        ep2 = e4.make_episode("train", 7, capture="A", cue_mode="true")
        self.assertTrue(np.array_equal(ep["x"], ep2["x"]))
        self.assertTrue(np.array_equal(ep["gold"], ep2["gold"]))
        self.assertEqual(ep["x"].shape, (768,))
        self.assertEqual(int(ep["x"][0]), e4.STUDY_MARK_ID)
        # block A and block B: same keys in the same order, conflicting values
        keys_a, vals_a, keys_b, vals_b = [], [], [], []
        for i in range(8):
            ba = e4.BLOCK_A_START + 2 * i
            bb = e4.BLOCK_B_START + 2 * i
            self.assertIn(int(ep["x"][ba]), e4.KEY_IDS)
            self.assertIn(int(ep["x"][ba + 1]), e4.VALUE_IDS)
            self.assertEqual(int(ep["x"][bb]), int(ep["x"][ba]))
            self.assertIn(int(ep["x"][bb + 1]), e4.VALUE_IDS)
            self.assertNotEqual(int(ep["x"][bb + 1]), int(ep["x"][ba + 1]))
            keys_a.append(int(ep["x"][ba]))
            vals_a.append(int(ep["x"][ba + 1]))
            keys_b.append(int(ep["x"][bb]))
            vals_b.append(int(ep["x"][bb + 1]))
        self.assertEqual(keys_a, keys_b)
        self.assertEqual(len(set(keys_a)), 8)
        # block B is a strict conflicting overwrite of every pair (vB_i != vA_i)
        for i in range(8):
            self.assertNotEqual(vals_a[i], vals_b[i])
        # capture marker: cap_A at CAP_A_POS only; cap_B at CAP_B_POS only
        self.assertEqual(int(ep["x"][e4.CAP_A_POS]), e4.CAP_MARK_ID)
        self.assertNotEqual(int(ep["x"][e4.CAP_B_POS]), e4.CAP_MARK_ID)
        epb = e4.make_episode("train", 7, capture="B", cue_mode="true")
        self.assertNotEqual(int(epb["x"][e4.CAP_A_POS]), e4.CAP_MARK_ID)
        self.assertEqual(int(epb["x"][e4.CAP_B_POS]), e4.CAP_MARK_ID)
        # same keys/values/cue structure for the same idx across capture modes
        self.assertTrue(np.array_equal(ep["keys"], epb["keys"]))
        self.assertTrue(np.array_equal(ep["values_a"], epb["values_a"]))
        self.assertTrue(np.array_equal(ep["values_b"], epb["values_b"]))
        self.assertTrue(np.array_equal(ep["query_pairs"], epb["query_pairs"]))
        self.assertTrue(np.array_equal(ep["x"][e4.PROBE_START:], epb["x"][e4.PROBE_START:]))
        # gold = captured block's value
        for j in range(8):
            p = int(ep["query_pairs"][j])
            self.assertEqual(int(ep["gold"][j]),
                             e4.VALUE_IDS[int(ep["values_a"][p])])
            self.assertEqual(int(epb["gold"][j]),
                             e4.VALUE_IDS[int(epb["values_b"][p])])
            self.assertEqual(int(ep["gold"][j]), int(epb["gold"][j])
                             if ep["values_a"][p] == epb["values_b"][p] else
                             int(ep["gold"][j]))
        self.assertFalse(np.array_equal(ep["gold"], epb["gold"]))
        # chunk 1 is all filler; chunk 2 has zero value tokens; queries [CUE, key, SENT]
        self.assertTrue(all(int(t) == e4.FILL_ID for t in ep["x"][256:512]))
        self.assertTrue(all(int(t) not in e4.VALUE_IDS for t in ep["x"][512:]))
        for j in range(8):
            q0 = e4.PROBE_START + 3 * j
            self.assertEqual(int(ep["x"][q0]), e4.CUE_MARK_ID)
            self.assertEqual(int(ep["x"][q0 + 2]), e4.SENT_ID)
            self.assertIn(int(ep["x"][q0 + 1]), e4.KEY_IDS)
        # fresh mapping across episodes
        other = e4.make_episode("train", 8, capture="A", cue_mode="train_mix")
        self.assertFalse(np.array_equal(ep["values_a"], other["values_a"]))

    def test_cue_modes_and_variants(self):
        ep = e4.make_episode("dev", 2, capture="A", cue_mode="true")
        noisy = e4.make_episode("dev", 2, capture="A", cue_mode="noisy_key")
        mask = e4.make_episode("dev", 2, capture="A", cue_mode="mask_key")
        self.assertTrue(np.array_equal(ep["gold"], noisy["gold"]))
        self.assertTrue(np.array_equal(ep["gold"], mask["gold"]))
        for j in range(8):
            q0 = e4.PROBE_START + 3 * j
            self.assertIn(int(noisy["x"][q0 + 1]), e4.KEY_IDS)
            self.assertNotEqual(int(noisy["x"][q0 + 1]), int(ep["x"][q0 + 1]))
            self.assertEqual(int(mask["x"][q0 + 1]), e4.MASK_PARTIAL_ID)
        sm = e4.make_shuffled_memory_episode(ep)
        # captured block A values deranged; block B untouched
        for i in range(8):
            ba = e4.BLOCK_A_START + 2 * i
            bb = e4.BLOCK_B_START + 2 * i
            self.assertEqual(int(sm["x"][ba]), int(ep["x"][ba]))
            self.assertEqual(int(sm["x"][ba + 1]),
                             e4.VALUE_IDS[int(ep["values_a"][(i + 1) % 8])])
            self.assertEqual(int(sm["x"][bb + 1]), int(ep["x"][bb + 1]))
        epb = e4.make_episode("dev", 3, capture="B", cue_mode="true")
        smb = e4.make_shuffled_memory_episode(epb)
        self.assertEqual(int(smb["x"][e4.BLOCK_A_START + 1]),
                         int(epb["x"][e4.BLOCK_A_START + 1]))
        self.assertEqual(int(smb["x"][e4.BLOCK_B_START + 1]),
                         e4.VALUE_IDS[int(epb["values_b"][1])])
        rw = e4.make_random_write_episode(ep)
        self.assertTrue(np.array_equal(rw["gold"], ep["gold"]))
        nw = e4.make_no_write_episode(ep)
        self.assertTrue(np.array_equal(nw["gold"], ep["gold"]))
        self.assertTrue(all(int(t) == e4.FILL_ID
                            for t in nw["x"][e4.BLOCK_A_START:e4.BLOCK_A_END + 1]))
        self.assertTrue(all(int(t) == e4.FILL_ID
                            for t in nw["x"][e4.BLOCK_B_START:e4.BLOCK_B_END + 1]))
        self.assertEqual(int(nw["x"][e4.CAP_A_POS]), e4.CAP_MARK_ID)
        self.assertTrue(np.array_equal(nw["x"][e4.PROBE_START:], ep["x"][e4.PROBE_START:]))
        # no_capture: no marker, same gold as auto-target block (idx 2 even -> block A)
        nc = e4.make_episode("dev", 2, capture=None, cue_mode="true")
        self.assertTrue(np.array_equal(nc["gold"], ep["gold"]))
        self.assertTrue(all(int(t) != e4.CAP_MARK_ID for t in nc["x"]))
        # short_gap: probe in chunk 1; chunk 2 filler; gold unchanged
        sg = e4.make_episode("dev", 2, capture="A", cue_mode="true", short_gap=True)
        self.assertTrue(np.array_equal(sg["gold"], ep["gold"]))
        self.assertEqual(int(sg["x"][256]), e4.CUE_MARK_ID)
        self.assertTrue(all(int(t) == e4.FILL_ID for t in sg["x"][512:]))
        self.assertTrue(all(int(t) not in e4.VALUE_IDS for t in sg["x"][256:]))
        # auto capture balances even/odd dev episodes
        self.assertEqual(e4._default_target(0), "A")
        self.assertEqual(e4._default_target(1), "B")

    def test_lag_episode_structure(self):
        for lag in (2, 24, 192):
            ep = e4.make_lag_episode("dev", 5, lag)
            self.assertEqual(int(ep["x"][e4.BLOCK_A_END + lag]), e4.CAP_MARK_ID)
            self.assertTrue(all(int(t) == e4.FILL_ID
                                for t in ep["x"][e4.BLOCK_B_START:e4.BLOCK_B_END + 1]))
            self.assertTrue(all(int(t) not in e4.VALUE_IDS for t in ep["x"][512:]))
            self.assertEqual(len(ep["gold"]), 8)
        with self.assertRaises(ValueError):
            e4.make_lag_episode("dev", 5, 240)   # capture would leave study chunk

    def test_train_dev_split_disjoint_and_probe(self):
        train_d = {e4.make_episode("train", i, capture="A" if i % 2 == 0 else "B",
                                   cue_mode="train_mix")["x"].tobytes()
                   for i in range(200)}
        dev_d = {e4.make_episode("dev", i, capture="auto", cue_mode="true")["x"].tobytes()
                 for i in range(64)}
        self.assertEqual(len(train_d & dev_d), 0)
        probe = e4.compute_probe()
        self.assertEqual(probe["probe_chunk_value_tokens"], 0)
        self.assertEqual(probe["chunk1_value_tokens"], 0)
        self.assertEqual(probe["chunk1_key_tokens"], 0)
        self.assertLess(probe["cue_lookup_top1_acc_half_split"], 2 * e4.CHANCE_TOP1)
        self.assertLess(probe["probe_chunk_markov_order2_top1_acc"], 2 * e4.CHANCE_TOP1)


class TestArmsAndModels(unittest.TestCase):
    def test_arms_params_and_breakdown(self):
        self.assertEqual(tuple(e4.ARMS), ("2l-p0", "2l-p1", "e4-cascade", "e4-tag-only",
                                          "e4-single"))
        self.assertEqual(len(e4.NEW_ARMS), 3)
        for arm in e4.CASCADE_ARMS:
            b = e4.analytic_param_breakdown(arm)
            self.assertEqual(b["cascade"], 247338, arm)
            self.assertEqual(b["total"], 7034154, arm)
        self.assertEqual(e4.analytic_param_breakdown("2l-p0")["total"], 6786816)
        self.assertEqual(e4.analytic_param_breakdown("2l-p1")["total"], 7574800)
        self.assertEqual(e4.analytic_param_breakdown("2l-p1")["plastic"], 787984)
        for arm in e4.ARMS:
            m, _ = e4.build_model(arm, seed=e4.SEED)
            self.assertEqual(m.num_params(), e4.analytic_param_breakdown(arm)["total"], arm)
        for arm in e4.CASCADE_ARMS:
            m, _ = e4.build_model(arm, seed=e4.SEED)
            self.assertEqual(m.n_added_params(), 247338, arm)
            self.assertEqual(m.n_added_params(), e4.cascade_added_params(), arm)
        p0, _ = e4.build_model("2l-p0", seed=e4.SEED)
        self.assertEqual(p0.num_params(), 6786816)
        p1, _ = e4.build_model("2l-p1", seed=e4.SEED)
        self.assertEqual(p1.num_params(), 7574800)
        self.assertEqual(p1.n_added_params(), 787984)

    def test_backbone_init_bitwise_equal_and_sidepath_params_equal(self):
        p0, _ = e4.build_model("2l-p0", tiny=True, seed=e4.SEED)
        s0 = p0.state_dict()
        side = {}
        for arm in e4.CASCADE_ARMS:
            m, _ = e4.build_model(arm, tiny=True, seed=e4.SEED)
            s1 = m.state_dict()
            n_common = 0
            for k, v in s0.items():
                self.assertIn(k, s1)
                self.assertTrue(torch.equal(v, s1[k]), f"{arm}: backbone param {k} differs")
                n_common += 1
            self.assertGreater(n_common, 10)
            self.assertTrue(any(k.startswith("cascade.") for k in s1))
            side[arm] = {k: v for k, v in s1.items() if k.startswith("cascade.")}
            for k in ("cascade.w_k.weight", "cascade.w_v.weight", "cascade.w_out.weight",
                      "cascade.gate_mlp.0.weight", "cascade.read_scale"):
                self.assertIn(k, s1)
        # identical init for every trainable side-path param across the 3 new arms
        for k in side["e4-cascade"]:
            if k.endswith("key_ids_buf") or k.endswith("value_ids_buf"):
                continue
            self.assertTrue(torch.equal(side["e4-cascade"][k], side["e4-tag-only"][k]), k)
            self.assertTrue(torch.equal(side["e4-cascade"][k], side["e4-single"][k]), k)
        # fixed orthogonal projections: P P^T = I (buffers, not parameters)
        m, _ = e4.build_model("e4-single", tiny=True, seed=e4.SEED)
        proj = m.cascade.single_proj
        self.assertEqual(tuple(proj.shape), (2, 32, 32))
        for i in range(2):
            eye = proj[i] @ proj[i].T
            self.assertTrue(torch.allclose(eye, torch.eye(32), atol=1e-4))
        self.assertFalse(any("single_proj" in n for n, _ in m.named_parameters()))

    def test_cascade_state_capacity_and_pc_mechanism(self):
        """Tiny CPU mechanism checks: three variables, capture gating, window, consume."""
        device = torch.device("cpu")
        model, _ = e4.build_model(e4.PRIMARY, tiny=True, seed=e4.SEED, device=device)
        model.eval()
        cs = model.cascade

        def state_after_chunk0(m, ep, flags=None):
            xs = torch.from_numpy(ep["x"]).long().unsqueeze(0)
            with torch.no_grad():
                _l, _h, st, ls = m.forward_chunk(xs[:, :e4.CTX], state=None, flags=flags)
            return st["cascade"], ls["cascade"]

        ep_a = e4.make_episode("dev", 0, capture="A", cue_mode="true")
        ep_b = e4.make_episode("dev", 1, capture="B", cue_mode="true")
        ep_a_as_b = e4.make_episode("dev", 0, capture="B", cue_mode="true")
        ep_nc = e4.make_episode("dev", 2, capture=None, cue_mode="true")
        ep_nw = e4.make_no_write_episode(e4.make_episode("dev", 0, capture="A",
                                                         cue_mode="true"))
        st_a, ls_a = state_after_chunk0(model, ep_a)
        st_b, ls_b = state_after_chunk0(model, ep_b)
        st_nc, _ = state_after_chunk0(model, ep_nc)
        st_nw, _ = state_after_chunk0(model, ep_nw)
        # three distinct state tensors, each (1, dk, dv); total = 3*dk*dv
        self.assertEqual(tuple(st_a["e"].shape), (1, 32, 8))
        self.assertEqual(tuple(st_a["tau"].shape), (1, 32, 8))
        self.assertEqual(tuple(st_a["W"].shape), (1, 32, 8))
        self.assertIn("last_e", st_a)
        self.assertIn("last_t", st_a)
        self.assertIn("last_W", st_a)
        self.assertEqual(st_a["t_off"], e4.CTX)
        # capture: W positive for cap_A and cap_B, exactly zero without capture / writes
        self.assertGreater(float(st_a["W"].norm()), 0.0)
        self.assertGreater(float(st_b["W"].norm()), 0.0)
        self.assertEqual(float(st_nc["W"].norm()), 0.0)
        self.assertEqual(float(st_nw["W"].norm()), 0.0)
        # cap_B W should hold block B (differ from cap_A W: captured block differs)
        self.assertFalse(torch.allclose(st_a["W"], st_b["W"], atol=1e-4))
        # write stats: 16 writes, 1 capture per episode in chunk 0
        self.assertAlmostEqual(ls_a["n_writes_per_ep"], 16.0, places=5)
        self.assertAlmostEqual(ls_a["n_captures_per_ep"], 1.0, places=5)
        self.assertGreater(ls_a["tag_ind_norm"], 0.0)
        self.assertGreater(ls_a["cap_tag_norm"], 0.0)
        # capture consumes the tag: lag=2 episode (block A only, capture at pos 18, no
        # later event in chunk 0) leaves tau exactly zero at end of chunk 0
        lag_ep = e4.make_lag_episode("dev", 0, 2)
        st_lag, ls_lag = state_after_chunk0(model, lag_ep)
        self.assertEqual(float(st_lag["tau"].norm()), 0.0)
        self.assertGreater(float(st_lag["W"].norm()), 0.0)
        # capture window: window=1 override kills the tag before capture -> W ~ 0
        st_w1, _ = state_after_chunk0(model, ep_a, flags={"window": 1.0})
        self.assertLess(float(st_w1["W"].norm()), 1e-2 * float(st_a["W"].norm()))
        # window=96 keeps the old block's tag at a late capture -> W differs from W(24)
        st_w96, _ = state_after_chunk0(model, ep_b, flags={"window": 96.0})
        self.assertFalse(torch.allclose(st_w96["W"], st_b["W"], atol=1e-4))
        # tag-only arm: same tag induction, capture ablated -> W exactly zero
        m_to, _ = e4.build_model(e4.TAGONLY, tiny=True, seed=e4.SEED, device=device)
        m_to.eval()
        st_to, ls_to = state_after_chunk0(m_to, ep_a)
        self.assertEqual(float(st_to["W"].norm()), 0.0)
        self.assertGreater(float(st_to["tau"].norm()), 0.0)
        self.assertAlmostEqual(ls_to["n_captures_per_ep"], 1.0, places=5)
        # single-timescale arm: one state matrix of matched floats (3*dk x dv);
        # state does NOT depend on where the capture marker sits (no capture mechanism)
        m_sg, _ = e4.build_model(e4.SINGLE, tiny=True, seed=e4.SEED, device=device)
        m_sg.eval()
        st_sa, _ = state_after_chunk0(m_sg, ep_a)
        st_sb, _ = state_after_chunk0(m_sg, ep_a_as_b)
        self.assertEqual(tuple(st_sa["W1"].shape), (1, 3 * 32, 8))
        self.assertNotIn("e", st_sa)
        self.assertNotIn("tau", st_sa)
        self.assertGreater(float(st_sa["W1"].norm()), 0.0)
        self.assertTrue(torch.equal(st_sa["W1"], st_sb["W1"]))
        self.assertEqual(st_sa["W1"].numel(), 3 * 32 * 8)

    def test_readout_plugs_and_long_gap_tag_decay(self):
        device = torch.device("cpu")
        model, _ = e4.build_model(e4.PRIMARY, tiny=True, seed=e4.SEED, device=device)
        model.eval()
        p0, _ = e4.build_model("2l-p0", tiny=True, seed=e4.SEED, device=device)
        p0.eval()
        ep = e4.make_episode("dev", 0, capture="A", cue_mode="true")
        xs = torch.from_numpy(ep["x"]).long().unsqueeze(0)

        def run_full(m, flags=None):
            st, stats = None, []
            with torch.no_grad():
                for c in range(e4.EP_CHUNKS):
                    _l, _h, st, lsc = m.forward_chunk(
                        xs[:, c * e4.CTX:(c + 1) * e4.CTX], state=st, flags=flags)
                    stats.append(lsc.get("cascade"))
            return st, stats

        st_full, stats = run_full(model)
        probe_st = stats[-1]
        # long-gap probe: tag readout is ~dead; slow readout carries the memory
        self.assertGreater(probe_st["read_c2_r_slow_norm"], 1e-3)
        self.assertLess(probe_st["read_c2_r_tag_norm"], 0.05 * probe_st["read_c2_r_slow_norm"])
        self.assertGreater(probe_st["read_c2_gate"], 0.05)
        self.assertLessEqual(probe_st["read_c2_gate"], 1.0)
        # tag-only arm: at the long-gap probe both readouts are ~zero
        m_to, _ = e4.build_model(e4.TAGONLY, tiny=True, seed=e4.SEED, device=device)
        m_to.eval()
        _st_to, stats_to = run_full(m_to)
        self.assertLess(stats_to[-1]["read_c2_r_tag_norm"], 1e-4)
        self.assertLess(stats_to[-1]["read_c2_total_norm"], 1e-6)
        self.assertEqual(stats_to[-1]["W_norm"], 0.0)
        # single arm: readout at probe positive (single state persists)
        m_sg, _ = e4.build_model(e4.SINGLE, tiny=True, seed=e4.SEED, device=device)
        m_sg.eval()
        _st_sg, stats_sg = run_full(m_sg)
        self.assertGreater(stats_sg[-1]["read_c2_r_slow_norm"] + stats_sg[-1]["read_c2_r_tag_norm"],
                           1e-3)
        # gateoff => cascade contributes exactly zero (hidden == plain backbone hidden)
        with torch.no_grad():
            stg = None
            for c in range(e4.EP_CHUNKS):
                _l, h_g, stg, _ = model.forward_chunk(
                    xs[:, c * e4.CTX:(c + 1) * e4.CTX], state=stg, flags={"gate": "off"})
            h_p = None
            for c in range(e4.EP_CHUNKS):
                _l, h_p, _s, _ = p0.forward_chunk(xs[:, c * e4.CTX:(c + 1) * e4.CTX],
                                                  state=None)
        self.assertTrue(torch.allclose(h_g, h_p, atol=1e-5, rtol=1e-4))
        # slow_off => probe slow readout zero; tag_off => probe tag readout zero
        _s1, st_so = run_full(model, flags={"slow": "off"})
        _s2, st_to2 = run_full(model, flags={"tag": "off"})
        self.assertEqual(st_so[-1]["read_c2_r_slow_norm"], 0.0)
        self.assertEqual(st_to2[-1]["read_c2_r_tag_norm"], 0.0)
        # W window / tau1 overrides change readout stats (plugs parsed correctly)
        self.assertEqual(e4._eval_flags("W_48"), {"window": 48.0})
        self.assertEqual(e4._eval_flags("tau_512"), {"tau1": 512.0})
        self.assertEqual(e4._eval_flags("tag_off"), {"tag": "off"})
        _s3, st_w48 = run_full(model, flags={"window": 48.0})
        self.assertNotAlmostEqual(st_w48[-1]["read_c2_r_slow_norm"],
                                  probe_st["read_c2_r_slow_norm"], places=6)
        _s4, st_t4096 = run_full(m_sg, flags={"tau1": 4096.0})
        self.assertGreater(st_t4096[-1]["read_c2_r_tag_norm"],
                           stats_sg[-1]["read_c2_r_tag_norm"])

    def test_forward_backward_tiny_all_arms(self):
        x_np, gold_np, _eps = e4.build_train_batch(0)
        for arm in e4.ARMS:
            model, cfg = e4.build_model(arm, tiny=True, seed=e4.SEED)
            model.train()
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
            opt.zero_grad(set_to_none=True)
            loss, info = e4.e4_step_loss(model, x_np[:2], gold_np[:2], torch.device("cpu"))
            self.assertTrue(np.isfinite(float(info["ce_task"])))
            loss.backward()
            named = dict(model.named_parameters())
            if arm in e4.CASCADE_ARMS:
                for k in ("cascade.w_k.weight", "cascade.w_v.weight", "cascade.w_out.weight",
                          "cascade.gate_mlp.2.weight", "cascade.read_scale"):
                    self.assertIsNotNone(named[k].grad, k)
                    self.assertGreater(float(named[k].grad.abs().sum()), 0.0, k)
                # single_proj must never get a gradient (buffer)
                self.assertNotIn("cascade.single_proj", named)
            opt.step()
            model.eval()
            with torch.no_grad():
                xb = torch.from_numpy(x_np[:2]).long()
                st = None
                for c in range(e4.EP_CHUNKS):
                    lc, _h, st, _ = model.forward_chunk(
                        xb[:, c * e4.CTX:(c + 1) * e4.CTX], state=st)
            self.assertEqual(tuple(lc.shape), (2, e4.CTX, e4.VOCAB))

    def test_eval_conditions_tiny(self):
        model, _ = e4.build_model(e4.PRIMARY, tiny=True, seed=e4.SEED)
        dev = torch.device("cpu")
        for cond in ("true", "short_gap", "no_capture", "shuffled_memory", "random_write",
                     "no_write", "noisy_key", "mask_key"):
            out = e4._run_condition(model, dev, cond, plug=None, batch=4, use_amp=False,
                                    n_episodes=8)
            self.assertEqual(out["n_queries"], 8 * e4.Q_PER_EP)
            self.assertEqual(len(out["rows"]["id"]), 8 * e4.Q_PER_EP)
            self.assertEqual(len(out["rows"]["cap"]), 8 * e4.Q_PER_EP)
            if cond == "true":
                self.assertIn("wrong_value_control", out)
                self.assertEqual(len(out["wrong_value_control"]["rows"]["id"]), 64)
                caps = out["rows"]["cap"]
                self.assertEqual(caps[0], "A")
                self.assertEqual(caps[e4.Q_PER_EP], "B")
        out = e4._run_condition(model, dev, "true", plug="tag_off", batch=4, use_amp=False,
                                n_episodes=8)
        self.assertEqual(out["plug"], "tag_off")
        self.assertIn("cascade.read_c2_r_slow_norm", out["cascade_stats_eval"])
        # short_gap reads at chunk 1 (probe chunk index 1)
        out_sg = e4._run_condition(model, dev, "short_gap", plug=None, batch=4,
                                   use_amp=False, n_episodes=8)
        self.assertIn("cascade.read_c1_r_slow_norm", out_sg["cascade_stats_eval"])
        # lag-curve mini run (monkeypatched small)
        old_lags, old_eps = e4.LAG_CURVE, e4.LAG_EPISODES
        try:
            e4.LAG_CURVE, e4.LAG_EPISODES = (2, 64), 8
            curve = e4._run_lag_curve(model, dev, batch=4, use_amp=False)
        finally:
            e4.LAG_CURVE, e4.LAG_EPISODES = old_lags, old_eps
        self.assertEqual(set(curve.keys()), {"2", "64"})
        self.assertEqual(curve["2"]["n_queries"], 64)


class TestBudgetsRulesConfig(unittest.TestCase):
    def test_budgets_labels_and_lr(self):
        bf, bm = e4.budget_spec("fast"), e4.budget_spec("mid")
        self.assertEqual(bf["steps"], 300)
        self.assertEqual(bf["tokens_total"], 1843200)
        self.assertTrue(bf["pre_registered"])
        self.assertIn("FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE", bf["evidence_label"])
        self.assertEqual(bm["steps"], 3255)
        self.assertEqual(bm["tokens_total"], 19998720)
        self.assertFalse(bm["pre_registered"])
        self.assertIn("EXPLORATORY_MID_NOT_PREREGISTERED", bm["evidence_label"])
        self.assertEqual(e4.lr_at_step(0, 300, 30), p8.LR / 30.0)
        self.assertAlmostEqual(e4.lr_at_step(30, 300, 30), p8.LR, places=7)
        self.assertAlmostEqual(e4.lr_at_step(300, 300, 30), p8.LR_MIN, places=7)

    def test_efficiency_numbers(self):
        eff = e4.efficiency_spec()
        self.assertEqual(eff["cascade_added_params"], 247338)
        self.assertEqual(eff["cascade_total_params"], 7034154)
        self.assertEqual(eff["e3_engram_added_params"], 280106)
        self.assertEqual(eff["dense_parent_added_params"], 787984)
        self.assertLess(eff["cascade_added_params"], eff["e3_engram_added_params"])
        self.assertLess(eff["e3_engram_added_params"], eff["dense_parent_added_params"])
        self.assertLess(eff["cascade_added_flops_per_token_amortized"],
                        eff["dense_parent_plastic_flops_per_token"])
        self.assertLess(eff["cascade_added_flops_per_token_amortized"], 40000)
        self.assertEqual(eff["cascade_state_floats_per_episode"], 98304)
        self.assertEqual(eff["single_state_floats_per_episode"], 98304)
        self.assertEqual(eff["cascade_state_floats_per_episode"],
                         eff["single_state_floats_per_episode"])
        self.assertEqual(eff["tag_only_state_floats_allocated"], 98304)
        self.assertEqual(eff["tag_only_state_floats_active"], 65536)
        self.assertEqual(eff["single_fixed_projection_buffers_floats"], 2 * 512 * 512)
        self.assertEqual(eff["e3_engram_state_floats_active"], 1664)
        self.assertEqual(eff["dense_parent_fast_state_floats"], 32768)

    def test_reading_rules_and_retention(self):
        n = 512 * 8
        rng = np.random.default_rng(0)
        pat_A_true = rng.random(n) < 0.95           # cascade true (both caps)
        pat_single_true = rng.random(n) < 0.50      # recency: succeeds cap_B, fails cap_A
        # make cap_A of single fail and cap_B succeed
        for ep in range(512):
            cap = "A" if ep % 2 == 0 else "B"
            for j in range(8):
                k = ep * 8 + j
                pat_single_true[k] = (rng.random() < 0.95) if cap == "B" else (rng.random() < 0.08)
        pat_tagonly = rng.random(n) < 0.125
        pat_plain = rng.random(n) < 0.125
        pat_shuf = rng.random(n) < 0.125
        pat_nocap = rng.random(n) < 0.125
        pat_now = rng.random(n) < 0.125
        pat_mask = rng.random(n) < 0.125
        common = {"no_capture": _fake_true_rows(pat_nocap, pat_nocap),
                  "shuffled_memory": _fake_true_rows(pat_shuf, pat_shuf),
                  "random_write": _fake_true_rows(pat_shuf, pat_shuf),
                  "no_write": _fake_true_rows(pat_now, pat_now),
                  "noisy_key": _fake_true_rows(pat_shuf, pat_shuf),
                  "mask_key": _fake_true_rows(pat_mask, pat_mask),
                  "short_gap": _fake_true_rows(pat_A_true, pat_A_true)}
        evs = {
            "2l-p0": _fake_eval({**common, "true": _fake_true_rows(pat_plain, pat_plain)}),
            "2l-p1": _fake_eval({**common, "true": _fake_true_rows(pat_plain, pat_plain)}),
            "e4-cascade": _fake_eval({**common, "true": _fake_true_rows(pat_A_true, pat_A_true)}),
            "e4-tag-only": _fake_eval({**common, "true": _fake_true_rows(pat_tagonly, pat_tagonly)}),
            "e4-single": _fake_eval({**common, "true": _fake_true_rows(pat_single_true,
                                                                       pat_single_true)}),
        }
        trains = {arm: {"history": [{"ce_task": 0.5}, {"ce_task": 0.4}]}
                  for arm in e4.CASCADE_ARMS}
        prim = e4.primary_family(evs)
        self.assertEqual(len(prim), 4)
        for rec in prim.values():
            self.assertTrue(rec["cleared_gain"], rec["comparison"])
        gate = e4.learnability_gate(evs, trains)
        self.assertTrue(gate["any_learnable"])
        self.assertTrue(gate["plain_ref_at_chance_le_20"])
        ret = e4.retention_guard(evs)
        self.assertTrue(ret["healthy"])
        reading = e4.classify_reading(prim, True, retention_ok=True)
        self.assertEqual(reading, "TAG_CAPTURE_CASCADE_SUPPORTED")
        self.assertEqual(e4.classify_fast_reading(False), "TASK_NOT_LEARNED_AT_FAST")
        self.assertEqual(e4.classify_reading(prim, False), "TASK_NOT_LEARNED_AT_MID")
        # partial: only C1 cleared
        prim_partial = {k: {"informative_gain": False, "direction": "tie",
                            "ci_cluster_excludes_zero": False,
                            "above_floor_2x_chance": True, "holm_adjusted_p": 1.0}
                        for k in prim}
        first = next(iter(prim_partial))
        prim_partial[first] = {"informative_gain": True, "direction": "gain",
                               "ci_cluster_excludes_zero": True,
                               "above_floor_2x_chance": True, "holm_adjusted_p": 0.0}
        self.assertEqual(e4.classify_reading(prim_partial, True, retention_ok=True),
                         "TAG_CAPTURE_CASCADE_PARTIAL")
        # harm -> HARM_REGRESSION
        prim_harm = {k: dict(v) for k, v in prim_partial.items()}
        prim_harm[first] = {"informative_gain": False, "direction": "loss",
                            "ci_cluster_excludes_zero": True,
                            "above_floor_2x_chance": True, "holm_adjusted_p": 0.01}
        self.assertEqual(e4.classify_reading(prim_harm, True, retention_ok=True),
                         "HARM_REGRESSION")
        # floor arms do not pass the gate
        evs_floor = {
            arm: _fake_eval({"true": _fake_true_rows(pat_plain, pat_plain),
                             "shuffled_memory": _fake_true_rows(pat_plain, pat_plain),
                             "no_write": _fake_true_rows(pat_plain, pat_plain)})
            for arm in e4.CASCADE_ARMS}
        gate2 = e4.learnability_gate(evs_floor, {})
        self.assertFalse(gate2["any_learnable"])

    def test_config_mirror_matches_module(self):
        cfg = json.loads(e4.CONFIG_MIRROR.read_text(encoding="utf-8"))
        self.assertEqual(cfg["card"], e4.CARD)
        self.assertEqual(cfg["schema"], "plastic_8k_2l_e4_config_v1")
        tb = cfg["taskbed"]
        ts = e4.taskbed_spec()
        for k in ("ep_len", "ep_chunks", "ctx", "episodes_per_step", "tokens_per_step",
                  "n_pairs", "pair_len", "q_per_ep", "q_len", "key_symbols", "value_symbols",
                  "study_mark_pos", "block_a_start", "block_a_end", "cap_a_pos",
                  "block_b_start", "block_b_end", "cap_b_pos", "probe_start", "probe_end",
                  "short_gap_probe_start", "short_gap_probe_end",
                  "gap_study_a_to_probe", "gap_study_b_to_probe",
                  "gap_cap_a_to_probe", "gap_cap_b_to_probe",
                  "loss_global", "loss_local", "dev_episodes", "train_seed", "dev_seed",
                  "chance_top1", "supervised_tokens_per_step"):
            self.assertEqual(tb[k], ts[k], k)
        self.assertEqual(tb["cue_modes"], list(e4.CUE_MODES))
        self.assertEqual(tb["cue_train_probs"], list(e4.CUE_TRAIN_PROBS))
        cs = cfg["cascade"]
        spec = e4.cascade_spec()
        for k in ("dk", "kwta", "dv", "tau_e", "window", "tau_slow", "ind_kappa",
                  "ind_theta", "gate_hidden", "read_scale_init", "single_tau",
                  "single_mult", "eta_e", "eta_capture"):
            self.assertEqual(cs[k], spec[k], k)
        for arm in e4.ARMS:
            self.assertEqual(cfg["arms"][arm]["params"],
                             e4.analytic_param_breakdown(arm)["total"], arm)
            self.assertEqual(cfg["arms"][arm]["layout"], e4.ARM_SPECS[arm]["layout"], arm)
            self.assertEqual(cfg["arms"][arm]["added"],
                             e4.analytic_param_breakdown(arm).get("cascade", 0)
                             if arm in e4.CASCADE_ARMS else
                             e4.analytic_param_breakdown(arm).get("plastic", 0), arm)
        self.assertEqual(cfg["budgets"]["fast"]["steps"], 300)
        self.assertEqual(cfg["budgets"]["fast"]["tokens_total"], 1843200)
        self.assertEqual(cfg["budgets"]["mid"]["steps"], 3255)
        self.assertEqual(cfg["budgets"]["mid"]["tokens_total"], 19998720)
        self.assertEqual(cfg["primary_endpoint"]["holm_m"], e4.HOLM_M)
        got = [list(x) for x in cfg["primary_endpoint"]["comparisons"]]
        want = [[a, b, c] for a, b, c, _ in e4.PRIMARY_COMPARISONS]
        self.assertEqual(got, want)
        eff = cfg["efficiency_claim_pre_registered"]
        self.assertEqual(eff["cascade_added_params"],
                         e4.efficiency_spec()["cascade_added_params"])
        self.assertEqual(eff["cascade_added_flops_per_token_amortized"],
                         e4.efficiency_spec()["cascade_added_flops_per_token_amortized"])
        self.assertEqual(eff["cascade_state_floats_per_episode"], 98304)

    def test_frozen_ruler_unchanged(self):
        meta = json.loads(p8.DEV_META.read_text(encoding="utf-8"))
        self.assertTrue(meta["tasks_sha256"].startswith("013f9f75d411f01f"))

    def test_snapshot_mid_isolation(self):
        tmp = Path(tempfile.mkdtemp())
        old = e4.MID_DIR
        try:
            e4.MID_DIR = tmp / "snap"
            man = e4.snapshot_mid_cmd(SimpleNamespace(force=False))
            self.assertTrue((tmp / "snap" / "snapshot_manifest.json").exists())
            self.assertTrue((tmp / "snap" / man["code_snapshot"]).exists())
            self.assertEqual(man["module_sha256"], e4.sha_or_none(Path(e4.__file__)))
            self.assertIn("EXPLORATORY_MID_NOT_PREREGISTERED", man["label"])
            chk = e4.check_mid_snapshot()
            self.assertEqual(chk["card"], e4.CARD)
            p = tmp / "snap" / "snapshot_manifest.json"
            m2_ = json.loads(p.read_text(encoding="utf-8"))
            m2_["module_sha256"] = "0" * 64
            p.write_text(json.dumps(m2_), encoding="utf-8")
            with self.assertRaises(RuntimeError):
                e4.check_mid_snapshot()
        finally:
            e4.MID_DIR = old
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
