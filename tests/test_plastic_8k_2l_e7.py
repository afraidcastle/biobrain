"""CPU unit tests for E7 learned working-memory state vs long-gap episodic consolidation
(card t_ddb5987a)."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import plastic_8k as p8  # noqa: E402
import plastic_8k_2l as m2  # noqa: E402
import plastic_8k_2l_e7 as e7  # noqa: E402

ALL_ARMS = e7.ARMS
NEW = e7.NEW_ARMS


def _rows_acc(n_ep, p, suffix, seed, n=8):
    rng = np.random.default_rng(int(seed))
    ok = (rng.random(n_ep * n) < float(p)).astype(int).tolist()
    ids, books = [], []
    for ep in range(n_ep):
        for j in range(n):
            ids.append(f"{ep:04d}_{suffix}{j}")
            books.append(str(ep))
    return {"id": ids, "book": books, "top1": ok, "correct": ok}


def _fake_eval(near_p, far_p, seed_near, seed_far, n_ep=64, shuf_p=0.125, nw_p=0.125):
    rn = _rows_acc(n_ep, near_p, "n", seed_near)
    rf = _rows_acc(n_ep, far_p, "f", seed_far)
    rsh_n = _rows_acc(n_ep, shuf_p, "n", 9000 + seed_near)
    rsh_f = _rows_acc(n_ep, shuf_p, "f", 9000 + seed_far)
    rnw_n = _rows_acc(n_ep, nw_p, "n", 8000 + seed_near)
    rnw_f = _rows_acc(n_ep, nw_p, "f", 8000 + seed_far)
    rmk_n = _rows_acc(n_ep, nw_p, "n", 7000 + seed_near)
    rmk_f = _rows_acc(n_ep, nw_p, "f", 7000 + seed_far)

    def _c(name, r_n, r_f):
        return {"condition": name, "plug": None,
                "rows_near": r_n, "rows_far": r_f,
                "rows_all": {"id": r_n["id"] + r_f["id"],
                             "book": r_n["book"] + r_f["book"],
                             "top1": r_n["top1"] + r_f["top1"],
                             "correct": r_n["correct"] + r_f["correct"]},
                "summary": {"top1_near": float(np.mean(r_n["top1"])),
                            "top1_far": float(np.mean(r_f["top1"])),
                            "top1_acc": float(np.mean(r_n["top1"] + r_f["top1"]))}}
    return {"conditions": {"true": _c("true", rn, rf),
                           "shuffled_memory": _c("shuffled_memory", rsh_n, rsh_f),
                           "no_write": _c("no_write", rnw_n, rnw_f),
                           "mask_key": _c("mask_key", rmk_n, rmk_f)}}


class TestLayoutAndTaskbed(unittest.TestCase):
    def test_layout_constants(self):
        self.assertTrue(e7._assert_layout())
        self.assertEqual(e7.EP_LEN, 512)
        self.assertEqual(e7.EP_CHUNKS, 2)
        self.assertEqual(e7.TOKENS_PER_STEP, 4096)
        self.assertEqual(e7.WRITE_END, 16)
        self.assertEqual((e7.DISTRACTOR_START, e7.DISTRACTOR_END), (17, 20))
        self.assertEqual((e7.NEAR_START, e7.NEAR_END), (21, 44))
        self.assertEqual(e7.NEAR_LOSS_GLOBAL, [22, 25, 28, 31, 34, 37, 40, 43])
        self.assertEqual((e7.FAR_START, e7.FAR_END), (256, 279))
        self.assertEqual(e7.FAR_LOSS_GLOBAL, [257, 260, 263, 266, 269, 272, 275, 278])
        self.assertEqual(e7.FAR_LOSS_LOCAL, [1, 4, 7, 10, 13, 16, 19, 22])
        self.assertEqual(e7.N_ANSWER_PER_EP, 16)
        self.assertAlmostEqual(e7.CHANCE_TOP1, 0.125)
        self.assertEqual(e7.NEAR_GAP_MAX, 32)
        self.assertEqual((e7.FAR_GAP_MIN, e7.FAR_GAP_MAX), (241, 276))
        self.assertEqual(e7.HOLM_M_NEAR, 4)
        self.assertEqual(e7.HOLM_M_FAR, 3)
        self.assertEqual(e7.WM_DK, 64)
        self.assertEqual(e7.WM_DV, 32)
        self.assertEqual(e7.WM_GATED_PARAMS, 57268)
        self.assertEqual(e7.WM_WIDE_DK, 81)
        self.assertEqual(e7.WM_WIDE_PARAMS, 57217)
        tb = e7.taskbed_spec()
        self.assertTrue(tb["new_taskbed"])
        self.assertFalse(tb["text_data_used"])
        self.assertEqual(tb["supervised_tokens_per_step"], 128)
        self.assertEqual(tb["dev_query_rows"], 8192)

    def test_symbol_ids_disjoint_and_in_vocab(self):
        ids = set(e7.KEY_IDS) | set(e7.VALUE_IDS) | {
            e7.FILL_ID, e7.WRITE_MARK_ID, e7.CUE_MARK_ID, e7.MASK_PARTIAL_ID, e7.SENT_ID}
        self.assertEqual(len(ids), 8 + 8 + 5)
        self.assertTrue(all(0 <= i < e7.VOCAB for i in ids))
        self.assertEqual(set(e7.KEY_IDS), set(range(6000, 6008)))
        self.assertEqual(set(e7.VALUE_IDS), set(range(6100, 6108)))

    def test_episode_structure(self):
        keyset, valset = set(e7.KEY_IDS), set(e7.VALUE_IDS)
        for idx in (0, 1, 7, 31, 200):
            ep = e7.make_episode("dev", idx, "true")
            x = ep["x"]
            self.assertEqual(len(x), e7.EP_LEN)
            self.assertEqual(int(x[0]), e7.WRITE_MARK_ID)
            # 8 distinct keys and 8 distinct values (one-to-one fresh mapping)
            self.assertEqual(len(set(ep["keys"].tolist())), 8)
            self.assertEqual(len(set(ep["values"].tolist())), 8)
            # content-triggered write positions are exactly 2,4,..,16
            wp = [t for t in range(1, e7.EP_LEN)
                  if int(x[t]) in valset and int(x[t - 1]) in keyset]
            self.assertEqual(wp, list(range(2, 17, 2)))
            # near queries: triples [CUE, key, SENT] at 21..44, gold matches pair values
            for j in range(8):
                q0 = e7.NEAR_START + 3 * j
                self.assertEqual(int(x[q0]), e7.CUE_MARK_ID)
                self.assertEqual(int(x[q0 + 2]), e7.SENT_ID)
                p = int(ep["near_pairs"][j])
                self.assertEqual(int(x[q0 + 1]), e7.KEY_IDS[int(ep["keys"][p])])
                self.assertEqual(int(ep["gold"][j]), e7.VALUE_IDS[int(ep["values"][p])])
                self.assertGreaterEqual(ep["near_gaps"][j], 6)
                self.assertLessEqual(ep["near_gaps"][j], 32)
            for j in range(8):
                q0 = e7.FAR_START + 3 * j
                self.assertEqual(int(x[q0]), e7.CUE_MARK_ID)
                self.assertEqual(int(x[q0 + 2]), e7.SENT_ID)
                p = int(ep["far_pairs"][j])
                self.assertEqual(int(x[q0 + 1]), e7.KEY_IDS[int(ep["keys"][p])])
                self.assertEqual(int(ep["gold"][8 + j]), e7.VALUE_IDS[int(ep["values"][p])])
                self.assertGreaterEqual(ep["far_gaps"][j], 241)
                self.assertLessEqual(ep["far_gaps"][j], 276)
            # chunk 1 has zero value tokens
            self.assertFalse(any(int(t) in valset for t in x[e7.CTX:]))
            # distractor value tokens are not preceded by a key
            for dp in (e7.DISTRACTOR_START, e7.DISTRACTOR_START + 2):
                self.assertIn(int(x[dp]), valset)
                self.assertNotIn(int(x[dp - 1]), keyset)
            # gold values never appear at the query key positions
            for pos in e7.NEAR_LOSS_GLOBAL + e7.FAR_LOSS_GLOBAL:
                self.assertNotIn(int(x[pos]), valset)

    def test_episode_determinism_and_fresh_mapping(self):
        a = e7.make_episode("dev", 3, "true")
        b = e7.make_episode("dev", 3, "true")
        c = e7.make_episode("dev", 4, "true")
        self.assertTrue(np.array_equal(a["x"], b["x"]))
        self.assertTrue(np.array_equal(a["gold"], b["gold"]))
        self.assertFalse(np.array_equal(a["x"], c["x"]))
        self.assertFalse(np.array_equal(a["values"], c["values"]))
        tr = e7.make_episode("train", 3, "train_mix")
        self.assertFalse(np.array_equal(a["x"], tr["x"]))
        # near permutation constraint holds for the sampled permutation
        for j in range(8):
            self.assertLessEqual(20 + 3 * j - 2 * int(a["near_pairs"][j]), 32)

    def test_train_dev_disjoint_sample(self):
        train = set(e7.make_episode("train", i, "train_mix")["x"].tobytes()
                    for i in range(1200))
        dev = set(e7.make_episode("dev", i, "true")["x"].tobytes()
                  for i in range(e7.DEV_EPISODES))
        self.assertEqual(len(train & dev), 0)

    def test_shuffled_memory_control(self):
        ep = e7.make_episode("dev", 5, "true")
        sh = e7.make_shuffled_memory_episode(ep)
        self.assertTrue(np.array_equal(ep["gold"], sh["gold"]))
        self.assertTrue(np.array_equal(ep["x"][:e7.WRITE_START], sh["x"][:e7.WRITE_START]))
        self.assertTrue(np.array_equal(ep["x"][e7.DISTRACTOR_START:],
                                       sh["x"][e7.DISTRACTOR_START:]))
        written = np.roll(ep["values"], -1)
        for i in range(8):
            self.assertEqual(int(sh["x"][2 + 2 * i]), e7.VALUE_IDS[int(written[i])])
        # cyclic derangement of a permutation: every stored value != its original value
        self.assertTrue(all(int(written[i]) != int(ep["values"][i]) for i in range(8)))

    def test_random_write_and_no_write_controls(self):
        ep = e7.make_episode("dev", 6, "true")
        rw = e7.make_random_write_episode(ep)
        self.assertTrue(np.array_equal(ep["gold"], rw["gold"]))
        self.assertTrue(np.array_equal(ep["x"][:e7.WRITE_START], rw["x"][:e7.WRITE_START]))
        self.assertEqual(len(rw["values_written"]), 8)
        nw = e7.make_no_write_episode(ep)
        self.assertTrue(np.array_equal(ep["gold"], nw["gold"]))
        self.assertTrue(np.all(nw["x"][:e7.DISTRACTOR_END + 1] == e7.FILL_ID))
        # no gold value token appears anywhere in the no-fact context
        valset = set(e7.VALUE_IDS)
        self.assertFalse(any(int(t) in valset for t in nw["x"]))
        self.assertTrue(np.array_equal(ep["x"][e7.NEAR_START:], nw["x"][e7.NEAR_START:]))

    def test_near_query_not_trivially_copyable(self):
        valset = set(e7.VALUE_IDS)
        near_total = near_recent_match = 0
        for idx in range(64):
            ep = e7.make_episode("dev", idx, "true")
            x = ep["x"]
            for j in range(8):
                pos = e7.NEAR_LOSS_GLOBAL[j]
                last = None
                for q in range(pos - 1, -1, -1):
                    if int(x[q]) in valset:
                        last = int(x[q])
                        break
                near_total += 1
                near_recent_match += int(last == int(ep["gold"][j]))
        self.assertLessEqual(near_recent_match / near_total, 0.2)
        # 8 distinct gold values per episode => a fixed-pair value lookup cannot beat 1/8
        ep = e7.make_episode("dev", 9, "true")
        self.assertEqual(len(set(ep["gold"].tolist())), 8)

    def test_probe_at_chance(self):
        pr = e7.compute_probe()
        self.assertEqual(pr["chunk1_value_tokens"], 0)
        self.assertTrue(pr["all_probes_at_chance"])
        for k in ("marginal_predictor_top1_acc", "latest_value_token_predictor_near_top1",
                  "latest_value_token_predictor_far_top1", "last_pair_value_predictor_top1",
                  "key_lookup_top1_acc_half_split", "markov_order2_top1_acc_half_split"):
            self.assertLessEqual(pr[k], 0.2, k)
            self.assertGreaterEqual(pr[k], 0.08, k)


class TestModelAndAccounting(unittest.TestCase):
    def test_param_accounting_all_arms(self):
        exp_total = {"2l-p0": 6786816, "2l-p1": 7574800, "e7-wm-state": 6844084,
                     "e7-wm-state-wide": 6844033, "e7-wm-state-zero": 6844084}
        exp_added = {"2l-p0": 0, "2l-p1": 787984, "e7-wm-state": 57268,
                     "e7-wm-state-wide": 57217, "e7-wm-state-zero": 57268}
        for arm in ALL_ARMS:
            m, cfg = e7.build_model(arm, tiny=False, seed=e7.SEED)
            pb = e7.analytic_param_breakdown(arm)
            self.assertEqual(m.num_params(), pb["total"], arm)
            self.assertEqual(m.num_params(), exp_total[arm], arm)
            self.assertEqual(m.n_added_params(), exp_added[arm], arm)
            if arm in NEW:
                self.assertEqual(pb["wm"], exp_added[arm], arm)
            del m
        es = e7.efficiency_spec()
        self.assertTrue(es["wm_wide_param_match_within_tol"])
        self.assertEqual(es["wm_wide_param_diff"], -51)
        self.assertLessEqual(abs(es["wm_wide_param_diff"]),
                             e7.WM_PARAM_MATCH_TOL * e7.WM_GATED_PARAMS)
        self.assertEqual(es["dense_parent_added_params"], 787984)
        self.assertEqual(es["dense_parent_fast_state_floats"], 32768)

    def test_flops_and_state_accounting(self):
        es = e7.efficiency_spec()
        self.assertEqual(es["wm_added"]["e7-wm-state"]["added_flops_per_token"], 22016)
        self.assertEqual(es["wm_added"]["e7-wm-state-zero"]["added_flops_per_token"], 0)
        self.assertGreater(es["wm_added"]["e7-wm-state-wide"]["added_flops_per_token"], 0)
        self.assertEqual(es["wm_added"]["e7-wm-state"]["state_floats_per_episode"], 2048)
        self.assertEqual(es["wm_added"]["e7-wm-state-wide"]["state_floats_per_episode"], 2592)
        self.assertEqual(e7.flops_per_token("e7-wm-state")["total"], 13786112)
        self.assertEqual(e7.flops_per_token("2l-p0")["total"], 13764096)
        self.assertEqual(e7.flops_per_token("2l-p1")["total"], 16254464)
        self.assertEqual(e7.flops_per_token("e7-wm-state-zero")["total"], 13764096)
        self.assertEqual(e7.analytic_param_breakdown("e7-wm-state")["layout"], "wm_state")
        self.assertEqual(e7.analytic_param_breakdown("2l-p1")["plastic"], 787984)

    def test_init_equality_backbone(self):
        p8.seed_all(e7.SEED)
        ref, _ = e7.build_model("2l-p0", tiny=True, seed=e7.SEED)
        sref = ref.state_dict()
        ref_keys = sorted(k for k in sref if not k.startswith("wm.") and
                          not k.endswith("key_ids_buf") and not k.endswith("value_ids_buf"))
        for arm in NEW:
            p8.seed_all(e7.SEED)
            m, _ = e7.build_model(arm, tiny=True, seed=e7.SEED)
            sm = m.state_dict()
            for k in ref_keys:
                self.assertIn(k, sm, f"{arm} missing {k}")
                self.assertTrue(torch.equal(sref[k], sm[k]), f"{arm} backbone {k} differs at init")
            self.assertTrue(any(k.startswith("wm.") for k in sm), arm)
            del m
        del ref

    def test_tied_weights_all_arms(self):
        for arm in ALL_ARMS:
            m, _ = e7.build_model(arm, tiny=True, seed=e7.SEED)
            self.assertEqual(m.head.weight.data_ptr(), m.tok_emb.weight.data_ptr(), arm)
            del m

    def test_zero_variant_forward_equals_plain(self):
        x_np, gold_np, _ = e7.build_train_batch(0)
        xb = torch.from_numpy(x_np[:2].astype(np.int64))
        p8.seed_all(e7.SEED)
        mp, _ = e7.build_model("2l-p0", tiny=True, seed=e7.SEED)
        p8.seed_all(e7.SEED)
        mz, _ = e7.build_model("e7-wm-state-zero", tiny=True, seed=e7.SEED)
        mp.eval(); mz.eval()
        with torch.no_grad():
            for m, name in ((mp, "plain"), (mz, "zero")):
                pass
            lp0, _h, _s, _ls = mp.forward_chunk(xb[:, :e7.CTX], state=None)
            lp1, _h, _s, _ls = mp.forward_chunk(xb[:, e7.CTX:], state=None)
            lz0, _h, sz0, lsz = mz.forward_chunk(xb[:, :e7.CTX], state=None)
            lz1, _h, sz1, _ls = mz.forward_chunk(xb[:, e7.CTX:], state=sz0)
        self.assertTrue(torch.equal(lp0, lz0))
        self.assertTrue(torch.equal(lp1, lz1))
        self.assertEqual(float(sz0["wm"].abs().sum()), 0.0)
        self.assertEqual(float(sz1["wm"].abs().sum()), 0.0)
        self.assertEqual(float(lsz["wm"]["wm_n_writes"]), 0.0)
        del mp, mz

    def test_wm_off_flag_equals_zero_variant(self):
        x_np, gold_np, _ = e7.build_train_batch(0)
        xb = torch.from_numpy(x_np[:2].astype(np.int64))
        p8.seed_all(e7.SEED)
        mg, _ = e7.build_model("e7-wm-state", tiny=True, seed=e7.SEED)
        p8.seed_all(e7.SEED)
        mz, _ = e7.build_model("e7-wm-state-zero", tiny=True, seed=e7.SEED)
        mg.eval(); mz.eval()
        with torch.no_grad():
            a0, _h, _s, _ls = mg.forward_chunk(xb[:, :e7.CTX], state=None, flags={"wm": "off"})
            a1, _h, _s, _ls = mg.forward_chunk(xb[:, e7.CTX:], state=None, flags={"wm": "off"})
            b0, _h, _s, _ls = mz.forward_chunk(xb[:, :e7.CTX], state=None)
            b1, _h, _s, _ls = mz.forward_chunk(xb[:, e7.CTX:], state=None)
        self.assertTrue(torch.equal(a0, b0))
        self.assertTrue(torch.equal(a1, b1))
        # wm params receive zero gradient under wm=off
        mg.train()
        mg.zero_grad(set_to_none=True)
        ce, _ = e7.e7_step_loss(mg, x_np[:2], gold_np[:2], torch.device("cpu"),
                                flags0={"wm": "off"}, flags1={"wm": "off"})
        ce.backward()
        wm_g = {n: (0.0 if p.grad is None else float(p.grad.abs().sum()))
                for n, p in mg.named_parameters() if n.startswith("wm.")}
        self.assertTrue(all(v == 0.0 for v in wm_g.values()))
        del mg, mz

    def test_state_writes_reads_dynamics(self):
        p8.seed_all(e7.SEED)
        m, _ = e7.build_model("e7-wm-state", tiny=True, seed=e7.SEED)
        m.eval()
        ep = e7.make_episode("dev", 0, "true")
        xs = torch.from_numpy(ep["x"]).long().unsqueeze(0)
        with torch.no_grad():
            _l, _h, s_pre, _ls = m.forward_chunk(xs[:, :1], state=None)
            l0, _h, st0, ls0 = m.forward_chunk(xs[:, :e7.CTX], state=None)
            l1, _h, st1, ls1 = m.forward_chunk(xs[:, e7.CTX:], state=st0)
        self.assertEqual(float(s_pre["wm"].abs().sum()), 0.0)
        self.assertEqual(ls0["wm"]["wm_n_writes"], 8.0)
        self.assertEqual(ls1["wm"]["wm_n_writes"], 0.0)
        self.assertGreater(float(st0["wm"].norm()), 0.0)
        self.assertEqual(tuple(st0["wm"].shape), (1, m.wm.dk, m.wm.dv))
        self.assertTrue(0.0 < ls0["wm"]["wm_lam_write"] < 1.0)
        self.assertTrue(0.0 < ls0["wm"]["wm_lam_nonwrite"] < 1.0)
        self.assertGreater(ls0["wm"]["wm_lam_std"], 0.0)      # context-dependent gating
        self.assertGreater(ls0["wm"]["wm_read_norm"], 0.0)
        self.assertGreater(ls0["wm"]["wm_eta_write"], 0.0)
        self.assertGreater(ls0["wm"]["wm_rg_read"], 0.0)
        # chunk-1 state is the decayed decimated carry of the chunk-0 state
        self.assertLess(float(st1["wm"].norm()), float(st0["wm"].norm()))
        self.assertGreater(float(st1["wm"].norm()), 0.0)
        del m

    def test_state_carry_and_chunkreset(self):
        p8.seed_all(e7.SEED)
        m, _ = e7.build_model("e7-wm-state", tiny=True, seed=e7.SEED)
        m.eval()
        ep = e7.make_episode("dev", 2, "true")
        xs = torch.from_numpy(ep["x"]).long().unsqueeze(0)
        with torch.no_grad():
            l0, _h, st0, _ls = m.forward_chunk(xs[:, :e7.CTX], state=None)
            l1, _h, _st1, _ls = m.forward_chunk(xs[:, e7.CTX:], state=st0)
            l0r, _h, _st0r, _ls = m.forward_chunk(xs[:, :e7.CTX], state=None)
            l1r, _h, _st1r, _ls = m.forward_chunk(xs[:, e7.CTX:], state=None)
        self.assertTrue(torch.equal(l0, l0r))
        self.assertFalse(torch.equal(l1, l1r))
        loc_n = torch.tensor(e7.NEAR_LOSS_GLOBAL, dtype=torch.long)
        loc_f = torch.tensor(e7.FAR_LOSS_LOCAL, dtype=torch.long)
        self.assertTrue(torch.equal(l0[:, loc_n], l0r[:, loc_n]))
        self.assertGreater(float((l1[:, loc_f] - l1r[:, loc_f]).abs().max()), 0.0)
        del m

    def test_stateoff_and_gateoff_change_logits(self):
        p8.seed_all(e7.SEED)
        m, _ = e7.build_model("e7-wm-state", tiny=True, seed=e7.SEED)
        m.eval()
        ep = e7.make_episode("dev", 1, "true")
        xs = torch.from_numpy(ep["x"]).long().unsqueeze(0)
        with torch.no_grad():
            l0, _h, st0, _ls = m.forward_chunk(xs[:, :e7.CTX], state=None)
            l1, _h, _st, _ls = m.forward_chunk(xs[:, e7.CTX:], state=st0)
            o0, _h, _s, _ls = m.forward_chunk(xs[:, :e7.CTX], state=None, flags={"wm": "off"})
            o1, _h, _s, _ls = m.forward_chunk(xs[:, e7.CTX:], state=None, flags={"wm": "off"})
            g0, _h, _s, _ls = m.forward_chunk(xs[:, :e7.CTX], state=None, flags={"wm": "gateoff"})
            g1, _h, _s, _ls = m.forward_chunk(xs[:, e7.CTX:], state=None, flags={"wm": "gateoff"})
        loc_n = torch.tensor(e7.NEAR_LOSS_GLOBAL, dtype=torch.long)
        loc_f = torch.tensor(e7.FAR_LOSS_LOCAL, dtype=torch.long)
        self.assertGreater(float((l0[:, loc_n] - o0[:, loc_n]).abs().max()), 0.0)
        self.assertGreater(float((l1[:, loc_f] - o1[:, loc_f]).abs().max()), 0.0)
        self.assertGreater(float((l0[:, loc_n] - g0[:, loc_n]).abs().max()), 0.0)
        self.assertGreater(float((l1[:, loc_f] - g1[:, loc_f]).abs().max()), 0.0)
        rec = e7._plug_config("stateoff")
        self.assertEqual(rec, ({"wm": "off"}, False))
        self.assertEqual(e7._plug_config("gateoff"), ({"wm": "gateoff"}, False))
        self.assertEqual(e7._plug_config("chunkreset"), (None, True))
        self.assertEqual(e7._plug_config(None), (None, False))
        del m

    def test_gradients_flow_all_new_arms(self):
        for arm in NEW:
            rec = e7.gradient_path_audit(arm)
            self.assertTrue(rec["pass"], f"{arm}: {rec}")
            if arm == "e7-wm-state-zero":
                self.assertEqual(rec["wm_grad_nonzero"], [])
            else:
                self.assertGreater(len(rec["wm_grad_nonzero"]), 0)
        g = e7.gradient_path_audit("e7-wm-state")
        self.assertTrue(g["all_expected_wm_grads_nonzero"])
        self.assertTrue(g["wm_off_wm_grad_all_zero"])
        self.assertGreater(g["gateoff_max_abs_logit_diff"], 0.0)
        w = e7.gradient_path_audit("e7-wm-state-wide")
        self.assertTrue(all("gate_mlp" not in k and "read_gate" not in k
                            for k in w["wm_grad_abs_sum"]))
        self.assertEqual(len([k for k in w["wm_grad_abs_sum"] if k.startswith("wm.")]), 8)

    def test_loss_components_and_train_step(self):
        p8.seed_all(e7.SEED)
        m, _ = e7.build_model("e7-wm-state", tiny=True, seed=e7.SEED)
        m.train()
        x_np, gold_np, _ = e7.build_train_batch(0)
        x2, g2 = x_np[:2], gold_np[:2]
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3, betas=(p8.BETA1, p8.BETA2))
        losses = []
        for _s in range(3):
            opt.zero_grad(set_to_none=True)
            ce, info = e7.e7_step_loss(m, x2, g2, torch.device("cpu"))
            ce.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            losses.append(float(info["ce_task"]))
            self.assertTrue(np.isfinite(info["ce_task"]))
            self.assertAlmostEqual(info["ce_task"],
                                   0.5 * (info["ce_near"] + info["ce_far"]), places=5)
            for k in ("train_top1", "train_top1_near", "train_top1_far"):
                self.assertTrue(0.0 <= info[k] <= 1.0)
        self.assertLess(losses[-1], losses[0])
        self.assertIn("wm.wm_n_writes", info["stats"])
        del m

    def test_run_condition_and_carry_prev_small(self):
        device = torch.device("cpu")
        for arm in ("2l-p0", "2l-p1", "e7-wm-state"):
            p8.seed_all(e7.SEED)
            m, _ = e7.build_model(arm, tiny=True, seed=e7.SEED)
            m.eval()
            rec = e7.run_condition(m, device, "true", n_episodes=4, use_amp=False, batch=2)
            self.assertEqual(rec["n_episodes"], 4)
            self.assertEqual(len(rec["rows_near"]["id"]), 32)
            self.assertEqual(len(rec["rows_far"]["id"]), 32)
            self.assertEqual(len(rec["rows_all"]["id"]), 64)
            s = rec["summary"]
            for k in ("top1_acc", "top1_near", "top1_far", "nll_near", "nll_far", "chance_top1"):
                self.assertIn(k, s)
            self.assertIn("wrong_value_control", rec)
            self.assertEqual(len(rec["wrong_value_control"]["rows_near"]["id"]), 32)
            for pl in e7.PLUGS[arm][:1]:
                rp = e7.run_condition(m, device, "true", plug=pl, n_episodes=4, use_amp=False,
                                      batch=2)
                self.assertEqual(rp["n_episodes"], 4)
            if arm in e7.WM_ARMS:
                cp = e7.run_carry_prev(m, device, n_episodes=4, use_amp=False, batch=2)
                self.assertEqual(cp["condition"], "carry_prev")
                self.assertEqual(len(cp["rows_near"]["id"]), 32)
            del m
        # plain arm has no state, so a state plug is rejected at the CLI level
        self.assertNotIn("stateoff", e7.PLUGS["2l-p0"])

    def test_mechanism_trajectory_and_efficiency_audits(self):
        self.assertTrue(e7.state_mechanism_audit()["all_pass"])
        self.assertTrue(e7.training_trajectory_audit()["pass"])
        self.assertEqual(e7.efficiency_audit()["pass"], True)
        self.assertTrue(e7.layout_audit()["pass"])


class TestGateAndReadingRules(unittest.TestCase):
    def _evs(self, spec):
        evs = {}
        for i, arm in enumerate(ALL_ARMS):
            np_, fp = spec.get(arm, (0.125, 0.125))
            evs[arm] = _fake_eval(np_, fp, seed_near=100 + i, seed_far=200 + i, n_ep=64)
        return evs

    def test_primary_cleared_dissociation_reading(self):
        evs = self._evs({"e7-wm-state": (0.90, 0.125)})
        prim = e7.primary_family(evs)
        far = e7.far_family(evs)
        self.assertTrue(prim["e7-wm-state_vs_2l-p0__near"]["informative_gain"])
        self.assertTrue(prim["e7-wm-state_vs_2l-p1__near"]["informative_gain"])
        self.assertTrue(prim["e7-wm-state_vs_e7-wm-state-wide__near"]["informative_gain"])
        self.assertTrue(prim["e7-wm-state_vs_e7-wm-state-zero__near"]["informative_gain"])
        self.assertFalse(far["e7-wm-state_vs_e7-wm-state-zero__far"]["cleared_gain"])
        reading, detail = e7.classify_reading(evs, prim, far, True, True)
        self.assertEqual(reading, "WM_STATE_NEAR_TERM_ONLY_DISSOCIATION")
        self.assertTrue(detail["EA"] and detail["EB"] and detail["EC"] and detail["ED"])
        self.assertTrue(detail["far_below_floor"])

    def test_capacity_not_state_mechanism_reading(self):
        evs = self._evs({"e7-wm-state": (0.90, 0.125)})
        # wide arm indistinguishable from primary (same seed => identical rows)
        evs["e7-wm-state-wide"] = _fake_eval(0.90, 0.125, 100 + 2, 200 + 2, n_ep=64)
        prim = e7.primary_family(evs)
        far = e7.far_family(evs)
        self.assertFalse(prim["e7-wm-state_vs_e7-wm-state-wide__near"]["cleared_gain"])
        reading, _d = e7.classify_reading(evs, prim, far, True, True)
        self.assertEqual(reading, "CAPACITY_NOT_STATE_MECHANISM")

    def test_no_gain_negative_reading_and_suffix(self):
        evs = self._evs({"2l-p0": (0.5, 0.125), "2l-p1": (0.5, 0.125),
                         "e7-wm-state": (0.5, 0.125), "e7-wm-state-wide": (0.5, 0.125),
                         "e7-wm-state-zero": (0.5, 0.125)})
        prim = e7.primary_family(evs)
        far = e7.far_family(evs)
        reading, detail = e7.classify_reading(evs, prim, far, True, True)
        self.assertIn("NO_WM_STATE_GAIN_NEGATIVE", reading)
        self.assertFalse(detail["EA"])
        unhealthy, _ = e7.classify_reading(evs, prim, far, True, False)
        self.assertTrue(unhealthy.endswith("_RETENTION_GUARD_UNHEALTHY"))
        notgate, _ = e7.classify_reading(evs, prim, far, False, True)
        self.assertEqual(notgate, "TASK_NOT_LEARNED_AT_MID")

    def test_learnability_gate_and_retention_guard(self):
        evs = self._evs({"e7-wm-state": (0.90, 0.125)})
        trains = {"e7-wm-state": {"history": [{"ce_task": 0.5}, {"ce_task": 0.4}]}}
        gate = e7.learnability_gate(evs, trains)
        self.assertTrue(gate["any_learnable"])
        self.assertEqual(gate["best_new_arm"], "e7-wm-state")
        self.assertTrue(gate["best_new_arm_learnable"])
        self.assertTrue(gate["plain_at_floor"])
        self.assertEqual(e7.classify_fast_reading(True), "LEARNABLE_RUN_MID")
        self.assertEqual(e7.classify_fast_reading(False), "TASK_NOT_LEARNED_AT_FAST")
        rg = e7.retention_guard(evs, "e7-wm-state")
        self.assertTrue(rg["true_gt_shuffled_near"])
        self.assertTrue(rg["no_write_ok"])
        self.assertTrue(rg["mask_key_ok"])
        self.assertTrue(rg["healthy"])
        # no arm learnable -> gate fails
        evs2 = self._evs({})
        gate2 = e7.learnability_gate(evs2, {})
        self.assertFalse(gate2["any_learnable"])
        self.assertEqual(e7.classify_fast_reading(gate2["any_learnable"]),
                         "TASK_NOT_LEARNED_AT_FAST")

    def test_rows_subset_and_pair_test_shapes(self):
        ev = _fake_eval(0.8, 0.3, 11, 12, n_ep=16)
        self.assertEqual(len(e7._rows_subset(ev, "true", "near")), 16 * 8)
        self.assertEqual(len(e7._rows_subset(ev, "true", "far")), 16 * 8)
        self.assertEqual(len(e7._rows_subset(ev, "true", "all")), 16 * 16)
        evb = _fake_eval(0.2, 0.3, 21, 22, n_ep=16)
        pt = e7._pair_test(ev, evb, "true", "near")
        self.assertEqual(pt["n"], 128)
        self.assertGreater(pt["diff_pp"], 0)
        pt2 = e7._within_test(ev, "true", "shuffled_memory", "far")
        self.assertEqual(pt2["n"], 128)

    def test_config_mirror_matches_spec(self):
        cfg_file = ROOT / "configs" / "plastic_8k_2l_e7.json"
        self.assertTrue(cfg_file.exists())
        disk = json.loads(cfg_file.read_text(encoding="utf-8"))
        self.assertEqual(disk["schema"], "plastic_8k_2l_e7_config_v1")
        self.assertEqual(disk["card"], e7.CARD)
        self.assertEqual(sorted(disk["arms"].keys()), sorted(e7.ARMS))
        self.assertEqual(disk["wm_module"]["dk"], 64)
        self.assertEqual(disk["efficiency_spec"]["wm_gated_params"], 57268)
        self.assertEqual(disk["efficiency_spec"]["wm_wide_params"], 57217)
        self.assertEqual(disk["taskbed"]["near_loss_global"], e7.NEAR_LOSS_GLOBAL)
        self.assertEqual(disk["taskbed"]["far_loss_local"], e7.FAR_LOSS_LOCAL)
        self.assertEqual(disk["endpoints"]["primary_family"]["holm_m"], 4)
        self.assertEqual(disk["endpoints"]["far_family"]["holm_m"], 3)
        spec = e7._jsonable(e7.config_spec())
        self.assertEqual(disk, json.loads(json.dumps(spec)))

    def test_variant_specs_and_roles(self):
        for arm in NEW:
            vs = e7.variant_spec(arm)
            self.assertEqual(vs["arm"], arm)
            self.assertEqual(vs["params_added_analytic"],
                             {"e7-wm-state": 57268, "e7-wm-state-wide": 57217,
                              "e7-wm-state-zero": 57268}[arm])
            self.assertIn("rule", vs)
        self.assertEqual(e7.variant_spec("e7-wm-state")["wm"]["dk"], 64)
        self.assertEqual(e7.variant_spec("e7-wm-state-wide")["wm"]["dk"], 81)
        self.assertEqual(set(e7.PLUGS["e7-wm-state"]), {"stateoff", "gateoff", "chunkreset"})
        self.assertEqual(e7.PLUGS["2l-p0"], ())
        self.assertEqual(e7.PLUGS["2l-p1"], ("chunkreset",))
        self.assertEqual(e7.eval_tag("e7-wm-state"), "eval_e7-wm-state")
        self.assertEqual(e7.eval_tag("e7-wm-state", "stateoff"), "eval_e7-wm-state_plug_stateoff")


if __name__ == "__main__":
    unittest.main()
