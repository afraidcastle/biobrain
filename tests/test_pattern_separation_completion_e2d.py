"""CPU unit tests for the E2d attractor pattern-completion readout (card t_9d002c05)."""
from __future__ import annotations

import contextlib
import hashlib
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pattern_separation_completion as psc  # noqa: E402  (read-only parent)
import pattern_separation_completion_e2d as e2d  # noqa: E402


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


class TestConfigAndPreRegistration(unittest.TestCase):
    def test_config_matches_module(self):
        cfg = json.loads(e2d.CONFIG_PATH.read_text(encoding="utf-8"))
        self.assertEqual(cfg["card"], e2d.CARD)
        self.assertEqual(cfg["seed"], e2d.SEED)
        self.assertEqual(cfg["worlds"], e2d.WORLDS)
        self.assertEqual(cfg["raw_pattern"]["dim"], e2d.D_RAW)
        self.assertEqual(cfg["raw_pattern"]["active"], e2d.A_RAW)
        self.assertEqual(tuple(cfg["overlap_rhos"]), e2d.RHOS)
        self.assertEqual(tuple(cfg["cue_masks"]), e2d.CUE_MASKS)
        self.assertEqual(tuple(cfg["cue_noises"]), e2d.CUE_NOISES)
        self.assertEqual(tuple(cfg["cue_levels"]), e2d.CUE_KEYS)
        self.assertEqual(tuple(cfg["capacities"]), e2d.CAPACITIES)
        self.assertEqual(cfg["separation_store_n"], e2d.SEP_N)
        self.assertEqual(cfg["nll_tau"], e2d.NLL_TAU)
        self.assertEqual(cfg["k3_iters"], e2d.K3_ITERS)
        self.assertEqual(cfg["noise_stream_tag"], e2d.TAG_NOISE)
        self.assertEqual(tuple(cfg["geometry_order"]), e2d.GEOMS)
        self.assertEqual(cfg["primary_geometry"], e2d.PRIMARY_GEOM)
        self.assertEqual(tuple(cfg["readout_order"]), e2d.READOUTS)
        self.assertEqual(cfg["readouts"]["attractor"]["iters"], e2d.T_ATTR)
        self.assertEqual(cfg["readouts"]["attractor_no_inhib"]["iters"], e2d.T_ATTR)
        self.assertEqual(cfg["readouts"]["hopping"]["iters"], e2d.T_HOP)
        self.assertEqual(cfg["readouts"]["attractor"]["conv_tol"], e2d.CONV_TOL)
        self.assertEqual(cfg["operating_point"],
                         {"rho": e2d.OPE_RHO, "cue_mask": e2d.OPE_MASK,
                          "cue_noise": e2d.OPE_NOISE, "capacity": e2d.OPE_N})
        self.assertEqual(len(cfg["high_interference_conditions"]), len(e2d.HIGH_CONDS))
        for a, b in zip(cfg["high_interference_conditions"], e2d.HIGH_CONDS):
            for k in ("id", "rho", "mask", "noise", "N", "role"):
                self.assertEqual(a[k], b[k], (a["id"], k))
        for g in e2d.GEOMS:
            self.assertEqual(cfg["geometries"][g]["d"], psc.CONDITIONS[g]["d"], g)
            self.assertEqual(cfg["geometries"][g]["k"], psc.CONDITIONS[g]["k"], g)
            self.assertEqual(cfg["geometries"][g]["kind"], psc.CONDITIONS[g]["kind"], g)
        self.assertEqual(cfg["primary_geometry"], "sparse_highd_512_16")
        self.assertEqual(cfg["statistics"]["family_F1"].count("Holm m=3") >= 1, True)
        self.assertTrue(cfg["local_only"] and cfg["no_rent"] and cfg["no_push"])
        self.assertTrue(cfg["no_subagents"] and cfg["no_6l_or_language_port"])
        self.assertTrue(cfg["frozen_suites_untouched"])
        self.assertTrue(cfg["synthetic_only"])
        self.assertEqual(cfg["post_hoc_hopping_centered"]["status"],
                         "POST_HOC_NOT_PREREGISTERED_EXPLORATORY")
        self.assertEqual(cfg["post_hoc_hopping_centered"]["in_primary_verdict"], False)

    def test_high_conditions_are_the_preregistered_six_at_rho04(self):
        ids = [h["id"] for h in e2d.HIGH_CONDS]
        self.assertEqual(ids, ["H0_OP_mask25_N32", "H1_mask50_N32", "H2_mask25_noise25_N32",
                               "H3_mask50_noise25_N32", "H4_noise25_N32", "H5_mask25_N64"])
        for h in e2d.HIGH_CONDS:
            self.assertEqual(h["rho"], 0.4)
            self.assertIn(h["mask"], e2d.CUE_MASKS)
            self.assertIn(h["noise"], e2d.CUE_NOISES)
            self.assertIn(h["N"], e2d.CAPACITIES)
        self.assertEqual(e2d.HIGH_CONDS[0]["mask"], e2d.OPE_MASK)
        self.assertEqual(e2d.HIGH_CONDS[0]["noise"], e2d.OPE_NOISE)
        self.assertEqual(e2d.HIGH_CONDS[0]["N"], e2d.OPE_N)

    def test_protocol_file_exists_and_states_preregistration(self):
        p = ROOT / "pattern_separation_completion_e2d_protocol.md"
        txt = p.read_text(encoding="utf-8")
        self.assertIn("before any evaluation run", txt)
        self.assertIn("no parameter is tuned on test", txt)
        self.assertIn("ATTRACTOR_NO_WIN_NEGATIVE", txt)
        self.assertIn("ATTRACTOR_WINS", txt)
        for rid in ("H0_OP_mask25_N32", "H1_mask50_N32", "H2_mask25_noise25_N32",
                    "H3_mask50_noise25_N32", "H4_noise25_N32", "H5_mask25_N64"):
            self.assertIn(rid, txt)
        for lab in ("e2d-oneshot", "e2d-k3-cleanup", "e2d-attractor-iter",
                    "e2d-attractor-iter-no-inhib", "e2d-hopping"):
            self.assertIn(lab, txt)
        self.assertIn("propose a later 2L", txt)
        self.assertIn("no 6l", txt.lower())
        self.assertIn("post-hoc", txt.lower())
        self.assertIn("e2d-hopping-centered", txt)

    def test_e2_parent_files_unmodified(self):
        """Read-only E2 parent: hashes still equal the ones recorded in E2's results JSON."""
        res = json.loads((ROOT / "pattern_separation_completion_results.json")
                         .read_text(encoding="utf-8"))
        self.assertEqual(res["module_sha256"], _sha(ROOT / "pattern_separation_completion.py"))
        self.assertEqual(res["config_sha256"],
                         _sha(ROOT / "configs" / "pattern_separation_completion.json"))
        self.assertEqual(res["verdict"]["verdict"],
                         "SUPPORTED_CURRENT_CODES_HIGH_OVERLAP_SPARSE_HIGHD_WINS")
        self.assertEqual(res["verdict"]["winner"]["condition"], "sparse_highd_512_16")

    def test_module_constants_mirror_e2(self):
        self.assertEqual(e2d.SEED, 20261224)
        self.assertEqual(e2d.D_RAW, 1024)
        self.assertEqual(e2d.A_RAW, 32)
        self.assertEqual(e2d.WORLDS, 5)
        self.assertEqual(e2d.NLL_TAU, 10.0)
        self.assertEqual(e2d.K3_ITERS, 3)
        self.assertEqual(e2d.T_ATTR, 8)
        self.assertEqual(e2d.T_HOP, 8)
        self.assertEqual(e2d.CONV_TOL, 1e-6)
        self.assertEqual(e2d.TAG_NOISE, 11)
        self.assertEqual(e2d.PRIMARY_CONTRASTS, ("oneshot", "k3", "attractor_no_inhib"))
        self.assertEqual(len(e2d.READOUTS), 4)
        self.assertEqual(e2d.ALL_READOUTS, ("oneshot", "k3", "attractor",
                                            "attractor_no_inhib", "hopping"))


class TestCuesAndNoise(unittest.TestCase):
    def test_noise_zero_is_bitwise_e2_cue(self):
        ri = psc.RHOS.index(0.4)
        raw = psc.make_store(0, ri)
        for mi in range(len(psc.CUE_MASKS)):
            a = e2d.make_noisy_cues(0, ri, mi, 0, raw)
            b = psc.make_cues(0, ri, mi, raw)
            np.testing.assert_array_equal(a, b)

    def test_noise_adds_false_positive_dims_only(self):
        ri = psc.RHOS.index(0.4)
        raw = psc.make_store(1, ri)
        mi = psc.CUE_MASKS.index(0.25)
        ni = e2d.CUE_NOISES.index(0.25)
        cue0 = psc.make_cues(1, ri, mi, raw)
        cue1 = e2d.make_noisy_cues(1, ri, mi, ni, raw)
        add = int(round(0.25 * e2d.A_RAW))
        self.assertEqual(add, 8)
        self.assertTrue(np.all(cue1.sum(1) == cue0.sum(1) + add))
        # masked true dims stay off; noise dims are disjoint from the item's stored support
        self.assertTrue(np.all((cue1 > 0) >= (cue0 > 0)))
        for i in range(0, len(raw), 37):
            supp = set(np.flatnonzero(raw[i] > 0.5).tolist())
            new = set(np.flatnonzero((cue1[i] > 0) & (cue0[i] == 0)).tolist())
            self.assertEqual(len(new), add)
            self.assertTrue(new.isdisjoint(supp))
            self.assertEqual(len(set(np.flatnonzero(cue0[i] > 0).tolist()) - supp), 0)

    def test_noise_deterministic_and_distinct_from_e2_streams(self):
        ri = psc.RHOS.index(0.4)
        raw = psc.make_store(2, ri)
        mi = psc.CUE_MASKS.index(0.5)
        ni = e2d.CUE_NOISES.index(0.25)
        a = e2d.make_noisy_cues(2, ri, mi, ni, raw)
        b = e2d.make_noisy_cues(2, ri, mi, ni, raw)
        np.testing.assert_array_equal(a, b)
        c = e2d.make_noisy_cues(3, ri, mi, ni, raw)
        self.assertFalse(np.array_equal(a[:8, 512:], c[:8, 512:]))
        # tag-11 stream is not any E2 stream
        x = psc.stream(e2d.SEED, e2d.TAG_NOISE, 0, 0, 0, 0).random(4)
        for tag in (1, 2, 3, 4, 5, 6, 7, 9, 10):
            y = psc.stream(e2d.SEED, tag, 0, 0, 0, 0).random(4)
            self.assertFalse(np.array_equal(x, y))

    def test_mask_plus_noise_counts(self):
        ri = psc.RHOS.index(0.0)
        raw = psc.make_store(0, ri)
        for mi, m in enumerate(psc.CUE_MASKS):
            for ni, n in enumerate(e2d.CUE_NOISES):
                cue = e2d.make_noisy_cues(0, ri, mi, ni, raw[:24])
                expect = e2d.A_RAW - int(round(m * e2d.A_RAW)) + int(round(n * e2d.A_RAW))
                self.assertTrue(np.all(cue.sum(1) == expect), (m, n, expect))


class TestReadoutPrimitives(unittest.TestCase):
    def test_wta_normalize_topk_and_norm(self):
        rng = np.random.default_rng(0)
        u = rng.random((5, 64))
        out, zero = e2d._wta_normalize(u, 8)
        self.assertFalse(zero.any())
        self.assertTrue(np.all((out > 0).sum(1) == 8))
        np.testing.assert_allclose(np.linalg.norm(out, axis=1), 1.0, atol=1e-6)
        # kept entries are the top-k of the row
        for i in range(5):
            kept = set(np.flatnonzero(out[i] > 0).tolist())
            top = set(np.argsort(u[i])[-8:].tolist())
            self.assertEqual(kept, top)
        z, zero2 = e2d._wta_normalize(np.zeros((2, 16)), 4)
        self.assertTrue(zero2.all())
        self.assertTrue(np.all(z == 0))

    def test_attractor_single_item_exact_fixed_point(self):
        raw = psc.make_store(0, 0)[:1]
        name = "sparse_highd_512_16"
        R = psc.make_projection(name, 0)
        K = psc.encode_keys(name, R, raw)
        st = psc.build_state(name, K, raw)
        k_geom = int(psc.CONDITIONS[name]["k"])
        cue = psc.encode_keys(name, R, raw)  # clean single-item cue = stored key
        dyn = e2d.attractor_dynamics(K, cue, k_geom, iters=e2d.T_ATTR, inhibit=True)
        self.assertEqual(dyn["converged"][0], True)
        self.assertEqual(int(dyn["iters_used"][0]), 1)
        np.testing.assert_allclose(dyn["c"], K, atol=1e-6)
        r = psc.read_state(st, dyn["c"].astype(np.float32))
        met = psc.decode_metrics(r, raw)
        self.assertEqual(float(met["full"][0]), 1.0)
        self.assertEqual(float(met["top1"][0]), 1.0)

    def test_attractor_multi_item_clean_cues_converge_at_rho0(self):
        name = "sparse_highd_512_16"
        ri = psc.RHOS.index(0.0)
        raw = psc.make_store(0, ri)[:8]
        R = psc.make_projection(name, 0)
        K = psc.encode_keys(name, R, raw)
        k_geom = int(psc.CONDITIONS[name]["k"])
        dyn = e2d.attractor_dynamics(K, K.copy(), k_geom, iters=e2d.T_ATTR, inhibit=True)
        self.assertTrue(np.all(dyn["converged"]))
        self.assertTrue(np.all(dyn["iters_used"] <= e2d.T_ATTR))
        # clean stored-key cues keep their exact support (WTA fixed point support == key support)
        self.assertTrue(np.all((dyn["c"] > 0) == (K > 0)))
        np.testing.assert_allclose(np.linalg.norm(dyn["c"], axis=1), 1.0, atol=1e-6)

    def test_no_inhib_single_item_fixed_point_and_norm(self):
        name = "sparse_highd_256_16"
        raw = psc.make_store(0, 0)[:1]
        R = psc.make_projection(name, 0)
        K = psc.encode_keys(name, R, raw)
        k_geom = int(psc.CONDITIONS[name]["k"])
        dyn = e2d.attractor_dynamics(K, K.copy(), k_geom, iters=e2d.T_ATTR, inhibit=False)
        self.assertEqual(dyn["converged"][0], True)
        self.assertEqual(int(dyn["iters_used"][0]), 1)
        np.testing.assert_allclose(dyn["c"], K, atol=1e-6)
        # multi-item no-inhibit: state stays finite, normalized, and differs in sparsity
        raw8 = psc.make_store(0, 0)[:8]
        K8 = psc.encode_keys(name, R, raw8)
        d1 = e2d.attractor_dynamics(K8, K8.copy(), k_geom, iters=e2d.T_ATTR, inhibit=False)
        self.assertTrue(np.all(np.isfinite(d1["c"])))
        np.testing.assert_allclose(np.linalg.norm(d1["c"], axis=1), 1.0, atol=1e-6)
        self.assertTrue(np.all((d1["c"] > 0).sum(1) > k_geom))

    def test_attractor_zero_memory_is_safe(self):
        c0 = np.zeros((2, 32), dtype=np.float32)
        c0[:, :4] = 0.5
        dyn = e2d.attractor_dynamics(np.zeros((4, 32)), c0, 4, iters=4, inhibit=True)
        self.assertTrue(np.all(np.isfinite(dyn["c"])))
        self.assertTrue(np.all(dyn["converged"]))
        np.testing.assert_allclose(dyn["c"], c0, atol=1e-8)

    def test_attractor_deterministic(self):
        name = "sparse_highd_512_16"
        ri = psc.RHOS.index(0.4)
        raw = psc.make_store(0, ri)[:16]
        R = psc.make_projection(name, 0)
        K = psc.encode_keys(name, R, raw)
        cue = psc.encode_keys(name, R, e2d.make_noisy_cues(0, ri, 1, 1, psc.make_store(0, ri))[:16])
        a = e2d.attractor_dynamics(K, cue, 16, iters=8, inhibit=True)
        b = e2d.attractor_dynamics(K, cue, 16, iters=8, inhibit=True)
        np.testing.assert_array_equal(a["c"], b["c"])
        np.testing.assert_array_equal(a["iters_used"], b["iters_used"])

    def test_hopping_factored_equals_dense(self):
        rng = np.random.default_rng(3)
        raw_mem = (rng.random((6, 64)) < 0.2).astype(np.float32)
        cue = (rng.random((4, 64)) < 0.3).astype(np.float32)
        xi = 2.0 * raw_mem.astype(np.float64) - 1.0
        s = 2.0 * cue.astype(np.float64) - 1.0
        W = xi.T @ xi
        np.testing.assert_allclose((s @ xi.T) @ xi, s @ W, atol=1e-9)
        self.assertEqual(W.shape, (64, 64))
        np.testing.assert_allclose(W, W.T, atol=1e-9)

    def test_hopping_single_item_exact_and_tie_rule(self):
        raw = psc.make_store(0, 0)[:1]
        dyn = e2d.hopping_dynamics(raw, raw, iters=e2d.T_HOP)
        self.assertEqual(dyn["converged"][0], True)
        self.assertEqual(int(dyn["iters_used"][0]), 1)
        np.testing.assert_array_equal(dyn["r"], raw)
        met = psc.decode_metrics(dyn["r"], raw)
        self.assertEqual(float(met["full"][0]), 1.0)
        self.assertEqual(float(met["top1"][0]), 1.0)
        # zero memory -> h == 0 -> tie rule sign(0) = +1, s all +1, converged in 1 step
        z = e2d.hopping_dynamics(raw, raw, iters=4, zero_memory=True)
        self.assertTrue(np.all(z["s"] == 1.0))
        self.assertTrue(np.all(z["converged"]))
        self.assertTrue(np.all(z["iters_used"] <= 2))

    def test_hopping_centered_single_item_exact_and_zero_memory(self):
        raw = psc.make_store(0, 0)[:1]
        dyn = e2d.hopping_centered_dynamics(raw, raw, iters=e2d.T_HOP)
        self.assertEqual(dyn["converged"][0], True)
        self.assertEqual(int(dyn["iters_used"][0]), 1)
        np.testing.assert_array_equal(dyn["r"], raw)
        met = psc.decode_metrics(dyn["r"], raw)
        self.assertEqual(float(met["full"][0]), 1.0)
        self.assertEqual(float(met["top1"][0]), 1.0)
        # zero memory -> h == 0 -> s <- 1[0>0] = 0 -> all-zero state, converged <= 2 steps
        z = e2d.hopping_centered_dynamics(raw, raw, iters=4, zero_memory=True)
        self.assertTrue(np.all(z["s"] == 0.0))
        self.assertTrue(np.all(z["converged"]))
        self.assertTrue(np.all(z["iters_used"] <= 2))

    def test_hopping_centered_deterministic_and_shapes(self):
        ri = psc.RHOS.index(0.4)
        raw = psc.make_store(0, ri)[:16]
        cue = e2d.make_noisy_cues(0, ri, 1, 1, psc.make_store(0, ri)[:16])
        a = e2d.hopping_centered_dynamics(raw, cue, iters=8)
        b = e2d.hopping_centered_dynamics(raw, cue, iters=8)
        np.testing.assert_array_equal(a["r"], b["r"])
        np.testing.assert_array_equal(a["iters_used"], b["iters_used"])
        self.assertEqual(a["r"].shape, raw.shape)
        self.assertTrue(set(np.unique(a["r"]).tolist()) <= {0.0, 1.0})

    def test_hopping_deterministic_and_shapes(self):
        ri = psc.RHOS.index(0.4)
        raw = psc.make_store(0, ri)[:16]
        cue = e2d.make_noisy_cues(0, ri, 1, 1, psc.make_store(0, ri)[:16])
        a = e2d.hopping_dynamics(raw, cue, iters=8)
        b = e2d.hopping_dynamics(raw, cue, iters=8)
        np.testing.assert_array_equal(a["r"], b["r"])
        np.testing.assert_array_equal(a["iters_used"], b["iters_used"])
        self.assertEqual(a["r"].shape, raw.shape)
        self.assertTrue(set(np.unique(a["r"]).tolist()) <= {0.0, 1.0})

    def test_margin_and_decode_helpers(self):
        eye = np.eye(4, dtype=np.float32)
        m = e2d.readout_margin(eye, eye)
        np.testing.assert_allclose(m, 1.0, atol=1e-6)
        self.assertEqual(float(e2d.readout_margin(eye[:1], eye[:1])[0]), 0.0)
        raw = psc.make_store(0, 0)[:4]
        rng = np.random.default_rng(0)
        r = rng.random((4, e2d.D_RAW)).astype(np.float32)
        met, marg = e2d._metrics(r, raw)
        ref = psc.decode_metrics(r, raw)
        np.testing.assert_array_equal(met["full"], ref["full"])
        np.testing.assert_array_equal(met["top1"], ref["top1"])
        self.assertEqual(marg.shape, (4,))

    def test_refs_match_e2_functions_exactly(self):
        name = "sparse_highd_512_16"
        ri = psc.RHOS.index(0.4)
        raw = psc.make_store(0, ri)[:32]
        R = psc.make_projection(name, 0)
        K = psc.encode_keys(name, R, raw)
        cue = psc.encode_keys(name, R, e2d.make_noisy_cues(0, ri, 1, 0, psc.make_store(0, ri))[:32])
        st = psc.build_state(name, K, raw)
        ev = e2d.eval_geom_cell(name, R, K, raw, st, cue, 16, detail=True)
        m_raw = psc.decode_metrics(psc.read_state(st, cue), raw)
        m_k3 = psc.decode_metrics(psc.completion_readout(name, R, st, cue, iters=3), raw)
        for lab, ref in (("oneshot", m_raw), ("k3", m_k3)):
            np.testing.assert_array_equal(ev["rows"][lab]["full"], ref["full"])
            np.testing.assert_array_equal(ev["rows"][lab]["top1"], ref["top1"])
            np.testing.assert_allclose(ev["rows"][lab]["nll"], ref["nll"], atol=1e-5)

    def test_accounting_exact(self):
        a = e2d.accounting("sparse_highd_512_16", 32)
        self.assertEqual(a["stored_key_floats"], 32 * 512)
        self.assertEqual(a["stored_value_floats"], 32 * 1024)
        self.assertEqual(a["e2_state_floats"], 1024 * 512)
        self.assertEqual(a["attractor_extra_params"], 0)
        self.assertEqual(a["attractor_extra_floats"], 0)
        self.assertEqual(a["hopping_stored_floats_factored"], 32 * 1024)
        self.assertEqual(a["hopping_dense_W_floats"], 1024 * 1024)
        fl = a["leading_flops_per_probe"]
        enc = 1024 * 512
        read = 32 * 512 + 32 * 1024
        dec = 2 * 32 * 1024
        self.assertEqual(fl["oneshot"], enc + read + dec)
        self.assertEqual(fl["attractor"], enc + 8 * 2 * 32 * 512 + read + dec)
        self.assertEqual(fl["attractor_no_inhib"], fl["attractor"])
        self.assertEqual(fl["k3"], enc + 4 * read + 3 * enc + dec)
        self.assertEqual(fl["hopping_factored"], 8 * 2 * 32 * 1024 + dec)
        self.assertEqual(fl["hopping_dense"], 8 * 1024 * 1024 + dec)


class TestPipelineTiny(unittest.TestCase):
    """Tiny end-to-end run of the real pipeline with patched constants (no real artifacts)."""

    TINY_HIGH = (
        {"id": "H0_OP_mask25_N32", "rho": 0.4, "mask": 0.25, "noise": 0.0, "N": 32,
         "role": "operating_point"},
        {"id": "H4_noise25_N32", "rho": 0.4, "mask": 0.0, "noise": 0.25, "N": 32,
         "role": "noise_only"},
    )

    @contextlib.contextmanager
    def _tiny(self):
        names = ("current_kwta64", "sparse_highd_512_16")
        patches = [
            mock.patch.object(psc, "RHOS", (0.0, 0.4)),
            mock.patch.object(psc, "CUE_MASKS", (0.0, 0.25)),
            mock.patch.object(e2d, "RHOS", (0.0, 0.4)),
            mock.patch.object(e2d, "RHO_KEYS", ("0", "0.4")),
            mock.patch.object(e2d, "CUE_MASKS", (0.0, 0.25)),
            mock.patch.object(e2d, "CUE_NOISES", (0.0, 0.25)),
            mock.patch.object(e2d, "CUE_KEYS", ("m0_n0", "m0_n0.25", "m0.25_n0",
                                                "m0.25_n0.25")),
            mock.patch.object(e2d, "CAPACITIES", (8, 32)),
            mock.patch.object(e2d, "GEOMS", names),
            mock.patch.object(e2d, "PRIMARY_GEOM", "sparse_highd_512_16"),
            mock.patch.object(e2d, "HIGH_CONDS", self.TINY_HIGH),
        ]
        for p in patches:
            p.start()
        try:
            yield names
        finally:
            for p in patches:
                p.stop()

    def test_tiny_run_aggregate_and_render(self):
        with self._tiny() as names:
            res = e2d.run_all(geoms=names, worlds=2, progress=None)
            txt = e2d.render_md(res)
            js = json.dumps(res)
            self.assertGreater(len(js), 2000)
        for key in ("verdict", "separation", "high_condition_summary",
                    "high_condition_contrasts", "nll_contrasts", "secondary_f2_op",
                    "iteration_diagnostics", "controls", "capacity_curve",
                    "hopping_capacity_curve", "capacity_summary", "constants", "timing",
                    "post_hoc_diagnostic"):
            self.assertIn(key, res)
        self.assertEqual(res["post_hoc_diagnostic"]["status"],
                         "POST_HOC_NOT_PREREGISTERED_EXPLORATORY")
        for h in self.TINY_HIGH:
            hid = h["id"]
            self.assertIn(hid, res["post_hoc_diagnostic"]["high_condition_summary"])
            for g in names:
                self.assertEqual(len(res["post_hoc_diagnostic"]["contrasts"][g][hid]), 3)
                for cn in ("shuffled_cue", "wrong_memory", "no_memory"):
                    e = res["post_hoc_diagnostic"]["controls"][g][cn]
                    # centered Hopfield state can retain the partial cue (dense), so wrong_memory
                    # top-1 can exceed chance while full-pattern exact stays 0; check no completion
                    self.assertLessEqual(e["full"], 0.15, (g, cn))
                    self.assertLessEqual(e["top1"], 0.8, (g, cn))
        for g in names:
            self.assertIn(g, res["verdict"]["regime_notes"])
            self.assertIn("0", res["verdict"]["regime_notes"][g]["full_pattern_exact_mean_over_worlds"])
        self.assertEqual(res["schema"], "pattern_separation_completion_e2d_results_v1")
        self.assertEqual(res["card"], e2d.CARD)
        self.assertIn(res["verdict"]["verdict"],
                      {"ATTRACTOR_WINS", "ATTRACTOR_NO_WIN_NEGATIVE"})
        self.assertIn(res["verdict"]["port"], {"PROPOSE_2L_TEST", "NO_PORT_NEGATIVE"})
        self.assertEqual(res["verdict"]["port"] == "PROPOSE_2L_TEST",
                         res["verdict"]["verdict"] == "ATTRACTOR_WINS")
        self.assertEqual(res["timing"]["device"], "cpu")
        # all readouts present everywhere expected
        for g in names:
            for h in self.TINY_HIGH:
                hid = h["id"]
                for r in e2d.ALL_READOUTS:
                    e = res["high_condition_summary"][g][hid][r]
                    self.assertEqual(e["n"], 2 * h["N"])
                    self.assertGreaterEqual(e["full_pattern_exact"], 0.0)
                    self.assertLessEqual(e["full_pattern_exact"], 1.0)
                    self.assertIn("margin", e)
                refs = [c["ref"] for c in res["high_condition_contrasts"][g][hid]]
                self.assertEqual(refs, ["oneshot", "k3", "attractor_no_inhib", "hopping"])
                # Holm p >= raw p for the m=3 family; cleared flag is consistent
                for rec in res["high_condition_contrasts"][g][hid]:
                    t = rec["test"]
                    self.assertGreaterEqual(rec["holm_p"] + 1e-9, t["mcnemar_exact_p"])
                    self.assertEqual(rec["cleared"],
                                     bool(t["diff_pp"] > 0
                                          and t["task_bootstrap_ci_pp"][0] > 0
                                          and t["cluster_bootstrap_pooled_ci_pp"][0] > 0
                                          and rec["holm_p"] < 0.05), rec["ref"])
                # iteration curves have T entries
                cv = res["iteration_diagnostics"][g][hid]["iter_curve_full_pattern_exact"]
                for r in ("attractor", "attractor_no_inhib", "hopping"):
                    self.assertEqual(len(cv[r]["full"]), e2d.T_ATTR)
            for ck in res["capacity_summary"][g]:
                for r in e2d.ALL_READOUTS:
                    e = res["capacity_summary"][g][ck][r]
                    self.assertEqual(len(e["full_by_N"]), 2)
                    self.assertIn(e["capacity_50"], (0, 8, 32))
            for rk in ("0", "0.4"):
                for ck in res["capacity_curve"][g][rk]:
                    for N in (8, 32):
                        cell = res["capacity_curve"][g][rk][ck][str(N)]
                        for r in e2d.READOUTS:
                            self.assertIn(r, cell)
                            self.assertIsNotNone(cell[r]["full"])
                        self.assertIn("hopping", res["hopping_capacity_curve"][rk][ck][str(N)])
        # controls at chance (top-1 <= 0.2, full <= 0.15)
        for g in names:
            for cn in ("shuffled_cue", "wrong_memory", "no_memory"):
                for r in e2d.ALL_READOUTS:
                    e = res["controls"][g][cn][r]
                    self.assertLessEqual(e["top1"], 0.2, (g, cn, r))
                    self.assertLessEqual(e["full"], 0.15, (g, cn, r))
        for sec in ("## Verdict", "Readouts", "Separation diagnostics",
                    "Pre-registered high-interference conditions",
                    "Iteration / convergence diagnostics", "Controls at the operating point",
                    "Capacity curves", "Regime note", "Post-hoc diagnostic",
                    "Limitations / non-goals", "Cost / timing"):
            self.assertIn(sec, txt)

    def test_tiny_run_is_deterministic(self):
        with self._tiny() as names:
            r1 = e2d.run_all(geoms=names, worlds=1, progress=None)
            r2 = e2d.run_all(geoms=names, worlds=1, progress=None)
        self.assertEqual(r1["separation"], r2["separation"])
        self.assertEqual(r1["high_condition_summary"], r2["high_condition_summary"])
        self.assertEqual(r1["high_condition_contrasts"], r2["high_condition_contrasts"])
        self.assertEqual(r1["controls"], r2["controls"])
        self.assertEqual(r1["verdict"], r2["verdict"])
        self.assertEqual(r1["capacity_curve"], r2["capacity_curve"])

    def test_tiny_run_writes_json_and_md_without_touching_real_outputs(self):
        with self._tiny() as names, tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            out_j, out_m = tmp / "r.json", tmp / "r.md"
            res = e2d.run_all(geoms=names, worlds=1, progress=None)
            out_j.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
            out_m.write_text(e2d.render_md(res), encoding="utf-8")
            self.assertTrue(out_j.exists() and out_m.exists())
            loaded = json.loads(out_j.read_text(encoding="utf-8"))
            self.assertEqual(loaded["card"], e2d.CARD)
            self.assertIn("Verdict", out_m.read_text(encoding="utf-8"))
            # real outputs untouched by the tiny run
            self.assertNotEqual(out_j.resolve(), e2d.OUT_JSON.resolve())


class TestSavedResultsArtifacts(unittest.TestCase):
    def test_saved_results_produced_by_current_module(self):
        p = ROOT / "pattern_separation_completion_e2d_results.json"
        if not p.exists():
            self.skipTest("E2d results json not present")
        res = json.loads(p.read_text(encoding="utf-8"))
        self.assertEqual(res["schema"], "pattern_separation_completion_e2d_results_v1")
        self.assertEqual(res["card"], e2d.CARD)
        self.assertEqual(res["module_sha256"], _sha(Path(e2d.__file__).resolve()))
        self.assertEqual(res["config_sha256"], _sha(e2d.CONFIG_PATH))
        self.assertEqual(res["protocol_sha256"], _sha(e2d.PROTOCOL_PATH))
        self.assertIn(res["verdict"]["verdict"],
                      {"ATTRACTOR_WINS", "ATTRACTOR_NO_WIN_NEGATIVE"})
        self.assertEqual(res["verdict"]["primary_geometry"], e2d.PRIMARY_GEOM)
        self.assertEqual(res["verdict"]["port"],
                         "PROPOSE_2L_TEST" if res["verdict"]["verdict"] == "ATTRACTOR_WINS"
                         else "NO_PORT_NEGATIVE")
        self.assertEqual(res["verdict"]["proposal_2l"] is not None,
                         res["verdict"]["verdict"] == "ATTRACTOR_WINS")
        for g in e2d.GEOMS:
            for h in e2d.HIGH_CONDS:
                for r in e2d.ALL_READOUTS:
                    self.assertIn(r, res["high_condition_summary"][g][h["id"]])
        self.assertEqual(res["post_hoc_diagnostic"]["status"],
                         "POST_HOC_NOT_PREREGISTERED_EXPLORATORY")
        self.assertIn("post_hoc_note", res["verdict"])
        self.assertEqual(res["post_hoc_diagnostic"]["status"].startswith("POST_HOC"), True)
        # post-hoc diagnostic cannot change the pre-registered verdict/port fields
        self.assertIn("primary_wins", res["verdict"])
        for h in e2d.HIGH_CONDS:
            self.assertIn(h["id"], res["post_hoc_diagnostic"]["high_condition_summary"])
        txt = e2d.render_md(res)
        self.assertIn(res["verdict"]["verdict"], txt)
        self.assertIn("Separation diagnostics", txt)

    def test_saved_results_reproduce_e2_operating_point_and_separation(self):
        """The read-only E2 refs on the same H0 cell must reproduce E2's published numbers."""
        p = ROOT / "pattern_separation_completion_e2d_results.json"
        if not p.exists():
            self.skipTest("E2d results json not present")
        res = json.loads(p.read_text(encoding="utf-8"))
        e2 = json.loads((ROOT / "pattern_separation_completion_results.json")
                        .read_text(encoding="utf-8"))
        h0 = "H0_OP_mask25_N32"
        for g in e2d.GEOMS:
            got_os = res["high_condition_summary"][g][h0]["oneshot"]["full_pattern_exact"]
            got_k3 = res["high_condition_summary"][g][h0]["k3"]["full_pattern_exact"]
            ref_os = e2["operating_point"][g]["raw"]["full_pattern_exact"]
            ref_k3 = e2["operating_point"][g]["completion_iter3"]["full_pattern_exact"]
            self.assertAlmostEqual(got_os, ref_os, places=5, msg=(g, "oneshot"))
            self.assertAlmostEqual(got_k3, ref_k3, places=5, msg=(g, "k3"))
        for g in e2d.GEOMS:
            for rk in ("0", "0.4"):
                got = res["separation"][g][rk]["code_cos"]["mean"]
                ref = e2["separation"][g][rk]["code_cos"]["mean"]
                self.assertAlmostEqual(got, ref, places=5, msg=(g, rk))


if __name__ == "__main__":
    unittest.main(verbosity=2)
