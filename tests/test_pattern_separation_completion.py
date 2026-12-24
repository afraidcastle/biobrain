"""CPU unit tests for the E2 pattern separation / completion testbed (card t_dfc29030)."""
from __future__ import annotations

import contextlib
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

import pattern_separation_completion as psc  # noqa: E402
import plastic_8k as p8  # noqa: E402


class TestConfigAndPreRegistration(unittest.TestCase):
    def test_config_matches_module(self):
        cfg = json.loads(psc.CONFIG_PATH.read_text(encoding="utf-8"))
        self.assertEqual(cfg["card"], psc.CARD)
        self.assertEqual(cfg["seed"], psc.SEED)
        self.assertEqual(cfg["worlds"], psc.WORLDS)
        self.assertEqual(cfg["raw_pattern"]["dim"], psc.D_RAW)
        self.assertEqual(cfg["raw_pattern"]["active"], psc.A_RAW)
        self.assertEqual(tuple(cfg["overlap_rhos"]), psc.RHOS)
        self.assertEqual(tuple(cfg["cue_masks"]), psc.CUE_MASKS)
        self.assertEqual(tuple(cfg["capacities"]), psc.CAPACITIES)
        self.assertEqual(cfg["completed_readout_iters"], psc.K_ITERS)
        self.assertEqual(cfg["nll_tau"], psc.NLL_TAU)
        self.assertEqual(cfg["operating_point"],
                         {"rho": psc.OPE_RHO, "cue_mask": psc.OPE_MASK, "capacity": psc.OPE_N})
        self.assertEqual(cfg["separation_store_n"], psc.SEP_N)
        self.assertEqual(tuple(cfg["primary_conditions"]), psc.PRIMARY)
        self.assertEqual(tuple(cfg["conditions"]), psc.COND_NAMES)
        for n, spec in cfg["conditions"].items():
            self.assertEqual(spec["d"], psc.CONDITIONS[n]["d"], n)
            self.assertEqual(spec["k"], psc.CONDITIONS[n]["k"], n)
            self.assertEqual(spec["kind"], psc.CONDITIONS[n]["kind"], n)
        self.assertEqual(cfg["projection"]["trained"], False)

    def test_parent_constants_unchanged(self):
        # the testbed mirrors the parent's key geometry and dual-trace decays
        self.assertEqual(p8.DK, 64)
        self.assertEqual(p8.KWTA, 32)
        self.assertEqual(psc.LAM_F, p8.LAM_F)
        self.assertEqual(psc.LAM_S, p8.LAM_S)
        self.assertEqual(psc.CONDITIONS["current_kwta64"]["d"], p8.DK)
        self.assertEqual(psc.CONDITIONS["current_kwta64"]["k"], p8.KWTA)

    def test_protocol_file_exists_and_states_preregistration(self):
        p = ROOT / "pattern_separation_completion_protocol.md"
        txt = p.read_text(encoding="utf-8")
        self.assertIn("before any evaluation run", txt)
        self.assertIn("pigeonhole", txt)
        self.assertIn("Operating point", txt)


class TestStreamsAndPatterns(unittest.TestCase):
    def test_streams_deterministic(self):
        a = psc.stream(psc.SEED, 1, 0, 0).random(5)
        b = psc.stream(psc.SEED, 1, 0, 0).random(5)
        c = psc.stream(psc.SEED, 1, 0, 1).random(5)
        np.testing.assert_array_equal(a, b)
        self.assertFalse(np.array_equal(a, c))

    def test_store_structure_and_overlap_rungs(self):
        rho_idx = [psc.RHOS.index(r) for r in (0.0, 0.1, 0.2, 0.4)]
        means = []
        for ri in rho_idx:
            raw = psc.make_store(0, ri)
            self.assertEqual(raw.shape, (psc.N_MAX, psc.D_RAW))
            self.assertTrue(np.all(raw.sum(axis=1) == psc.A_RAW))
            self.assertTrue(set(np.unique(raw).tolist()) <= {0.0, 1.0})
            # unique supports
            sups = {tuple(np.flatnonzero(r).tolist()) for r in raw}
            self.assertEqual(len(sups), psc.N_MAX)
            # shared core: dims active in every pattern
            common = int(raw.sum(axis=0).__eq__(psc.N_MAX).sum())
            self.assertEqual(common, int(round(psc.RHOS[ri] * psc.A_RAW)))
            means.append(float(psc.pair_vectors(raw).mean() / psc.A_RAW))
        self.assertLess(means[0], 0.06)
        self.assertTrue(0.06 < means[1] < 0.16)
        self.assertTrue(0.14 < means[2] < 0.27)
        self.assertTrue(0.32 < means[3] < 0.5)
        self.assertEqual(means, sorted(means))

    def test_cues_mask_fraction(self):
        raw = psc.make_store(0, 3)
        c0 = psc.make_cues(0, 3, 0, raw)
        np.testing.assert_array_equal(c0, raw)
        c25 = psc.make_cues(0, 3, 1, raw)
        c50 = psc.make_cues(0, 3, 2, raw)
        self.assertTrue(np.all(c25.sum(1) == psc.A_RAW - 8))
        self.assertTrue(np.all(c50.sum(1) == psc.A_RAW - 16))
        # cue is a subset of the stored support (active dims can only be removed)
        self.assertTrue(np.all((c50 > 0) <= (raw > 0)))
        self.assertTrue(np.all((c25 > 0) <= (raw > 0)))
        # independent of capacity slicing (per-item RNG order)
        c25_full = psc.make_cues(0, 3, 1, raw)
        np.testing.assert_array_equal(c25_full[:32], c25[:32])

    def test_shuffled_patterns_disjoint(self):
        raw = psc.make_store(0, 3)
        shuf = psc.make_shuffled_raw(0, 3)
        psc._assert_disjoint(shuf, raw)  # must not raise
        # the assertion really fires on a collision
        with self.assertRaises(RuntimeError):
            psc._assert_disjoint(raw[:1], raw)
        self.assertEqual(psc.make_shuffled_raw(0, 3).sum(1).tolist(),
                         [psc.A_RAW] * psc.N_MAX)


class TestEncoders(unittest.TestCase):
    def test_softplus_matches_torch(self):
        import torch
        z = np.linspace(-6, 6, 101).astype(np.float32)
        ref = torch.nn.functional.softplus(torch.from_numpy(z)).numpy()
        np.testing.assert_allclose(psc.softplus_np(z), ref, rtol=1e-5, atol=1e-6)

    def test_topk_mask_exact_and_matches_torch(self):
        import torch
        rng = np.random.default_rng(0)
        z = rng.standard_normal((4, 32)).astype(np.float32)
        mask = psc.topk_mask(z, 8)
        self.assertTrue(np.all(mask.sum(1) == 8))
        top = torch.topk(torch.from_numpy(z), 8, dim=-1).indices.numpy()
        ref = np.zeros_like(mask)
        np.put_along_axis(ref, top, True, axis=1)
        np.testing.assert_array_equal(mask, ref)

    def test_projection_scales(self):
        for name in ("current_kwta64", "sparse_highd_256_16", "sparse_highd_512_16",
                     "generic_delta", "orthogonal_sparse_256_16"):
            R = psc.make_projection(name, 0)
            d = psc.CONDITIONS[name]["d"]
            self.assertEqual(R.shape, (d, psc.D_RAW))
            raw = psc.make_store(0, 0)
            z = raw @ R.T
            self.assertTrue(0.30 < float(z.std()) < 0.50, (name, float(z.std())))
        # semi-orthogonal rows: R R^T proportional to identity
        R = psc.make_projection("orthogonal_sparse_256_16", 0)
        g = R @ R.T
        diag = np.diag(g)
        off = g - np.diag(diag)
        self.assertLess(float(np.abs(off).max()), 1e-3 * float(diag.mean()))
        self.assertLess(float(diag.std() / diag.mean()), 1e-4)

    def test_encoding_shapes_sparsity_norm(self):
        raw = psc.make_store(0, 3)[:16]
        for name in ("current_kwta64", "sparse_highd_256_16", "sparse_highd_512_16",
                     "orthogonal_sparse_256_16"):
            spec = psc.CONDITIONS[name]
            K = psc.encode_keys(name, psc.make_projection(name, 0), raw)
            self.assertEqual(K.shape, (16, spec["d"]))
            self.assertTrue(np.all(K >= 0))
            self.assertTrue(np.all((K > 0).sum(1) == spec["k"]))
            np.testing.assert_allclose(np.linalg.norm(K, axis=1), 1.0, atol=1e-4)
        for name in ("generic_delta", "random_projection_dense64"):
            K = psc.encode_keys(name, psc.make_projection(name, 0), raw)
            self.assertEqual(K.shape, (16, 64))
            self.assertTrue(np.all((K > 0).any(1)) and np.all((K < 0).any(1)))
            np.testing.assert_allclose(np.linalg.norm(K, axis=1), 1.0, atol=1e-4)
        rc = psc.make_random_codes(0, 3, "random_codes_256_16", "rc_store")[:16]
        self.assertTrue(np.all((rc > 0).sum(1) == 16))
        np.testing.assert_allclose(np.linalg.norm(rc, axis=1), 1.0, atol=1e-5)

    def test_encoder_matches_parent_fastweightlayer_key_path(self):
        """The bio encoder is the parent FastWeightLayer bio key code for the same weights."""
        import torch
        name = "current_kwta64"
        spec = psc.CONDITIONS[name]
        R = psc.make_projection(name, 0)
        raw = psc.make_store(0, 3)[:4]
        mine = psc.encode_keys(name, R, raw)
        layer = p8.FastWeightLayer(psc.D_RAW, n_heads=1, dk=spec["d"], dv=spec["d"],
                                   mode="bio", kwta=spec["k"])
        layer.ln = torch.nn.Identity()
        with torch.no_grad():
            layer.w_k.weight.copy_(torch.from_numpy(R))
        captured = {}
        real = p8.dual_trace_read

        def spy(q, k, v, *a, **kw):
            captured["k"] = k.detach().clone()
            return real(q, k, v, *a, **kw)

        x = torch.from_numpy(raw)[None, :, :]  # (B=1, T=4, D)
        with mock.patch.object(p8, "dual_trace_read", spy):
            with torch.no_grad():
                layer(x, None, None)
        parent_k = captured["k"].numpy().reshape(len(raw), spec["d"])
        np.testing.assert_allclose(mine, parent_k, rtol=1e-5, atol=1e-5)


class TestMemoryAndReadout(unittest.TestCase):
    def test_norm_read_is_convex_combination(self):
        rng = np.random.default_rng(1)
        K = rng.random((5, 16)).astype(np.float32) + 0.1
        K /= np.linalg.norm(K, axis=1, keepdims=True)
        V = psc.make_store(0, 0)[:5]
        st = psc.build_state("current_kwta64", K, V)
        cues = rng.random((3, 16)).astype(np.float32)
        r = psc.read_state(st, cues)
        scores = cues @ K.T
        ref = (scores @ V) / (scores.sum(1, keepdims=True) + psc.EPS)
        np.testing.assert_allclose(r, ref, rtol=1e-5, atol=1e-5)

    def test_norm_read_single_item_is_value(self):
        raw = psc.make_store(0, 3)[:1]
        R = psc.make_projection("current_kwta64", 0)
        K = psc.encode_keys("current_kwta64", R, raw)
        st = psc.build_state("current_kwta64", K, raw)
        r = psc.read_state(st, K)
        np.testing.assert_allclose(r, raw, rtol=1e-5, atol=1e-5)

    def test_zero_state_returns_zero(self):
        raw = psc.make_store(0, 0)[:4]
        R = psc.make_projection("current_kwta64", 0)
        K = psc.encode_keys("current_kwta64", R, raw)
        st = psc.build_state("current_kwta64", K, raw, zero=True)
        r = psc.read_state(st, K)
        self.assertTrue(np.all(r == 0))

    def test_delta_rule_exact_recall_for_orthonormal_keys(self):
        raw = psc.make_store(0, 0)[:8]
        K = np.zeros((8, 64), np.float32)
        K[np.arange(8), np.arange(8)] = 1.0
        st = psc.build_state("generic_delta", K, raw)
        r = psc.read_state(st, K)
        np.testing.assert_allclose(r, raw, rtol=1e-5, atol=1e-5)
        met = psc.decode_metrics(r, raw)
        self.assertTrue(np.all(met["top1"] == 1.0))
        self.assertTrue(np.all(met["full"] == 1.0))
        self.assertLess(float(met["nll"].max()), 0.5)

    def test_decode_zero_read_is_chance(self):
        raw = psc.make_store(0, 0)[:8]
        r = np.zeros_like(raw)
        met = psc.decode_metrics(r, raw)
        self.assertEqual(float(met["top1"].mean()), 1.0 / 8.0)
        self.assertEqual(float(met["full"].mean()), 0.0)
        np.testing.assert_allclose(met["nll"], math.log(8), rtol=1e-5)

    def test_decode_identical_value_is_exact(self):
        raw = psc.make_store(0, 0)[:8]
        met = psc.decode_metrics(raw.copy(), raw)
        self.assertTrue(np.all(met["top1"] == 1.0))
        self.assertTrue(np.all(met["full"] == 1.0))
        self.assertLess(float(met["nll"].mean()), 0.01)

    def test_decode_full_pattern_needs_exact_support(self):
        raw = psc.make_store(0, 0)[:8]
        r = raw.copy()
        r[0, np.flatnonzero(r[0])[0]] = 0.0          # drop one true bit, add a false one
        r[0, np.flatnonzero(1 - raw[0])[0]] = 1.0
        met = psc.decode_metrics(r, raw)
        self.assertEqual(float(met["full"][0]), 0.0)
        self.assertEqual(float(met["top1"][0]), 1.0)  # still nearest to its own pattern

    def test_completion_readout_shapes_and_idempotence_single_item(self):
        raw = psc.make_store(0, 3)[:1]
        R = psc.make_projection("sparse_highd_256_16", 0)
        K = psc.encode_keys("sparse_highd_256_16", R, raw)
        st = psc.build_state("sparse_highd_256_16", K, raw)
        r0 = psc.read_state(st, K)
        r3 = psc.completion_readout("sparse_highd_256_16", R, st, K, iters=3)
        np.testing.assert_allclose(r3, r0, rtol=1e-4, atol=1e-4)
        met = psc.decode_metrics(r3, raw)
        self.assertEqual(float(met["full"][0]), 1.0)

    def test_completion_readout_not_defined_for_random_codes(self):
        with self.assertRaises(ValueError):
            psc.completion_readout("random_codes_256_16", None, {}, np.zeros((1, 256), np.float32))

    def test_dual_trace_read_formula(self):
        raw = psc.make_store(0, 0)[:6]
        R = psc.make_projection("current_kwta64", 0)
        K = psc.encode_keys("current_kwta64", R, raw)
        st = psc.build_state("current_kwta64", K, raw)
        r = psc.dual_trace_read(st, K, lam_f=1.0, lam_s=1.0)
        scores = K @ K.T
        s_k = K.sum(1)
        ref = 2.0 * (scores @ raw) / (s_k.sum() + psc.EPS)
        np.testing.assert_allclose(r, ref, rtol=1e-4, atol=1e-4)
        # decay makes recent items dominate
        r2 = psc.dual_trace_read(st, K, lam_f=0.5, lam_s=0.5)
        cos_old = float(np.dot(r2[0], raw[0]) / (np.linalg.norm(r2[0]) * np.linalg.norm(raw[0]) + 1e-12))
        cos_new = float(np.dot(r2[-1], raw[-1]) / (np.linalg.norm(r2[-1]) * np.linalg.norm(raw[-1]) + 1e-12))
        self.assertGreater(cos_new, cos_old)

    def test_separation_stats_and_pigeonhole_bound(self):
        self.assertAlmostEqual(psc.pigeonhole_bound(32, 32, 64), (16 - 1) / 31, places=6)
        self.assertAlmostEqual(psc.pigeonhole_bound(32, 16, 256), 1 / 31, places=6)
        self.assertEqual(psc.pigeonhole_bound(32, 16, 512), 0.0)
        self.assertEqual(psc.pigeonhole_bound(1, 16, 256), 0.0)
        rng = np.random.default_rng(2)
        keys = rng.random((8, 32)).astype(np.float32)
        raw = psc.make_store(0, 0)[:8]
        st = psc.separation_stats(keys, raw, 32, dense=True)
        self.assertEqual(len(st["cos"]), 28)          # C(8,2)
        self.assertTrue(np.all(np.isnan(st["support"])))
        st2 = psc.separation_stats(keys, raw, 32, dense=False)
        self.assertEqual(len(st2["support"]), 28)
        self.assertTrue(np.all((st2["cos"] >= 0) & (st2["cos"] <= 1.0001)))
        # measured support overlap respects the any-encoder pigeonhole floor
        raw_c = psc.make_store(0, 3)[:psc.SEP_N]
        R = psc.make_projection("current_kwta64", 0)
        K = psc.encode_keys("current_kwta64", R, raw_c)
        stc = psc.separation_stats(K, raw_c, 32, dense=False)
        self.assertGreaterEqual(float(stc["support"].mean()), psc.pigeonhole_bound(32, 32, 64) - 1e-3)

    def test_paired_mean_diff_ci_deterministic(self):
        rng = np.random.default_rng(0)
        a = rng.random(50)
        b = a - 0.2 + rng.normal(0, 0.05, 50)
        clusters = np.repeat(np.arange(5), 10)
        r1 = psc.paired_mean_diff_ci(a, b, clusters, n_boot=200, seed=7)
        r2 = psc.paired_mean_diff_ci(a, b, clusters, n_boot=200, seed=7)
        self.assertEqual(r1, r2)
        self.assertGreater(r1["diff"], 0.1)
        self.assertEqual(r1["n_clusters"], 5)


class TestPipelineSmoke(unittest.TestCase):
    """Tiny end-to-end run of the real pipeline (patched to a small grid) — no real artifacts."""

    @contextlib.contextmanager
    def _tiny(self):
        names = ("current_kwta64", "sparse_highd_256_16", "generic_delta")
        patches = [
            mock.patch.object(psc, "RHOS", (0.0, 0.4)),
            mock.patch.object(psc, "RHO_KEYS", ("0", "0.4")),
            mock.patch.object(psc, "CUE_MASKS", (0.0, 0.25)),
            mock.patch.object(psc, "MASK_KEYS", ("0", "0.25")),
            mock.patch.object(psc, "CAPACITIES", (8, 32)),
            mock.patch.object(psc, "COND_NAMES", names),
            mock.patch.object(psc, "PRIMARY", names),
            mock.patch.object(psc, "CONTRASTS", ("sparse_highd_256_16", "generic_delta")),
        ]
        for p in patches:
            p.start()
        try:
            yield names
        finally:
            for p in patches:
                p.stop()

    def test_tiny_run_all_aggregate_and_render(self):
        with self._tiny() as names:
            res = psc.run_all(names=names, worlds=2, progress=None)
            txt = psc.render_md(res)
            js = json.dumps(res)  # must be JSON serializable
            self.assertGreater(len(js), 1000)
        for key in ("verdict", "separation", "operating_point", "controls",
                    "capacity_curve", "completion_contrasts", "readout_gain",
                    "dual_trace_diagnostic", "geometry_diagnostic", "timing"):
            self.assertIn(key, res)
        self.assertIn(res["verdict"]["verdict"],
                      {"SUPPORTED_CURRENT_CODES_HIGH_OVERLAP_SPARSE_HIGHD_WINS",
                       "FALSIFIED_NO_SEPARATION_ADVANTAGE", "FALSIFIED_NO_COMPLETION_ADVANTAGE",
                       "FALSIFIED_CURRENT_CODES_SEPARATE_WELL"})
        self.assertIn(res["verdict"]["port_gate"], {"PORT_RECOMMENDED", "NO_PORT"})
        self.assertEqual(res["timing"]["device"], "cpu")
        self.assertIn("Operating point", txt)
        self.assertIn("Separation index", txt)
        # random_codes is absent from the tiny name set -> completion table has no None rows
        for n in names:
            self.assertIsNotNone(res["operating_point"][n]["completion_iter3"])
            self.assertIsNotNone(res["operating_point"][n]["raw"])
        # readout gain must be paired against the matching raw readout (regression)
        for g in res["readout_gain"]:
            e = res["operating_point"][g["condition"]]
            self.assertEqual(g["a_k"], int(round(e["completion_iter3"]["full_pattern_exact"] * e["completion_iter3"]["n"])))
            self.assertEqual(g["b_k"], int(round(e["raw"]["full_pattern_exact"] * e["raw"]["n"])))
            t = g["test"]
            self.assertEqual((t["a_k"], t["b_k"]), (g["a_k"], g["b_k"]))
            self.assertAlmostEqual(t["diff_pp"], 100.0 * (g["a_k"] - g["b_k"]) / g["n"], places=2)
        # controls are near chance for top-1 (1/32) and full-pattern exact
        for n in names:
            for c in psc.READOUT_CONTROLS:
                self.assertLessEqual(res["controls"][n][c]["full"], 0.1, (n, c))
                self.assertLessEqual(res["controls"][n][c]["top1"], 0.2, (n, c))
        # capacity curve cells exist for every (config, rho, mask, N)
        for n in names:
            for rk in ("0", "0.4"):
                for mk in ("0", "0.25"):
                    for N in (8, 32):
                        cell = res["capacity_curve"][n][rk][mk][N]
                        self.assertIsNotNone(cell["raw"])
                        self.assertIsNotNone(cell["comp"])

    def test_tiny_run_is_deterministic(self):
        with self._tiny() as names:
            r1 = psc.run_all(names=names, worlds=1, progress=None)
            r2 = psc.run_all(names=names, worlds=1, progress=None)
        for n in names:
            self.assertEqual(r1["separation"][n]["0.4"]["code_cos"],
                             r2["separation"][n]["0.4"]["code_cos"])
            self.assertEqual(r1["operating_point"][n], r2["operating_point"][n])
        self.assertEqual(r1["verdict"]["verdict"], r2["verdict"]["verdict"])
        self.assertEqual(r1["controls"], r2["controls"])

    def test_tiny_run_writes_json_and_md_without_touching_real_outputs(self):
        with self._tiny() as names, tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            out_j, out_m = tmp / "r.json", tmp / "r.md"
            res = psc.run_all(names=names, worlds=1, progress=None)
            out_j.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
            out_m.write_text(psc.render_md(res), encoding="utf-8")
            self.assertTrue(out_j.exists() and out_m.exists())
            self.assertEqual(json.loads(out_j.read_text())["card"], psc.CARD)
            self.assertIn("Verdict", out_m.read_text(encoding="utf-8"))


class TestSavedResultsArtifacts(unittest.TestCase):
    def test_saved_results_produced_by_current_module(self):
        p = ROOT / "pattern_separation_completion_results.json"
        if not p.exists():
            self.skipTest("synthetic results json not present")
        res = json.loads(p.read_text(encoding="utf-8"))
        self.assertEqual(res["schema"], "pattern_separation_completion_results_v1")
        self.assertEqual(res["card"], psc.CARD)
        self.assertEqual(res["module_sha256"], psc._sha(Path(psc.__file__).resolve()))
        self.assertEqual(res["config_sha256"], psc._sha(psc.CONFIG_PATH))
        self.assertEqual(res["verdict"]["verdict"], "SUPPORTED_CURRENT_CODES_HIGH_OVERLAP_SPARSE_HIGHD_WINS")
        self.assertEqual(res["verdict"]["port_gate"], "PORT_RECOMMENDED")
        self.assertEqual(res["verdict"]["winner"]["condition"], "sparse_highd_512_16")
        txt = psc.render_md(res)
        self.assertIn("Separation index", txt)
        self.assertIn(res["verdict"]["verdict"], txt)


if __name__ == "__main__":
    unittest.main(verbosity=2)
