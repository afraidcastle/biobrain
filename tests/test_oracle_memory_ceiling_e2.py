"""CPU unit tests for the E2 -> 2L/8k port module (card t_dfc29030)."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import oracle_memory_ceiling as om  # noqa: E402
import oracle_memory_ceiling_e2 as pe  # noqa: E402
import plastic_8k as p8  # noqa: E402
import plastic_8k_2l as m2  # noqa: E402


class TestPortGeometry(unittest.TestCase):
    def test_config_matches_module(self):
        cfg = json.loads((ROOT / "configs" / "oracle_memory_ceiling_e2.json").read_text(encoding="utf-8"))
        self.assertEqual(cfg["card"], pe.CARD)
        self.assertEqual(cfg["port_arm"], pe.PORT_ARM)
        self.assertEqual(cfg["base_arm"], pe.BASE_ARM)
        self.assertEqual(cfg["change"]["plastic_dk"], pe.PLASTIC_DK)
        self.assertEqual(cfg["change"]["plastic_kwta"], pe.PLASTIC_KWTA)
        self.assertEqual(cfg["unchanged"]["plastic_dv"], pe.PLASTIC_DV)
        self.assertEqual(cfg["unchanged"]["plastic_heads"], pe.PLASTIC_HEADS)
        self.assertEqual(cfg["budget"]["fast"]["steps"], om.N_FAST_STEPS)
        self.assertEqual(cfg["budget"]["mid"]["steps"], om.N_MID_STEPS)
        self.assertEqual(cfg["fast_port_gate"]["k_min"], pe.FAST_PROMISING_K_MIN)
        self.assertEqual(cfg["params"]["port_total"], pe.port_param_breakdown()["total"])
        self.assertEqual(cfg["params"]["parent_total"], m2.analytic_param_breakdown(pe.BASE_ARM)["total"])
        self.assertFalse(cfg["params"]["parameter_matched"])

    def test_cfg_fields(self):
        cfg = pe.port_cfg(tiny=False)
        self.assertEqual(cfg["plastic_dk"], 512)
        self.assertEqual(cfg["plastic_kwta"], 16)
        self.assertEqual(cfg["plastic_dv"], 64)
        self.assertEqual(cfg["plastic_heads"], 4)
        self.assertEqual(cfg["layout_2l"], "fill")
        self.assertEqual(cfg["plastic_kind"], "bio")
        self.assertEqual(tuple(cfg["plastic_layers"]), (0, 1))
        self.assertEqual(cfg["seed"], om.SEED)
        self.assertEqual(cfg["arm"], pe.PORT_ARM)

    def test_params_match_analytic_and_parent(self):
        port, _ = pe.build_port_model(tiny=False, seed=om.SEED)
        parent, _ = m2.build_model(pe.BASE_ARM, tiny=False, seed=om.SEED)
        pb = pe.port_param_breakdown()
        self.assertEqual(port.num_params(), pb["total"])
        self.assertEqual(port.n_added_params(), pb["plastic"])
        self.assertEqual(port.num_params(), pe.arm_spec()["params"])
        self.assertEqual(parent.num_params(), m2.analytic_param_breakdown(pe.BASE_ARM)["total"])
        self.assertEqual(parent.num_params(), pe.arm_spec()["parent_params"])
        self.assertEqual(pb["plastic_per_layer"],
                         2 * m2.D_MODEL + 2 * m2.D_MODEL * 4 * 512 + 2 * m2.D_MODEL * 4 * 64 + 8)
        # plastic layers really carry the port geometry
        layers = [m for m in port.modules() if isinstance(m, p8.FastWeightLayer)]
        self.assertEqual(len(layers), 2)
        for m in layers:
            self.assertEqual((m.H, m.dk, m.dv, m.kwta, m.mode), (4, 512, 64, 16, "bio"))
            self.assertEqual(tuple(m.w_k.weight.shape), (4 * 512, m2.D_MODEL))
            self.assertEqual(tuple(m.w_q.weight.shape), (4 * 512, m2.D_MODEL))
            self.assertEqual(tuple(m.w_o.weight.shape), (m2.D_MODEL, 4 * 64))

    def test_flops_accounting_matches_parent_formulas(self):
        # with the parent geometry (dk=dv=64) the port flops accounting must equal m2's
        orig = (pe.PLASTIC_DK, pe.PLASTIC_DV)
        try:
            pe.PLASTIC_DK, pe.PLASTIC_DV = m2.DK, m2.DV
            mine = pe.port_flops_per_token()
        finally:
            pe.PLASTIC_DK, pe.PLASTIC_DV = orig
        ref = m2.flops_per_token(pe.BASE_ARM)
        for k in ("total", "lm_head", "attn_proj", "attn_bilinear", "mlp",
                  "plastic_proj", "plastic_read", "plastic_state"):
            self.assertEqual(mine[k], ref[k], k)
        # port increases plastic flops only
        port_f = pe.port_flops_per_token()
        self.assertGreater(port_f["plastic_proj"], ref["plastic_proj"])
        self.assertEqual(port_f["mlp"], ref["mlp"])

    def test_backbone_init_equals_parent(self):
        eq = pe.parent_backbone_equal(seed=om.SEED)
        self.assertTrue(eq["backbone_keys_equal"])
        self.assertGreater(eq["n_backbone_keys"], 0)
        self.assertTrue(all(k.startswith("plastic.") for k in eq["port_plastic_shapes"]))
        self.assertIn("plastic.0.w_k.weight", eq["port_plastic_shapes"])
        self.assertEqual(eq["port_plastic_shapes"]["plastic.0.w_k.weight"], [2048, 384])


class TestPatchAndGate(unittest.TestCase):
    def test_patched_redirects_and_restores(self):
        before_arms = om.ARMS
        before_train_dir = om.train_dir
        had = pe.PORT_ARM in om.ARM_SPECS
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            with pe.patched(tmp) as spec:
                self.assertEqual(om.ARMS, (pe.PORT_ARM,))
                self.assertIn(pe.PORT_ARM, om.ARM_SPECS)
                self.assertEqual(om.train_dir(om.FAST, pe.PORT_ARM), tmp / "fast" / pe.PORT_ARM)
                self.assertEqual(om.evals_dir(om.FAST), tmp / "fast" / "evals")
                self.assertEqual(om.budget_dir(om.MID), tmp / "exploratory_mid_snapshot")
                self.assertEqual(spec["base"], "2l-p1")
                # E1 paths are never redirected while patched
                self.assertEqual(om.TRAIN_PLAN_PATH, ROOT / "runs" / "oracle_memory_ceiling" / "train_plan.npz")
                self.assertEqual(om.DEV_PLAN_PATH, ROOT / "runs" / "oracle_memory_ceiling" / "dev_plan.npz")
                # non-port arms still build via the original builder
                m, mcfg = om.build_model("oracle-2l-p0", tiny=True, seed=om.SEED)
                self.assertGreater(m.num_params(), 0)
                self.assertEqual(mcfg["oracle_arm"], "oracle-2l-p0")
        self.assertEqual(om.ARMS, before_arms)
        self.assertIs(om.train_dir, before_train_dir)
        self.assertEqual(pe.PORT_ARM in om.ARM_SPECS, had)

    def test_patched_builds_port_model(self):
        with tempfile.TemporaryDirectory() as td, pe.patched(Path(td)):
            m, cfg = om.build_model(pe.PORT_ARM, tiny=True, seed=om.SEED)
            self.assertEqual(cfg["plastic_dk"], 512)
            self.assertGreater(m.n_added_params(), 0)
            self.assertLess(m.n_added_params(), m.num_params())
            layers = [x for x in m.modules() if isinstance(x, p8.FastWeightLayer)]
            self.assertTrue(all(x.kwta == 16 and x.dk == 512 for x in layers))

    def test_tiny_forward_runs_with_port_geometry(self):
        m, cfg = pe.build_port_model(tiny=True, seed=om.SEED)
        m.eval()
        ids = torch.randint(0, m2.TINY_CFG_2L["vocab_size"], (2, 8))
        with torch.no_grad():
            logits, h, st, ls = m.forward_chunk(ids, state=None, flags=None)
        self.assertEqual(tuple(logits.shape[:2]), (2, 8))
        self.assertEqual(logits.shape[-1], m2.TINY_CFG_2L["vocab_size"])
        self.assertTrue(all(torch.isfinite(logits).flatten()))

    def test_fast_gate_rule(self):
        def mk(k, p3_cleared, n=348):
            ev = {"oracle_memory": {"conditions": {"oracle": {"summary": {"correct": k, "n": n}}}}}
            comp = {"by_id": {"P3": {"cleared": p3_cleared, "holm_adjusted_p": 0.001 if p3_cleared else 1.0}}}
            return pe.fast_port_gate(ev, comp)
        self.assertEqual(pe.FAST_PROMISING_K_MIN, 35)
        self.assertTrue(mk(35, True)["promising"])
        self.assertFalse(mk(34, True)["promising"])
        self.assertFalse(mk(100, False)["promising"])
        g = mk(6, False)
        self.assertIn("AT_FLOOR", g["next"])
        self.assertTrue(mk(40, True)["next"].startswith("PROMISING"))

    def test_comparisons_on_e1_fast_parent_eval(self):
        """_comparisons reproduces the E1 fast parent verdicts from the saved E1 evals."""
        p = ROOT / "runs" / "oracle_memory_ceiling" / "fast" / "evals" / "eval_oracle-2l-p1.json"
        if not p.exists():
            self.skipTest("E1 fast eval not present")
        ev = json.loads(p.read_text(encoding="utf-8"))
        comp = pe._comparisons(ev["oracle_memory"])
        self.assertEqual(set(comp["by_id"]), {"P1", "P2", "P3"})
        self.assertEqual(comp["verdict"], "ORACLE_MEMORY_NOT_USABLE")   # E1 fast parent arm
        self.assertFalse(comp["by_id"]["P1"]["cleared"])
        # gate on the parent's own fast numbers must be AT_FLOOR too
        gate = pe.fast_port_gate(ev, comp)
        self.assertFalse(gate["promising"])
        self.assertEqual(gate["oracle_k"], 6)


class TestSavedPortArtifacts(unittest.TestCase):
    def test_render_saved_port_results_and_meta_fix(self):
        p = ROOT / "oracle_memory_ceiling_e2_results.json"
        if not p.exists():
            self.skipTest("port results json not present")
        res = json.loads(p.read_text(encoding="utf-8"))
        txt = pe.render_md(res)
        self.assertIn("Verdict", txt)
        self.assertIn(res["reading"], txt)
        self.assertEqual(res["port"]["arm"], pe.PORT_ARM)
        self.assertEqual(res["port"]["spec"]["params"], pe.port_param_breakdown()["total"])
        self.assertEqual(res["fast_port_gate"]["promising"], False)
        self.assertTrue(res["ruler_v1"]["no_harm"])
        ev = ROOT / "runs" / "oracle_memory_ceiling_e2" / "fast" / "evals" / f"eval_{pe.PORT_ARM}.json"
        if ev.exists():
            e = json.loads(ev.read_text(encoding="utf-8"))
            self.assertEqual(e["params"], pe.port_param_breakdown()["total"])
            self.assertEqual(e["param_breakdown"]["total"], pe.port_param_breakdown()["total"])
            self.assertEqual(e["flops_per_token"]["total"], pe.port_flops_per_token()["total"])
            self.assertEqual(e["train_step"], om.N_FAST_STEPS)
            self.assertEqual(e["device"], "cuda")
        # E1 parent artifacts were not overwritten by the port eval
        e1 = ROOT / "runs" / "oracle_memory_ceiling" / "fast" / "evals" / "eval_oracle-2l-p1.json"
        if e1.exists():
            e = json.loads(e1.read_text(encoding="utf-8"))
            self.assertEqual(e["arm"], "oracle-2l-p1")
            self.assertNotIn("port", e)


if __name__ == "__main__":
    unittest.main(verbosity=2)
