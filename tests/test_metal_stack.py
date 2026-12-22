"""Metal-stack unit tests: router, feature extraction, v2 LoRA bank wrapping."""
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from metal_stack import MetalRouter, numeric_features, FEATURE_DIM
from lora_bank import LoRABankModel, LoRAExpertLinear


class TestMetalRouter(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="bb_metal_"))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_numeric_features(self):
        a = numeric_features("A box has 5 red balls. Answer: ")
        b = numeric_features("It was a quiet morning in the old town.")
        self.assertEqual(a.shape, (FEATURE_DIM,))
        self.assertEqual(b.shape, (FEATURE_DIM,))
        self.assertGreater(a[5], b[5])  # Answer: flag
        self.assertGreater(a[3], b[3])  # digit fraction

    def test_router_fit_save_load_and_route(self):
        rng = np.random.default_rng(0)
        X0 = rng.normal(0.0, 1.0, size=(60, FEATURE_DIM)).astype(np.float32)
        X1 = rng.normal(2.5, 1.0, size=(60, FEATURE_DIM)).astype(np.float32)
        X = np.concatenate([X0, X1])
        y = np.array([0] * 60 + [1] * 60)
        r = MetalRouter(input_dim=FEATURE_DIM, hidden=16, threshold=0.5)
        r.fit(X, y, steps=200, lr=1e-2, seed=0)
        pred = (r.predict_proba(X) >= 0.5).astype(int)
        self.assertGreater(float(np.mean(pred == y)), 0.95)
        p = self.tmp / "router.pt"
        r.save(p)
        r2 = MetalRouter.load(p)
        np.testing.assert_allclose(r.predict_proba(X[:5]), r2.predict_proba(X[:5]), atol=1e-5)
        kind, prob = r2.route(X[0])
        self.assertEqual(kind, "prose")
        kind, prob = r2.route(X[-1])
        self.assertEqual(kind, "task")

    def test_router_threshold_changes_route(self):
        r = MetalRouter(input_dim=4, hidden=8, threshold=0.0)
        x = np.zeros((1, 4), dtype=np.float32)
        self.assertEqual(r.route(x)[0], "task")
        r.threshold = 1.1
        self.assertEqual(r.route(x)[0], "prose")


class TestLoRABankV2(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="bb_bank_"))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_wraps_v2_nested_module_names(self):
        torch.manual_seed(0)
        d, d_ff = 4, 8

        class MLP(nn.Module):
            def __init__(self):
                super().__init__()
                self.fc1 = nn.Linear(d, d_ff, bias=False)
                self.fc2 = nn.Linear(d_ff, d, bias=False)

        class Block(nn.Module):
            def __init__(self):
                super().__init__()
                self.qkv = nn.Linear(d, 3 * d, bias=False)
                self.o_proj = nn.Linear(d, d, bias=False)
                self.mlp = MLP()

        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.blocks = nn.ModuleList([Block()])

        model = Model()
        rank = 2
        shapes = {
            "qkv": (d, 3 * d),
            "o_proj": (d, d),
            "mlp.fc1": (d, d_ff),
            "mlp.fc2": (d_ff, d),
        }
        layers = []
        for name, (inp, out) in shapes.items():
            layers.append({"layer": 0, "name": name,
                           "A": torch.randn(inp, rank) * 0.1,
                           "B": torch.randn(rank, out) * 0.1})
        ap = self.tmp / "task_lora.pt"
        torch.save({"kind": "own_cortex_lora", "rank": rank, "alpha": 4.0,
                    "layers": layers, "meta": {}}, ap)
        bank = LoRABankModel(model, {"base": None, "task": str(ap)})
        blk = model.blocks[0]
        for name in ("qkv", "o_proj", "mlp.fc1", "mlp.fc2"):
            obj = blk
            for part in name.split("."):
                obj = getattr(obj, part)
            self.assertIsInstance(obj, LoRAExpertLinear, msg=name)
        x = torch.randn(2, d)
        bank.set_expert("base")
        y_base = blk.qkv(x)
        bank.set_expert("task")
        y_task = blk.qkv(x)
        self.assertFalse(torch.allclose(y_base, y_task))
        # nested MLP LoRA actually active
        bank.set_expert("base")
        z_base = blk.mlp.fc2(blk.mlp.fc1(x))
        bank.set_expert("task")
        z_task = blk.mlp.fc2(blk.mlp.fc1(x))
        self.assertFalse(torch.allclose(z_base, z_task))


if __name__ == "__main__":
    unittest.main()
