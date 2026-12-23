"""Tests for true memory-token bank (prepended to frozen cortex context)."""
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from train_cortex import build_model
from memory_tokens import (
    MemoryTokenBank,
    forward_query_with_memory,
    load_memory_token_bank,
    query_decision_logits,
    save_memory_token_bank,
)


def tiny_v2():
    cfg = {"vocab_size": 64, "d_model": 32, "n_layers": 2, "n_heads": 2,
           "n_kv_heads": 2, "d_ff": 64, "ctx": 32, "arch": "v2",
           "norm": "rmsnorm", "mlp": "gelu", "pos_emb": "rope",
           "dropout": 0.0}
    torch.manual_seed(0)
    return build_model(cfg)


class TestMemoryTokens(unittest.TestCase):
    def test_write_and_forward_shapes(self):
        torch.manual_seed(0)
        model = tiny_v2()
        model.eval()
        bank = MemoryTokenBank(32, n_tokens=4, rank=8)
        self.assertLess(bank.num_params(), 1_000_000)
        a_emb = torch.randn(2, 5, 32)
        mask = torch.ones(2, 5, dtype=torch.bool)
        mem = bank.write(a_emb, mask=mask)
        self.assertEqual(tuple(mem.shape), (2, 4, 32))
        q = torch.randint(0, 64, (2, 3))
        logits = forward_query_with_memory(model, q, mem)
        self.assertEqual(tuple(logits.shape), (2, 7, 64))
        self.assertTrue(torch.isfinite(logits).all())
        dec = query_decision_logits(model, q, [3, 2], mem)
        self.assertEqual(tuple(dec.shape), (2, 64))

    def test_padding_mask_ignores_pad_tokens(self):
        torch.manual_seed(0)
        bank = MemoryTokenBank(32, n_tokens=4, rank=8)
        a = torch.randn(1, 5, 32)
        b = torch.randn(1, 3, 32)
        # Build padded batch [a; b + pad] and compare effect of mask.
        pad = torch.zeros(1, 2, 32)
        A = torch.cat([a, torch.cat([b, pad], dim=1)], dim=0)
        M = torch.tensor([[True] * 5, [True] * 3 + [False] * 2])
        mem_b = bank.write(A, mask=M)
        mem_single = bank.write(b)
        # The masked second row should be close to the unpadded single row in
        # its pooled summary path; projection/gain identical so exact.
        self.assertTrue(torch.allclose(mem_b[1], mem_single[0], atol=1e-5))

    def test_gradients_flow_through_frozen_cortex(self):
        torch.manual_seed(0)
        model = tiny_v2()
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        bank = MemoryTokenBank(32, n_tokens=4, rank=8)
        a_emb = torch.randn(2, 4, 32)
        mem = bank.write(a_emb)
        q = torch.randint(0, 64, (2, 3))
        dec = query_decision_logits(model, q, [3, 3], mem)
        loss = F.cross_entropy(dec, torch.tensor([1, 2]))
        loss.backward()
        grads = [p.grad for p in bank.parameters() if p.grad is not None]
        self.assertTrue(len(grads) > 0)
        self.assertTrue(any(float(g.abs().sum()) > 0 for g in grads))

    def test_save_load_roundtrip(self):
        bank = MemoryTokenBank(32, n_tokens=4, rank=8)
        bank.eval()
        tmp = Path(tempfile.mkdtemp(prefix="bb_mtb_"))
        try:
            p = tmp / "bank.pt"
            save_memory_token_bank(p, bank, meta={"unit": True})
            b2, meta = load_memory_token_bank(p)
            self.assertTrue(meta.get("unit"))
            x = torch.randn(1, 3, 32)
            self.assertTrue(torch.allclose(bank.write(x), b2.write(x), atol=1e-6))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
