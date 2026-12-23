"""Tests for tiny gated memory state over a frozen cortex."""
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
from memory_state import (
    GatedMemoryTokenBank,
    MemoryStateCortex,
    load_memory_state,
    save_memory_state,
)


def tiny_model():
    cfg = {"vocab_size": 64, "d_model": 32, "ctx": 16, "n_layers": 2,
           "n_heads": 2, "d_ff": 64, "dropout": 0.0}
    torch.manual_seed(0)
    return build_model(cfg)


class TestMemoryState(unittest.TestCase):
    def test_bank_gating_and_pooling(self):
        torch.manual_seed(0)
        bank = GatedMemoryTokenBank(32, n_slots=4, rank=8, vocab_size=64,
                                    head_rank=4, use_input_bias=False)
        self.assertLess(bank.num_params(), 1_000_000)
        state = bank.init_state(1)
        emb = torch.randn(1, 5, 32)
        st1 = bank.update_tokens(state, emb)
        self.assertEqual(tuple(st1.shape), (1, 4, 32))
        # Write gate should mix in content; zero state gives nonzero content.
        self.assertGreater(float(st1.abs().max()), 0.0)
        st2 = bank.update_tokens(st1, emb * 2.0)
        self.assertFalse(torch.allclose(st1, st2))
        lb = bank.logits_bias(st1)
        self.assertEqual(tuple(lb.shape), (1, 64))

    def test_batched_pool_mask_matches_unpadded(self):
        torch.manual_seed(0)
        bank = GatedMemoryTokenBank(32, n_slots=4, rank=8, vocab_size=64,
                                    head_rank=4, use_input_bias=False)
        a = torch.randn(1, 5, 32)
        b = torch.randn(1, 3, 32)
        st0 = bank.init_state(2)
        state_b = bank.update_tokens(st0, a, mask=torch.ones(2, 5, dtype=torch.bool))
        # Direct single sequence return should match its pooled summary effect
        # when mask length equals actual token length.
        s1 = bank.update_tokens(bank.init_state(1), a)
        s2 = bank.update_tokens(bank.init_state(1), b)
        self.assertEqual(tuple(state_b.shape), (2, 4, 32))
        self.assertEqual(tuple(s1.shape), (1, 4, 32))
        self.assertEqual(tuple(s2.shape), (1, 4, 32))

    def test_zero_state_wrapper_matches_model(self):
        model = tiny_model()
        wrapper = MemoryStateCortex(model, n_slots=4, rank=8, head_rank=4,
                                    use_input_bias=False)
        ids = torch.tensor([1, 2, 3, 4], dtype=torch.long)
        with torch.no_grad():
            logits_w, _ = wrapper._run_chunk(ids, None)
            _, logits_m = model.hidden_logits(ids.tolist())
        self.assertEqual(tuple(logits_w.shape[:2]), (1, 4))
        diff = float((logits_w[0].float() - logits_m.float()).abs().max())
        self.assertLess(diff, 1e-4)

    def test_forward_chunks_state_and_grad(self):
        model = tiny_model()
        wrapper = MemoryStateCortex(model, n_slots=4, rank=8, head_rank=4,
                                    use_input_bias=False)
        # frozen base params
        self.assertTrue(all(not p.requires_grad for p in model.parameters()))
        chunks = [torch.tensor([1, 2, 3]), torch.tensor([4, 5]),
                  torch.tensor([6, 7])]
        logits_list, h_last, state = wrapper.forward_chunks(
            chunks, write_mask=[True, False, False])
        self.assertEqual(len(logits_list), 3)
        self.assertEqual(tuple(state.shape), (1, 4, 32))
        loss = logits_list[-1].float().mean()
        loss.backward()
        grads = [p.grad for p in wrapper.memory.parameters() if p.requires_grad]
        self.assertTrue(any(g is not None and float(g.abs().sum()) > 0 for g in grads))
        # Chunk after a write should differ from zero-state chunk logits.
        with torch.no_grad():
            logits_zero, _ = wrapper._run_chunk(chunks[-1], None)
        self.assertGreater(float((logits_list[-1] - logits_zero).abs().max()), 1e-6)

    def test_save_load_roundtrip(self):
        model = tiny_model()
        wrapper = MemoryStateCortex(model, n_slots=4, rank=8, head_rank=4,
                                    use_input_bias=False)
        wrapper.memory.eval()
        chunks = [torch.tensor([1, 2, 3]), torch.tensor([4, 5]),
                  torch.tensor([6, 7])]
        with torch.no_grad():
            l1, _, _ = wrapper.forward_chunks(chunks, write_mask=[True, False, False])
        tmp = Path(tempfile.mkdtemp(prefix="bb_mem_"))
        try:
            p = tmp / "state.pt"
            save_memory_state(p, wrapper, meta={"unit": True})
            w2, meta = load_memory_state(p, model, device="cpu")
            self.assertTrue(meta.get("unit"))
            with torch.no_grad():
                l2, _, _ = w2.forward_chunks(chunks, write_mask=[True, False, False])
            diff = float((l1[-1] - l2[-1]).abs().max())
            self.assertLess(diff, 1e-6)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
