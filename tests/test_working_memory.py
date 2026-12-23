"""Tests for parameter-free working memory: KV cache + text buffer."""
import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from arch_v2 import CortexLMv2
from working_memory import (
    KVCache,
    WorkingMemoryBuffer,
    build_memory_prompt,
    cached_generate,
    cached_hidden_logits,
    evidence_aligned_query,
    evidence_copy_index,
    make_memory_prompt,
    split_sentences,
    static_salience,
)


def tiny_model(pos_emb="rope"):
    torch.manual_seed(7)
    cfg = {
        "vocab_size": 64, "d_model": 32, "n_layers": 2, "n_heads": 4,
        "n_kv_heads": 2, "d_ff": 64, "ctx": 32, "dropout": 0.0,
        "theta": 500.0, "pos_emb": pos_emb, "mlp": "gelu", "norm": "rmsnorm",
    }
    m = CortexLMv2(cfg)
    m.eval()
    return m


def naive_greedy(model, prompt, n):
    ids = [int(x) for x in prompt]
    out = []
    for _ in range(int(n)):
        _, lg = model.hidden_logits(ids[-model.ctx:])
        tok = int(lg[-1].argmax())
        out.append(tok)
        ids.append(tok)
    return out


class TestKVCache(unittest.TestCase):
    def test_prefill_matches_full_forward(self):
        m = tiny_model()
        ids = [3, 9, 1, 27, 5, 14, 8, 22, 11, 2]
        h_full, l_full = m.hidden_logits(ids)
        cache = KVCache(m)
        h_c, l_c = cached_hidden_logits(m, ids, cache)
        self.assertEqual(cache.length, len(ids))
        self.assertLess(float((h_full - h_c).abs().max()), 1e-5)
        self.assertLess(float((l_full - l_c).abs().max()), 1e-5)

    def test_incremental_matches_full_forward(self):
        m = tiny_model()
        ids = [3, 9, 1, 27, 5, 14, 8, 22, 11, 2, 17, 4, 19]
        h_full, l_full = m.hidden_logits(ids)
        cache = KVCache(m)
        h0, l0 = cached_hidden_logits(m, ids[:6], cache)
        h1, l1 = cached_hidden_logits(m, ids[6:], cache)
        h_c = torch.cat([h0, h1], 0)
        l_c = torch.cat([l0, l1], 0)
        self.assertLess(float((h_full - h_c).abs().max()), 1e-5)
        self.assertLess(float((l_full - l_c).abs().max()), 1e-5)

    def test_single_token_steps_match_full_forward(self):
        m = tiny_model()
        ids = [5, 4, 3, 2, 1, 10, 20]
        _, l_full = m.hidden_logits(ids)
        cache = KVCache(m)
        outs = []
        for t in ids:
            _, lt = cached_hidden_logits(m, [t], cache)
            outs.append(lt[-1])
        l_c = torch.stack(outs, 0)
        self.assertLess(float((l_full - l_c).abs().max()), 1e-5)

    def test_cached_greedy_matches_naive(self):
        m = tiny_model()
        prompt = [3, 9, 1, 27, 5, 14]
        got = cached_generate(m, prompt, max_new_tokens=8)
        want = naive_greedy(m, prompt, 8)
        self.assertEqual(got, want)

    def test_learned_positions_cache_matches(self):
        m = tiny_model(pos_emb="learned")
        ids = [3, 9, 1, 27, 5, 14, 8, 22]
        _, l_full = m.hidden_logits(ids)
        cache = KVCache(m)
        _, l0 = cached_hidden_logits(m, ids[:5], cache)
        _, l1 = cached_hidden_logits(m, ids[5:], cache)
        diff = float((l_full - torch.cat([l0, l1], 0)).abs().max())
        self.assertLess(diff, 1e-5)

    def test_capacity_enforced_and_reset(self):
        m = tiny_model()
        cache = KVCache(m, max_seq=8)
        cached_hidden_logits(m, [1, 2, 3], cache)
        with self.assertRaises(ValueError):
            cached_hidden_logits(m, [4, 5, 6, 7, 8, 9], cache)
        self.assertEqual(cache.length, 3)
        cache.reset()
        self.assertEqual(cache.length, 0)
        self.assertEqual(cache.nbytes(), 0)


class DummyTok:
    """Character-level encode/decode so token budgets are easy to reason about."""
    @staticmethod
    def encode(s):
        return [ord(c) for c in str(s)]

    @staticmethod
    def decode(ids):
        return "".join(chr(int(i)) for i in ids)


class TestWorkingMemoryBuffer(unittest.TestCase):
    def setUp(self):
        self.tok = DummyTok()
        self.text = ("The red key is kept in the cedar chest. "
                     "The blue key is kept in the iron box. "
                     "Mira found 3 gold coins near the old tower. "
                     "The cat sat on the mat.")

    def make_buf(self, budget=110, max_notes=3):
        return WorkingMemoryBuffer(self.tok.encode, self.tok.decode,
                                   budget_tokens=budget, max_notes=max_notes)

    def test_split_and_observe(self):
        sents = split_sentences(self.text)
        self.assertEqual(len(sents), 4)
        b = self.make_buf().observe(self.text)
        self.assertEqual(len(b.archive), 4)
        self.assertEqual(b.archive[0]["text"], sents[0])
        self.assertEqual(b.observed_sentences, 4)

    def test_streamed_matches_full(self):
        b1 = self.make_buf().observe(self.text)
        b2 = self.make_buf()
        for chunk in [self.text[:40], self.text[40:95], self.text[95:]]:
            b2.observe_chunk(chunk)
        b2.flush()
        self.assertEqual([r["text"] for r in b1.archive],
                         [r["text"] for r in b2.archive])
        b3 = self.make_buf().observe_stream(self.text, chunk_chars=17)
        self.assertEqual([r["text"] for r in b1.archive],
                         [r["text"] for r in b3.archive])

    def test_bm25_retrieves_relevant_sentence(self):
        # Budget fits exactly one sentence so this tests ranking selectivity.
        b = self.make_buf(budget=60, max_notes=1).observe(self.text)
        det = b.retrieve_details("Where is the red key kept?", policy="bm25")
        note = det["note"].lower()
        self.assertIn("red key", note)
        self.assertIn("cedar chest", note)
        self.assertNotIn("blue key", note)
        self.assertLessEqual(det["used_tokens"], 60)
        self.assertEqual(len(det["selected"]), 1)

    def test_recent_policy_keeps_last_sentence(self):
        b = self.make_buf(budget=100, max_notes=1).observe(self.text)
        det = b.retrieve_details("red key", policy="recent")
        self.assertEqual(det["note"], "The cat sat on the mat.")

    def test_salient_prefers_names_and_numbers(self):
        b = self.make_buf(budget=120, max_notes=1).observe(self.text)
        det = b.retrieve_details("", policy="salient")
        self.assertIn("Mira", det["note"])
        self.assertIn("3", det["note"])
        self.assertGreater(static_salience(b.archive[2]["text"]),
                           static_salience(b.archive[3]["text"]))

    def test_decoy_uses_decoy_archive(self):
        b = self.make_buf().observe(self.text)
        decoy = [{"order": 0, "text": "The stone bridge is near the river.",
                  "n_tokens": 38, "norm": "the stone bridge is near the river"}]
        det = b.retrieve_details("red key", policy="decoy", decoy_archive=decoy)
        self.assertIn("stone bridge", det["note"])
        with self.assertRaises(ValueError):
            b.retrieve_details("red key", policy="decoy")

    def test_none_and_empty_archive(self):
        b = self.make_buf().observe(self.text)
        self.assertEqual(b.retrieve_details("red key", policy="none")["note"], "")
        empty = self.make_buf()
        self.assertEqual(empty.retrieve_details("red key", policy="bm25")["note"], "")

    def test_budget_enforced_on_long_sentence(self):
        b = self.make_buf(budget=24, max_notes=1)
        b.observe("This is a deliberately long sentence with many words in it.")
        det = b.retrieve_details("deliberately long sentence", policy="bm25")
        self.assertGreater(len(det["note"]), 0)
        self.assertLessEqual(len(self.tok.encode(det["note"])), 24)
        self.assertEqual(det["used_tokens"], len(self.tok.encode(det["note"])))

    def test_dedup_and_reset(self):
        b = self.make_buf().observe(self.text + " " + self.text)
        self.assertEqual(len(b.archive), 4)
        b.reset()
        self.assertEqual(len(b.archive), 0)
        self.assertEqual(b.ingested_tokens, 0)

    def test_invalid_policy_raises(self):
        b = self.make_buf().observe(self.text)
        with self.assertRaises(ValueError):
            b.retrieve_details("red key", policy="magic")

    def test_prompt_templates_and_trim(self):
        b = self.make_buf().observe(self.text)
        note = b.retrieve("Where is the red key kept?", policy="bm25")
        p = make_memory_prompt(note, "The red key is kept in the ?", "A")
        self.assertIn("Memory note:", p)
        self.assertIn(note, p)
        self.assertIn("The red key is kept in the ?", p)
        self.assertTrue(p.endswith("\nAnswer:"))
        p_c = make_memory_prompt(note, "The red key is kept in the ?", "C")
        self.assertIn("Recall this line:", p_c)
        p_d = make_memory_prompt(note, "The red key is kept in the", "D")
        self.assertIn("Memory note:", p_d)
        self.assertTrue(p_d.endswith("The red key is kept in the"))
        p_e = make_memory_prompt(note, "The red key is kept in the", "E")
        self.assertIn("Reference passage:", p_e)
        long_p = build_memory_prompt(note * 8, "The red key is kept in the ?", "A",
                                     encode=self.tok.encode, decode=self.tok.decode,
                                     max_tokens=120)
        self.assertLessEqual(len(self.tok.encode(long_p)), 120)
        self.assertIn("The red key is kept in the ?", long_p)
        self.assertTrue(long_p.endswith("\nAnswer:"))
        with self.assertRaises(ValueError):
            make_memory_prompt(note, "q", "Z")

    def test_evidence_aligned_query_multihop_rewrites_to_relation_sentence(self):
        note = "Clara keeps the map. The map opens the village."
        q, info = evidence_aligned_query("Clara's map opens the", note)
        self.assertEqual(q, "The map opens the")
        self.assertTrue(info["changed"])
        self.assertEqual(info["matched_tokens"], 3)
        self.assertEqual(info["source_sentence"], "The map opens the village.")

    def test_evidence_aligned_query_single_hop_unchanged(self):
        note = "Clara's hat is kept in the wall."
        q, info = evidence_aligned_query("Clara's hat is kept in the", note)
        self.assertEqual(q, "Clara's hat is kept in the")
        self.assertFalse(info["changed"])
        self.assertEqual(info["matched_tokens"], 6)

    def test_evidence_aligned_query_no_match_returns_original(self):
        q, info = evidence_aligned_query("Where is the red key kept",
                                        "The cat sat on the mat.")
        self.assertEqual(q, "Where is the red key kept")
        self.assertFalse(info["changed"])
        self.assertEqual(info["matched_tokens"], 0)
        self.assertEqual(info["reason"], "no_match")
        q2, info2 = evidence_aligned_query("Clara's map opens the",
                                           "The map opens the village.",
                                           min_match_tokens=4)
        self.assertEqual(q2, "Clara's map opens the")
        self.assertFalse(info2["changed"])

    def test_evidence_copy_index_matches_continuation(self):
        note = "Clara keeps the map. The map opens the village."
        idx, aligned, info = evidence_copy_index(
            "Clara's map opens the", note, ["box", "village", "garden"])
        self.assertEqual(idx, 1)
        self.assertEqual(aligned, "The map opens the")
        self.assertEqual(info["continuation"], "village")
        idx2, _, info2 = evidence_copy_index(
            "Clara's map opens the", note, ["box", "garden"])
        self.assertIsNone(idx2)
        self.assertEqual(info2["continuation"], "village")


if __name__ == "__main__":
    unittest.main()
