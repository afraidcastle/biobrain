"""SpanStore v4 tests: recall, ties, chaining, persistence, OwnBrain integration."""
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from span_store import SpanStore, VERSION
from cortex_v2 import OwnBrain


class DummyCortex:
    def __init__(self, d=32, V=64, max_ctx=8, name="dummy"):
        self.d = int(d)
        self.V = int(V)
        self.max_ctx = int(max_ctx)
        self.ctx = self.max_ctx
        self.device = torch.device("cpu")
        self.checkpoint_path = "dummy_checkpoint.pt"
        self.tok_path = "dummy_tokenizer.json"
        self.name = name
        self.lora_loaded = False

    def encode(self, text):
        return [int(b) % self.V for b in str(text).encode("utf-8")]

    def decode(self, ids):
        return " ".join(str(int(i)) for i in ids)

    def hidden_logits(self, ids):
        xs = [int(x) for x in ids]
        T = max(len(xs), 1)
        hs, lgs = [], []
        for t in range(T):
            g = torch.Generator().manual_seed(1000 + t)
            hs.append(torch.randn(1, self.d, generator=g))
            lgs.append(torch.randn(1, self.V, generator=g))
        return torch.cat(hs, 0).float(), torch.cat(lgs, 0).float()


class SpanBase(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="bb_span_"))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)


class TestSpanRecall(SpanBase):
    def _store(self):
        ss = SpanStore(suffix_len=4, min_suffix=6)
        ss.add_doc(0, list(range(100, 140)), meta={"id": "a"})
        ss.add_doc(1, list(range(500, 540)), meta={"id": "b"})
        return ss

    def test_midstream_and_tail(self):
        ss = self._store()
        r = ss.recall([11 + 100] * 0 + list(range(110, 120)), max_tokens=5, min_suffix=6)
        self.assertEqual(r["reason"], "span")
        self.assertEqual(r["doc_id"], 0)
        self.assertEqual(r["tokens"], [120, 121, 122, 123, 124])
        # prompt shorter than min_suffix abstains
        r2 = ss.recall([115, 116, 117], max_tokens=4, min_suffix=6)
        self.assertEqual(r2["reason"], "none")

    def test_chained_continuation_beyond_short_context(self):
        ss = self._store()
        prompt = list(range(105, 111))
        got = []
        p = 111
        while len(got) < 20 and p < 140:
            r = ss.recall(prompt, max_tokens=5, min_suffix=6)
            self.assertEqual(r["reason"], "span")
            got.extend(r["tokens"])
            prompt = (prompt + r["tokens"])[-30:]
            p += len(r["tokens"])
        self.assertEqual(got, list(range(111, 131)))

    def test_long_prompt_uses_only_tail(self):
        ss = self._store()
        prompt = list(range(100, 130))  # 30 tokens, > suffix window
        r = ss.recall(prompt, max_tokens=4, min_suffix=6)
        self.assertEqual(r["tokens"], [130, 131, 132, 133])

    def test_repeated_suffix_identical_continuation_flags_ambiguous(self):
        ss = SpanStore(suffix_len=2, min_suffix=3)
        ss.add_doc(0, [1, 2, 3, 4, 5, 9, 9])
        ss.add_doc(1, [7, 1, 2, 3, 4, 5, 9, 9])
        r = ss.recall([1, 2, 3, 4, 5], max_tokens=2, min_suffix=3)
        self.assertEqual(r["reason"], "span")
        self.assertTrue(r["ambiguous"])
        self.assertEqual(r["tokens"], [9, 9])

    def test_repeated_suffix_divergent_continuation_abstains(self):
        ss = SpanStore(suffix_len=2, min_suffix=3)
        ss.add_doc(0, [1, 2, 3, 4, 5, 9, 9])
        ss.add_doc(1, [1, 2, 3, 4, 5, 8, 8])
        r = ss.recall([1, 2, 3, 4, 5], max_tokens=2, min_suffix=3)
        self.assertEqual(r["reason"], "ambiguous")
        self.assertEqual(r["tokens"], [])
        self.assertTrue(r["ambiguous"])
        # explicit document preference resolves deterministically
        r2 = ss.recall([1, 2, 3, 4, 5], max_tokens=2, min_suffix=3, prefer_doc=1)
        self.assertEqual(r2["reason"], "span")
        self.assertEqual(r2["tokens"], [8, 8])

    def test_longer_context_disambiguates(self):
        ss = SpanStore(suffix_len=2, min_suffix=3)
        ss.add_doc(0, [6, 7, 1, 2, 3, 4, 9])
        ss.add_doc(1, [8, 8, 1, 2, 3, 4, 5])
        r = ss.recall([6, 7, 1, 2, 3, 4], max_tokens=1, min_suffix=3)
        self.assertEqual(r["reason"], "span")
        self.assertEqual(r["doc_id"], 0)
        self.assertEqual(r["tokens"], [9])

    def test_no_match_and_short_prompt(self):
        ss = self._store()
        self.assertEqual(ss.recall([999] * 8, max_tokens=4)["reason"], "none")
        self.assertEqual(ss.recall([], max_tokens=4)["reason"], "none")


class TestSpanPersistence(SpanBase):
    def test_save_load_roundtrip_and_digest(self):
        ss = SpanStore(suffix_len=4, min_suffix=6, meta={"name": "t"})
        ss.add_doc(0, [1, 2, 3, 4, 5, 6, 7, 8], meta={"title": "x"})
        ss.add_doc(2, [9, 8, 7, 6, 5, 4, 3, 2], meta={"title": "y"})
        p = self.tmp / "span.pt"
        ss.save(p)
        ss2 = SpanStore.load(p)
        self.assertEqual(VERSION, 4)
        self.assertEqual(ss2.content_sha256(), ss.content_sha256())
        self.assertEqual(ss2.doc_ids, [0, 2])
        self.assertEqual(ss2.per_doc_rows(), {"0": 8, "2": 8})
        r = ss2.recall([1, 2, 3, 4, 5, 6], max_tokens=2, min_suffix=6)
        self.assertEqual(r["tokens"], [7, 8])

    def test_corrupt_digest_raises(self):
        ss = SpanStore(suffix_len=2, min_suffix=2)
        ss.add_doc(0, [1, 2, 3])
        p = self.tmp / "bad.pt"
        ss.save(p)
        payload = torch.load(p, map_location="cpu", weights_only=False)
        payload["content_sha256"] = "0" * 64
        torch.save(payload, p)
        with self.assertRaises(ValueError):
            SpanStore.load(p)

    def test_fingerprint_mismatch_raises(self):
        ss = SpanStore(suffix_len=2, min_suffix=2)
        ss.add_doc(0, [1, 2, 3])
        ss.meta["cortex_fingerprint"] = {"checkpoint_sha256": "abc"}
        p = self.tmp / "fp.pt"
        ss.save(p)
        with self.assertRaises(ValueError):
            SpanStore.load(p, expected_fingerprint={"checkpoint_sha256": "def"})
        self.assertIsNotNone(SpanStore.load(p, expected_fingerprint={"checkpoint_sha256": "abc"}))

    def test_empty_and_single_doc(self):
        ss = SpanStore()
        self.assertEqual(len(ss), 0)
        self.assertEqual(ss.content_sha256(), SpanStore().content_sha256())
        ss.add_doc(5, [42])
        self.assertEqual(ss.recall([42], max_tokens=3, min_suffix=1)["reason"], "none")


class TestOwnBrainSpanChannel(SpanBase):
    def test_opt_in_load_exact_recall_and_save_manifest(self):
        c = DummyCortex()
        ss = SpanStore(suffix_len=3, min_suffix=4)
        ss.add_doc(0, list(range(1, 40)))
        sp = self.tmp / "span_only.pt"
        ss.save(sp)
        # explicit span path works when primary has no manifest
        mem = self.tmp / "mem.pt"
        b = OwnBrain(c, memory_path=None, gate_threshold=None)
        b.docs = {"0": {"id": "0", "title": "doc0", "n_tokens": 39, "source": "test"}}
        b.save(mem)
        b2 = OwnBrain(c, memory_path=mem, gate_threshold=None,
                      span_memory_path=sp, span_min_suffix=4)
        self.assertIsNotNone(b2.span_memory)
        self.assertEqual(b2.channel_status["span"], "loaded:1docs/39tok")
        ids = list(range(1, 8))
        r = b2.exact_recall(ids, max_tokens=5, use_span=True)
        self.assertEqual(r["reason"], "span")
        self.assertEqual(r["tokens"], list(range(8, 13)))
        # default (no span) does not use span
        b3 = OwnBrain(c, memory_path=mem, gate_threshold=None)
        self.assertIsNone(b3.span_memory)
        self.assertEqual(b3.channel_status["span"], "none")
        r3 = b3.exact_recall(ids, max_tokens=5, use_span=True)
        self.assertNotEqual(r3["reason"], "span")

    def test_span_saved_as_manifest_companion_and_reloaded(self):
        c = DummyCortex()
        ss = SpanStore(suffix_len=3, min_suffix=4)
        ss.add_doc(0, [10, 11, 12, 13, 14, 15, 16, 17])
        b = OwnBrain(c, memory_path=None, gate_threshold=None, span_memory_path=None)
        b.docs = {"0": {"id": "0", "title": "d", "n_tokens": 8, "source": "test"}}
        b.span_memory = ss
        p = self.tmp / "brain.pt"
        b.save(p)
        self.assertTrue(Path(str(p) + ".span.pt").exists())
        self.assertTrue(Path(str(p) + ".manifest.json").exists())
        b2 = OwnBrain(c, memory_path=p, gate_threshold=None)
        self.assertIsNotNone(b2.span_memory)
        self.assertTrue(b2.channel_status["span"].startswith("loaded:"))
        r = b2.exact_recall([10, 11, 12, 13, 14, 15], max_tokens=2, use_span=True,
                            min_suffix=4)
        self.assertEqual(r["tokens"], [16, 17])
        self.assertEqual(b2.exact_recall([10, 11, 12, 13, 14, 15], max_tokens=2,
                                         use_span=False)["reason"], "none")

    def test_generate_text_use_span_opt_in(self):
        c = DummyCortex()
        ss = SpanStore(suffix_len=3, min_suffix=4)
        ss.add_doc(0, [56, 56, 56, 56, 7, 8, 9])  # DummyCortex.encode("xxxx") = [56]*4
        b = OwnBrain(c, memory_path=None, gate_threshold=None)
        b.span_memory = ss
        out = b.generate_text("xxxx", tokens=3, use_span=True, span_min_suffix=4)
        self.assertEqual(out, "7 8 9")
        # disabled by default → normal cortex decoding
        out_default = b.generate_text("xxxx", tokens=3, use_memory=False)
        self.assertIsInstance(out_default, str)
        self.assertNotEqual(out_default, "7 8 9")


if __name__ == "__main__":
    unittest.main()
