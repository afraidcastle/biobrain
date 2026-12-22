"""Phase 0 safety/honesty regression tests (CPU, deterministic, scratch only).

Run:  python3.13 -m unittest discover -s tests -p "test_phase0*.py" -v
"""
import hashlib
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from live import EpisodicMemory
from cortex_v2 import (OwnBrain, _own_exact_path, _own_manifest_path,
                       _sha256_file)
from compress_memory import prune_by_surprise
from span_prune_memory import build_span_store
import scale_memory_x10 as x10
from verifier import candidate_scores, continuation_logprob, prompt_gate


class DummyCortex:
    """Tiny deterministic causal cortex for fast CPU tests (no checkpoints)."""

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
        if torch.is_tensor(ids):
            xs = [int(x) for x in ids.reshape(-1).tolist()]
        else:
            xs = [int(x) for x in ids]
        T = max(len(xs), 1)
        hs, lgs = [], []
        for t in range(T):
            pref = xs[:t + 1] if xs else [0]
            seed = (sum((i + 1) * x for i, x in enumerate(pref)) + 17) % (2 ** 31 - 1)
            g = torch.Generator().manual_seed(seed)
            hs.append(torch.randn(1, self.d, generator=g))
            lgs.append(torch.randn(1, self.V, generator=g))
        return torch.cat(hs, 0).float(), torch.cat(lgs, 0).float()


class Phase0Base(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="bb_phase0_"))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    @staticmethod
    def _mem(dim=32, cap=None, sdr_k=4):
        return EpisodicMemory(dim, "cpu", max_items=cap, key_mode="sdr", sdr_k=sdr_k)

    @staticmethod
    def _rows(mem, n, doc=0, seed=0):
        g = torch.Generator().manual_seed(seed)
        keys = torch.randn(n, mem.dim, generator=g)
        vals = torch.randint(0, 64, (n,), generator=g)
        surp = torch.rand(n, generator=g)
        dids = torch.full((n,), int(doc), dtype=torch.long)
        return keys, vals, surp, dids


class TestEpisodicCapacity(Phase0Base):
    def test_none_capacity_never_shrinks_beyond_old_default(self):
        m = EpisodicMemory(4, "cpu", max_items=None, key_mode="dense")
        n = 200_010  # above the legacy 200k default
        keys = torch.randn(n, 4)
        m.write(keys, torch.zeros(n, dtype=torch.long), torch.zeros(n))
        self.assertEqual(len(m), n)
        self.assertIsNone(m.max_items)
        self.assertEqual(m.keys.shape[0], n)

    def test_finite_cap_raises_without_mutating_store(self):
        m = EpisodicMemory(4, "cpu", max_items=5, key_mode="dense")
        k, v, s = torch.randn(5, 4), torch.arange(5), torch.zeros(5)
        m.write(k, v, s)
        before = [m.keys.clone(), m.vals.clone(), m.surprises.clone(), m.doc_ids.clone()]
        with self.assertRaises(OverflowError):
            m.write(torch.randn(1, 4), torch.tensor([99]), torch.tensor([0.5]))
        self.assertEqual(len(m), 5)
        self.assertTrue(torch.equal(m.vals, before[1]))
        self.assertTrue(torch.equal(m.keys, before[0]))

    def test_explicit_drop_oldest_policy_still_available(self):
        m = EpisodicMemory(4, "cpu", max_items=5, key_mode="dense", overflow="drop_oldest")
        m.write(torch.randn(5, 4), torch.arange(5), torch.zeros(5))
        m.write(torch.randn(2, 4), torch.tensor([10, 11]), torch.zeros(2))
        self.assertEqual(len(m), 5)
        self.assertEqual(m.vals.tolist(), [2, 3, 4, 10, 11])

    def test_invalid_overflow_rejected(self):
        with self.assertRaises(ValueError):
            EpisodicMemory(4, "cpu", max_items=5, key_mode="dense", overflow="silent")

    def test_save_load_roundtrip_none_and_finite_capacity(self):
        m = EpisodicMemory(4, "cpu", max_items=None, key_mode="dense")
        m.write(torch.randn(7, 4), torch.arange(7), torch.zeros(7), doc_ids=torch.zeros(7, dtype=torch.long))
        p = self.tmp / "none_cap.pt"
        m.save(p, meta={"docs": {"0": {"title": "t"}}})
        self.assertFalse(any(x.name.startswith(".") and ".tmp." in x.name for x in self.tmp.iterdir()))
        r = EpisodicMemory.load(p, "cpu")
        self.assertIsNone(r.max_items)
        self.assertEqual(len(r), 7)
        self.assertEqual(r.overflow, "raise")
        f = EpisodicMemory(4, "cpu", max_items=1234, key_mode="dense")
        f.write(torch.randn(3, 4), torch.arange(3), torch.zeros(3))
        p2 = self.tmp / "finite_cap.pt"
        f.save(p2)
        self.assertEqual(EpisodicMemory.load(p2, "cpu").max_items, 1234)

    def test_legacy_payload_without_overflow_defaults_to_raise(self):
        m = EpisodicMemory(4, "cpu", max_items=5, key_mode="dense")
        m.write(torch.randn(2, 4), torch.arange(2), torch.zeros(2))
        p = self.tmp / "legacy.pt"
        m.save(p)
        ck = torch.load(p, map_location="cpu", weights_only=False)
        ck.pop("overflow", None)
        torch.save(ck, p)
        r = EpisodicMemory.load(p, "cpu")
        self.assertEqual(r.overflow, "raise")
        self.assertEqual(r.max_items, 5)


class TestOwnBrainCapacity(Phase0Base):
    def test_own_brain_default_none_and_grows(self):
        c = DummyCortex()
        b = OwnBrain(c, memory_path=None, gate_threshold=None)
        self.assertIsNone(b.memory.max_items)
        b.read_tokens(list(range(1, 40)), provenance={"title": "a"}, block=8, doc_id=0)
        self.assertGreater(len(b.memory), 30)
        self.assertIsNone(b.memory.max_items)

    def test_loader_never_lowers_saved_capacity(self):
        c = DummyCortex()
        m = self._mem()
        k, v, s, d = self._rows(m, 12, doc=0)
        m.write(k, v, s, doc_ids=d)
        p = self.tmp / "saved_cap.pt"
        m.max_items = 1000
        m.save(p, meta={"docs": {"0": {"title": "x"}}, "next_doc_id": 1})
        b = OwnBrain(c, memory_path=p, gate_threshold=None, max_items=10)
        self.assertEqual(b.memory.max_items, 1000)
        self.assertEqual(len(b.memory), 12)
        b2 = OwnBrain(c, memory_path=p, gate_threshold=None)  # default None: keep saved cap
        self.assertEqual(b2.memory.max_items, 1000)
        self.assertEqual(getattr(b2.memory, "cap_origin", None), "saved")
        self.assertEqual(len(b2.memory), 12)
        # explicit override (set_cap=True) may raise/set a session cap; truncate only with explicit flag
        b3 = OwnBrain(c, memory_path=p, gate_threshold=None, max_items=500, set_cap=True)
        self.assertEqual(b3.memory.max_items, 500)
        b4 = OwnBrain(c, memory_path=p, gate_threshold=None, max_items=5, set_cap=True, truncate=True)
        self.assertEqual(b4.memory.max_items, 5)
        self.assertEqual(len(b4.memory), 5)
        # saved unbounded + finite request without set_cap stays unbounded
        u = EpisodicMemory(c.d, "cpu", max_items=None, key_mode="sdr", sdr_k=4)
        k, v, s, d = self._rows(u, 3, doc=0)
        u.write(k, v, s, doc_ids=d)
        pu = self.tmp / "unbounded.pt"
        u.save(pu)
        b5 = OwnBrain(c, memory_path=pu, gate_threshold=None, max_items=10)
        self.assertIsNone(b5.memory.max_items)

    def test_read_tokens_capacity_precheck_leaves_zero_rows(self):
        c = DummyCortex(max_ctx=8)
        b = OwnBrain(c, memory_path=None, gate_threshold=None, max_items=10)
        with self.assertRaises(OverflowError):
            b.read_tokens(list(range(1, 25)), provenance={"title": "big"}, block=8, doc_id=0)
        self.assertEqual(len(b.memory), 0)
        self.assertEqual(len(b.docs), 0)

    def test_capacity_precheck_row_count_matches_actual_writes(self):
        c = DummyCortex(d=16, V=64, max_ctx=64)
        for block in (2, 3, 5, 8, 16):
            for n in (2, 3, 4, 7, 15, 16, 17, 31, 32, 33, 64, 65):
                ids = [(i % 60) + 1 for i in range(n)]
                est = OwnBrain(c, memory_path=None, gate_threshold=None)._row_count_for(n, block)
                b = OwnBrain(c, memory_path=None, gate_threshold=None, max_items=est)
                st = b.read_tokens(ids, block=block, doc_id=0)
                self.assertEqual(st["n"], est, (block, n))
                self.assertEqual(len(b.memory), est, (block, n))

    def test_dirty_flag_tracks_writes_and_clears_on_save(self):
        c = DummyCortex()
        b = OwnBrain(c, memory_path=None, gate_threshold=None)
        self.assertFalse(b.dirty)
        b.read_tokens(list(range(1, 12)), block=8, doc_id=0)
        self.assertTrue(b.dirty)
        p = self.tmp / "dirty.pt"
        b.save(p)
        self.assertFalse(b.dirty)
        b2 = OwnBrain(c, memory_path=p, gate_threshold=None)
        self.assertFalse(b2.dirty)

    def test_read_tokens_validates_block_and_doc_id(self):
        c = DummyCortex(max_ctx=8)
        b = OwnBrain(c, memory_path=None, gate_threshold=None)
        with self.assertRaises(ValueError):
            b.read_tokens([1, 2, 3], block=0)
        with self.assertRaises(ValueError):
            b.read_tokens([1, 2, 3], block=1)
        with self.assertRaises(ValueError):
            b.read_tokens([1, 2, 3], block=9)
        with self.assertRaises(ValueError):
            b.read_tokens([1, 2, 3], doc_id=-1)
        self.assertEqual(len(b.memory), 0)


class TestOwnBrainSaveLoad(Phase0Base):
    def _dual_brain(self):
        c = DummyCortex()
        b = OwnBrain(c, memory_path=None, gate_threshold=None, sdr_k=4)
        b.exact_memory = EpisodicMemory(c.d, c.device, max_items=None, key_mode="sdr", sdr_k=4)
        b.exact_memory_path = "IN_MEMORY_EXACT"
        b.read_text("The quick brown fox jumps over the lazy dog. " * 4,
                    max_tokens=40, provenance={"title": "fox", "source": "test"})
        return c, b

    def test_dual_channel_atomic_save_manifest_and_reload(self):
        c, b = self._dual_brain()
        p = self.tmp / "store.pt"
        saved = b.save(p)
        self.assertEqual(Path(saved), p)
        ep = _own_exact_path(p)
        mp = _own_manifest_path(p)
        self.assertTrue(p.exists() and ep.exists() and mp.exists())
        self.assertEqual(len(b.memory), len(b.exact_memory))
        self.assertGreater(len(b.memory), 0)
        leftovers = [x.name for x in self.tmp.iterdir() if ".tmp." in x.name]
        self.assertEqual(leftovers, [])
        manifest = json.loads(mp.read_text(encoding="utf-8"))
        self.assertEqual(manifest["kind"], "ownbrain_manifest")
        self.assertEqual(manifest["format"], 4)
        self.assertNotIn("created", manifest)
        self.assertEqual(manifest["channels"]["primary"]["rows"], len(b.memory))
        self.assertEqual(manifest["channels"]["exact"]["rows"], len(b.exact_memory))
        self.assertEqual(manifest["channels"]["primary"]["sha256"], _sha256_file(p))
        self.assertEqual(manifest["channels"]["exact"]["sha256"], _sha256_file(ep))
        self.assertEqual(manifest["channels"]["primary"]["content_sha256"],
                         __import__("live").store_content_sha256(b.memory))
        self.assertEqual(manifest["channels"]["exact"]["content_sha256"],
                         __import__("live").store_content_sha256(b.exact_memory))
        self.assertNotIn("docs", manifest)  # full docs blob removed; digest + counts only
        self.assertEqual(manifest["docs_count"], len(b.docs))
        self.assertEqual(manifest["docs_sha256"], __import__("cortex_v2")._canonical_docs_sha256(b.docs))
        self.assertEqual(manifest["next_doc_id"], b.next_doc_id)
        primary_payload = torch.load(p, map_location="cpu", weights_only=False)
        self.assertEqual(primary_payload["version"], 4)
        self.assertEqual(primary_payload["meta"]["docs"], b.docs)
        self.assertEqual(primary_payload["meta"]["next_doc_id"], manifest["next_doc_id"])
        exact_payload = torch.load(ep, map_location="cpu", weights_only=False)
        self.assertEqual(exact_payload["meta"]["docs"], b.docs)
        self.assertEqual(primary_payload["meta"]["generation"], manifest["generation"])
        self.assertEqual(exact_payload["meta"]["generation"], manifest["generation"])

        # reload only primary path: exact channel must come from the manifest
        b2 = OwnBrain(c, memory_path=p, gate_threshold=None, sdr_k=4)
        self.assertEqual(len(b2.memory), len(b.memory))
        self.assertIsNotNone(b2.exact_memory)
        self.assertEqual(len(b2.exact_memory), len(b.exact_memory))
        self.assertEqual(Path(b2.exact_memory_path), ep)
        self.assertEqual(b2.docs, b.docs)
        self.assertEqual(b2.next_doc_id, b.next_doc_id)
        self.assertEqual(b2.channel_status["manifest"], "ok")
        self.assertEqual(b2.channel_status["exact"], f"loaded:{len(b2.exact_memory)}")
        self.assertEqual(b2.load_warnings, [])

        # exact channel keeps the same doc rows after reload
        self.assertEqual(sorted(torch.unique(b2.exact_memory.doc_ids).tolist()),
                         sorted(torch.unique(b.exact_memory.doc_ids).tolist()))

    def test_save_preserves_existing_store_meta_extras(self):
        c, b = self._dual_brain()
        b.memory.meta["pruning"] = "surprise_top50_per_doc"
        b.memory.meta["x10_books"] = [{"index": 0, "id": "1"}]
        p = self.tmp / "meta_extras.pt"
        b.save(p)
        primary = torch.load(p, map_location="cpu", weights_only=False)
        self.assertEqual(primary["meta"]["pruning"], "surprise_top50_per_doc")
        self.assertEqual(primary["meta"]["x10_books"], [{"index": 0, "id": "1"}])
        man = json.loads(_own_manifest_path(p).read_text(encoding="utf-8"))
        self.assertEqual(man["store_meta_extras"]["pruning"], "surprise_top50_per_doc")
        self.assertEqual(man["store_meta_extras"]["x10_books"], [{"index": 0, "id": "1"}])

    def test_save_path_aliasing_guard_preserves_artifacts(self):
        c, b = self._dual_brain()
        p = self.tmp / "store.pt"
        b.save(p)
        ep = _own_exact_path(p)
        mp = _own_manifest_path(p)
        h_primary, h_exact, h_manifest = _sha256_file(p), _sha256_file(ep), _sha256_file(mp)
        with self.assertRaises(ValueError):
            b.save(ep)
        with self.assertRaises(ValueError):
            b.save(mp)
        self.assertEqual(_sha256_file(p), h_primary)
        self.assertEqual(_sha256_file(ep), h_exact)
        self.assertEqual(_sha256_file(mp), h_manifest)

    def test_stale_exact_checksum_is_not_loaded(self):
        c, b = self._dual_brain()
        p = self.tmp / "store.pt"
        b.save(p)
        ep = _own_exact_path(p)
        with open(ep, "ab") as f:
            f.write(b"corrupt-tail")
        b2 = OwnBrain(c, memory_path=p, gate_threshold=None)
        self.assertEqual(len(b2.memory), len(b.memory))
        self.assertIsNone(b2.exact_memory)
        self.assertTrue(any("exact sha256 mismatch" in w for w in b2.load_warnings))

    def test_stale_primary_manifest_detected(self):
        c, b = self._dual_brain()
        p = self.tmp / "store.pt"
        b.save(p)
        mp = _own_manifest_path(p)
        man = json.loads(mp.read_text(encoding="utf-8"))
        man["channels"]["primary"]["sha256"] = "0" * 64
        mp.write_text(json.dumps(man), encoding="utf-8")
        b2 = OwnBrain(c, memory_path=p, gate_threshold=None)
        self.assertEqual(len(b2.memory), len(b.memory))
        self.assertEqual(b2.channel_status["manifest"], "stale")
        self.assertTrue(any("primary sha256 mismatch" in w for w in b2.load_warnings))
        self.assertIsNone(b2.exact_memory)
        self.assertFalse(b2.manifest_trusted)
        with self.assertRaises(RuntimeError):
            b2.save(self.tmp / "rebless.pt")

    def test_corrupt_manifest_warns_and_primary_still_loads(self):
        c, b = self._dual_brain()
        p = self.tmp / "store.pt"
        b.save(p)
        mp = _own_manifest_path(p)
        mp.write_text("{not json", encoding="utf-8")
        b2 = OwnBrain(c, memory_path=p, gate_threshold=None)
        self.assertEqual(len(b2.memory), len(b.memory))
        self.assertEqual(b2.channel_status["manifest"], "unreadable")
        self.assertTrue(any("manifest unreadable" in w for w in b2.load_warnings))
        self.assertIsNone(b2.exact_memory)
        self.assertFalse(b2.manifest_trusted)

    def test_duplicate_doc_id_rejected_and_replace_doc_works(self):
        c = DummyCortex()
        b = OwnBrain(c, memory_path=None, gate_threshold=None)
        st = b.read_tokens(list(range(1, 13)), provenance={"title": "a"}, block=8, doc_id=2)
        n1 = len(b.memory)
        self.assertEqual(n1, 11)
        self.assertEqual(st["n"], 11)
        with self.assertRaises(ValueError):
            b.read_tokens(list(range(1, 13)), provenance={"title": "again"}, block=8, doc_id=2)
        self.assertEqual(len(b.memory), n1)
        st2 = b.read_tokens(list(range(20, 30)), provenance={"title": "b"}, block=8,
                            doc_id=2, replace_doc=True)
        self.assertEqual(len(b.memory), 9)  # 10 tokens -> 9 rows, old rows dropped
        self.assertEqual(st2["n"], 9)
        self.assertEqual(len(b.docs), 1)
        self.assertEqual(b.docs["2"]["title"], "b")
        self.assertTrue(bool((b.memory.doc_ids == 2).all()))
        self.assertEqual(torch.unique(b.memory.doc_ids).tolist(), [2])
        # short read with replace_doc must be a no-op, not destroy the existing doc
        n_before = len(b.memory)
        res_short = b.read_tokens([5], doc_id=2, replace_doc=True)
        self.assertEqual(res_short["n"], 0)
        self.assertEqual(len(b.memory), n_before)
        self.assertEqual(b.docs["2"]["title"], "b")
        # injected mid-doc failure must leave zero rows/docs changed
        class BoomCortex(DummyCortex):
            def __init__(self):
                super().__init__(max_ctx=8)
                self.calls = 0
            def hidden_logits(self, ids):
                self.calls += 1
                if self.calls == 2:
                    raise RuntimeError("injected mid-doc failure")
                return super().hidden_logits(ids)
        cb = BoomCortex()
        bb = OwnBrain(cb, memory_path=None, gate_threshold=None)
        with self.assertRaises(RuntimeError):
            bb.read_tokens(list(range(1, 20)), block=8, doc_id=0)
        self.assertEqual(len(bb.memory), 0)
        self.assertEqual(len(bb.docs), 0)
        self.assertEqual(bb.next_doc_id, 0)

    def test_ask_not_early_return_when_only_exact_channel_has_rows(self):
        c = DummyCortex()
        b = OwnBrain(c, memory_path=None, gate_threshold=None)
        b.exact_memory = EpisodicMemory(c.d, c.device, max_items=None, key_mode="sdr", sdr_k=4)
        k, v, s, d = self._rows(b.exact_memory, 5, doc=0)
        b.exact_memory.write(k, v, s, doc_ids=d)
        out = b.ask("hello", tokens=1, temperature=0)
        self.assertNotIn("haven't read anything", out["answer"])


class TestPruneAndSpan(Phase0Base):
    def test_prune_by_surprise_never_lowers_capacity(self):
        m = EpisodicMemory(8, "cpu", max_items=500_000, key_mode="dense")
        k, v, s, d = self._rows(m, 30, doc=0)
        d[10:] = 1
        s = torch.linspace(0, 1, 30)
        m.write(k, v, s, doc_ids=d)
        pr = prune_by_surprise(m, 0.5)
        self.assertEqual(pr.max_items, 500_000)
        self.assertEqual(len(pr), 15)  # half-up: floor(10*.5+.5)=5 + floor(20*.5+.5)=10
        self.assertEqual(pr.meta["pruning"]["budget_mode"], "half_up")
        self.assertEqual(pr.meta["pruning"]["rows_before"], 30)
        self.assertEqual(pr.meta["pruning"]["rows_after"], 15)
        pr2 = prune_by_surprise(m, 0.5, max_items=100)
        self.assertEqual(pr2.max_items, 500_000)
        m.max_items = None
        pr3 = prune_by_surprise(m, 0.5, max_items=100)
        self.assertIsNone(pr3.max_items)
        empty = EpisodicMemory(8, "cpu", max_items=123, key_mode="dense")
        pr_empty = prune_by_surprise(empty, 0.5)
        self.assertIsNot(pr_empty, empty)
        self.assertEqual(pr_empty.max_items, 123)
        self.assertEqual(len(pr_empty), 0)
        # uniform surprises: exact per-doc k (no threshold tie inflation)
        m_unif = EpisodicMemory(8, "cpu", max_items=None, key_mode="dense")
        k, v, s, d = self._rows(m_unif, 4000, doc=0)
        d[2000:] = 1
        m_unif.write(k, v, torch.full((4000,), 0.5), doc_ids=d)
        pr_u = prune_by_surprise(m_unif, 0.5)
        self.assertEqual(len(pr_u), 2000)
        self.assertEqual(pr_u.meta["pruning"]["per_doc"]["0"]["rows_after"], 1000)
        self.assertEqual(pr_u.meta["pruning"]["per_doc"]["1"]["rows_after"], 1000)
        with self.assertRaises(ValueError):
            prune_by_surprise(m_unif, 1.5)
        with self.assertRaises(ValueError):
            prune_by_surprise(m_unif, -0.1)

    def test_span_store_covers_dynamic_doc_ids_not_range4(self):
        m = EpisodicMemory(32, "cpu", max_items=None, key_mode="sdr", sdr_k=4)
        docs = [0, 2, 5, 7, 9, 11]  # not range(4); ids deliberately sparse
        for j, doc in enumerate(docs):
            k, v, s, d = self._rows(m, 40, doc=doc, seed=100 + j)
            m.write(k, v, s, doc_ids=d)
        raw = self.tmp / "raw.pt"
        out = self.tmp / "span.pt"
        m.save(raw, meta={"docs": {str(d): {"title": f"d{d}"} for d in docs}})
        payload, stats = build_span_store(raw_path=raw, out_path=out)
        self.assertEqual(sorted(int(k) for k in stats), docs)
        self.assertEqual(sorted(int(k) for k in payload["meta"].get("docs", {})) if payload["meta"].get("docs") else docs,
                         docs)
        self.assertTrue(out.exists())
        self.assertFalse(any(x.name.startswith(".") and ".tmp." in x.name for x in self.tmp.iterdir()))
        self.assertEqual(payload["meta"]["pruning"], "span_window_50")
        self.assertEqual(payload["meta"]["pruning_doc_count"], len(docs))
        self.assertEqual(payload["keys_shape"], [int(payload["keys"].shape[0]), int(payload["dim"])])
        loaded = EpisodicMemory.load(out, "cpu")
        self.assertEqual(sorted(torch.unique(loaded.doc_ids).tolist()), docs)
        self.assertEqual(len(loaded), 6 * 20)  # 20 of 40 rows per doc kept
        # empty doc run_stats guard
        from span_prune_memory import run_stats
        self.assertEqual(run_stats([])["n"], 0)


class TestX10CacheAndBounds(Phase0Base):
    def _ids(self, n=None):
        n = int(x10.TOKENS_PER_BOOK if n is None else n)
        return [((i % 60) + 1) for i in range(n)]

    def test_npy_cache_roundtrip(self):
        ids = self._ids()
        cache = self.tmp / "pg1.npy"
        x10.save_token_cache(cache, ids)
        with open(cache, "rb") as f:
            self.assertEqual(f.read(6), b"\x93NUMPY")
        got = x10.load_token_cache(cache, vocab_size=64)
        self.assertEqual([int(x) for x in got], ids)
        self.assertEqual(len([x for x in self.tmp.iterdir() if ".tmp." in x.name]), 0)
        # invalid caches must be rejected (short, out-of-vocab)
        short = self.tmp / "short.npy"
        x10.save_token_cache(short, self._ids(500))
        self.assertIsNone(x10.load_token_cache(short, vocab_size=64))
        oov = self.tmp / "oov.npy"
        x10.save_token_cache(oov, [30000] + self._ids()[1:])
        self.assertIsNone(x10.load_token_cache(oov, vocab_size=16384))
        # read-only mode must not rewrite a legacy cache
        legacy = self.tmp / "legacy_ro.npy"
        with open(legacy, "wb") as f:
            np.asarray(self._ids(), dtype=np.uint16).tofile(f)
        self.assertIsNotNone(x10.load_token_cache(legacy, vocab_size=64, migrate=False))
        with open(legacy, "rb") as f:
            self.assertNotEqual(f.read(6), b"\x93NUMPY")

    def test_legacy_tofile_cache_reads_and_migrates(self):
        ids = self._ids()
        cache = self.tmp / "pg2.npy"
        with open(cache, "wb") as f:
            np.asarray(ids, dtype=np.uint16).tofile(f)
        with open(cache, "rb") as f:
            self.assertNotEqual(f.read(6), b"\x93NUMPY")
        got = x10.load_token_cache(cache, vocab_size=64)
        self.assertEqual([int(x) for x in got], ids)
        with open(cache, "rb") as f:
            self.assertEqual(f.read(6), b"\x93NUMPY")
        self.assertEqual([int(x) for x in np.load(cache, allow_pickle=False)], ids)
        self.assertEqual([int(x) for x in x10.load_token_cache(cache, vocab_size=64)], ids)
        # short legacy and out-of-vocab legacy are rejected and not migrated
        short = self.tmp / "short_legacy.npy"
        with open(short, "wb") as f:
            np.asarray(self._ids(500), dtype=np.uint16).tofile(f)
        self.assertIsNone(x10.load_token_cache(short, vocab_size=64))
        with open(short, "rb") as f:
            self.assertNotEqual(f.read(6), b"\x93NUMPY")
        oov = self.tmp / "oov_legacy.npy"
        with open(oov, "wb") as f:
            np.asarray([30000] + self._ids()[1:], dtype=np.uint16).tofile(f)
        self.assertIsNone(x10.load_token_cache(oov, vocab_size=16384))

    def test_corrupt_or_empty_cache_returns_none(self):
        p = self.tmp / "empty.npy"
        p.write_bytes(b"")
        self.assertIsNone(x10.load_token_cache(p))
        q = self.tmp / "bad.npy"
        q.write_bytes(b"\x93NUMPY" + b"garbage")
        self.assertIsNone(x10.load_token_cache(q))

    def test_tokens_for_book_uses_legacy_cache_without_retokenizing(self):
        root = self.tmp / "repo"
        cdir = root / "corpus_v2" / "memory_x10_tokens"
        cdir.mkdir(parents=True)
        ids = self._ids()
        cache = cdir / "pg999.npy"
        with open(cache, "wb") as f:
            np.asarray(ids, dtype=np.uint16).tofile(f)

        class BoomTok:
            def get_vocab_size(self):
                return 64
            def encode(self, *a, **k):
                raise AssertionError("should not retokenize when cache exists")

        old_root = x10.ROOT
        try:
            x10.ROOT = root
            out = x10.tokens_for_book({"id": "999", "token_source": "cache"}, BoomTok())
        finally:
            x10.ROOT = old_root
        self.assertEqual(out, ids)
        self.assertEqual([int(x) for x in np.load(cache, allow_pickle=False)], ids)

    def test_do_read_skips_already_present_doc_id(self):
        from unittest import mock
        c = DummyCortex(d=32, V=64, max_ctx=8)
        raw = self.tmp / "raw_x10.pt"
        b = OwnBrain(c, memory_path=None, gate_threshold=None)
        b.read_tokens(list(range(1, 13)), provenance={"title": "a"}, block=8, doc_id=0)
        b.save(raw)
        rows_before = len(b.memory)

        class TokCls:
            @staticmethod
            def from_file(path):
                return object()

        books = [{"id": "1", "index": 0, "title": "Book One", "token_source": "cache"}]
        with mock.patch.object(x10, "load_books", return_value=books), \
             mock.patch.object(x10, "OwnCortex", lambda *a, **k: c), \
             mock.patch.object(x10, "Tokenizer", TokCls), \
             mock.patch.object(x10, "RAW", raw), \
             mock.patch.object(x10, "tokens_for_book",
                               side_effect=AssertionError("must not re-read existing doc")):
            x10.do_read(0, 1)
        after = OwnBrain(c, memory_path=raw, gate_threshold=None)
        self.assertEqual(len(after.memory), rows_before)
        self.assertEqual(sorted(torch.unique(after.memory.doc_ids).tolist()), [0])
        self.assertEqual(len(after.docs), 1)

    def test_read_bounds_validation(self):
        with self.assertRaises(ValueError):
            x10.do_read(0, 0)
        with self.assertRaises(ValueError):
            x10.do_read(-1, 2)
        with self.assertRaises(ValueError):
            x10.do_read(5, 1000)


class TestVerifierGateSymmetry(Phase0Base):
    def _brain_with_memory(self, gate_threshold=0.0):
        c = DummyCortex(d=32, V=64, max_ctx=8)
        b = OwnBrain(c, memory_path=None, gate_threshold=gate_threshold)
        k, v, s, d = self._rows(b.memory, 10, doc=0, seed=7)
        b.memory.write(k, v, s, doc_ids=d)
        return c, b

    def test_gate_is_candidate_independent_for_long_prompt(self):
        c, b = self._brain_with_memory()
        prompt = "abcdefghij"  # 10 chars -> encode len 10 > max_ctx=8
        r_short = continuation_logprob(c, prompt, "a", brain=b, alpha=0.2)
        r_long = continuation_logprob(c, prompt, "abcdef", brain=b, alpha=0.2)
        self.assertEqual(r_short["gate"], r_long["gate"])
        self.assertEqual(r_short["alpha_eff"], r_long["alpha_eff"])
        rows, _ = candidate_scores(c, prompt, ["a", "abcdef", "xyz"], brain=b, alpha=0.2)
        self.assertEqual(len({r["gate"] for r in rows}), 1)
        self.assertEqual(len({r["alpha_eff"] for r in rows}), 1)
        self.assertEqual(rows[0]["gate"], prompt_gate(c, prompt, brain=b))

    def test_short_prompt_gate_matches_prompt_hidden_states(self):
        c, b = self._brain_with_memory()
        prompt, cand = "abc", "de"
        pid, cid = c.encode(prompt), c.encode(cand)
        h, _ = c.hidden_logits(pid + cid[:-1])
        legacy_gate = float(b.memory_gate_value(h[:len(pid)]))
        new_gate = prompt_gate(c, prompt, brain=b)
        self.assertAlmostEqual(new_gate, legacy_gate, places=6)
        r = continuation_logprob(c, prompt, cand, brain=b, alpha=0.2)
        self.assertAlmostEqual(r["gate"], legacy_gate, places=4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
