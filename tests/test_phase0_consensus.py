"""Consensus Phase-0 tests: storage safety M1-M12, gate_v2 math, exact semantics, provenance."""
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cortex_v2
from cortex_v2 import OwnBrain, _own_exact_path, _own_manifest_path, _sha256_file
from live import EpisodicMemory, protected_artifact_reason, store_content_sha256
from compress_memory import prune_by_surprise
from gate_v2 import (negative_quantile_threshold, apply_threshold, feature_rows,
                     feature_score, make_gate_artifact, validate_gate_artifact)
from provenance import check_gate_artifact
import verifier


class DummyCortex:
    def __init__(self, d=16, V=64, max_ctx=8, name="dummy"):
        self.d = int(d); self.V = int(V); self.max_ctx = int(max_ctx); self.ctx = self.max_ctx
        self.device = torch.device("cpu")
        self.checkpoint_path = "dummy_ckpt.pt"; self.tok_path = "dummy_tok.json"
        self.name = name; self.lora_loaded = False

    def encode(self, text):
        return [int(b) % self.V for b in str(text).encode("utf-8")]

    def decode(self, ids):
        return " ".join(str(int(i)) for i in ids)

    def hidden_logits(self, ids):
        xs = [int(x) for x in (ids.reshape(-1).tolist() if torch.is_tensor(ids) else ids)]
        T = max(len(xs), 1)
        hs, lgs = [], []
        for t in range(T):
            pref = xs[:t + 1] if xs else [0]
            seed = (sum((i + 1) * x for i, x in enumerate(pref)) + 17) % (2 ** 31 - 1)
            g = torch.Generator().manual_seed(seed)
            hs.append(torch.randn(1, self.d, generator=g))
            lgs.append(torch.randn(1, self.V, generator=g))
        return torch.cat(hs, 0).float(), torch.cat(lgs, 0).float()


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="bb_consensus_"))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    @staticmethod
    def _mem(dim=16, cap=None, sdr_k=4, key_mode="sdr"):
        return EpisodicMemory(dim, "cpu", max_items=cap, key_mode=key_mode, sdr_k=sdr_k)

    @staticmethod
    def _fill(mem, n, doc=0, seed=0, vals=None):
        g = torch.Generator().manual_seed(seed)
        keys = torch.randn(n, mem.dim, generator=g)
        if vals is None:
            vals = torch.randint(0, 64, (n,), generator=g)
        surp = torch.rand(n, generator=g)
        dids = torch.full((n,), int(doc), dtype=torch.long)
        mem.write(keys, vals, surp, doc_ids=dids)
        return keys, vals, surp, dids


class TestStorageSafety(Base):
    def test_empty_sdr_primary_and_exact_roundtrip(self):
        # direct memory
        m = self._mem(dim=16, cap=None, sdr_k=4)
        p0 = self.tmp / "empty_mem.pt"
        m.save(p0)
        r = EpisodicMemory.load(p0, "cpu")
        self.assertEqual(len(r), 0)
        self.assertEqual(r.dim, 16)
        self.assertEqual(r.key_mode, "sdr")
        # brain empty primary + empty exact
        c = DummyCortex(d=16)
        b = OwnBrain(c, memory_path=None, gate_threshold=None, sdr_k=4)
        b.exact_memory = EpisodicMemory(16, c.device, max_items=None, key_mode="sdr", sdr_k=4)
        p = self.tmp / "empty_brain.pt"
        b.save(p)
        self.assertTrue(p.exists() and _own_exact_path(p).exists() and _own_manifest_path(p).exists())
        b2 = OwnBrain(c, memory_path=p, gate_threshold=None, sdr_k=4)
        self.assertEqual(len(b2.memory), 0)
        self.assertIsNotNone(b2.exact_memory)
        self.assertEqual(len(b2.exact_memory), 0)
        self.assertEqual(b2.channel_status["exact"], "empty:0")
        self.assertEqual(b2.channel_status["manifest"], "ok")
        self.assertEqual(b2.load_warnings, [])

    def test_capacity_precedence_and_exact_keeps_own_cap(self):
        c = DummyCortex(d=16)
        b = OwnBrain(c, memory_path=None, gate_threshold=None, max_items=1000)
        self._fill(b.memory, 5, doc=0)
        b.exact_memory = EpisodicMemory(16, c.device, max_items=5, key_mode="sdr", sdr_k=4)
        self._fill(b.exact_memory, 2, doc=0)
        p = self.tmp / "caps.pt"
        b.save(p)
        # default load keeps saved caps, ignores requested cap
        b2 = OwnBrain(c, memory_path=p, gate_threshold=None, max_items=10, sdr_k=4)
        self.assertEqual(b2.memory.max_items, 1000)
        self.assertEqual(b2.exact_memory.max_items, 5)
        # set_cap overrides only the primary; exact keeps its saved cap
        b3 = OwnBrain(c, memory_path=p, gate_threshold=None, max_items=500, set_cap=True, sdr_k=4)
        self.assertEqual(b3.memory.max_items, 500)
        self.assertEqual(b3.exact_memory.max_items, 5)
        # manifest persists effective cap + origin
        man = json.loads(_own_manifest_path(p).read_text(encoding="utf-8"))
        self.assertEqual(man["max_items"], 1000)
        self.assertEqual(man["max_items_origin"], "created")
        p2 = self.tmp / "caps_reload.pt"
        b2.save(p2)
        man2 = json.loads(_own_manifest_path(p2).read_text(encoding="utf-8"))
        self.assertEqual(man2["max_items"], 1000)
        self.assertEqual(man2["max_items_origin"], "saved")

    def test_loud_load_errors_and_no_clobber(self):
        c = DummyCortex(d=16)
        # missing explicit path
        with self.assertRaises(FileNotFoundError):
            OwnBrain(c, memory_path=self.tmp / "missing.pt", gate_threshold=None)
        # allow_missing marks failure and save refuses
        bm = OwnBrain(c, memory_path=self.tmp / "missing.pt", gate_threshold=None, allow_missing=True)
        self.assertEqual(bm.channel_status["gist"], "failed:missing")
        with self.assertRaises(RuntimeError):
            bm.save(self.tmp / "should_not_exist.pt")
        # dim mismatch raises and source unchanged
        m16 = self._mem(dim=16, cap=None, sdr_k=4); self._fill(m16, 4, doc=0)
        p16 = self.tmp / "dim16.pt"; m16.save(p16); h = _sha256_file(p16)
        c32 = DummyCortex(d=32)
        with self.assertRaises(ValueError):
            OwnBrain(c32, memory_path=p16, gate_threshold=None)
        self.assertEqual(_sha256_file(p16), h)
        # corrupt file error names path
        bad = self.tmp / "corrupt.pt"; bad.write_bytes(b"not a torch file")
        with self.assertRaises(RuntimeError) as cm:
            OwnBrain(c, memory_path=bad, gate_threshold=None)
        self.assertIn("corrupt.pt", str(cm.exception))

    def test_manifest_first_strict_rejects_before_torch_load(self):
        c = DummyCortex(d=16)
        b = OwnBrain(c, memory_path=None, gate_threshold=None)
        b.read_tokens(list(range(1, 12)), block=8, doc_id=0)
        p = self.tmp / "strict.pt"; b.save(p)
        mp = _own_manifest_path(p)
        man = json.loads(mp.read_text(encoding="utf-8"))
        man["channels"]["primary"]["sha256"] = "0" * 64
        mp.write_text(json.dumps(man), encoding="utf-8")
        with mock.patch("cortex_v2.torch.load", side_effect=AssertionError("must not load")):
            with self.assertRaises(RuntimeError):
                OwnBrain(c, memory_path=p, gate_threshold=None, strict_manifest=True)

    def test_generation_mismatch_equal_content_drops_exact(self):
        c = DummyCortex(d=16)
        b = OwnBrain(c, memory_path=None, gate_threshold=None)
        b.exact_memory = EpisodicMemory(16, c.device, max_items=None, key_mode="sdr", sdr_k=4)
        b.read_tokens(list(range(1, 12)), block=8, doc_id=0)
        p1 = self.tmp / "gen1.pt"; p2 = self.tmp / "gen2.pt"
        b.save(p1)
        b.save(p2)  # same content, fresh generation token
        m1 = json.loads(_own_manifest_path(p1).read_text(encoding="utf-8"))
        m2 = json.loads(_own_manifest_path(p2).read_text(encoding="utf-8"))
        self.assertNotEqual(m1["generation"], m2["generation"])
        # simulate crash: gen2 primary + gen1 exact/manifest, with manifest sha updated to hide sha mismatch
        shutil.copy2(p2, p1)
        m1["channels"]["primary"]["sha256"] = _sha256_file(p1)
        m1["channels"]["primary"]["content_sha256"] = m2["channels"]["primary"]["content_sha256"]
        _own_manifest_path(p1).write_text(json.dumps(m1), encoding="utf-8")
        b2 = OwnBrain(c, memory_path=p1, gate_threshold=None, sdr_k=4)
        self.assertEqual(b2.channel_status["manifest"], "stale")
        self.assertIsNone(b2.exact_memory)
        self.assertFalse(b2.manifest_trusted)

    def test_nonjson_docs_coerced_and_exact_temp_failure_is_atomic(self):
        c = DummyCortex(d=16)
        b = OwnBrain(c, memory_path=None, gate_threshold=None)
        b.exact_memory = EpisodicMemory(16, c.device, max_items=None, key_mode="sdr", sdr_k=4)
        b.read_tokens(list(range(1, 12)), block=8, doc_id=0)
        b.docs["0"]["path_value"] = Path("some/path.txt")
        p = self.tmp / "coerce.pt"; b.save(p)
        man = json.loads(_own_manifest_path(p).read_text(encoding="utf-8"))
        self.assertEqual(man["channels"]["primary"]["rows"], len(b.memory))
        payload = torch.load(p, map_location="cpu", weights_only=False)
        self.assertEqual(payload["meta"]["docs"]["0"]["path_value"], str(Path("some/path.txt")))
        self.assertFalse(any(".tmp." in x.name for x in self.tmp.iterdir()))
        # failure writing exact temp must leave old target + manifest unchanged
        h_p, h_m = _sha256_file(p), _sha256_file(_own_manifest_path(p))
        b.read_tokens(list(range(13, 22)), block=8, doc_id=1)

        def boom(*a, **k):
            raise OSError("injected exact temp failure")
        b.exact_memory.save = boom
        with self.assertRaises(OSError):
            b.save(p)
        self.assertEqual(_sha256_file(p), h_p)
        self.assertEqual(_sha256_file(_own_manifest_path(p)), h_m)
        self.assertFalse(any(".tmp." in x.name for x in self.tmp.iterdir()))

    def test_exact_docs_mismatch_reported(self):
        c = DummyCortex(d=16)
        b = OwnBrain(c, memory_path=None, gate_threshold=None)
        b.exact_memory = EpisodicMemory(16, c.device, max_items=None, key_mode="sdr", sdr_k=4)
        b.read_tokens(list(range(1, 12)), block=8, doc_id=0)
        self._fill(b.exact_memory, 4, doc=9, seed=3)
        p = self.tmp / "mismatch.pt"
        b.save(p)
        man = json.loads(_own_manifest_path(p).read_text(encoding="utf-8"))
        self.assertIn(9, man.get("channel_docs_mismatch", {}).get("exact", []))
        b2 = OwnBrain(c, memory_path=p, gate_threshold=None, sdr_k=4)
        self.assertTrue(any("channel_docs_mismatch" in w or "absent from" in w for w in b2.load_warnings))

    def test_sdr_k_authority_and_dense_migration_refusal(self):
        m = self._mem(dim=16, cap=None, sdr_k=4)
        keys, vals, _, _ = self._fill(m, 3, doc=0)
        p = self.tmp / "k4.pt"; m.save(p)
        r = EpisodicMemory.load(p, "cpu", sdr_k=64, key_mode="dense")
        self.assertEqual(r.sdr_k, 4)
        self.assertEqual(r.ignored_requested_sdr_k, 64)
        self.assertTrue(any("sdr_k=64 ignored" in w for w in r.load_warnings))
        q = keys[:1]
        mp, ex = r.query_probs(q, V=64, k=2, temp=0.08, exact_thresh=0.9)
        self.assertAlmostEqual(float(r._sim_chunk(r._prep_query(q), r.keys).max()), 1.0, places=5)
        self.assertTrue(bool(ex[0]))
        # dense -> sdr migration cannot overwrite source in place
        dm = EpisodicMemory(16, "cpu", max_items=None, key_mode="dense")
        self._fill(dm, 3, doc=0)
        pd = self.tmp / "dense.pt"; dm.save(pd); h = _sha256_file(pd)
        mig = EpisodicMemory.load(pd, "cpu", key_mode="sdr", sdr_k=4)
        with self.assertRaises(ValueError):
            mig.save(pd)
        self.assertEqual(_sha256_file(pd), h)

    def test_load_validation_vocab_rows_and_keys_shape_repair(self):
        c = DummyCortex(d=16, V=64)
        m = self._mem(dim=16, cap=None, sdr_k=4)
        self._fill(m, 4, doc=0, vals=torch.tensor([1, 200, 3, 4]))
        p = self.tmp / "bad_vocab.pt"; m.save(p)
        with self.assertRaises(ValueError):
            OwnBrain(c, memory_path=p, gate_threshold=None)
        # row mismatch
        good = self._mem(dim=16, cap=None, sdr_k=4); self._fill(good, 4, doc=0)
        pg = self.tmp / "good.pt"; good.save(pg)
        ck = torch.load(pg, map_location="cpu", weights_only=False)
        ck["vals"] = ck["vals"][:2]
        pbad = self.tmp / "rows.pt"; torch.save(ck, pbad)
        with self.assertRaises(ValueError):
            EpisodicMemory.load(pbad, "cpu")
        # stale keys_shape is repaired + noted, not fatal
        ck = torch.load(pg, map_location="cpu", weights_only=False)
        ck["keys_shape"] = [999, 16]
        pks = self.tmp / "ks.pt"; torch.save(ck, pks)
        r = EpisodicMemory.load(pks, "cpu")
        self.assertTrue(any("keys_shape repaired" in w for w in r.load_warnings))

    def test_protected_path_guard_and_alias_rules(self):
        c = DummyCortex(d=16)
        b = OwnBrain(c, memory_path=None, gate_threshold=None)
        b.read_tokens(list(range(1, 12)), block=8, doc_id=0)
        protected = ROOT / "cortex_v2" / "episodic_memory_16k_consensus_probe.pt"
        self.assertTrue(protected_artifact_reason(protected))
        if protected.exists():
            self.skipTest("probe target unexpectedly exists")
        with self.assertRaises(ValueError):
            b.save(protected)
        self.assertFalse(protected.exists())
        self.assertFalse(Path(str(protected) + ".exact.pt").exists())
        # sidecar primary name refused
        with self.assertRaises(ValueError):
            b.save(self.tmp / "x.exact.pt")
        # session path is not protected
        self.assertIsNone(protected_artifact_reason(ROOT / "cortex_v2" / "user_memory" / "u.pt"))

    def test_v4_payload_version_and_old_loader_failure_documented(self):
        m = self._mem(dim=16, cap=None, sdr_k=4); self._fill(m, 2, doc=0)
        p = self.tmp / "v4.pt"; m.save(p)
        ck = torch.load(p, map_location="cpu", weights_only=False)
        self.assertEqual(ck["version"], 4)
        self.assertIsNone(ck["max_items"])
        # documented pre-v4 failure mode: int(None) TypeError
        with self.assertRaises(TypeError):
            int(ck["max_items"])
        # v3 payload still loads via current reader
        ck["version"] = 3
        p3 = self.tmp / "v3.pt"; torch.save(ck, p3)
        r = EpisodicMemory.load(p3, "cpu")
        self.assertEqual(len(r), 2)

    def test_do_read_repairs_orphan_rows_and_finalize_checks_rows(self):
        from unittest import mock
        import scale_memory_x10 as x10
        c = DummyCortex(d=16, V=64, max_ctx=8)
        raw = self.tmp / "raw_orphan.pt"
        b = OwnBrain(c, memory_path=None, gate_threshold=None, sdr_k=4)
        b.read_tokens(list(range(1, 13)), block=8, doc_id=0)  # 11 rows
        b.docs.clear()  # simulate orphan rows (rows present, docs lost)
        b.save(raw)
        self.assertGreater(len(OwnBrain(c, memory_path=raw, gate_threshold=None, sdr_k=4).load_warnings), 0)

        class TokCls:
            @staticmethod
            def from_file(path):
                return object()

        books = [{"id": "1", "index": 0, "title": "Book One", "token_source": "cache"}]
        with mock.patch.object(x10, "load_books", return_value=books), \
             mock.patch.object(x10, "OwnCortex", lambda *a, **k: c), \
             mock.patch.object(x10, "Tokenizer", TokCls), \
             mock.patch.object(x10, "RAW", raw), \
             mock.patch.object(x10, "tokens_for_book", return_value=[(i % 60) + 1 for i in range(120)]):
            x10.do_read(0, 1)
        after = OwnBrain(c, memory_path=raw, gate_threshold=None, sdr_k=4)
        self.assertGreater(len(after.memory), 100)
        self.assertIn("0", after.docs)
        # finalize must reject a raw store whose docs.n_tokens disagrees with rows
        b2 = OwnBrain(c, memory_path=raw, gate_threshold=None, sdr_k=4)
        b2.docs["0"]["n_tokens"] = 999
        b2.save(raw)
        with mock.patch.object(x10, "load_books", return_value=books), \
             mock.patch.object(x10, "OwnCortex", lambda *a, **k: c), \
             mock.patch.object(x10, "RAW", raw):
            with self.assertRaises(RuntimeError) as cm:
                x10.do_finalize()
        self.assertIn("row mismatch", str(cm.exception))

    def test_docs_text_provenance_and_prune_accounting(self):
        c = DummyCortex(d=16)
        b = OwnBrain(c, memory_path=None, gate_threshold=None)
        b.read_text("The quick brown fox jumps over the lazy dog. " * 4, max_tokens=30,
                    provenance={"title": "fox", "source": "test"})
        p = self.tmp / "docsprov.pt"; b.save(p)
        payload = torch.load(p, map_location="cpu", weights_only=False)
        d0 = payload["meta"]["docs"]["0"]
        self.assertIn("text_sha256", d0); self.assertIn("n_chars", d0); self.assertIn("text_source", d0)
        self.assertEqual(d0["n_chars"], len(d0["text"]))
        # prune exact budget on uniform surprises and accounting
        m = EpisodicMemory(8, "cpu", max_items=None, key_mode="dense")
        g = torch.Generator().manual_seed(1)
        keys = torch.randn(100, 8, generator=g); vals = torch.randint(0, 64, (100,), generator=g)
        dids = torch.tensor([0] * 30 + [1] * 70)
        m.write(keys, vals, torch.full((100,), 0.5), doc_ids=dids)
        pr = prune_by_surprise(m, 0.5, max_items=50)
        self.assertIsNone(pr.max_items)  # unbounded source is inherited (not lowered)
        self.assertEqual(len(pr), 15 + 35)
        m.max_items = 80
        pr = prune_by_surprise(m, 0.5, max_items=50)
        self.assertEqual(pr.max_items, 80)
        self.assertEqual(pr.meta["pruning"]["per_doc"]["0"]["rows_after"], 15)
        self.assertEqual(pr.meta["pruning"]["per_doc"]["1"]["rows_after"], 35)
        self.assertEqual(pr.meta["pruning"]["rows_before"], 100)


class TestGateExact(Base):
    def test_negative_quantile_matrix(self):
        neg = [0.9, 0.8, 0.8, 0.5, 0.1, 0.0]
        for b in (0.0, 0.01, 0.10, 0.15, 0.25, 0.40, 1.0):
            q = negative_quantile_threshold(neg, b)
            self.assertLessEqual(q["achieved_val_use_calib"], b + 1e-12, b)
            self.assertEqual(q["comparison"], ">=")
            if b == 1.0:
                self.assertEqual(q["threshold"], min(neg))
                self.assertEqual(q["achieved_val_use_calib"], 1.0)
            if b == 0.0:
                self.assertGreater(q["threshold"], max(neg))
                self.assertEqual(q["achieved_val_use_calib"], 0.0)
        all_eq = [0.0625] * 600
        q = negative_quantile_threshold(all_eq, 0.25)
        self.assertTrue(q["degenerate"])
        self.assertEqual(q["achieved_val_use_calib"], 0.0)
        self.assertEqual(q["tie_count_at_threshold"], 600)
        for bad in (-0.1, 1.1, float("nan")):
            with self.assertRaises(ValueError):
                negative_quantile_threshold(neg, bad)
        grid = [i / 384.0 for i in range(100, 201)]
        q = negative_quantile_threshold(grid, 0.25)
        self.assertEqual(q["achieved_count"], q["m"])
        self.assertNotEqual(q["threshold"], round(q["threshold"], 4))

    def test_feature_golden_vectors(self):
        # N=2 -> margin38 = s1-s2; N=3 -> s1-s3; m28 -> s1-mean(s2,s3)
        s2 = np.array([[0.9, 0.3]])
        self.assertAlmostEqual(feature_rows(s2, "margin38")[0], 0.6)
        self.assertAlmostEqual(feature_rows(s2, "m28")[0], 0.6)
        s3 = np.array([[0.9, 0.5, 0.3]])
        self.assertAlmostEqual(feature_rows(s3, "margin38")[0], 0.6)
        self.assertAlmostEqual(feature_rows(s3, "m28")[0], 0.5)
        s8 = np.array([[0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2]])
        self.assertAlmostEqual(feature_rows(s8, "margin38")[0], 0.9 - np.mean([0.7, 0.6, 0.5, 0.4, 0.3, 0.2]))
        self.assertAlmostEqual(feature_rows(s8, "m28")[0], 0.9 - np.mean([0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2]))
        self.assertEqual(float(feature_rows(np.array([[0.5]]), "margin38")[0]), 0.0)
        self.assertEqual(float(feature_rows(np.array([[0.5, 0.5, 0.5]]), "zmean")[0]), 0.0)
        self.assertAlmostEqual(feature_rows(np.array([[0.9, 0.1, 0.2]]), "zmean")[0],
                               (0.9 - 0.15) / np.sqrt(0.0025))
        self.assertAlmostEqual(feature_score(np.vstack([s8, s8]), "margin38"), feature_rows(s8, "margin38")[0])

    def test_gate_use_truth_table(self):
        c = DummyCortex(d=16)
        b = OwnBrain(c, memory_path=None, gate_threshold=0.5)
        h, _ = c.hidden_logits(list(range(1, 12)))
        self.assertEqual(b.gate_use(h), (False, 0.0))          # empty store even threshold set
        self.assertEqual(b.gate_use(h, threshold=None), (False, 0.0))
        self._fill(b.memory, 5, doc=0)
        self.assertEqual(b.gate_use(h, threshold=None), (True, b.gate_use(h, threshold=None)[1]))
        self.assertEqual(b.gate_use(score=0.6), (True, 0.6))
        self.assertEqual(b.gate_use(score=0.4), (False, 0.4))
        ok, sc = b.gate_use(score=float("nan"))
        self.assertEqual((ok, sc), (False, 0.0))
        self.assertIsNotNone(b.last_gate_error)
        ok, sc = b.gate_use(score=0.7, threshold=float("nan"))
        self.assertEqual((ok, sc), (False, 0.0))
        self.assertEqual(b.gate_use(h=None, score=None), (False, 0.0))
        a, g = b.effective_alpha(h, alpha=0.2)
        self.assertIn(a, (0.0, 0.2))
        # default feature is margin38
        self.assertEqual(b.gate_feature, "margin38")

    def test_exact_thresh_semantics_and_tie_scan(self):
        self.assertIsNone(EpisodicMemory.resolve_exact_thresh(None))
        self.assertIsNone(EpisodicMemory.resolve_exact_thresh(2.0))
        self.assertEqual(EpisodicMemory.resolve_exact_thresh(0.97), 0.97)
        self.assertEqual(EpisodicMemory.resolve_exact_thresh(1.0), 1.0)
        for bad in (0.0, -1.0, float("nan"), float("inf"), 1.2):
            with self.assertRaises(ValueError):
                EpisodicMemory.resolve_exact_thresh(bad)
        # same key, conflicting targets -> exact False + ambiguous
        m = EpisodicMemory(16, "cpu", max_items=None, key_mode="sdr", sdr_k=4)
        key = torch.zeros(1, 16); key[0, :4] = 1.0
        m.write(torch.cat([key, key], 0), torch.tensor([3, 7]), torch.zeros(2),
                doc_ids=torch.zeros(2, dtype=torch.long))
        mp, ex, stats = m.query_probs(key, 64, k=2, temp=0.08, exact_thresh=0.9, return_maxsim=True)
        self.assertFalse(bool(ex[0]))
        self.assertTrue(bool(stats["exact_ambiguous"][0]))
        # same key, agreeing targets -> exact one-hot
        m2 = EpisodicMemory(16, "cpu", max_items=None, key_mode="sdr", sdr_k=4)
        m2.write(torch.cat([key, key], 0), torch.tensor([3, 3]), torch.zeros(2),
                 doc_ids=torch.zeros(2, dtype=torch.long))
        mp, ex = m2.query_probs(key, 64, k=2, temp=0.08, exact_thresh=0.9)
        self.assertTrue(bool(ex[0]))
        self.assertEqual(float(mp[0, 3]), 1.0)
        # None disables exact
        mp, ex = m2.query_probs(key, 64, k=2, temp=0.08, exact_thresh=None)
        self.assertFalse(bool(ex[0]))

    def test_store_content_digest_and_gate_artifact_loader(self):
        m = self._mem(dim=16, cap=None, sdr_k=4)
        g = torch.Generator().manual_seed(2)
        keys = torch.randn(5, 16, generator=g)
        vals = torch.randint(0, 64, (5,), generator=g)
        m.write(keys, vals, torch.zeros(5), doc_ids=torch.tensor([0, 0, 1, 1, 2]))
        h0 = store_content_sha256(m)
        p = self.tmp / "digest.pt"; m.save(p)
        r = EpisodicMemory.load(p, "cpu")
        self.assertEqual(store_content_sha256(r), h0)
        # permutation changes digest; replacement at constant N changes digest
        r.doc_ids = r.doc_ids.flip(0).clone()
        self.assertNotEqual(store_content_sha256(r), h0)
        art = make_gate_artifact(feature="margin38", threshold=0.075, comparison=">=",
                                 budget=0.25, n_calib=300, n_holdout=300, m=75,
                                 achieved_val_use_calib=0.25, achieved_val_use_holdout=0.24,
                                 tie_count_at_threshold=1, tpr_at_budget=0.65,
                                 store_content_sha256=h0, key_mode="sdr", sdr_k=4,
                                 dim=16, vocab=64, n_rows=len(m), n_docs=1)
        v = validate_gate_artifact(art, store_content_sha256=h0, key_mode="sdr", sdr_k=4, dim=16)
        self.assertTrue(v["valid"])
        bad = dict(art); bad["threshold"] = None
        with self.assertRaises(ValueError):
            validate_gate_artifact(bad, strict=True)
        stale = validate_gate_artifact(art, store_content_sha256="0" * 64, strict=False)
        self.assertEqual(stale["gate_status"], "stale")
        gp = self.tmp / "gate.json"; gp.write_text(json.dumps(art), encoding="utf-8")
        self.assertTrue(check_gate_artifact(gp, p, mem=m)["ok"])
        art2 = dict(art); art2["store_content_sha256"] = "1" * 64
        gp.write_text(json.dumps(art2), encoding="utf-8")
        self.assertTrue(check_gate_artifact(gp, p, mem=m)["stale"])

    def test_split_config_disjointness(self):
        cfg = json.loads((ROOT / "configs/x10_eval_splits.json").read_text(encoding="utf-8"))
        store_books = set(cfg["store_groups"]["stream_clean"]) | set(cfg["store_groups"]["lora_trained"]) | set(cfg["store_groups"]["train_books"])
        self.assertEqual(len(store_books), 40)
        self.assertFalse(store_books & set(cfg["unseen_eval_books"]))
        self.assertFalse(store_books & set(cfg["gate_cal_neg_books"]))
        self.assertEqual(len(cfg["unseen_eval_books"]), 9)
        self.assertEqual(len(cfg["gate_cal_neg_books"]), 4)
        self.assertEqual(cfg["calibration"]["neg_total"], 600)

    def test_verifier_prompt_prefix_symmetry(self):
        c = DummyCortex(d=16, max_ctx=8)
        b = OwnBrain(c, memory_path=None, gate_threshold=0.0)
        self._fill(b.memory, 6, doc=0)
        prompt = "abcdefghij"
        rows, _ = verifier.candidate_scores(c, prompt, ["a", "abcdef", "xyz"], brain=b, alpha=0.2)
        self.assertEqual(len({r["prompt_len"] for r in rows}), 1)
        self.assertEqual(len({r["gate"] for r in rows}), 1)
        self.assertEqual(len({r["alpha_eff"] for r in rows}), 1)


class TestBuild3(Base):
    def test_legacy_root_user_stores_not_protected(self):
        self.assertIsNone(protected_artifact_reason("episodic_memory.pt"))
        self.assertIsNone(protected_artifact_reason("episodic_memory_gpt2.pt"))
        self.assertEqual(protected_artifact_reason("cortex_v2/episodic_memory_16k_compressed.pt"),
                         "benchmark episodic store")
        # actual write to a repo-root legacy-style name is allowed (temp name; cleaned)
        c = DummyCortex(d=16, V=64)
        m = self._mem(dim=16, cap=None, sdr_k=4)
        self._fill(m, 4)
        p = ROOT / "episodic_memory_build3_probe.pt"
        try:
            m.save(p)
            self.assertTrue(p.exists())
        finally:
            try:
                p.unlink()
            except FileNotFoundError:
                pass

    def test_ownbrain_refuses_dense_same_path_overwrite(self):
        c = DummyCortex(d=16, V=64)
        dense = self.tmp / "dense.pt"
        m = EpisodicMemory(16, "cpu", max_items=None, key_mode="dense", sdr_k=4)
        self._fill(m, 6)
        m.save(dense)
        before = dense.read_bytes()
        b = OwnBrain(c, memory_path=dense, key_mode="sdr", gate_threshold=None)
        self.assertEqual(b.memory.key_mode, "sdr")
        self.assertTrue(getattr(b.memory, "_migrated_from_dense", False))
        with self.assertRaises(ValueError) as cm:
            b.save(dense)
        self.assertIn("dense source", str(cm.exception))
        self.assertEqual(dense.read_bytes(), before)
        b.save(self.tmp / "migrated.pt")
        self.assertTrue((self.tmp / "migrated.pt").exists())

    def test_exact_overlap_min_uses_effective_sdr_k(self):
        c = DummyCortex(d=16, V=64)
        p = self.tmp / "k4.pt"
        m = EpisodicMemory(16, "cpu", max_items=None, key_mode="sdr", sdr_k=4)
        self._fill(m, 4)
        b0 = OwnBrain(c, memory_path=None, sdr_k=4, gate_threshold=None)
        b0.memory = m
        b0.save(p)
        b = OwnBrain(c, memory_path=p, sdr_k=8, gate_threshold=None)
        self.assertEqual(b.sdr_k, 4)
        self.assertEqual(b.exact_overlap_min, int(np.ceil(0.97 * 4)))
        man = json.loads(_own_manifest_path(p).read_text(encoding="utf-8"))
        self.assertEqual(man["exact_overlap_min"], int(np.ceil(0.97 * 4)))
        # default request must not emit an "ignored sdr_k" warning
        b2 = OwnBrain(c, memory_path=p, gate_threshold=None)
        self.assertFalse(any("ignored" in w and "sdr_k" in w for w in b2.load_warnings))

    def test_prototype_store_loads_without_vals_attribute(self):
        from prototype_memory import PrototypeMemory
        c = DummyCortex(d=16, V=64)
        pr = PrototypeMemory(16, "cpu", sdr_k=4)
        pr.keys = torch.zeros(2, 16)
        pr.top_vals = torch.zeros(2, 4, dtype=torch.long)
        pr.top_probs = torch.ones(2, 4) / 4.0
        pr.doc_ids = torch.zeros(2, dtype=torch.long)
        pr.surprises = torch.zeros(2)
        pr.counts = torch.ones(2)
        p = self.tmp / "proto.pt"
        pr.save(p)
        b = OwnBrain(c, memory_path=p, gate_threshold=None)
        self.assertEqual(type(b.memory).__name__, "PrototypeMemory")
        self.assertIn("loaded:2", b.channel_status["gist"])

    def test_gate_v2_budget0_not_degenerate_and_skeleton_rejected(self):
        q = negative_quantile_threshold([0.1, 0.2, 0.3], 0.0)
        self.assertFalse(q["degenerate"])
        self.assertEqual(q["threshold"], np.nextafter(np.float64(0.3), np.inf).item())
        # skeleton with only basic fields is rejected by strict validator
        sk = {"schema": "gate_v2", "feature": "margin38", "threshold": 0.1,
              "comparison": ">=", "window_positions": 64,
              "window_policy": "freeze_prompt_last_min64",
              "store_content_sha256": "0" * 64, "key_mode": "sdr", "sdr_k": 4, "dim": 16}
        with self.assertRaises(ValueError):
            validate_gate_artifact(sk, strict=True)
        art = make_gate_artifact(
            feature="margin38", threshold=0.1, comparison=">=", budget=0.25,
            n_calib=300, n_holdout=300, m=75, achieved_val_use_calib=0.25,
            achieved_val_use_holdout=0.25, tie_count_at_threshold=1, tpr_at_budget=0.7,
            store_content_sha256="0" * 64, key_mode="sdr", sdr_k=4, dim=16,
            vocab=64, n_rows=4, n_docs=1,
            fpr_by_len_bin={"<8": {"n": 10, "rate": 0.2}},
            tpr_by_len_bin={"<8": {"n": 10, "rate": 0.7}},
            thresholds_by_len={"<8": {"threshold": 0.1, "n": 10, "m": 2}})
        self.assertTrue(validate_gate_artifact(art, strict=True)["valid"])
        bad = dict(art); bad["tpr_by_len_bin"] = {"1023": {"n": 10, "rate": 0.7}}
        with self.assertRaises(ValueError):
            validate_gate_artifact(bad, strict=True)

    def test_exact_horizon_row_formula(self):
        self.assertEqual(OwnBrain._row_count_for(None, 600, 256), 599)
        self.assertEqual(OwnBrain._row_count_for(None, 256, 256), 255)
        self.assertEqual(OwnBrain._row_count_for(None, 255, 256), 254)
        self.assertEqual(OwnBrain._row_count_for(None, 257, 256), 256)
        self.assertEqual(OwnBrain._row_count_for(None, 32, 256), 31)

    def test_propose_verify_uses_shared_prompt_ids(self):
        c = DummyCortex(d=16, V=64, max_ctx=8)
        b = OwnBrain(c, memory_path=None, gate_threshold=0.0)
        self._fill(b.memory, 6, doc=0)
        seen = []
        orig = verifier.continuation_logprob
        def spy(*a, **kw):
            seen.append(kw.get("prompt_ids"))
            return orig(*a, **kw)
        b.generate_text = lambda prompt, tokens=4, **kw: ["abc" if len(seen) < 2 else "abcdef"][0]
        with mock.patch.object(verifier, "continuation_logprob", side_effect=spy):
            verifier.propose_verify(b, "hello", n_samples=2, max_new_tokens=4)
        self.assertEqual(len(seen), 2)
        self.assertEqual(seen[0], seen[1])
        self.assertIsNotNone(seen[0])

    def test_do_read_repairs_stale_manifest_and_saves(self):
        import scale_memory_x10 as x10
        c = DummyCortex(d=16, V=64, max_ctx=8)
        raw = self.tmp / "raw_stale.pt"
        b = OwnBrain(c, memory_path=None, gate_threshold=None, sdr_k=4)
        b.read_tokens([(i % 60) + 1 for i in range(120)], block=8, doc_id=0)
        b.save(raw)
        mp = _own_manifest_path(raw)
        man = json.loads(mp.read_text(encoding="utf-8"))
        man["channels"]["primary"]["sha256"] = "0" * 64
        mp.write_text(json.dumps(man), encoding="utf-8")
        self.assertFalse(OwnBrain(c, memory_path=raw, gate_threshold=None).manifest_trusted)
        class TokCls:
            @staticmethod
            def from_file(path):
                return object()
        books = [{"id": "1", "index": 0, "title": "Book One", "token_source": "cache"}]
        with mock.patch.object(x10, "load_books", return_value=books), \
             mock.patch.object(x10, "OwnCortex", lambda *a, **k: c), \
             mock.patch.object(x10, "Tokenizer", TokCls), \
             mock.patch.object(x10, "RAW", raw), \
             mock.patch.object(x10, "tokens_for_book", return_value=[(i % 60) + 1 for i in range(120)]):
            x10.do_read(0, 1)
        after = OwnBrain(c, memory_path=raw, gate_threshold=None)
        self.assertTrue(after.manifest_trusted)
        self.assertEqual(after.channel_status["manifest"], "ok")
        self.assertGreater(len(after.memory), 100)

    def test_gate_thresholds_by_len_dispatch(self):
        c = DummyCortex(d=16, V=64)
        b = OwnBrain(c, memory_path=None, gate_threshold=0.9,
                     gate_thresholds_by_len={"<8": {"threshold": 0.1}, "64+": {"threshold": 0.8}})
        self._fill(b.memory, 6, doc=0)
        self.assertTrue(b.gate_use(score=0.2, prompt_len=4)[0])
        self.assertFalse(b.gate_use(score=0.2, prompt_len=64)[0])
        self.assertEqual(b._threshold_for_len(4), 0.1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
