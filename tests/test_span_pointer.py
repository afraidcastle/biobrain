"""Tests for token-level span pointer."""
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from span_pointer import (
    SPAN_FEATURE_DIM,
    SPAN_FEATURE_NAMES,
    SpanPointer,
    extract_span_features,
    find_answer_span,
    load_span_pointer,
    predict_span,
    rule_aligned_span,
    save_span_pointer,
    train_span_pointer,
)
from span_pointer_eval import build_span_tasks, make_span_task
import random


class TestSpanFeatures(unittest.TestCase):
    def test_feature_shapes(self):
        toks, feats = extract_span_features(
            "Clara's hat is kept in the",
            "For Clara, the hat is kept in the wall. "
            "For Clara, the hat was seen near the box.")
        self.assertGreater(len(toks), 5)
        self.assertEqual(len(toks), len(feats))
        for f in feats:
            self.assertEqual(len(f), SPAN_FEATURE_DIM)
            self.assertEqual(len(f), len(SPAN_FEATURE_NAMES))

    def test_answer_span_single_and_phrase(self):
        note = "The clock opens the gold box."
        toks, _ = extract_span_features("Frank's clock opens the", note)
        span = find_answer_span(toks, "gold box")
        self.assertIsNotNone(span)
        s, e = span
        self.assertEqual([t["raw"] for t in toks[s:e + 1]], ["gold", "box"])
        nums = ["17"]
        note2 = "For Mira, the key costs 17 coins."
        toks2, _ = extract_span_features("Mira's key costs", note2)
        span2 = find_answer_span(toks2, "17")
        self.assertIsNotNone(span2)
        self.assertEqual(toks2[span2[0]]["raw"], "17")

    def test_rule_span_1_and_2(self):
        note = "Clara keeps the map. The map opens the village."
        p1 = rule_aligned_span("Clara's map opens the", note, max_span=1)
        self.assertEqual(p1["text"], "village")
        note2 = "The clock opens the gold box."
        p2 = rule_aligned_span("Frank's clock opens the", note2, max_span=2)
        self.assertEqual(p2["text"].lower(), "gold box")


class TestSpanHead(unittest.TestCase):
    def test_forward_and_params(self):
        head = SpanPointer(SPAN_FEATURE_DIM, hidden=16)
        x = torch.randn(5, SPAN_FEATURE_DIM)
        s, e = head(x)
        self.assertEqual(tuple(s.shape), (5,))
        self.assertEqual(tuple(e.shape), (5,))
        self.assertLess(sum(p.numel() for p in head.parameters()), 2000)

    def test_train_save_load_predict(self):
        tasks = []
        for i in range(12):
            note = (f"For Name{i}, the key is stored in the chest. "
                    f"The sky grew pale above the silent water.")
            tasks.append({"id": f"t{i}", "query": f"Name{i}'s key is in the",
                          "note": note, "answer": "chest"})
        for t in tasks:
            t["tokens"], t["span_features"] = extract_span_features(t["query"], t["note"])
            t["gold_span"] = find_answer_span(t["tokens"], t["answer"])
        head, mean, std, stats = train_span_pointer(
            tasks[:9], tasks[9:], hidden=8, epochs=50, lr=0.05, seed=2)
        self.assertGreaterEqual(stats["val"]["exact_span"], 0.6)
        pred = predict_span(head, mean, std, tasks[0]["query"], tasks[0]["note"])
        self.assertIsNotNone(pred)
        self.assertEqual(pred["text"].lower(), "chest")
        tmp = Path(tempfile.mkdtemp(prefix="bb_span_"))
        try:
            p = tmp / "span.pt"
            save_span_pointer(p, head, mean, std, meta={"unit": True})
            h2, m2, s2, meta2 = load_span_pointer(p)
            self.assertTrue(meta2.get("unit"))
            p2 = predict_span(h2, m2, s2, tasks[0]["query"], tasks[0]["note"])
            self.assertEqual(p2["text"], pred["text"])
            self.assertEqual(p2["start"], pred["start"])
            self.assertEqual(p2["end"], pred["end"])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_span_eval_splits_disjoint(self):
        tasks = build_span_tasks(per_kind=1)
        self.assertEqual({t["split"] for t in tasks}, {"train", "val", "test"})
        tr = {t["book"] for t in tasks if t["split"] in ("train", "val")}
        te = {t["book"] for t in tasks if t["split"] == "test"}
        self.assertFalse(tr & te)
        self.assertTrue(all(t["kind"].startswith("unseen_")
                            for t in tasks if t["split"] == "test"))
        for t in tasks:
            self.assertIsNotNone(t["gold_span"])


if __name__ == "__main__":
    unittest.main()
