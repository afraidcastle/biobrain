"""Tests for the learned copy/pointer head and hard readout suite."""
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from copy_pointer_head import (
    FEATURE_DIM,
    FEATURE_NAMES,
    PointerHead,
    combine_candidate_scores,
    exact_copy_candidate_index,
    extract_pointer_features,
    extract_task_features,
    load_pointer_head,
    predict_with_head,
    readout_choice,
    save_pointer_head,
    train_pointer_head,
)
from working_memory import WorkingMemoryBuffer
import working_memory_hard_eval as H


class TestPointerFeatures(unittest.TestCase):
    def test_feature_shape_and_names(self):
        f = extract_pointer_features(
            "Clara's map opens the",
            "Clara keeps the map. The map opens the village.",
            "village")
        self.assertEqual(len(f), FEATURE_DIM)
        self.assertEqual(len(FEATURE_NAMES), FEATURE_DIM)
        self.assertTrue(all(isinstance(x, float) for x in f))
        d = dict(zip(FEATURE_NAMES, f))
        self.assertEqual(d["cand_in_note"], 1.0)
        self.assertEqual(d["cand_after_exact_match"], 1.0)
        self.assertEqual(d["cand_after_stem_match"], 1.0)
        self.assertGreater(d["cand_sent_exact_suffix_frac"], 0.5)

    def test_paraphrase_uses_stem_alignment(self):
        note = ("Clara has the map. "
                "The map is used for opening the village.")
        f = extract_pointer_features("Clara's map opens the", note, "village")
        d = dict(zip(FEATURE_NAMES, f))
        self.assertEqual(d["cand_after_stem_match"], 1.0)
        self.assertGreater(d["cand_sent_stem_suffix_frac"], 0.0)
        self.assertEqual(d["cand_in_note"], 1.0)
        # Exact alignment does not have the full "opens the" relation.
        self.assertLess(d["cand_sent_exact_suffix_frac"],
                        d["cand_sent_stem_suffix_frac"] + 1e-9)

    def test_lure_candidate_has_lower_suffix_alignment(self):
        note = ("For Grace, the ship is stored in the church. "
                "For Grace, the ship was seen near the house.")
        gold = dict(zip(FEATURE_NAMES, extract_pointer_features(
            "Grace's ship is in the", note, "church")))
        lure = dict(zip(FEATURE_NAMES, extract_pointer_features(
            "Grace's ship is in the", note, "house")))
        self.assertEqual(gold["cand_after_exact_match"], 1.0)
        self.assertEqual(lure["cand_after_exact_match"], 1.0)
        self.assertGreater(gold["cand_sent_exact_suffix_frac"],
                           lure["cand_sent_exact_suffix_frac"])
        self.assertEqual(gold["cand_in_note"], lure["cand_in_note"])
        self.assertEqual(gold["cand_sent_query_content_overlap"],
                         lure["cand_sent_query_content_overlap"])

    def test_multiword_candidate_features(self):
        note = "The clock opens the gold box."
        d = dict(zip(FEATURE_NAMES, extract_pointer_features(
            "Frank's clock opens the", note, "gold box")))
        self.assertEqual(d["cand_in_note"], 1.0)
        self.assertEqual(d["cand_after_exact_match"], 1.0)
        self.assertGreater(d["cand_phrase_words_frac"], 0.25)
        miss = dict(zip(FEATURE_NAMES, extract_pointer_features(
            "Frank's clock opens the", note, "north gate")))
        self.assertEqual(miss["cand_in_note"], 0.0)

    def test_rule_copy_exact_and_paraphrase(self):
        note = "Clara keeps the map. The map opens the village."
        i, info = exact_copy_candidate_index(
            "Clara's map opens the", note, ["box", "village", "garden"])
        self.assertEqual(i, 1)
        self.assertEqual(info["matched_tokens"], 3)
        phrase_note = "The clock opens the gold box."
        i2, _ = exact_copy_candidate_index(
            "Frank's clock opens the", phrase_note,
            ["north gate", "gold box", "old mill"])
        self.assertEqual(i2, 1)
        para = "The map is used for opening the village."
        i3, _ = exact_copy_candidate_index(
            "Clara's map opens the", para, ["box", "village", "garden"])
        # Only a 1-token exact suffix ("the") would align; min 2 => None.
        self.assertIsNone(i3)


class TestPointerHead(unittest.TestCase):
    def test_forward_shape_and_params(self):
        head = PointerHead(FEATURE_DIM, hidden=16)
        x = torch.randn(4, FEATURE_DIM)
        out = head(x)
        self.assertEqual(tuple(out.shape), (4,))
        self.assertLess(sum(p.numel() for p in head.parameters()), 1000)

    def test_train_save_load_and_predict(self):
        tasks = []
        for i in range(12):
            note = (f"For Name{i}, the key opens the chest. "
                    f"For Name{i}, the key was seen near the box. "
                    f"For Name{i}, the key was seen near the garden.")
            tasks.append({
                "query": f"Name{i}'s key opens the",
                "note": note,
                "candidates": ["box", "chest", "garden", "room"],
                "answer": 1,
            })
        for t in tasks:
            t["features"] = extract_task_features(t)
        head, mean, std, stats = train_pointer_head(
            tasks[:9], tasks[9:], hidden=8, epochs=40, lr=0.05, seed=1)
        self.assertGreaterEqual(stats["val"]["top1"], 0.66)
        self.assertGreater(stats["params"], 0)
        pred, scores, _ = predict_with_head(
            head, mean, std, tasks[0]["query"], tasks[0]["note"],
            tasks[0]["candidates"])
        self.assertEqual(pred, 1)
        self.assertEqual(len(scores), 4)

        tmp = Path(tempfile.mkdtemp(prefix="bb_ptr_"))
        try:
            p = tmp / "head.pt"
            save_pointer_head(p, head, mean, std, meta={"unit": True})
            h2, m2, s2, meta2 = load_pointer_head(p)
            self.assertTrue(meta2.get("unit"))
            self.assertEqual(predict_with_head(
                h2, m2, s2, tasks[0]["query"], tasks[0]["note"],
                tasks[0]["candidates"])[0], pred)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_reward_sample_weights_train(self):
        tasks = []
        for i in range(10):
            note = (f"For Name{i}, the key opens the chest. "
                    f"For Name{i}, the key was seen near the box.")
            tasks.append({"query": f"Name{i}'s key opens the",
                          "note": note,
                          "candidates": ["box", "chest", "gate", "wall"],
                          "answer": 1})
            t = tasks[-1]
            t["features"] = extract_task_features(t)
        head, mean, std, stats = train_pointer_head(
            tasks, tasks, hidden=8, epochs=30, lr=0.05,
            sample_weights=[1.0] * len(tasks))
        self.assertGreaterEqual(stats["train"]["top1"], 0.8)
        with self.assertRaises(ValueError):
            train_pointer_head(tasks, tasks, hidden=8, epochs=2,
                               sample_weights=[1.0])

    def test_hybrid_and_buffer_readout_api(self):
        # train tiny head
        tasks = []
        for i in range(8):
            t = {"query": "Clara's map opens the",
                 "note": "Clara keeps the map. The map opens the village.",
                 "candidates": ["box", "village", "garden", "room"],
                 "answer": 1}
            t["features"] = extract_task_features(t)
            tasks.append(t)
        head, mean, std, _ = train_pointer_head(
            tasks, tasks, hidden=8, epochs=30, lr=0.05)
        from tests.test_working_memory import DummyTok
        buf = WorkingMemoryBuffer(DummyTok.encode, DummyTok.decode,
                                  budget_tokens=56, max_notes=3)
        buf.observe("Clara keeps the map. The map opens the village.")
        res = buf.readout("Clara's map opens the", ["box", "village", "garden", "room"],
                          head, mean, std)
        self.assertEqual(res["candidate"], "village")
        self.assertEqual(res["index"], 1)
        self.assertIn("scores", res)
        # Hybrid score combination is standardized; alpha=1 equals pointer z-scores.
        ps = [0.1, 0.9, 0.2, 0.4]
        lm = [-2.0, -1.0, -3.0, -1.5]
        h = combine_candidate_scores(ps, lm_scores=lm, alpha=0.5)
        self.assertEqual(len(h), 4)
        self.assertEqual(max(range(4), key=lambda i: h[i]), 1)
        chosen, info = readout_choice(head, mean, std, tasks[0]["query"],
                                      tasks[0]["note"], tasks[0]["candidates"],
                                      lm_scores=[0.0, 0.0, 0.0, 0.0], alpha=1.0)
        self.assertEqual(chosen, 1)


class TestHardBenchmark(unittest.TestCase):
    def test_splits_disjoint_and_deterministic(self):
        a = H.build_tasks(per_kind=1, seed=20261223)
        b = H.build_tasks(per_kind=1, seed=20261223)
        self.assertEqual([t["id"] for t in a], [t["id"] for t in b])
        self.assertEqual({t["split"] for t in a}, {"train", "val", "test"})
        tr = {t["book"] for t in a if t["split"] in ("train", "val")}
        te = {t["book"] for t in a if t["split"] == "test"}
        self.assertFalse(tr & te)
        kinds_test = {t["kind"] for t in a if t["split"] == "test"}
        self.assertTrue(all(k.startswith("unseen_") for k in kinds_test))
        self.assertEqual(kinds_test, set(H.TEST_KINDS))
        # Vocabulary pools disjoint between train/val and test.
        self.assertFalse(set(H.TRAIN_PLACES) & set(H.TEST_PLACES))
        self.assertFalse(set(H.TRAIN_NAMES) & set(H.TEST_NAMES))
        self.assertFalse(set(H.TRAIN_PHRASES) & set(H.TEST_PHRASES))

    def test_lure_tasks_contain_all_candidates_in_note(self):
        tasks = H.build_tasks(per_kind=2)
        for t in tasks:
            if "lure" not in t["kind"]:
                continue
            note = t["note"].lower()
            for c in t["candidates"]:
                self.assertIn(c.lower(), note)


if __name__ == "__main__":
    unittest.main()
