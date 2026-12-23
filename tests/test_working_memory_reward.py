"""Integration tests: reward/neuromodulation coupled to WorkingMemoryBuffer."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from working_memory import WorkingMemoryBuffer
from mixed_neuromod import MixedNeuromod
from dopamine import DopamineSystem
from cortisol import CortisolSystem


class DummyTok:
    @staticmethod
    def encode(s):
        return [ord(c) for c in str(s)]

    @staticmethod
    def decode(ids):
        return "".join(chr(int(i)) for i in ids)


NOTES = ("The red key is kept in the cedar chest. "
         "The red key is kept in the iron box. "
         "The red key is kept in the oak drawer.")
QUERY = "Where is the red key kept?"


def make_buf(reward_weight=0.5, utility_lr=0.5, neuromod=None, max_notes=1):
    return WorkingMemoryBuffer(DummyTok.encode, DummyTok.decode,
                               budget_tokens=80, max_notes=max_notes,
                               min_relative_score=0.8,
                               reward_weight=reward_weight,
                               utility_lr=utility_lr,
                               neuromod=neuromod).observe(NOTES)


def make_mixed():
    return MixedNeuromod(
        dopamine=DopamineSystem(tonic=0.55),
        cortisol=CortisolSystem(baseline=0.15, accuracy_threshold=0.60, window=5))


class TestRewardWorkingMemory(unittest.TestCase):
    def test_positive_feedback_promotes_selected_note(self):
        b = make_buf()
        d0 = b.retrieve_details(QUERY, policy="bm25")
        self.assertIn("order", d0["selected"][0])
        self.assertEqual(d0["selected"][0]["order"], 0)
        self.assertEqual(b.last_retrieved_orders, [0])
        fb = b.feedback(reward=1.0, note_orders=[2])
        self.assertEqual(fb["updated_orders"], [2])
        self.assertGreater(b.archive[2]["utility"], 0.0)
        d1 = b.retrieve_details(QUERY, policy="bm25")
        self.assertEqual(d1["selected"][0]["order"], 2)
        self.assertIn("oak drawer", d1["note"])
        self.assertEqual(b.last_retrieved_orders, [2])

    def test_negative_feedback_demotes_note(self):
        b = make_buf()
        b.feedback(reward=-1.0, note_orders=[0])
        self.assertLess(b.archive[0]["utility"], 0.0)
        d = b.retrieve_details(QUERY, policy="bm25")
        self.assertEqual(d["selected"][0]["order"], 1)
        self.assertTrue(b.archive[0]["utility"] < b.archive[1]["utility"])

    def test_feedback_credits_last_retrieved_by_default(self):
        b = make_buf()
        b.retrieve(QUERY, policy="bm25")  # selects order 0
        b.feedback(reward=1.0)
        self.assertGreater(b.archive[0]["utility"], 0.0)
        self.assertEqual(b.archive[1]["utility"], 0.0)
        self.assertEqual(b.archive[2]["utility"], 0.0)

    def test_feedback_without_retrieval_only_updates_neuromod(self):
        b = make_buf()
        fb = b.feedback(reward=0.5, accuracy=0.9, note_orders=[])
        self.assertEqual(fb["updated_orders"], [])
        self.assertTrue(any(abs(r["utility"]) < 1e-12 for r in b.archive))
        self.assertTrue(b.neuromod_active)
        self.assertEqual(b.feedback_events, 1)

    def test_utility_clipped(self):
        b = make_buf(utility_lr=2.0)
        for _ in range(5):
            b.feedback(reward=5.0, note_orders=[0])
        self.assertLessEqual(b.archive[0]["utility"], 1.0)
        for _ in range(10):
            b.feedback(reward=-5.0, note_orders=[0])
        self.assertGreaterEqual(b.archive[0]["utility"], -1.0)

    def test_neuromod_activates_only_after_feedback(self):
        b = make_buf(neuromod=make_mixed(), max_notes=3)
        self.assertFalse(b.neuromod_active)
        cutoff, max_n = b._effective_controls()
        self.assertAlmostEqual(cutoff, 0.8)
        self.assertEqual(max_n, 3)
        b.retrieve(QUERY, policy="bm25")
        b.feedback(reward=0.0, accuracy=0.5)
        self.assertTrue(b.neuromod_active)
        self.assertIsNotNone(b.neuromod)

    def test_low_accuracy_narrows_and_recovery_loosens(self):
        b = make_buf(neuromod=make_mixed(), max_notes=3)
        for _ in range(12):
            b.feedback(reward=-0.5, accuracy=0.1, note_orders=[])
        st_low = b.state()
        cort_low = st_low["neuromod"]["cortisol"]
        eff_low = st_low["neuromod"]["effective_dopamine"]
        cutoff_low, maxn_low = b._effective_controls()
        self.assertGreater(cort_low, 0.15)
        self.assertGreater(cutoff_low, 0.8)
        self.assertLessEqual(maxn_low, 3)

        for _ in range(30):
            b.feedback(reward=0.5, accuracy=0.95, novelty=0.5, note_orders=[])
        st_rec = b.state()
        self.assertLess(st_rec["neuromod"]["cortisol"], cort_low)
        self.assertGreater(st_rec["neuromod"]["effective_dopamine"], eff_low)
        cutoff_rec, _ = b._effective_controls()
        self.assertLessEqual(cutoff_rec, cutoff_low)

    def test_static_without_feedback_matches_plain_buffer(self):
        plain = WorkingMemoryBuffer(DummyTok.encode, DummyTok.decode,
                                    budget_tokens=80, max_notes=3).observe(NOTES)
        neuro = make_buf(neuromod=make_mixed(), max_notes=3)
        self.assertEqual(plain.retrieve(QUERY, policy="bm25"),
                         neuro.retrieve(QUERY, policy="bm25"))
        self.assertEqual(plain.retrieve("", policy="recent", max_notes=1),
                         neuro.retrieve("", policy="recent", max_notes=1))

    def test_decoy_and_none_do_not_credit_real_notes(self):
        b = make_buf()
        decoy = [{"order": 0, "text": "The stone bridge is near the river.",
                  "n_tokens": 38, "norm": "the stone bridge is near the river",
                  "utility": 0.0}]
        b.retrieve_details(QUERY, policy="decoy", decoy_archive=decoy)
        self.assertEqual(b.last_retrieved_orders, [])
        b.feedback(reward=1.0)
        self.assertTrue(all(abs(r["utility"]) < 1e-12 for r in b.archive))
        b.retrieve_details(QUERY, policy="none")
        self.assertEqual(b.last_retrieved_orders, [])

    def test_state_reports_reward_and_neuromod(self):
        b = make_buf(neuromod=make_mixed(), max_notes=3)
        b.retrieve(QUERY, policy="bm25")
        b.feedback(reward=1.0, accuracy=0.9)
        st = b.state()
        for key in ("feedback_events", "neuromod_active", "neuromod",
                    "effective_cutoff", "effective_max_notes",
                    "utilities_nonzero", "utility_mean", "last_retrieved_orders"):
            self.assertIn(key, st)
        self.assertEqual(st["feedback_events"], 1)
        self.assertGreaterEqual(st["utilities_nonzero"], 1)
        self.assertGreater(st["utility_mean"], 0.0)
        self.assertIn("focus_gain", st["neuromod"])
        self.assertIn("effective_dopamine", st["neuromod"])

    def test_invalid_reward_parameters(self):
        with self.assertRaises(ValueError):
            WorkingMemoryBuffer(DummyTok.encode, DummyTok.decode, reward_weight=-1.0)
        with self.assertRaises(ValueError):
            WorkingMemoryBuffer(DummyTok.encode, DummyTok.decode, utility_lr=-0.1)


if __name__ == "__main__":
    unittest.main()
