"""Tests for subject pivot + hypnagogic daydream state machine."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from hypnagogic import HypnagogicPivot


class TestHypnagogic(unittest.TestCase):
    def test_low_focus_enters_daydream_and_relaxes(self):
        hp = HypnagogicPivot([1.0, 0.0, 0.0], low_focus=0.3)
        r = hp.step(0.1, [0.0, 1.0, 0.0])
        self.assertEqual(r["state"], "daydream")
        self.assertTrue(r["entered_daydream"])
        self.assertLess(r["focus_gain"], 1.0)

    def test_associated_word_snaps_back_with_high_focus(self):
        hp = HypnagogicPivot([1.0, 0.0, 0.0], low_focus=0.3)
        hp.step(0.1, [0.0, 1.0, 0.0])
        r = hp.step(0.1, [1.0, 0.0, 0.0])
        self.assertTrue(r["snap"])
        self.assertEqual(r["state"], "focused")
        self.assertGreater(r["focus_gain"], 1.0)
        self.assertEqual(hp.snaps, 1)

    def test_unassociated_word_does_not_snap_and_daydream_expires(self):
        hp = HypnagogicPivot([1.0, 0.0, 0.0], low_focus=0.3, max_daydream=2)
        hp.step(0.1, [0.0, 1.0, 0.0])  # enter, left=2
        r1 = hp.step(0.1, [0.0, 1.0, 0.0])
        self.assertFalse(r1["snap"])
        r2 = hp.step(0.1, [0.0, 1.0, 0.0])
        self.assertEqual(r2["state"], "focused")
        self.assertEqual(hp.snaps, 0)

    def test_subject_pivot_nudges_vector_toward_associated_token(self):
        hp = HypnagogicPivot([1.0, 0.0, 0.0], low_focus=0.3)
        hp.step(0.1, [0.0, 1.0, 0.0])       # daydream
        before = hp.association([0.8, 0.2, 0.0])
        hp.step(0.1, [0.8, 0.2, 0.0])       # snaps because cosine .8 > .65
        after = hp.association([0.8, 0.2, 0.0])
        self.assertGreater(after, before)
        self.assertGreaterEqual(hp.pivots, 1)


if __name__ == "__main__":
    unittest.main()
