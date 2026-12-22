"""Tests for learned subject head and divided attention."""
import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from subject_head import SubjectRelevanceHead
from divided_attention import DividedAttention


class TestSubjectHead(unittest.TestCase):
    def test_feature_shape_and_probability(self):
        torch.manual_seed(0)
        head = SubjectRelevanceHead(32, hidden=16)
        h = torch.randn(5, 32)
        s = torch.randn(32)
        f = head.features(h, s)
        self.assertEqual(tuple(f.shape), (5, 4 * 32 + 1))
        logits = head(h, s)
        self.assertEqual(tuple(logits.shape), (5,))
        p = head.probability(h, s)
        self.assertTrue(torch.all((p >= 0) & (p <= 1)))

    def test_divided_attention_scores_and_assignment(self):
        torch.manual_seed(0)
        head = SubjectRelevanceHead(16, hidden=8)
        a = torch.randn(16); b = torch.randn(16)
        da = DividedAttention(head, [a, b], threshold=0.5)
        sc = da.score(torch.randn(4, 16))
        self.assertEqual(tuple(sc.shape), (4, 2))
        sc1 = da.score(torch.randn(16))
        self.assertEqual(tuple(sc1.shape), (2,))
        idx, _ = da.assign(torch.randn(16))
        self.assertIn(idx, (-1, 0, 1))
        before = da.subject_vecs[0].clone()
        da.pivot(0, torch.ones(16))
        self.assertGreaterEqual(da.pivots[0], 1)
        self.assertFalse(torch.equal(before, da.subject_vecs[0]))


if __name__ == "__main__":
    unittest.main()
