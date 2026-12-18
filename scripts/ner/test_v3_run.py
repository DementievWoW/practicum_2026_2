import unittest

from v3_run import eligible, intervals, probability


class ArbitrationTest(unittest.TestCase):
    def test_adjacent_candidates_beat_one_wide_candidate(self):
        left, right, wide = (0, 3, "a"), (3, 5, "b"), (0, 5, "c")
        scores = {left: 0.8, right: 0.8, wide: 0.9}
        self.assertEqual(intervals(scores, 0.5), {left, right})
        self.assertEqual(intervals(scores, 0.85), {wide})
        self.assertFalse(intervals(scores, 0.9))

    def test_raw_only_suppression(self):
        self.assertFalse(eligible({"old": 1, "check:fail": 1}))
        self.assertTrue(eligible({"old": 1, "check:fail": 1, "field_ok": 1}))

    def test_categorical_score(self):
        model = {"intercept": -3, "coef": {"type=A": 1, "len": 1}}
        self.assertEqual(probability(model, {"type": "A", "len": 2}), 0.5)
