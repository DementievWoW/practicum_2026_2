import unittest

from oracle_union import analyze, classify, match


class OracleTest(unittest.TestCase):
    def test_one_interval_cannot_explain_two_entities(self):
        gold = [(0, 3, 'A'), (3, 6, 'B')]
        self.assertEqual(len(match(gold, {(0, 6, 'A'), (0, 6, 'B')})), 1)

    def test_retyping_not_boundary_repair(self):
        gold = (0, 3, 'A')
        pool = {(0, 3, 'B')}
        self.assertEqual(classify(gold, pool), 'wrong_type')
        results = analyze([[gold]], [pool])
        self.assertEqual(results['boundary']['matched'], 0)
        self.assertEqual(results['retype_exact']['matched'], 1)

    def test_iou_and_empty(self):
        gold = [(1, 3, 'A')]
        self.assertEqual(match(gold, {(1, 5, 'A')}), {0: .5})
        self.assertEqual(match(gold, {(3, 5, 'A')}, False, 0), {})
        self.assertEqual(match(gold, set()), {})
