import unittest

from roadmap_oracle import cause, match, report, union


class RoadmapOracleTest(unittest.TestCase):
    def test_one_interval_cannot_explain_two_gold_spans_under_two_types(self):
        gold = [(0, 4, "A"), (4, 8, "B")]
        self.assertEqual(len(match(gold, {(0, 8): {"A", "B"}}, True, .5)), 1)

    def test_assignment_maximizes_cardinality_before_iou(self):
        gold = [(0, 4, "A"), (4, 8, "B")]
        pool = {(0, 8): {"A", "B"}, (0, 2): {"A"}}
        self.assertEqual(match(gold, pool, True, .5), {0: .5, 1: .5})
        self.assertEqual(match(gold[:1], union(pool, {(0, 4): {"A"}}), True, .5), {0: 1.})

    def test_boundary_and_retype_are_different_diagnostics(self):
        gold = [(0, 4, "A")]
        pool = union({(0, 4): set()}, {(0, 1): {"A"}, (4, 8): {"A"}})
        stats = report([gold], [pool], ["A"])["per_class"]["A"]
        self.assertEqual(stats["matches"], {
            "typed_exact": 0, "typed_iou50": 0, "boundary_typed_overlap": 1,
            "retype_exact": 1, "retype_iou50": 1, "boundary_and_retype_overlap": 1,
        })
        self.assertEqual(cause(gold[0], pool), "exact_untyped")
        self.assertEqual(stats["same_type_overlap_on_exact_retype_case"], 1)
        self.assertEqual(match(gold, {(4, 8): {"A"}}, False, 0), {})


if __name__ == "__main__":
    unittest.main()
