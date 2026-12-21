"""Regression tests for the scorer and the optional per-field coordinate check."""
import unittest

if __package__:
    from . import score
else:
    import score


def check(gold, answers):
    rows = []
    labels = {"A": "test", "B": "test"}
    output = {"doc": [dict(type=kind, category="test", confidence=1, span=box)
                      for kind, box in answers]}
    args = ({"doc": gold}, output, labels, lambda e, key: e["span"], score.iou_span)
    result = score.evaluate(*args, checks=rows)
    assert score.evaluate(*args) == result
    return rows, result


class Coordinates(unittest.TestCase):
    def test_index(self):
        r = score.overlap_percentages((389, 395), (394, 400))
        self.assertEqual(r["intersection_bounds"], (394, 395))
        self.assertEqual(r["intersection"], 1)
        self.assertAlmostEqual(r["iou_pct"], 100 / 11)
        self.assertAlmostEqual(r["reference_covered_pct"], 100 / 6)
        self.assertFalse(r["exact"])

    def test_containment_and_touch(self):
        r = score.overlap_percentages((2, 4), (1, 5))
        self.assertFalse(r["exact"])
        self.assertEqual(r["iou_pct"], 50)
        self.assertEqual(r["reference_covered_pct"], 100)
        self.assertEqual(r["prediction_inside_pct"], 50)
        for other in (None, (0, 2), (4, 6), (9, 10)):
            r = score.overlap_percentages((2, 4), other)
            self.assertFalse(r["intersects"])
            self.assertIsNone(r["intersection_bounds"])
            self.assertEqual(r["iou_pct"], 0)

    def test_box(self):
        ref = (0, 0, 10, 10)
        self.assertEqual(score.overlap_percentages(ref, list(ref))["iou_pct"], 100)
        r = score.overlap_percentages(ref, (5, 5, 15, 15))
        self.assertEqual(r["intersection_bounds"], (5, 5, 10, 10))
        self.assertEqual(r["intersection"], 25)
        self.assertAlmostEqual(r["iou_pct"], 100 / 7)
        self.assertEqual(r["reference_covered_pct"], 25)
        self.assertFalse(score.overlap_percentages(ref, (0, 10, 10, 15))["intersects"])

    def test_different_type(self):
        rows, (q, _) = check([("A", (1, 3))], [("B", (1, 3))])
        self.assertTrue(rows[0]["intersects_any"])
        self.assertFalse(rows[0]["intersects"])
        self.assertEqual(rows[0]["overlapping_predictions"][0]["iou_pct"], 100)
        self.assertEqual(q, 0)

    def test_no_double_count(self):
        rows, (_, summary) = check([("A", (0, 5)), ("A", (5, 10))], [("A", (0, 10))])
        self.assertEqual(summary["A"][:3], (1, 0, 1))
        self.assertEqual(sum(r["intersects"] for r in rows), 1)
        self.assertEqual(sum(r["intersects_any"] for r in rows), 2)
        self.assertEqual(sum(r["accepted"] for r in rows), 1)
        self.assertEqual(score.coordinate_summary(rows)["mean_iou_pct"], 25)
        rows, (_, summary) = check([("A", (2, 5))], [("A", (2, 4)), ("A", (2, 5))])
        self.assertTrue(rows[0]["exact"])
        self.assertEqual(summary["A"][:3], (1, 1, 0))

    def test_partial_does_not_change_score(self):
        rows, (_, summary) = check([("A", (0, 5)), ("A", (6, 9))],
                                   [("A", (4, 6)), ("A", (6, 9))])
        self.assertTrue(rows[0]["intersects"])
        self.assertFalse(rows[0]["accepted"])
        self.assertTrue(rows[1]["exact"])
        self.assertEqual(summary["A"][:3], (1, 1, 1))
        self.assertEqual(score.coordinate_summary(rows)["exact_pct"], 50)
        self.assertIsNone(score.coordinate_summary([])["exact_pct"])


if __name__ == "__main__":
    unittest.main()
