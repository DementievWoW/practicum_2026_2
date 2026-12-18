"""Toy inference-only checks: no checkpoints, datasets, or training."""

import io
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import c200_model as c
import joblib


class C200ModelTest(unittest.TestCase):
    def engine(self, e8=(), sparse=()):
        return SimpleNamespace(_e8=Mock(return_value=set(e8)),
                               _sparse=Mock(return_value=set(sparse)))

    def test_sources_all_types_boundaries_and_rule_exclusion(self):
        text = "abcdefghij klmnop"
        first, shared, other = (4, 6, "A"), (6, 8, "B"), (11, 16, "TYPE70")
        engine = self.engine([(1, 4, "A"), first, shared, (-1, 2, "A")],
                             [shared, other, (0, 99, "B")])
        rule = SimpleNamespace(start=0, end=4, type="RULE")
        with patch.object(c.pii_rules, "scan", return_value=[rule]) as scan, \
             patch.object(c.pii_rules, "select", return_value=[rule]) as select:
            rules, features = c.candidates(text, engine)
        scan.assert_called_once_with(text)
        select.assert_called_once_with([rule])
        self.assertEqual(rules, {(0, 4, "RULE")})
        self.assertEqual(set(features), {first, shared, other})
        self.assertEqual((features[first]["e8"], features[first]["sparse"]), (1., 0.))
        self.assertEqual((features[shared]["e8"], features[shared]["sparse"]), (1., 1.))
        self.assertEqual((features[other]["e8"], features[other]["sparse"]), (0., 1.))
        self.assertTrue(all(isinstance(v, float) for f in features.values() for v in f.values()))

    def test_sparse_can_be_disabled_and_all_70_types_survive(self):
        spans = {(0, 3, f"TYPE{i}") for i in range(70)}
        engine = self.engine(spans, {(4, 7, "ONLY_SPARSE")})
        with patch.object(c.pii_rules, "scan", return_value=[]), \
             patch.object(c.pii_rules, "select", return_value=[]):
            _, features = c.candidates("abc def", engine, sparse=False)
        self.assertEqual(set(features), spans)
        engine._sparse.assert_not_called()

    def test_empty_text_does_not_load_predictors(self):
        engine = self.engine()
        self.assertEqual(c.candidates("", engine), (set(), {}))
        engine._e8.assert_not_called()
        engine._sparse.assert_not_called()

    def test_context_roles_and_type_interactions(self):
        span = (7, 12, "NAME")
        feature = c._features("field: Alice next", span, True, False)
        self.assertEqual(feature["field_left"], 1.)
        self.assertEqual(feature["head:0:alice"], 1.)
        self.assertEqual(feature["right:0:next"], 1.)
        self.assertEqual(feature["type:NAME|head:0:alice"], 1.)
        self.assertEqual(feature, c._features("field: Alice next", span, True, False))

    def test_unfitted_scores_and_joblib_round_trip(self):
        model = c.Verifier(None, None)
        self.assertEqual(c.scores(model, {}), {})
        features = {(0, 3, "A"): {"e8": 1.}}
        stream = io.BytesIO()
        joblib.dump(model, stream)
        stream.seek(0)
        self.assertEqual(c.scores(joblib.load(stream), features), {(0, 3, "A"): .5})


if __name__ == "__main__":
    unittest.main()
