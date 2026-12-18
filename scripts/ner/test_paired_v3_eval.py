"""Synthetic-only evaluator contract tests; no models or control corpora loaded."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import paired_v3_eval as evaluation


class EvaluationTests(unittest.TestCase):
    def test_union_protects_native_baseline_and_exact_offsets(self):
        baseline = {(2, 5, "outside_projection")}
        proposals = {(0, 3, "A"), (5, 7, "A"), (6, 8, "B"), (8, 9, "B")}
        expected = baseline | {(5, 7, "A"), (8, 9, "B")}
        self.assertEqual(evaluation.additive(baseline, proposals), expected)
        self.assertEqual(evaluation.additive(baseline, reversed(sorted(proposals))), expected)
        self.assertEqual(baseline, {(2, 5, "outside_projection")})

    def test_union_recomputes_complete_route_and_passes_view(self):
        calls = []

        def baseline(text):
            calls.append("baseline")
            return {(0, 1, "A")}

        def model(text, guided):
            calls.append(("model", guided))
            return {(2, 3, "A")}

        def predictor(text):
            return evaluation.model_predict(text, model=model, guided=True, labels={"A"})

        for _ in range(2):
            result = evaluation.union_predict("abc", baseline=baseline, model=predictor)
            self.assertEqual(result, {(0, 1, "A"), (2, 3, "A")})
        self.assertEqual(calls, ["baseline", ("model", True)] * 2)

    def test_load_accepts_label_or_type_and_rejects_conflict(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "synthetic.jsonl"
            row = {"id": 1, "text": "abc", "entities": [{"start": 0, "end": 1, "label": "A"}]}
            path.write_text(json.dumps(row) + "\n", encoding="utf-8")
            loaded = evaluation.load_rows(path, {"A", "B"})
            self.assertEqual(loaded[0]["entities"], [{"start": 0, "end": 1, "type": "A"}])
            row["entities"][0]["type"] = "B"
            path.write_text(json.dumps(row) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                evaluation.load_rows(path, {"A", "B"})

    def test_projection_precedes_empty_document_metrics(self):
        captured = []

        class Meter:
            def __init__(self, labels):
                self.labels = labels

            def add(self, row, pred):
                captured.append((row, pred))

            def report(self):
                return {"per_class": {}}

        rows = [{"text": "abc", "entities": [{"start": 0, "end": 1, "type": "B"}]}]
        with patch.dict(sys.modules, {"scraber80": SimpleNamespace(Metrics=Meter)}):
            report = evaluation.measure(rows, lambda text: {(0, 1, "B")}, ("A",), {"A", "B"}, 0)
        self.assertEqual(captured, [({"entities": []}, set())])
        self.assertFalse(report["latency"]["cached"])
        self.assertEqual(report["latency"]["samples"], 1)

    def test_declared_views_and_invalid_predictions(self):
        self.assertEqual(evaluation.VIEWS, (("raw", False), ("guided", True),
                                          ("paired", False), ("paired", True)))
        for spans in ({(0, 4, "A")}, {(False, 1, "A")}, {(0, 1, "unknown")}):
            with self.assertRaises(ValueError):
                evaluation.checked(spans, "abc", {"A"})


if __name__ == "__main__":
    unittest.main()
