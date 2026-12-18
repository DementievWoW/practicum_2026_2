"""Synthetic unit tests only; never read experiment data or controls."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import scraber as s


class FakeFoundation:
    labels = tuple(f"PII_{i}" for i in range(51))
    crf_dir = Path("/synthetic/crf")

    def propose(self, text):
        # Deliberately wrong type and boundaries, plus an untyped alternative.
        return {(0, len(text) - 1): {self.labels[0]}, (0, len(text)): set()}

    def raw(self, text):
        return {(0, len(text) - 1, self.labels[0])}

    def fingerprint(self):
        return {"synthetic": "fixed"}


def rows():
    return [
        {
            "id": i,
            "family_id": i,
            "text": f"key{i}: value{i}",
            "entities": [{"start": 0, "end": len(f"key{i}: value{i}"), "type": label}],
        }
        for i, label in enumerate(FakeFoundation.labels)
    ]


class ScraberTests(unittest.TestCase):
    def test_training_coverage_and_no_provenance(self):
        foundation = FakeFoundation()
        x, y, log = s.training_examples(rows(), foundation, 1)
        self.assertEqual(set(y), set(foundation.labels) | {s.NONE})
        self.assertEqual(sum(v["natural"] for v in log["by_class"].values()), 51)
        self.assertEqual(sum(v["injected"] for v in log["by_class"].values()), 0)
        self.assertTrue(
            all(
                not any(
                    word in key for word in ("injected", "gold", "family", "provenance")
                )
                for f in x
                for key in f
            )
        )
        with self.assertRaisesRegex(ValueError, "51"):
            s.training_examples(rows()[:-1], foundation, 1)

    def test_missing_gold_and_jitter(self):
        foundation = FakeFoundation()
        foundation.propose = lambda text: {(0, 2): {foundation.labels[1]}}
        x, y, log = s.training_examples(rows(), foundation, 1)
        self.assertEqual(sum(v["injected"] for v in log["by_class"].values()), 51)
        self.assertGreater(y.count(s.NONE), 51)
        self.assertEqual(
            log["by_class"][foundation.labels[1]]["natural_typed_negative"], 51
        )
        text = rows()[0]["text"]
        pool = foundation.propose(text)
        # A gold-injected feature row is exactly the public inference featurizer.
        interval = (0, len(text))
        ordered = sorted(set(s.expand(text, pool, 1)) | s.variants(text, interval, 1))
        self.assertEqual(x[ordered.index(interval)], s.features(text, interval, pool))

    def test_expansion_and_wis(self):
        pool = {(1, 3): {"A", "B"}, (0, 4): set()}
        expanded = s.expand(" abc ", pool, 1)
        self.assertEqual(expanded[0, 4], {"A", "B"})
        self.assertTrue(all(0 <= a < b <= 5 for a, b in expanded))
        selected = s.wis({(0, 2, "A"): 0.9, (2, 4, "B"): 0.9, (0, 4, "C"): 0.99}, 0.5)
        self.assertEqual(selected, {(0, 2, "A"), (2, 4, "B")})

    def test_real_fit_sparse_export_and_ablations(self):
        import numpy as np
        from sklearn.feature_extraction import DictVectorizer

        foundation = FakeFoundation()
        engine, _ = s.fit(rows(), foundation, radius=1)
        pool = foundation.propose("test value")
        intervals = sorted(s.expand("test value", pool, 1))
        probabilities = engine.probabilities("test value", intervals, pool)
        np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
        # Validate serialized inference against sklearn's feature encoding.
        vec = DictVectorizer()
        vec.vocabulary_ = engine.model["vocabulary"]
        vec.feature_names_ = sorted(vec.vocabulary_, key=vec.vocabulary_.get)
        matrix = vec.transform([s.features("test value", k, pool) for k in intervals])
        logits = matrix @ engine.weights.T + engine.intercept
        logits -= logits.max(axis=1, keepdims=True)
        expected = np.exp(logits)
        expected /= expected.sum(axis=1, keepdims=True)
        np.testing.assert_allclose(probabilities, expected)
        scores = engine.score_modes("test value")
        self.assertEqual({k[2] for k in scores["verify"]}, {foundation.labels[0]})
        self.assertEqual({k[2] for k in scores["boundary"]}, {foundation.labels[0]})
        self.assertEqual({k[:2] for k in scores["retype"]}, set(pool))
        self.assertGreater(len(scores["both"]), len(scores["retype"]))
        engine.thresholds = dict.fromkeys(s.MODES, 0.01)
        with tempfile.TemporaryDirectory(dir="/tmp/kilo") as directory:
            path = Path(directory) / "model.json"
            with (
                patch.object(s, "source_hashes", return_value={"test": "fixed"}),
                patch.object(s, "Foundation", return_value=foundation),
            ):
                fingerprint = engine.save(path)
                restored = s.load(path)
                self.assertEqual(restored.fingerprint, fingerprint)
                self.assertEqual(
                    engine.predict("test value"), restored.predict("test value")
                )
                with self.assertRaises(FileExistsError):
                    engine.save(path)
                artifact = json.loads(path.read_text())
                artifact["radius"] = 3
                path.write_text(json.dumps(artifact))
                with self.assertRaisesRegex(ValueError, "integrity"):
                    s.load(path)

    def test_inference_never_uses_gold(self):
        engine, _ = s.fit(rows(), FakeFoundation(), radius=1)
        engine.thresholds = dict.fromkeys(s.MODES, 0.2)
        with patch.object(s, "gold_set", side_effect=AssertionError("gold leaked")):
            for mode in ("raw", *s.MODES):
                engine.predict("unseen field: unknown", mode)

    def test_calibration_and_dev_metrics(self):
        engine, _ = s.fit(rows(), FakeFoundation(), radius=1)
        # All tuning and evaluation use the same public metric implementation.
        grid = s.calibrate(engine, rows())
        self.assertEqual(set(grid), set(s.MODES))
        self.assertEqual(set(engine.thresholds), set(s.MODES))
        frozen = dict(engine.thresholds)
        result = s.evaluate(engine, rows()[:2], latency_repeats=1)
        self.assertEqual(engine.thresholds, frozen)
        for mode in ("raw", *s.MODES):
            self.assertTrue(
                {"q_supported", "micro", "macro", "empty_fp"} <= result[mode].keys()
            )
            self.assertEqual(result["warm_single_document_cpu_latency"][mode]["n"], 2)
        self.assertEqual(
            set(result["candidate_recall"]["before"]), set(FakeFoundation.labels)
        )

    def test_final_reads_only_blind_and_does_not_fit(self):
        foundation = FakeFoundation()
        engine = SimpleNamespace(
            foundation=foundation,
            fingerprint="frozen",
            metadata={"split_identities": {"fit": s.identities(rows())}},
        )
        blind = [
            {"id": "blind", "family_id": "new-family", "text": "unseen", "entities": []}
        ]
        with tempfile.TemporaryDirectory(dir="/tmp/kilo") as directory:  # noqa: SIM117
            with (
                patch.object(s, "load", return_value=engine) as load,
                patch.object(s, "read_rows", return_value=blind) as read,
                patch.object(s, "evaluate", return_value={}) as evaluate,
                patch.object(s, "file_hash", return_value="blind-hash"),
                patch.object(s, "runtime", return_value={}),
                patch.object(s, "fit", side_effect=AssertionError("final cannot fit")),
                patch.object(
                    s, "calibrate", side_effect=AssertionError("final cannot tune")
                ),
            ):
                path = Path(directory)
                s.main(
                    [
                        "--final",
                        "--out",
                        directory,
                        "--blind",
                        str(path / "blind.jsonl"),
                    ]
                )
                load.assert_called_once_with(path / "scraber.json")
                read.assert_called_once_with(path / "blind.jsonl", foundation.labels)
                evaluate.assert_called_once_with(engine, blind, 3)
                report = json.loads((path / "final-report.json").read_text())
                self.assertEqual(report["split"], "blind")
                self.assertEqual(report["fingerprint"], "frozen")

    def test_recall_and_split_leakage(self):
        rs = rows()[:1]
        before = s.candidate_recall(
            rs, [{(0, len(rs[0]["text"])): set()}], FakeFoundation.labels
        )
        self.assertEqual(before[FakeFoundation.labels[0]]["interval_recall"], 1.0)
        self.assertEqual(before[FakeFoundation.labels[0]]["typed_recall"], 0.0)
        self.assertIsNone(before[FakeFoundation.labels[1]]["typed_recall"])
        with self.assertRaisesRegex(ValueError, "leakage"):
            s.disjoint(s.identities(rs), s.identities(rs))
        self.assertEqual(s.digest({"b": 2, "a": 1}), s.digest({"a": 1, "b": 2}))

    def test_fields_are_independent(self):
        foundation = object.__new__(s.Foundation)
        foundation.labels = FakeFoundation.labels
        foundation.pool = lambda text, crf: {}
        foundation.crf = None
        text = 'unknown_key: "Alpha beta"; another=1234'
        pool = foundation.propose(text)
        self.assertIn((text.index("Alpha"), text.index('";')), pool)
        self.assertIn((text.index("1234"), len(text)), pool)
        self.assertTrue(all(not votes for votes in pool.values()))


if __name__ == "__main__":
    unittest.main()
