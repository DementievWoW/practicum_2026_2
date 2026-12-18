"""Toy-only checks. Never open experiment rows or run the real experiment."""

import contextlib
import io
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import scraber80 as m


class Foundation:
    labels = tuple(f"PII_{i:02}" for i in range(51))
    all_labels = set(labels) | {"EXCLUDED"}

    def propose(self, text):
        return {(1, 4): {self.labels[0]}, (0, 2): set()}

    def raw(self, text):
        return {(1, 4, self.labels[0])}


def toy_rows():
    return [{"id": i, "family_id": i, "text": f" value{i} ",
             "entities": [{"start": 1, "end": 6, "type": label}]}
            for i, label in enumerate(Foundation.labels)]


class Rows(list):
    @property
    def coverage(self):
        return Counter(e["type"] for r in self for e in r["entities"])


class Tests(unittest.TestCase):
    def test_foundation_never_loads_crf(self):
        import sys

        calls = []
        pool = lambda text, crf: calls.append(crf) or {(0, 2, Foundation.labels[0]): {}}
        with patch.dict(sys.modules, {"v3_run": SimpleNamespace(pool=pool),
                                    "pii_rules": SimpleNamespace()}), \
                patch.object(m, "inventory", return_value=(Foundation.labels, Foundation.all_labels)), \
                patch.object(m.s.Foundation, "__init__", side_effect=AssertionError("CRF")):
            foundation = m.Foundation()
            self.assertIn((0, 2), foundation.propose("abcd"))
            self.assertEqual(calls, [None])

    def test_projection_and_validation(self):
        row = toy_rows()[0]
        row["entities"].append({"start": 0, "end": 1, "type": "EXCLUDED"})
        self.assertEqual(len(m.project(row, Foundation.labels, Foundation.all_labels)["entities"]), 1)
        row["entities"][-1]["type"] = "UNKNOWN"
        with self.assertRaises(ValueError):
            m.project(row, Foundation.labels, Foundation.all_labels)
        with self.assertRaisesRegex(ValueError, "51"):
            m.require_classes(Rows(toy_rows()[:-1]), Foundation.labels)

    def test_streaming_subset_hashes_and_overlap(self):
        with tempfile.TemporaryDirectory(dir="/tmp/kilo") as directory:
            path = Path(directory) / "toy.jsonl"
            path.write_text("\n".join(json.dumps(r) for r in toy_rows()))
            a = m.Documents(path, Foundation.labels, Foundation.all_labels, 10, 51)
            b = m.Documents(path, Foundation.labels, Foundation.all_labels, 10, 51)
            self.assertEqual(a.offsets, b.offsets)
            self.assertEqual(len(a), 10)
            self.assertEqual(a.manifest, b.manifest)
            self.assertNotEqual(a.offsets, sorted(a.offsets))
            with self.assertRaisesRegex(ValueError, "overlap"):
                m.audit({"train": a.manifest, "dev": b.manifest})
            with self.assertRaisesRegex(ValueError, "Expected"):
                m.Documents(path, Foundation.labels, Foundation.all_labels, expected=52)
        self.assertEqual(m.text_hash("Ａ  B\n"), m.text_hash("a b"))

    def test_capped_jitter_gold_and_natural_negatives(self):
        foundation, row = Foundation(), toy_rows()[0]
        items = list(m.examples(row, foundation, 3))
        self.assertEqual(items, list(m.examples(row, foundation, 3)))
        self.assertEqual(len(items), 6)  # two natural + missing gold + three jitter
        self.assertEqual(Counter(y for _, y in items)[m.s.NONE], 5)
        expected = m.s.features(row["text"], (1, 6), foundation.propose(row["text"]))
        self.assertIn((expected, Foundation.labels[0]), items)
        self.assertEqual(len(list(m.examples(row, foundation, 0))), 3)

    def test_hashed_logits_and_selected_mode(self):
        import numpy as np
        import torch

        engine = m.Engine(Foundation(), width=128)
        with torch.no_grad():
            engine.weight.copy_(torch.arange(128 * 52).reshape(128, 52) / 10000)
            engine.bias[4] = 2
        matrix = engine.hasher.transform([{"number": 0.25, "category": "abc"}, {"bias": 1.0}])
        actual = m.logits(engine.weight, engine.bias, matrix, "cpu").detach().numpy()
        np.testing.assert_allclose(actual, matrix @ engine.weight.detach().numpy()
                                   + engine.bias.detach().numpy(), rtol=1e-5)
        with patch.object(m.s, "expand", side_effect=AssertionError("not selected")), \
                patch.object(m.s, "gold_set", side_effect=AssertionError("gold leaked")):
            scores = engine.score(" value ", "retype")
            self.assertEqual({k[:2] for k in scores}, set(engine.foundation.propose(" value ")))
            self.assertEqual(len(scores), 2)
        combined = engine.score(" value ", "combined")
        self.assertGreater(len(combined), 2)
        for a, b, _ in combined:
            self.assertTrue(any(abs(a - x) <= 2 and abs(b - y) <= 2
                                for x, y in engine.foundation.propose(" value ")))

    def test_fit_calibrate_metrics_and_checkpoint(self):
        import torch

        torch.set_num_threads(1)
        rows = Rows(toy_rows())
        with contextlib.redirect_stdout(io.StringIO()):
            engine, history = m.fit(rows, Foundation(), "cpu", epochs=1,
                                    batch_size=32, jitter_cap=2, width=128)
        self.assertEqual(set(history[0]["class_counts"]), set(Foundation.labels) | {m.s.NONE})
        grid = m.calibrate(engine, rows)
        self.assertEqual(set(grid), {"retype", "combined"})
        thresholds = dict(engine.thresholds)
        results = m.evaluate(engine, rows[:2])
        self.assertEqual(thresholds, engine.thresholds)
        self.assertEqual(set(results), set(m.MODES))
        self.assertEqual(len(results["rules"]["per_class"]), 51)
        meter = m.Metrics(Foundation.labels)
        meter.add(rows[0], m.s.gold_set(rows[0]))
        self.assertAlmostEqual(meter.report()["Q"], 1 / 51)
        self.assertEqual(meter.report()["exact_f1"], 1)
        engine.metadata = {"toy": True}
        with tempfile.TemporaryDirectory(dir="/tmp/kilo") as directory, \
                patch.object(m, "source_hashes", return_value={"toy": "fixed"}), \
                patch.object(m, "Foundation", return_value=Foundation()):
            path = Path(directory) / "model.pt"
            fingerprint = m.save(engine, path)
            restored = m.load(path)
            self.assertEqual(restored.fingerprint, fingerprint)
            self.assertEqual(restored.metadata, engine.metadata)
            self.assertEqual(engine.predict(" value ", "combined"),
                             restored.predict(" value ", "combined"))
            with self.assertRaises(FileExistsError):
                m.save(engine, path)
            with patch.object(m, "source_hashes", return_value={"changed": "yes"}), self.assertRaisesRegex(ValueError, "mismatch"):
                m.load(path)

    def test_final_is_frozen_and_only_reads_holdout(self):
        with tempfile.TemporaryDirectory(dir="/tmp/kilo") as directory:
            out = Path(directory)
            engine = SimpleNamespace(foundation=Foundation(), fingerprint="frozen", thresholds={},
                                     metadata={"size": 80000, "inputs": {
                                         "train": {"normalized_text_hashes": ["old"]}}})
            rows = SimpleNamespace(manifest={"normalized_text_hashes": ["new"]})
            with patch.object(m, "OUT", out), \
                    patch.object(m, "load", return_value=engine), \
                    patch.object(m, "Documents", return_value=rows) as documents, \
                    patch.object(m, "fit", side_effect=AssertionError("fit")), \
                    patch.object(m, "calibrate", side_effect=AssertionError("calibrate")), \
                    patch.object(m, "evaluate", return_value={}), \
                    patch.object(m.s, "runtime", return_value={}), \
                    contextlib.redirect_stdout(io.StringIO()):
                m.main(["--final", "--device", "cpu"])
            self.assertEqual(documents.call_count, 1)
            self.assertEqual(documents.call_args.args[0], out / "holdout.jsonl")
            report = json.loads((out / "80000/final-report.json").read_text())
            self.assertEqual(report["normalized_text_overlap"], {"train/final": 0})

    def test_cuda_toy_training_is_deterministic(self):
        import os

        import torch

        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        previous = torch.are_deterministic_algorithms_enabled()
        torch.use_deterministic_algorithms(True)
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                a, _ = m.fit(Rows(toy_rows()), Foundation(), "cuda", epochs=1,
                             batch_size=32, jitter_cap=1, width=128)
                b, _ = m.fit(Rows(toy_rows()), Foundation(), "cuda", epochs=1,
                             batch_size=32, jitter_cap=1, width=128)
            self.assertTrue(torch.equal(a.weight, b.weight))
            self.assertTrue(torch.equal(a.bias, b.bias))
            scores = a.score(" value ", "combined")
            self.assertEqual(scores, b.score(" value ", "combined"))
            a.to("cpu")
            cpu = a.score(" value ", "combined")
            self.assertEqual(scores.keys(), cpu.keys())
            for key in scores:
                self.assertAlmostEqual(scores[key], cpu[key], places=6)
        finally:
            torch.use_deterministic_algorithms(previous)

    def test_fit_cli_selects_exact_source_and_never_opens_final(self):
        for size in (80000, 1696):
            with self.subTest(size=size), tempfile.TemporaryDirectory(dir="/tmp/kilo") as directory:
                inputs = []

                def documents(path, *args, inputs=inputs, **kwargs):
                    inputs.append((path, kwargs))
                    return SimpleNamespace(manifest={"normalized_text_hashes": [str(path)]})

                engine = SimpleNamespace(thresholds={}, fingerprint="toy", width=65536)
                with patch.object(m, "OUT", Path(directory)), \
                        patch.object(m, "Foundation", return_value=Foundation()), \
                        patch.object(m, "Documents", side_effect=documents), \
                        patch.object(m, "fit", return_value=(engine, [])), \
                        patch.object(m, "calibrate", return_value={}), \
                        patch.object(m, "save"), patch.object(m, "load", return_value=engine), \
                        patch.object(m, "evaluate", return_value={}), \
                        patch.object(m.s, "runtime", return_value={}), \
                        contextlib.redirect_stdout(io.StringIO()):
                    m.main(["--size", str(size), "--device", "cpu"])
                self.assertEqual(len(inputs), 3)
                self.assertEqual(inputs[0], (
                    m.STRICT if size == 80000 else m.DATA / "fit.jsonl",
                    {"size": size, "expected": 81959 if size == 80000 else 1696}))
                self.assertEqual([p.name for p, _ in inputs[1:]], ["calibration.jsonl", "dev.jsonl"])
                self.assertEqual(engine.metadata["size"], size)

    def test_calibration_prefers_no_false_positives(self):
        rows = Rows(toy_rows())
        engine = SimpleNamespace(foundation=Foundation(), thresholds={})

        def score(text, mode):
            row = next(r for r in rows if r["text"] == text)
            return {next(iter(m.s.gold_set(row))): 0.9,
                    (0, 1, Foundation.labels[0]): 0.3}

        engine.score = score
        grid = m.calibrate(engine, rows)
        for mode, threshold in engine.thresholds.items():
            chosen = next(r for r in grid[mode] if r["threshold"] == threshold)
            self.assertEqual(chosen["FP"], 0)
            self.assertEqual(chosen["Q"], 1)
            self.assertEqual(chosen["exact_f1"], 1)


if __name__ == "__main__":
    unittest.main()
