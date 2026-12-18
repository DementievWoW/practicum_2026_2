"""Synthetic-only evaluator checks; never load corpora or real checkpoints."""

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

import balance_eval as m


LABELS = tuple(f"TOY_{i:02}" for i in range(51))
TYPES = (*LABELS, "EXTRA")


def row(identity, spans=()):
    return {"id": identity, "family_id": identity, "text": f"abcdefghij {identity}",
            "entities": [{"start": a, "end": b, "type": k} for a, b, k in spans]}


def heads(types, shifts, entities=None, quality=0.):
    size = len(types)
    kinds = torch.full((size, len(TYPES)), -20.)
    start, end = torch.full((size, 5), -20.), torch.full((size, 5), -20.)
    for i, (kind, (da, db)) in enumerate(zip(types, shifts, strict=True)):
        kinds[i, kind] = 20.
        start[i, da + 2], end[i, db + 2] = 20., 20.
    return (torch.tensor(entities if entities is not None else [0.] * size), kinds,
            start, end, torch.full((size,), quality))


class ScoreTests(unittest.TestCase):
    def test_offsets_use_sorted_natural_candidates_and_keep_confidence(self):
        pool = {(4, 7): {"EXTRA"}, (1, 3): set()}
        foundation = SimpleNamespace(propose=Mock(return_value=pool))
        outputs = heads([0, 1], [(2, -1), (-2, 2)], [-1., 1.], -100.)
        model = Mock(return_value=outputs)
        with patch.object(m.n, "TYPES", TYPES), \
                patch.object(m.n, "matrix", side_effect=list), \
                patch.object(m.s.s, "features", side_effect=lambda text, ab, pool: ab), \
                patch.object(m.s.s, "gold_set", side_effect=AssertionError("gold leaked")), \
                patch.object(m.s.s, "expand", side_effect=AssertionError("jitter injected")):
            plain = m.score("abcdefghij", foundation, model, False)
            corrected = m.score("abcdefghij", foundation, model, True)
            outputs[-1].fill_(100.)
            self.assertEqual(corrected, m.score("abcdefghij", foundation, model, True))
        self.assertEqual(model.call_args.args[0], [(1, 3), (4, 7)])
        self.assertEqual(set(plain), {(1, 3, LABELS[0]), (4, 7, LABELS[1])})
        self.assertEqual(set(corrected), {(2, 9, LABELS[1])})
        self.assertEqual(corrected[2, 9, LABELS[1]], plain[4, 7, LABELS[1]])
        self.assertAlmostEqual(plain[1, 3, LABELS[0]], torch.tensor(-1.).sigmoid().item())
        self.assertEqual(pool, {(4, 7): {"EXTRA"}, (1, 3): set()})

    def test_offset_collisions_take_max_per_type_and_drop_invalid_spans(self):
        intervals = [(0, 2), (1, 4), (2, 4), (3, 5), (5, 6), (8, 10)]
        foundation = SimpleNamespace(propose=lambda text: dict.fromkeys(intervals, set()))
        outputs = heads([0, 0, 0, 1, 0, 0],
                        [(-1, 0), (1, 0), (0, 0), (-1, -1), (1, -1), (0, 1)],
                        [0., -1., 1., 0., 0., 0.])
        with patch.object(m.n, "TYPES", TYPES), \
                patch.object(m.n, "matrix", side_effect=list), \
                patch.object(m.s.s, "features", return_value={}):
            actual = m.score("abcdefghij", foundation, lambda _: outputs, True)
        self.assertEqual(set(actual), {(2, 4, LABELS[0]), (2, 4, LABELS[1])})
        self.assertAlmostEqual(actual[2, 4, LABELS[0]], torch.tensor(1.).sigmoid().item())

    def test_empty_pool_does_not_invoke_model_or_encoder(self):
        model = Mock(side_effect=AssertionError("model called"))
        with patch.object(m.n, "matrix", side_effect=AssertionError("encoded")):
            self.assertEqual(m.score("abc", SimpleNamespace(propose=lambda _: {}), model, True), {})

    def test_candidate_audit_distinguishes_interval_type_and_two_endpoints(self):
        spans = [(1, 3, LABELS[0]), (4, 6, LABELS[0]), (8, 10, LABELS[0])]
        foundation = SimpleNamespace(propose=lambda _: {(1, 3): {LABELS[1]},
                                                       (2, 4): {LABELS[0]}})
        self.assertEqual(m.candidate_audit([row("audit", spans)], foundation),
                         {"gold": 3, "exact_interval": 1,
                          "repairable_interval": 2, "exact_typed": 0})


class CalibrationAndMetricsTests(unittest.TestCase):
    def test_calibration_prefers_quality_and_breaks_ties_with_larger_threshold(self):
        rows = [row("positive", [(0, 2, LABELS[0])]), row("negative")]
        scores = [{(0, 2, LABELS[0]): .9}, {(0, 2, LABELS[0]): .4}]
        with patch.object(m.s, "GRID", (.1, .5, .8, .95)):
            self.assertEqual(m.calibrate(rows, scores, LABELS), .8)
        with self.assertRaises(ValueError):
            m.calibrate(rows, scores[:1], LABELS)

    def test_calibration_penalizes_false_positives_on_nonempty_documents(self):
        # With 51-class macro Q, an extra exact hit can lose to its FP penalty.
        gold = [(0, 2, LABELS[0]), (4, 6, LABELS[1])]
        scores = {(0, 2, LABELS[0]): .9, (4, 6, LABELS[1]): .4,
                  (8, 10, LABELS[0]): .4}
        with patch.object(m.s, "GRID", (.1, .5)):
            self.assertEqual(m.calibrate([row("positive", gold)], [scores], LABELS), .5)

    def test_51_projection_filters_before_wis_and_counts_new_empty_documents(self):
        original = [row("mixed", [(0, 4, LABELS[0]), (6, 8, "EXTRA")]),
                    row("extra-only", [(0, 4, "EXTRA")])]
        projected = [m.s.project(r, LABELS, set(TYPES)) for r in original]
        scores = {(0, 4, LABELS[0]): .8, (0, 8, "EXTRA"): .99}
        retained = m.restricted(scores, set(LABELS))
        self.assertEqual(scores[0, 8, "EXTRA"], .99)
        self.assertEqual(m.s.s.wis(retained, .1), {(0, 4, LABELS[0])})
        predictions = iter([{(0, 4, LABELS[0])}, {(1, 3, LABELS[1])}] * 2)
        with patch.object(m.time, "perf_counter_ns", side_effect=[0, 1_000_000, 2_000_000, 5_000_000]):
            report = m.measure(projected, lambda _: next(predictions), LABELS)
        self.assertEqual((report["TP"], report["FP"], report["FN"]), (1, 1, 0))
        self.assertEqual((report["empty"], report["empty_fp"]), (1, 1))
        self.assertEqual(report["exact_documents"], 1)
        self.assertAlmostEqual(report["Q"], 1 / 51)
        self.assertAlmostEqual(report["exact_f1"], 2 / 3)
        self.assertEqual(len(report["per_class"]), 51)
        self.assertEqual(report["documents"], 2)  # Warmup must not count.
        self.assertEqual(report["p50_ms"], 2.)
        self.assertEqual(report["p95_ms"], 3.)
        self.assertEqual(report["docs_s"], 500.)
        self.assertEqual(len(original[0]["entities"]), 2)

    def test_measure_reports_iou_quality_separately_from_exact_metrics(self):
        rows = [row("partial", [(0, 4, LABELS[0])]), row("miss", [(0, 4, LABELS[1])])]
        with patch.object(m.time, "perf_counter_ns", side_effect=[0, 1_000_000, 2_000_000, 3_000_000]):
            report = m.measure(rows, lambda _: {(0, 2, LABELS[0])}, LABELS)
        self.assertAlmostEqual(report["Q"], (1 / 3) / 51)
        self.assertEqual((report["TP"], report["FP"], report["FN"]), (0, 2, 2))
        self.assertEqual(report["exact_f1"], 0.)


class InputTests(unittest.TestCase):
    def verify(self, cal, final, training=(), digest="source"):
        expected = {"sha256": "source", "selected_sha256": "selected",
                    "normalized_text_hashes": [m.s.text_hash(t) for t in training]}
        previous = SimpleNamespace(metadata={"inputs": {"train": expected}})
        with patch.object(m.s, "load", return_value=previous), \
                patch.object(m.s, "file_hash", return_value=digest), \
                patch.object(m.n, "TYPES", (LABELS[0],)), \
                patch.object(m.n, "ALL", set(TYPES)):
            return m.verify_inputs(cal, final)

    def test_independent_inputs_return_selected_training_hash(self):
        self.assertEqual(self.verify([row("cal", [(0, 2, LABELS[0])])],
                                     [row("final", [(0, 2, LABELS[0])])]), "selected")

    def test_reject_training_text_duplicates_and_cross_split_family_overlap(self):
        cal, final = row("cal", [(0, 2, LABELS[0])]), row("final", [(0, 2, LABELS[0])])
        cases = [([cal], [final], [cal["text"].upper()]),
                 ([cal, {**cal, "id": "duplicate"}], [final], []),
                 ([cal], [{**final, "text": cal["text"].upper()}], []),
                 ([cal], [{**final, "family_id": cal["family_id"]}], [])]
        for left, right, training in cases:
            with self.subTest(left=len(left), training=bool(training)), \
                    self.assertRaisesRegex(ValueError, "overlap"):
                self.verify(left, right, training)

    def test_reject_changed_source_missing_types_and_invalid_spans(self):
        cal, final = row("cal", [(0, 2, LABELS[0])]), row("final", [(0, 2, LABELS[0])])
        with self.assertRaisesRegex(ValueError, "Training source"):
            self.verify([cal], [final], digest="changed")
        with self.assertRaisesRegex(ValueError, "lacks a type"):
            self.verify([row("empty")], [final])
        with self.assertRaisesRegex(ValueError, "Invalid entity"):
            self.verify([row("bad", [(-1, 2, LABELS[0])])], [final])

    def test_reject_overlapping_or_repeated_gold_intervals(self):
        final = row("final", [(0, 2, LABELS[0])])
        for spans in ([(0, 3, LABELS[0]), (2, 4, LABELS[0])],
                      [(0, 2, LABELS[0]), (0, 2, LABELS[0])]):
            with self.subTest(spans=spans), self.assertRaisesRegex(ValueError, "Overlapping"):
                self.verify([row("bad", spans)], [final])


class MainIsolationTests(unittest.TestCase):
    def test_main_calibrates_only_unshifted_calibration_and_reuses_thresholds(self):
        calibration = [row("calibration", [(0, 4, LABELS[0]), (6, 8, "EXTRA")])]
        final = [row("final-a", [(0, 4, LABELS[0])]), row("final-b")]
        model = Mock()
        model.cpu.return_value = model
        trainer = SimpleNamespace(load_checkpoint=Mock(return_value=(
            model, {"arm": "toy", "train": "selected", "types": TYPES})))
        foundation = SimpleNamespace(raw=lambda text: set())
        previous = SimpleNamespace(predict=lambda text, mode: set())

        def fake_score(text, foundation, model, offsets):
            if text == calibration[0]["text"]:
                self.assertFalse(offsets, "offset calibration would confound the ablation")
            shift = int(offsets)
            return {(shift, 4 + shift, LABELS[0]): .9, (6, 8, "EXTRA"): .7}

        def fake_measure(rows, predict, labels):
            self.assertEqual([r["text"] for r in rows], [r["text"] for r in final])
            self.assertTrue(all(e["type"] in labels for r in rows for e in r["entities"]))
            for r in rows:
                self.assertTrue(all(span[2] in labels for span in predict(r["text"])))
            return {"Q": 0.}

        with tempfile.TemporaryDirectory() as directory, \
                contextlib.ExitStack() as stack:
            out = Path(directory)
            stack.enter_context(patch.dict(sys.modules, {"balance_train": trainer}))
            stack.enter_context(patch.object(sys, "argv", ["balance_eval.py", "model.pt"]))
            stack.enter_context(patch.object(m, "OUT", out))
            stack.enter_context(patch.object(m.n, "LABELS", LABELS))
            stack.enter_context(patch.object(m.n, "TYPES", TYPES))
            stack.enter_context(patch.object(m.n, "ALL", set(TYPES)))
            stack.enter_context(patch.object(m.n, "rows", side_effect=lambda p:
                                           calibration if p.name == "calibration.jsonl" else final))
            stack.enter_context(patch.object(m, "verify_inputs", return_value="selected"))
            stack.enter_context(patch.object(m.s, "Foundation", return_value=foundation))
            stack.enter_context(patch.object(m.s, "load", return_value=previous))
            stack.enter_context(patch.object(m.s, "file_hash", return_value="toy-hash"))
            stack.enter_context(patch.object(m.s, "GRID", (.1, .5, .8, .95)))
            stack.enter_context(patch.object(m.torch, "set_num_threads"))
            stack.enter_context(patch.object(m, "candidate_audit", return_value={}))
            stack.enter_context(patch.object(m, "measure", side_effect=fake_measure))
            scoring = stack.enter_context(patch.object(m, "score", side_effect=fake_score))
            calibrating = stack.enter_context(patch.object(m, "calibrate", wraps=m.calibrate))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            m.main()
            report = json.loads((out / "report-by-arm.json").read_text())

        self.assertEqual(calibrating.call_count, 2)
        for call, labels in zip(calibrating.call_args_list, (TYPES, LABELS), strict=True):
            rows, predictions, actual_labels = call.args
            self.assertEqual([r["text"] for r in rows], [calibration[0]["text"]])
            self.assertEqual(actual_labels, labels)
            self.assertTrue(all(k[2] in labels for scores in predictions for k in scores))
        cal_calls = [c for c in scoring.call_args_list if c.args[0] == calibration[0]["text"]]
        self.assertEqual(len(cal_calls), 1)
        results = report["models"]["toy"]["results"]
        self.assertEqual(set(results), {"70-0", "70-1", "51-0", "51-1"})
        self.assertEqual(results["70-0"]["threshold"], .5)
        self.assertEqual(results["51-0"]["threshold"], .8)
        for scope in ("70", "51"):
            self.assertEqual(results[f"{scope}-0"]["threshold"], results[f"{scope}-1"]["threshold"])


if __name__ == "__main__":
    unittest.main()
