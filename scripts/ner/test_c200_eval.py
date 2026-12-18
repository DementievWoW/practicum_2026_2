"""Synthetic evaluator checks only; never load real controls or checkpoints."""

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import c200_eval as c

LABELS = tuple(f"T{i}" for i in range(51))
A, B, D = (0, 2, "T0"), (3, 5, "T1"), (6, 8, "T2")


def row(spans=(), identity="one", text="ab cd ef gh"):
    return {"id": identity, "family_id": "family-" + identity, "text": text,
            "entities": [{"start": a, "end": b, "type": k} for a, b, k in spans]}


def report(q=.1, fp=0, latency=1):
    return {"Q": q, "FP": fp, "latency": {"p95_ms": latency}}


class C200EvalTest(unittest.TestCase):
    def test_e8_evidence_consistent_even_when_sparse_agrees(self):
        engine = SimpleNamespace(_e8=Mock(return_value={A}),
                                 _sparse=Mock(return_value={A, B}))
        seen = []

        def score(model, features):
            seen.append(copy.deepcopy(features))
            return {s: .4 + .4 * f["sparse"] for s, f in features.items()}

        with patch.object(c.pii_rules, "scan", return_value=[]), \
             patch.object(c.pii_rules, "select", return_value=[]), \
             patch.object(c.c200_model, "scores", side_effect=score):
            full = c.evidence("ab cd ef", engine, None, LABELS)
            alone = c.evidence("ab cd ef", engine, None, LABELS, sparse=False)
        self.assertEqual(full[1], alone[1])
        self.assertEqual(seen[0], seen[2])
        self.assertEqual(seen[0][A]["type:T0|sparse"], 0)
        self.assertEqual(full[2], {B: .8})
        engine._sparse.assert_called_once()

    def test_protect_e8_and_rules_before_sparse_wis(self):
        rule = (0, 1, "T0")
        e8 = {(2, 4, "T1"): .6, (0, 2, "T2"): .99}
        sparse = {(1, 5, "T3"): 1., (4, 6, "T4"): .7,
                  (0, 1, "T5"): 1.}
        thresholds = {"e8": .5, "sparse": .5}
        protected = c.select({rule}, e8, sparse, thresholds, "e8")
        combined = c.select({rule}, e8, sparse, thresholds, "sparse")
        self.assertEqual(protected, {rule, (2, 4, "T1")})
        self.assertEqual(combined, protected | {(4, 6, "T4")})
        with self.assertRaises(ValueError):
            c.select(set(), {}, {}, thresholds, "bad")

    def test_calibration_spends_residual_cap_not_two_caps(self):
        # E8's false positive scores higher than its TP. Keep the useful E8
        # addition first, then reject sparse's FP against the exhausted budget.
        rows = [row([A, B])]
        e8_bad, sparse_bad = (9, 10, "T0"), (10, 11, "T1")
        evidence = (set(), {A: .8, e8_bad: .9}, {B: .8, sparse_bad: .6})
        with patch.object(c, "evidence", return_value=evidence), \
             patch.object(c, "GRID", (0., .5, .7, 1.)):
            thresholds, result = c.calibrate(rows, None, None, LABELS, extra_fp=1)
        self.assertEqual(thresholds, {"e8": .7, "sparse": .7})
        self.assertEqual(result["fp_cap"], 1)
        selected = c.select(*evidence, thresholds, "sparse")
        self.assertEqual(selected, {A, B, e8_bad})
        # If sparse cannot get its TP without another FP, it must stay off.
        evidence = (set(), {A: .8, e8_bad: .9}, {B: .8, sparse_bad: .9})
        with patch.object(c, "evidence", return_value=evidence), \
             patch.object(c, "GRID", (0., .5, .7, 1.)):
            thresholds, _ = c.calibrate(rows, None, None, LABELS, extra_fp=1)
        self.assertEqual(thresholds, {"e8": .7, "sparse": 1.})

    def test_zero_budget_e8_first_can_disable_sparse(self):
        rows = [row([A])]
        evidence = (set(), {A: .8}, {B: .9})
        with patch.object(c, "evidence", return_value=evidence):
            thresholds, result = c.calibrate(rows, None, None, LABELS, extra_fp=0)
        self.assertEqual(c.select(*evidence, thresholds, "sparse"), {A})
        self.assertEqual(result["fp_cap"], 0)

    def test_metrics_q51_exact_fp_empty_and_full_route_latency(self):
        # Half-overlap is Q credit, never an exact TP. TYPE70 is not scored.
        rows = [row([A]), row([], "empty")]
        calls = []

        def prediction(text, engine, verifier, labels, thresholds, route):
            calls.append(route)
            return {(0, 1, "T0"), (6, 8, "TYPE70")}

        ticks = iter([0., .001, 1., 1.003] * 3)
        with patch.object(c, "predict", side_effect=prediction), \
             patch.object(c, "evidence", return_value=(set(), {}, {})), \
             patch.object(c.time, "perf_counter", side_effect=lambda: next(ticks)):
            result = c.evaluate(rows, None, None, LABELS, {"e8": .5, "sparse": .5})
        self.assertEqual(len(calls), 12)  # two warmups + two timed per route
        for metrics in result["routes"].values():
            self.assertEqual(len(metrics["per_class"]), 51)
            self.assertAlmostEqual(metrics["Q"], (1 / 3) / 51)
            self.assertEqual(metrics["exact_f1"], 0)
            self.assertEqual(metrics["FP"], 2)
            self.assertEqual(metrics["empty_fp"], 1)
            self.assertAlmostEqual(metrics["latency"]["p50_ms"], 2)
            self.assertAlmostEqual(metrics["latency"]["p95_ms"], 3)
            self.assertTrue(metrics["latency"]["full_route"])
            self.assertFalse(metrics["latency"]["cached"])

    def test_available_tps_distinguish_blocked_sparse(self):
        conflicting = (1, 3, "T2")
        rows = [row([A, B, conflicting])]
        evidence = (set(), {A: .9}, {B: .9, conflicting: .99})
        with patch.object(c, "predict", return_value=set()), \
             patch.object(c, "evidence", return_value=evidence):
            result = c.evaluate(rows, None, None, LABELS, {"e8": .5, "sparse": .5})
        self.assertEqual(result["available_new_tps"], {
            "e8_new_tp": 1, "sparse_only_new_tp": 2,
            "sparse_compatible_new_tp": 1, "selected_e8_new_tp": 1,
            "selected_sparse_new_tp": 1})

    def test_promotion_all_gates_and_e8_comparison(self):
        routes = {"rules": report(.1, 5), "e8": report(.2, 15, 6),
                  "sparse": report(.3, 15, 6)}
        self.assertEqual(c.promotion({"routes": routes})["selected_route"], "sparse")
        for field, value in (("FP", 16), ("Q", .2), ("latency", {"p95_ms": 6.01})):
            trial = copy.deepcopy(routes)
            trial["sparse"][field] = value
            self.assertEqual(c.promotion({"routes": trial})["selected_route"], "e8")
        routes["e8"] = report(.1, 5)
        routes["sparse"] = report(.1, 5)
        self.assertEqual(c.promotion({"routes": routes})["selected_route"], "rules")

    def test_split_guards_and_control_validation(self):
        first = row([A])
        for changed in ({"id": "one"}, {"family_id": "family-one"},
                        {"text": " AB  CD EF GH "}):
            other = {**row([], "two", "different"), **changed}
            with self.assertRaises(ValueError):
                c.audit_splits([first], [other])
        c.audit_splits([first], [row([], "two", "different")])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "toy.jsonl"
            path.write_text(json.dumps(first) + "\n", encoding="utf-8")
            self.assertEqual(c.load_rows(path, set(LABELS)), [first])
            with self.assertRaises(FileExistsError):
                c.save_json(path, first)
            bad = Path(tmp) / "bad.jsonl"
            bad.write_text(json.dumps({**first, "entities": [
                {"start": -1, "end": 2, "type": "T0"}]}) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                c.load_rows(bad, set(LABELS))

    def test_frozen_hashes_thresholds_and_decision_verified(self):
        dev = {"routes": {r: report() for r in c.ROUTES}}
        frozen = {"format": 1, "policy": c.POLICY, "labels": list(LABELS),
                  "hashes": {"sparse.pt": "hash"}, "thresholds": {"e8": .5, "sparse": .7},
                  "dev": dev, "decision": c.promotion(dev)}
        with patch.object(c, "fingerprints", return_value={"sparse.pt": "hash"}):
            c.verify(frozen, Path("unused"), LABELS)
            for change in ({"hashes": {}}, {"thresholds": {"e8": float("nan"), "sparse": .5}},
                           {"decision": {}}, {"labels": []}):
                with self.assertRaises(ValueError):
                    c.verify({**frozen, **change}, Path("unused"), LABELS)

    def test_explicit_final_uses_only_blind_rows_and_no_recalibration(self):
        dev = {"routes": {r: report() for r in c.ROUTES}}
        frozen = {"format": 1, "policy": c.POLICY, "labels": list(LABELS),
                  "hashes": {"x": "hash"}, "thresholds": {"e8": .5, "sparse": .7},
                  "dev": dev, "decision": c.promotion(dev),
                  "split_keys": {s: c.split_keys([row([], s, s)]) for s in ("cal", "dev")}}
        fake_torch = SimpleNamespace(set_num_threads=Mock(), set_num_interop_threads=Mock())
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            c.save_json(directory / "frozen.json", frozen)
            with patch.dict(sys.modules, {"torch": fake_torch,
                            "c200_train": SimpleNamespace(load_engine=Mock(return_value=object()))}), \
                 patch.object(c.scraber80, "inventory", return_value=(LABELS, set(LABELS))), \
                 patch.object(c, "DIRECTORY", directory), \
                 patch.object(c, "fingerprints", return_value={"x": "hash"}), \
                 patch.object(c, "load_rows", return_value=[row([], "blind", "blind")]) as load, \
                 patch.object(c, "calibrate", side_effect=AssertionError("no recalibration")), \
                 patch.object(c, "evaluate", return_value={}) as evaluate, \
                 patch("joblib.load", return_value=object()):
                c.main(["final"])
                load.assert_called_once_with(directory / "blind.jsonl", set(LABELS))
                self.assertEqual(evaluate.call_args.args[-1], frozen["thresholds"])
                self.assertTrue((directory / "final-report.json").exists())
        with self.assertRaises(SystemExit):
            c.main([])

    def test_freeze_uses_cal_dev_only_and_persists_decision(self):
        fake_torch = SimpleNamespace(set_num_threads=Mock(), set_num_interop_threads=Mock())
        cal = [row([], f"cal{i}", f"cal{i}") for i in range(406)]
        dev = [row([], "dev", "dev")]
        results = {"routes": {r: report() for r in c.ROUTES}}
        thresholds = {"e8": .7, "sparse": .8}
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(sys.modules, {"torch": fake_torch,
                            "c200_train": SimpleNamespace(load_engine=Mock(return_value=object()))}), \
                 patch.object(c.scraber80, "inventory", return_value=(LABELS, set(LABELS))), \
                 patch.object(c, "DIRECTORY", Path(tmp)), \
                 patch.object(c, "fingerprints", return_value={"x": "hash"}), \
                 patch.object(c, "load_rows", side_effect=[cal, dev]) as load, \
                 patch.object(c, "calibrate", return_value=(thresholds, {})) as calibrate, \
                 patch.object(c, "evaluate", return_value=results) as evaluate, \
                 patch("joblib.load", return_value=object()):
                c.main(["freeze"])
            self.assertEqual([call.args[0].name for call in load.call_args_list],
                             ["cal.jsonl", "dev.jsonl"])
            self.assertIs(calibrate.call_args.args[0], cal)
            self.assertEqual([call.args[0] for call in evaluate.call_args_list], [cal, dev])
            frozen = json.loads((Path(tmp) / "frozen.json").read_text(encoding="utf-8"))
            self.assertEqual(frozen["thresholds"], thresholds)
            self.assertEqual(frozen["decision"]["selected_route"], "rules")
            self.assertEqual(frozen["hashes"], {"x": "hash"})
            self.assertEqual(set(frozen["split_keys"]), {"cal", "dev"})

    def test_fingerprints_pin_artifacts_and_every_split_as_bytes(self):
        with patch.object(c.scraber80, "file_hash", return_value="hash") as digest:
            hashes = c.fingerprints(Path("toy"))
        for name in ("sparse.pt", "verifier.joblib", "manifest.json", "cal.jsonl",
                     "dev.jsonl", "blind.jsonl", "pilot_E8", "labels"):
            self.assertIn(name, hashes)
        self.assertIn(Path("toy/blind.jsonl"), [call.args[0] for call in digest.call_args_list])


if __name__ == "__main__":
    unittest.main()
