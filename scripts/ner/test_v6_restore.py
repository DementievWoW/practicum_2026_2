"""Synthetic R1 tests; no control text or checkpoint inspection."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import c200_eval
import v6_restore as r


class RestoreTest(unittest.TestCase):
    def test_v3_sources_share_raw_and_unpublished_proposals_stay_ineligible(self):
        def candidate(a, b, publish):
            return SimpleNamespace(start=a, end=b, type="A", publish=publish)

        raw = [candidate(0, 3, True), candidate(4, 6, False)]
        field = [candidate(0, 3, True), candidate(4, 6, False)]
        lex = [candidate(7, 9, True)]
        with patch.object(r.pii_rules, "scan", return_value=iter(raw)) as scan, \
             patch.object(r.v3_fields, "proposals", return_value=iter(field)) as fields, \
             patch.object(r.v3_lexicon, "proposals", return_value=iter(lex)) as lexicon:
            result = r.predict("abcdefghij", None, None, ("A",), {}, "rules3")
        self.assertEqual(result, {(0, 3, "A"), (7, 9, "A")})
        scan.assert_called_once()
        self.assertIs(fields.call_args.args[1], lexicon.call_args.args[1])
        self.assertEqual(fields.call_args.args[1], raw)

    def test_main_refuses_to_overwrite_before_loading_models(self):
        with patch.object(r, "OUT") as out:
            out.exists.return_value = True
            with self.assertRaises(FileExistsError):
                r.main()

    def test_rules3_matches_original_pool_arbitration(self):
        for text in ("", "hello", "Email: person@example.com", "IBAN: GB82 WEST 1234 5698 7654 32"):
            pool = r.v3_run.pool(text)
            expected = r.v3_run.intervals({
                k: 1.0 if f.get("field_ok") or f.get("lex_ok") else .85
                for k, f in pool.items() if r.v3_run.eligible(f)}, .5)
            self.assertEqual(r.rules3(text, list(r.pii_rules.scan(text))), expected)

    def test_compat_preserves_old_prefilter_and_scores(self):
        old = SimpleNamespace(start=0, end=3, type="A")
        blocked, shared, sparse = (1, 2, "B"), (4, 5, "B"), (6, 8, "C")
        engine = SimpleNamespace(_e8=Mock(return_value={blocked, shared}),
                                 _sparse=Mock(return_value={shared, sparse}))
        seen = []

        def score(model, features):
            seen.append(features)
            return {s: .8 + .1 * f["sparse"] for s, f in features.items()}

        with patch.object(r.pii_rules, "scan", return_value=[old]), \
             patch.object(r.pii_rules, "select", return_value=[old]), \
             patch.object(r.c200_model, "scores", side_effect=score):
            original = c200_eval.evidence("abcdefghij", engine, None, ("A", "B", "C"))
            restored = r.evidence("abcdefghij", engine, None, ("A", "B", "C"), original[0])
        self.assertEqual(original[1:], restored)
        self.assertEqual(seen[:2], seen[2:])
        self.assertNotIn(blocked, restored[0])

    def test_integration_recovers_candidate_blocked_by_wrong_old_base(self):
        old = SimpleNamespace(start=0, end=4, type="A")
        recovered, fixed, conflict, adjacent = ((1, 3, "B"), (5, 7, "A"),
                                               (6, 8, "C"), (7, 9, "C"))
        engine = SimpleNamespace(_e8=Mock(return_value={recovered, conflict}),
                                 _sparse=Mock(return_value={recovered, adjacent}))
        thresholds = {"e8": .4, "sparse": .7}
        with patch.object(r.pii_rules, "scan", return_value=[old]) as scan, \
             patch.object(r.pii_rules, "select", return_value=[old]), \
             patch.object(r, "rules3", return_value={fixed}), \
             patch.object(r.c200_model, "scores", side_effect=lambda m, f: {s: .9 for s in f}):
            compat = r.predict("abcdefghij", engine, None, ("A", "B", "C"), thresholds, "compat")
            integrated = r.predict("abcdefghij", engine, None, ("A", "B", "C"), thresholds, "integration")
            e8 = r.predict("abcdefghij", engine, None, ("A", "B", "C"), thresholds, "v3_e8")
        self.assertEqual(scan.call_count, 3)  # exactly one scan per full route
        self.assertEqual(compat, {fixed, adjacent})
        self.assertEqual(integrated, {fixed, recovered, adjacent})
        self.assertEqual(e8, {fixed, recovered})
        self.assertEqual(engine._sparse.call_count, 2)

    def test_invalid_empty_and_strict_thresholds(self):
        engine = SimpleNamespace(_e8=Mock(return_value={(-1, 2, "A"), (0, 2, "X"), (0, 2, "A")}),
                                 _sparse=Mock(return_value=set()))
        with patch.object(r.c200_model, "scores", side_effect=lambda m, f: {s: .4 for s in f}):
            e8, sparse = r.evidence("abcd", engine, None, ("A",), set())
        self.assertEqual(e8, {(0, 2, "A"): .4})
        self.assertEqual(c200_eval.select(set(), e8, sparse, {"e8": .4, "sparse": .7}, "sparse"), set())
        engine._e8.reset_mock()
        self.assertEqual(r.evidence("  ", engine, None, ("A",), set()), ({}, {}))
        engine._e8.assert_not_called()
        with self.assertRaises(ValueError):
            r.predict("", engine, None, (), {}, "bad")

    def test_aggregate_deltas_and_uncached_full_route_timing(self):
        rows = [{"id": "toy", "text": "abcd", "entities": [
            {"start": 0, "end": 2, "type": "A"}]}]
        with patch.object(r, "predict", side_effect=lambda *args: (
                {(0, 2, "A")} if args[-1] == "integration" else set())) as predict:
            report = r.evaluate(rows, None, None, ("A",), r.ORIGINAL_THRESHOLDS)
        self.assertEqual(predict.call_count, 12)
        delta = report["deltas"]["integration-minus-compat"]
        self.assertEqual((delta["TP"], delta["FN"], delta["Q"]), (1, -1, 1))
        self.assertEqual(delta["per_class"]["A"]["FN"], -1)
        for result in report["routes"].values():
            self.assertTrue(result["latency"]["full_route"])
            self.assertFalse(result["latency"]["cached"])
            self.assertEqual(result["latency"]["samples"], 1)


if __name__ == "__main__":
    unittest.main()
