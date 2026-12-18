"""Handwritten toy rows only: no data, model, inventory, or CRF loading."""

import copy
import unittest
from unittest.mock import patch

import none_targets as m
import scraber80


class Foundation:
    def __init__(self, pool=()):
        self.pool = dict(pool)

    def propose(self, text):
        return self.pool


def row(text, *entities):
    return {"id": "toy", "text": text, "entities": [
        {"start": a, "end": b, "type": label} for a, b, label in entities]}


class Tests(unittest.TestCase):
    def intervals(self, document, pool=()):
        with patch.object(m.s, "features", side_effect=lambda text, ab, pool: {"ab": ab}):
            return list(m.samples(document, Foundation(pool)))

    def test_exact_all_70_types_not_projected(self):
        text = " ".join(["value"] * 70)
        document = row(text, *((6 * i, 6 * i + 5, f"CLASS_{i}") for i in range(70)))
        result = self.intervals(document)
        exact = [item for item in result if item[2:] == (0, 0, 1.0)]
        self.assertEqual(len(exact), 70)
        self.assertEqual({item[1] for item in exact}, {f"CLASS_{i}" for i in range(70)})
        self.assertLessEqual(len(result), 140)
        self.assertTrue(all(item[1] is not None for item in result))

    def test_natural_preferred_signed_corrections_and_iou(self):
        document = row("xx abcdef yy", (3, 9, "EXTRA_70"))
        result = self.intervals(document, {(2, 8): {"WRONG"}, (0, 12): set()})
        self.assertEqual(result[0], ({"ab": (3, 9)}, "EXTRA_70", 0, 0, 1.0))
        self.assertEqual(result[1][:4], ({"ab": (2, 8)}, "EXTRA_70", 1, 1))
        self.assertAlmostEqual(result[1][4], 5 / 7)
        # A three-character correction is outside the head's output range.
        result = self.intervals(document, {(0, 9): set()})
        self.assertEqual(result[1][0]['ab'], (2, 9))
        self.assertEqual(result[1][2:4], (1, 0))

    def test_jitter_bounded_valid_and_deterministic(self):
        for text, a, b in [("abcd", 0, 4), (" x ", 1, 2), ("x", 0, 1)]:
            document = row(text, (a, b, "TYPE"))
            result = self.intervals(document)
            self.assertEqual(result, self.intervals(document))
            for features, label, ds, de, iou in result[1:]:
                x, y = features["ab"]
                self.assertTrue(0 <= x < y <= len(text))
                self.assertLessEqual(max(abs(ds), abs(de)), 2)
                self.assertGreaterEqual(iou, .5)
                self.assertEqual((x + ds, y + de), (a, b))
        self.assertEqual(len(result), 1)

    def test_multiple_and_other_partials_masked(self):
        document = row("abcd efgh", (0, 4, "A"), (5, 9, "B"))
        pool = {(0, 9): set(), (0, 1): set(), (4, 6): set()}
        result = self.intervals(document, pool)
        self.assertFalse(any(f["ab"] in pool for f, *_ in result))
        self.assertFalse(any(label is None for _, label, *_ in result))

    def test_negative_cues_cap_and_uncertain_mask(self):
        text = "{{TOKEN}}; ${FIELD}; <VALUE>; {{OTHER}}; mystery"
        spans = [(0, 9), (11, 19), (21, 28), (30, 39), (41, 48)]
        result = self.intervals(row(text), {ab: set() for ab in reversed(spans)})
        self.assertEqual([f["ab"] for f, *_ in result], spans[:3])
        self.assertTrue(all(item[1:] == (None, 0, 0, 0.0) for item in result))
        self.assertEqual(self.intervals(row("mystery"), {(0, 7): set()}), [])

    def test_context_is_explicit_local_and_not_a_value_allowlist(self):
        for prefix, value, votes, accepted in [
            ("encoding: ", "utf-8", set(), True),
            ("device model: ", "InventedWidget-Z", set(), True),
            ("", "SOFTWARE", {"SWIFT"}, True),
            ("", "SOFTWARE", {"PERSON"}, False),
            ("", "QZXWERTY", {"SWIFT"}, False),
            ("name: ", "InventedWidget-Z", set(), False),
            ("encoding: utf-8; name: ", "mystery", set(), False),
        ]:
            with self.subTest(prefix=prefix, value=value):
                ab = (len(prefix), len(prefix + value))
                result = self.intervals(row(prefix + value), {ab: votes})
                self.assertEqual(bool(result), accepted)

    def test_gold_overrides_cue_and_blocks_extra_class_negatives(self):
        text = "{{TOKEN}} mystery"
        result = self.intervals(row(text, (0, 9, "EXTRA_70")),
                                {(0, 9): set(), (1, 8): set(), (10, 17): set()})
        self.assertTrue(all(label == "EXTRA_70" for _, label, *_ in result))
        self.assertEqual(len(result), 2)

    def test_empty_fallback_only_safe_words_outside_all_proposals(self):
        text = "the and this is for mystery"
        result = self.intervals(row(text))
        self.assertEqual(len(result), 3)
        self.assertEqual([text[f["ab"][0]:f["ab"][1]] for f, *_ in result],
                         ["the", "and", "this"])
        result = self.intervals(row(text), {(0, 12): set()})
        self.assertEqual([f["ab"] for f, *_ in result], [(13, 15), (16, 19)])
        self.assertEqual(self.intervals(row("mystery ZX_123 and@example.invalid")), [])
        self.assertEqual(self.intervals(row("the.invalid and/path for:unknown")), [])
        self.assertFalse(any(label is None for _, label, *_ in
                             self.intervals(row(text, (20, 27, "EXTRA_70")))))

    def test_features_use_unmodified_natural_pool_no_provenance(self):
        document = row("xx abcdef yy", (3, 9, "TYPE"))
        foundation = Foundation({(2, 8): {"WRONG"}})
        before = copy.deepcopy((document, foundation.pool))
        result = list(m.samples(document, foundation))
        for feature, _, ds, de, _ in result:
            self.assertEqual(feature, m.s.features(document["text"], (3 - ds, 9 - de),
                                                  foundation.pool))
            self.assertFalse(any("gold" in key or "injected" in key for key in feature))
        self.assertEqual((document, foundation.pool), before)

    def test_real_foundation_propose_without_initialization_or_data(self):
        foundation = object.__new__(scraber80.Foundation)
        foundation.labels = ("TYPE",)
        foundation.crf = None
        foundation.pool = lambda text, crf: []
        result = list(m.samples(row("encoding: utf-8"), foundation))
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0][1:], (None, 0, 0, 0.0))

    def test_invalid_gold_rejected(self):
        for document in [row("abc", (-1, 2, "A")), row("abc", (0, 4, "A")),
                         row("abc", (0, 2, "A"), (0, 2, "B"))]:
            with self.assertRaises(ValueError):
                self.intervals(document)


if __name__ == "__main__":
    unittest.main()
