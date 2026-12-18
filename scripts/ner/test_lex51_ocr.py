import copy
import unittest

from lex51_ocr import corrupt


class OcrProbeTest(unittest.TestCase):
    def test_exact_offsets_and_noise_coverage(self):
        # Non-BMP prefix, a whitespace run crossed by gold boundaries, and
        # adjacent, overlapping and repeated surface forms.
        clean = "\U0001f4c4  \r\n\u041e\u041e\u041e  0018 ABCx ABCx"
        spans = [(4, 5), (5, 8), (8, 10), (10, 14), (5, 14), (15, 19), (20, 24)]
        entities = [{"start": s, "end": e, "type": "TEST", "value": clean[s:e]} for s, e in spans]
        coverage = set()
        for suffix in range(64):
            text = f"{clean} /{suffix}"
            [row] = corrupt([{"text": text, "entities": entities}])
            noisy = row["text"]
            edits = row["ocr_edits"]
            cursor = 0
            pieces = []
            for edit in edits:
                start, end = edit["start"], edit["end"]
                self.assertGreaterEqual(start, cursor)
                self.assertEqual(edit["before"], text[start:end])
                self.assertEqual(edit["after"], noisy[edit["new_start"]:edit["new_end"]])
                self.assertNotEqual(edit["after"], edit["before"])
                pieces.extend((text[cursor:start], edit["after"]))
                cursor = end
                if edit["kind"] == "split":
                    coverage.add("split")
                elif edit["after"] == "":
                    coverage.add("lost gap")
                elif edit["before"].isspace() and len(edit["before"]) > len(edit["after"]):
                    coverage.add("collapsed whitespace")
                elif {edit["before"], edit["after"]} in ({"0", "O"}, {"0", "\u041e"}):
                    coverage.add("digit")
                elif {edit["before"], edit["after"]} == {"O", "\u041e"}:
                    coverage.add("mixed script")
            self.assertEqual("".join(pieces) + text[cursor:], noisy)

            for entity, (start, end) in zip(row["entities"], spans):
                pos = start
                parts = []
                for edit in edits:
                    left, right = edit["start"], edit["end"]
                    if left < end and start < right:
                        self.assertTrue(start <= left < right <= end)
                        parts.extend((text[pos:left], edit["after"]))
                        pos = right
                expected = "".join(parts) + text[pos:end]
                self.assertTrue(expected)
                self.assertEqual(entity["start"], len(text[:start]) + sum(
                    len(edit["after"]) - len(edit["before"])
                    for edit in edits if edit["end"] <= start))
                self.assertEqual(noisy[entity["start"]:entity["end"]], expected)
                self.assertEqual(entity["value"], expected)
                self.assertEqual(entity["type"], "TEST")
        self.assertEqual(coverage, {"split", "lost gap", "collapsed whitespace", "digit", "mixed script"})

    def test_determinism_and_metadata(self):
        rows = [{"id": "a", "text": "0", "entities": [{"type": "TEST", "start": 0, "end": 1}]},
                {"id": "b", "text": "OOO  000", "entities": [], "supervised": ["TEST"]}]
        original = copy.deepcopy(rows)
        noisy = corrupt(iter(rows))
        self.assertEqual(noisy, corrupt(rows))
        self.assertEqual(noisy, corrupt(reversed(rows))[::-1])
        self.assertEqual(rows, original)
        self.assertIn(noisy[0]["text"], ("O", "\u041e"))
        self.assertEqual(noisy[0]["entities"], rows[0]["entities"])
        self.assertIsNot(noisy[0]["entities"][0], rows[0]["entities"][0])
        self.assertEqual(noisy[1]["supervised"], ["TEST"])

    def test_empty_unsupported_and_invalid_inputs(self):
        self.assertEqual(corrupt([]), [])
        self.assertEqual(corrupt([{"text": ""}, {"text": "!"}]),
                         [{"text": "", "ocr_edits": []}, {"text": "!", "ocr_edits": []}])
        for start, end in [(0, 0), (1, 0), (-1, 1), (0, 2), (0, 1.0), (False, 1)]:
            with self.subTest(start=start, end=end), self.assertRaises(ValueError):
                corrupt([{"text": "0", "entities": [{"start": start, "end": end}]}])
