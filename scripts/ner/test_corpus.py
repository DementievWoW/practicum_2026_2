import unittest
from collections import Counter

from corpus import LABELS, generate


class CorpusTest(unittest.TestCase):
    def test_bilingual_disjoint_reproducible_spans(self):
        rows = list(generate(42, {"train": 250, "dev": 250, "test": 250}))
        self.assertEqual(rows, list(generate(42, {"train": 250, "dev": 250, "test": 250})))
        self.assertEqual(len(rows), len({row["text"] for row in rows}))
        families = {}
        values = {}
        for split in ("train", "dev", "test"):
            part = [r for r in rows if r["split"] == split]
            self.assertEqual(Counter(r["language"] for r in part), {"ru": 200, "en": 50})
            families[split] = {r["family_id"] for r in part}
            values[split] = set()
            for lang in ("ru", "en"):
                subset = [r for r in part if r["language"] == lang]
                self.assertEqual({e["type"] for r in subset for e in r["entities"]}, set(LABELS))
            for row in part:
                previous_end = 0
                for entity in row["entities"]:
                    start, end = entity["start"], entity["end"]
                    self.assertLessEqual(previous_end, start)
                    self.assertTrue(start < end <= len(row["text"]))
                    self.assertEqual(entity["value"], row["text"][start:end])
                    values[split].add((row["language"], entity["type"], entity["value"]))
                    previous_end = end
        for left, right in (("train", "dev"), ("train", "test"), ("dev", "test")):
            self.assertFalse(families[left] & families[right])
            self.assertFalse(values[left] & values[right])


if __name__ == "__main__":
    unittest.main()
