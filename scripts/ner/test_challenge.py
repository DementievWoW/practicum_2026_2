import collections
import unittest

from challenge import build
from corpus import LABELS


class ChallengeTest(unittest.TestCase):
    def test_offsets_unique_and_coverage(self):
        rows = list(build())
        self.assertEqual(len(rows), len({r["id"] for r in rows}))
        self.assertEqual(len(rows), len({r["text"] for r in rows}))
        counts = collections.Counter((r["language"], r["slice"]) for r in rows)
        self.assertTrue(all(ru == counts["en", subset]
                            for (lang, subset), ru in counts.items() if lang == "ru"))
        for lang in ("ru", "en"):
            for subset in ("free", "false_anchor", "ocr_noise"):
                self.assertEqual({e["type"] for r in rows if r["language"] == lang and r["slice"] == subset
                                  for e in r["entities"]}, set(LABELS))
        for row in rows:
            end = 0
            for e in row["entities"]:
                self.assertLessEqual(end, e["start"])
                self.assertLess(e["start"], e["end"])
                self.assertEqual(row["text"][e["start"]:e["end"]], e["value"])
                end = e["end"]
            if row["slice"] == "negative":
                self.assertFalse(row["entities"])


if __name__ == "__main__":
    unittest.main()
