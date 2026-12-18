from collections import Counter
import unittest

from corpus_hard import augment
from corpus_c1 import train_rows


class HardCorpusTest(unittest.TestCase):
    def test_span_integrity_and_balanced_augmentation(self):
        counts = Counter()
        for row in train_rows(42):
            hard = augment(row)
            self.assertEqual(row["id"], hard["id"])
            self.assertEqual(bool(row["entities"]), bool(hard["entities"]))
            self.assertEqual([e["type"] for e in row["entities"]], [e["type"] for e in hard["entities"]])
            counts[hard["language"], hard["augmentation"]] += 1
            end = 0
            for e in hard["entities"]:
                self.assertLessEqual(end, e["start"])
                self.assertEqual(hard["text"][e["start"]:e["end"]], e["value"])
                end = e["end"]
        for lang, n in (("ru", 25600), ("en", 6400)):
            self.assertEqual(sum(v for (language, _), v in counts.items() if lang == language), n)
            for mode in ("hard_negative", "false_anchor", "ocr", "free_context"):
                self.assertGreater(counts[lang, mode], n * 0.06)
            self.assertEqual(counts[lang, "hard_negative"], n // 10)


if __name__ == "__main__":
    unittest.main()
