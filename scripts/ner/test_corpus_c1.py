import collections
from pathlib import Path
import tempfile
import unittest

from corpus import DEFAULT_SIZES, LABELS, generate
from corpus_c1 import build


class CorpusC1Test(unittest.TestCase):
    def test_train_only_changes(self):
        with tempfile.TemporaryDirectory() as path:
            result = build(Path(path) / "c1", 42)
        train = result["splits"]["train"]
        self.assertEqual(train["documents"], {"ru": 25600, "en": 6400})
        self.assertEqual(train["without_entities"], {"ru": 2560, "en": 640})
        for lang in ("ru", "en"):
            self.assertGreaterEqual(train["families"][lang], 8)
            values = train["distinct_values"][lang]
            self.assertEqual(set(values), set(LABELS))
            self.assertGreaterEqual(min(values.values()), 8)
        baseline = collections.Counter(row["split"] for row in generate(42, DEFAULT_SIZES))
        self.assertEqual(sum(result["splits"]["dev"]["documents"].values()), baseline["dev"])


if __name__ == "__main__":
    unittest.main()
