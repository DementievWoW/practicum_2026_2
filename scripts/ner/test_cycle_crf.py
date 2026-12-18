import json
import unittest
from collections import Counter
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

import cycle_crf


class CycleCrfTest(unittest.TestCase):
    def test_projection_and_decoding(self):
        text = "🟢 на А-Б Иван"
        offsets, features = cycle_crf._features(text)
        self.assertEqual(len(offsets), len(features))
        stats = Counter()
        entities = [dict(start=5, end=8, type="A"), dict(start=10, end=13, type="B")]
        tags = cycle_crf._targets(offsets, entities, {"A": 1, "B": 2}, len(text), stats)
        self.assertEqual(tags, ["O", "O", "B1", "I1", "I1", "B2"])
        self.assertEqual(stats["boundary_adjusted_entities"], 1)
        self.assertEqual(cycle_crf._decode(offsets, tags, {"1": "A", "2": "B"}),
                         {(5, 8, "A"), (9, 13, "B")})
        self.assertEqual(cycle_crf._decode([(0, 1), (2, 3), (3, 4)], ["I1", "I2", "B2"],
                                          {"1": "A", "2": "B"}),
                         {(0, 1, "A"), (2, 3, "B"), (3, 4, "B")})

    def test_train_and_reload_both_inventories(self):
        labels = cycle_crf._inventory(70)
        first, extension = labels[0], labels[-1]
        examples = [
            ("Привет! Фамилия: Тестов Синтетический.", "Тестов Синтетический", first),
            ("ОГРНИП: 000000000000000.", "000000000000000", extension),
        ]
        records = []
        expected = []
        for text, value, label in examples:
            start = text.index(value)
            end = start + len(value)
            expected.append({(start, end, label)})
            records.extend([dict(text=text, entities=[dict(start=start, end=end, type=label)])] * 8)
        records.append(dict(text=" \n\t", entities=[]))
        fixture = "\n".join(json.dumps(record, ensure_ascii=False) for record in records).encode()

        with TemporaryDirectory() as tmp:
            data = Path(tmp)
            (data / "train.jsonl").write_bytes(fixture)
            (data / "dev.jsonl").write_text("not JSON", encoding="utf-8")
            out = data / "export"
            for count in (51, 70):
                with redirect_stdout(StringIO()):
                    meta = cycle_crf.train(data, out, count, max_iterations=20)
                self.assertEqual(meta["labels"], labels[:count])
                self.assertEqual(meta["train_sha256"], sha256(fixture).hexdigest())
                self.assertEqual(meta["train"]["empty_rows"], 1)
                self.assertEqual(meta["train"]["excluded_entities"], 8 if count == 51 else 0)
                self.assertEqual(meta["model_bytes"], (out / f"model-{count}.crfsuite").stat().st_size)
            old, extended = cycle_crf.load(out, 51), cycle_crf.load(out, 70)
            self.assertEqual(old(examples[0][0]), expected[0])
            self.assertEqual(old(examples[1][0]), set())
            self.assertEqual(extended(examples[0][0]), expected[0])
            self.assertEqual(extended(examples[1][0]), expected[1])
            self.assertEqual(extended(" \t"), set())


if __name__ == "__main__":
    unittest.main()
