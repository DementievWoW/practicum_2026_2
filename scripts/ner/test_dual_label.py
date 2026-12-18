import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import dual_label as dl


class ExtendedLabels(unittest.TestCase):
    def test_inventory(self):
        schema = dl.extended_schema()
        self.assertEqual(list(schema)[:51], dl.LABELS)
        self.assertEqual(len(schema), 70)
        self.assertEqual({e["category"] for e in schema.values()}, set(dl.EXTRA))
        with self.assertRaises(ValueError):
            dl.decode("Lee", [[52, "Lee"]])

    def test_dual_export(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(dl, "OUT", Path(tmp)):
            for sub in ("input", "luna", "sol"):
                (dl.OUT / sub).mkdir()
            text = dl.encode([1, "Имя: Ann, middle name: Lee"]) + "\n"
            dl.publish(dl.OUT / "input/0000.jsonl", text)
            dl.publish(
                dl.OUT / "manifest.json",
                dl.encode(
                    [
                        {
                            "batch": "0000",
                            "refs": [["sample", 1, "en"]],
                            "sha256": dl.digest(text),
                        }
                    ]
                ),
            )
            for role in ("luna", "sol"):
                dl.publish(
                    dl.OUT / role / "0000.jsonl",
                    dl.encode([1, [[2, "Ann"], [52, "Lee"]]]),
                )
            dl.merge(None, dl.extended_schema())
            for name, expected in [
                ("official51", ["ИМЯ"]),
                ("consensus", ["ИМЯ", "MIDDLE_NAME"]),
            ]:
                row = json.loads((dl.OUT / f"{name}.jsonl").read_text())
                self.assertEqual([e["type"] for e in row["entities"]], expected)
                self.assertEqual(row["entities"][0]["category"], "Иные")
