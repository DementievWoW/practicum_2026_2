"""Contract checks for the CPU field classifier. No model files are required."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from cpu90_candidate.detector import Detector46a, Detector47a
from cpu90_candidate.field_head import Head, features, merge, proposals


class Predictor:
    def __init__(self, label, p=1.0):
        self.label = label
        self.p = p

    def classify(self, key, value):
        return self.label, self.p


class FieldChecks(unittest.TestCase):
    def test_bad_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mlp.npz"
            path.write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "checksum"):
                Head(path, "0" * 64)

    def test_features_use_shape(self):
        self.assertEqual(features("code", "843594"), features("code", "429877"))
        self.assertIn("refusal", features("Отрасль", "Не скажу"))
        self.assertIn("metadata", features("Цвет поля отрасль", "Синий"))

    def test_guardrails(self):
        for text in ["Цвет поля отрасль: Синий", "Отрасль: не скажу", "Отрасль: скрыто",
                     '{"Отрасль": "Авиация", "Отрасль": "Банки"}',
                     "Зарплата: 10000", "Отрасль: Отрасль"]:
            with self.subTest(text=text):
                self.assertEqual(list(proposals(Predictor("ОТРАСЛЬ"), text, set())), [])
        self.assertEqual(list(proposals(Predictor("NONE"), "Отрасль: Авиация", set())), [])

    def test_preserve_coordinates(self):
        text = "🙋\r\nСфера деятельности: «Авиация»\r\n"
        start = text.index("Авиация")
        expected = {(start, start+7, "ОТРАСЛЬ")}
        for base in (set(), {(start,start+3,"ИМЯ")}):
            candidates = proposals(Predictor("ОТРАСЛЬ"), text, base)
            self.assertEqual(merge(base,candidates,.999), base or expected)

    def test_deterministic_conflicts(self):
        candidates = [(1,4,"А",.999), (2,4,"Б",1.), (4,8,"В",.99)]
        for order in [candidates, reversed(candidates)]:
            self.assertEqual(merge(set(),order,.999), {(2,4,"Б")})
        self.assertIs(Detector47a.image, Detector46a.image)

    def test_output_format_and_original_order(self):
        model = Detector47a.__new__(Detector47a)
        model.extra_head = Predictor("ОТРАСЛЬ")
        model.categories = {"ОТРАСЛЬ": "Общедоступные"}
        text = "Отрасль: Авиация\r\nИван"
        keep = dict(type="ИМЯ",category="Иные",start=text.index("Иван"),end=len(text),confidence=.85)
        with patch.object(Detector46a, "text", return_value={"id":"a","entities":[keep]}):
            out = model.text({"id":"a","text":text})
        self.assertEqual(out["entities"][1],keep)
        first = out["entities"][0]
        self.assertEqual(set(first), set(keep))
        self.assertEqual(text[first["start"]:first["end"]],"Авиация")


if __name__ == "__main__":
    unittest.main()
