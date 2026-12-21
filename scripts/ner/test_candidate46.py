"""Geometry checks for page rotation inside OCR, including nested PDF transforms."""
from pathlib import Path
import unittest
from unittest.mock import patch

from cpu90_candidate import detector
from cpu90_candidate.detector import Detector41a, Detector46a, orientation
from test_candidate41 import words


class RotatedColumns(unittest.TestCase):
    def setUp(self):
        self.text, self.glyphs = words([
            ("Пароль", 10, 0), ("Логин", 180, 0),
            ("J2xABcd7", 10, 30), ("name91", 180, 30),
        ])

    def detect(self, angle, *, cls=Detector46a, pdf_turn=False, native=False):
        w, h = (100, 300) if angle in (90, 270) else (300, 100)
        layer = (self.text, self.glyphs) if native else None
        current = (b"", w, h, layer, pdf_turn or native)
        source = (b"", h, w, None, True) if pdf_turn else current
        model = cls.__new__(cls)
        model.categories = {"ПАРОЛЬ": "Иные", "ЛОГИН": "Иные"}
        model.spans = lambda *a, **k: []
        with (
            patch.object(detector, "open_page", return_value=source),
            patch.object(detector, "horizontal", return_value=(current, 90 if pdf_turn else 0)),
            patch.object(detector.reread, "reread", return_value=False),
            patch.object(detector.page_fields, "improve", side_effect=lambda t, spans, c: spans),
            patch.object(orientation, "read_aligned", return_value=(self.text, self.glyphs, angle)) as read,
        ):
            result = model.image(Path("form.pdf" if current[-1] else "form.png"), 0)
            self.assertEqual(read.call_count, int(not native))
        return {e["type"]: e["bbox"] for e in result["entities"]}

    def test_all_ocr_rotations(self):
        for angle, password, login in [
            (0, [10, 30, 66, 40], [180, 30, 222, 40]),
            (90, [60, 10, 70, 66], [60, 180, 70, 222]),
            (180, [234, 60, 290, 70], [78, 60, 120, 70]),
            (270, [30, 234, 40, 290], [30, 78, 40, 120]),
        ]:
            with self.subTest(angle=angle):
                self.assertEqual(self.detect(angle), {"ПАРОЛЬ": password, "ЛОГИН": login})

    def test_outer_pdf_turn_applies_exactly_once(self):
        self.assertEqual(self.detect(180, pdf_turn=True), self.detect(270))

    def test_old_and_new_frames(self):
        self.assertIs(Detector41a.text, Detector46a.text)
        self.assertEqual(self.detect(90, cls=Detector41a), {})
        self.assertEqual(self.detect(0, cls=Detector41a), self.detect(0))
        self.assertEqual(self.detect(0, native=True), self.detect(0))

    def test_original_read_contract(self):
        with patch.object(orientation, "read_aligned", return_value=("A ", [(1, 2, 8, 11), None], 90)):
            self.assertEqual(orientation.read(b"", 30, 50, False), ("A ", [(19, 1, 28, 8), None]))


if __name__ == "__main__":
    unittest.main()
