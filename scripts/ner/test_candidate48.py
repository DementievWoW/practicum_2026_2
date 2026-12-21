"""Small-angle geometry, distinct from OCR quarter turns."""
import io
from pathlib import Path
import unittest
from unittest.mock import patch

from PIL import Image, ImageDraw

from cpu90_candidate import deskew, detector


def page(im, layer=None):
    raw = io.BytesIO()
    im.save(raw, "PNG")
    return raw.getvalue(), *im.size, layer, True


def lines():
    im = Image.new("L", (820, 540), 255)
    draw = ImageDraw.Draw(im)
    for i, y in enumerate(range(31, 490, 60)):
        for x in range(48 + 3*i, 752 - 17*i, 20):
            draw.rectangle((x, y + x % 3, x+12, y+14), fill=25)
    return im


class Deskew(unittest.TestCase):
    def test_signed_corrections_with_rotations(self):
        for tilt, turn in ((-12, 0), (7, 90), (2, 180), (-4, 270)):
            with self.subTest(tilt=tilt, turn=turn):
                im = lines().rotate(tilt + turn, expand=True, fillcolor=255)
                self.assertAlmostEqual(deskew.correction(im), -tilt, delta=0.25)

    def test_skip(self):
        for im in [lines(), Image.new("L", (600, 800), 255), Image.new("L", (800, 600), 0)]:
            p = page(im)
            output, angle = deskew.align(p)
            self.assertIs(output, p)
            self.assertEqual(angle, 0)
        for p in [(b"", 300, 450, None, False), (b"", 900, 600, ("A", []), True)]:
            self.assertIs(deskew.align(p)[0], p)

    def test_preserve_mild_tilt_and_scan_policy(self):
        p = page(lines())
        for angle in (-1.25, 0.75, 1.375):
            with self.subTest(angle=angle), patch.object(deskew, "correction", return_value=angle):
                result, correction = deskew.align(p)
                self.assertIs(result, p)
                self.assertEqual(correction, 0)

    def test_inverse_rotated_expanded_box(self):
        for angle in (-9.5, 6):
            with self.subTest(angle=angle):
                ink = Image.new("L", (651, 381))
                ImageDraw.Draw(ink).rectangle((31,121,304,142), fill=255)
                rotated = ink.rotate(-angle, expand=True)
                actual = deskew.restore(ink.getbbox(), angle, rotated.size, ink.size)
                for observed, expected in zip(actual, rotated.getbbox()):
                    self.assertLessEqual(abs(observed - expected), 1)
        self.assertIsNone(deskew.restore((0,0,4,4), 12, (100, 100), (160,160)))

    def test_detector_coordinates_once(self):
        cls = detector.Detector48b
        self.assertIs(cls.text, detector.Detector47a.text)
        obj = cls.__new__(cls)
        im = lines().rotate(7, expand=True, fillcolor=255)
        orig = page(im)
        aligned, angle = deskew.align(orig)
        self.assertNotEqual(angle, 0)
        raw = dict(bbox=[50,150,290,180], type="ИНДЕКС", confidence=.8, category="other")
        with patch.object(detector, "open_page", return_value=orig), patch.object(
            detector.Detector47a, "_read_page", return_value=[raw]
        ) as base:
            result = obj.image(Path("form.pdf"), 5)
            self.assertEqual(base.call_args.args[0][1:], aligned[1:])
            expected = deskew.restore(raw["bbox"], angle, orig[1:3], aligned[1:3])
            self.assertEqual(result, dict(id="form",page=5,entities=[dict(raw,bbox=expected)]))


if __name__ == "__main__":
    unittest.main()
