"""Small CPU integration checks. Run with scripts/ner on PYTHONPATH."""
import io
import unittest
from unittest.mock import patch

from PIL import Image, ImageDraw

import cpu90_runtime as runtime
from cpu90_candidate import context, log_fields, log_guard, structure, subtypes, tables
from cpu90_candidate.detector import Detector30b, horizontal, orientation, policy
from cpu90_candidate.reread import merge, reread


class TextTests(unittest.TestCase):
    def test_log_cues_with_original_offsets(self):
        for key in ["auth_user", "remote_user", "AUTH_USER", "auth_username", "authenticated_user"]:
            t = '📬\r\nstatus=403 Forbidden ' + key + '="Forbidden" ip=192.0.2.1'
            s = t.index("Forbidden")
            a = t.rindex("Forbidden")
            ip = (t.index("192"), len(t), "IP")
            expected = {(a, a + 9, "ЛОГИН"), ip}
            self.assertEqual(log_fields.adjust(t, [(s, s + 9, "ИМЯ"), ip]), expected)
            self.assertEqual(log_fields.adjust(t, expected), expected)

    def test_reject_weak_evidence(self):
        for text in ["auth_user=unknown status=401", "auth_user=None status=401",
                     "auth_user=test@example.net status=200", "auth_user=alex\nstatus=200",
                     "not_auth_user=alex status=200", "auth_user=alex", "auth_user=- method=GET"]:
            self.assertFalse(log_fields.adjust(text, []))
        line = "auth_user=alex status=200"
        self.assertEqual(log_fields.adjust(line, [(10, 14, "ТОКЕН")]), {(10, 14, "ТОКЕН")})

    def test_named_fields_and_code(self):
        text = "    return inference(input, output)"
        a = text.index("input")
        self.assertEqual(log_guard.rejection(text, (a, a+5, "ФАМИЛИЯ")), "code")
        for value in log_guard.VOCAB:
            prefix = "Логин: "
            self.assertIsNone(log_guard.rejection(prefix+value, (len(prefix), len(prefix+value), "ЛОГИН")))

    def test_structured_data(self):
        text = '"comment","CVV"\r\n"🐱, ""ok""","312"\r\n"312","312"'
        _, matches = structure.candidates(text)
        self.assertEqual(matches, {(i, i+3, "КАРТА_CVV") for i in [text.index("312"), text.rindex("312")]})
        self.assertFalse(structure.candidates('{"cvv":"123","CVV":"456"}')[1])
        self.assertFalse(structure.candidates("PIN,CVV\n4567,321,42")[1])
        self.assertTrue(context.titles())

    def test_vertical_table(self):
        text = "Имя\tМаша\r\nCVV\t351"
        self.assertEqual(tables.vertical(text), {(4, 8, "ИМЯ"), (14, 17, "КАРТА_CVV")})

    def test_detectors_do_not_relabel_each_other(self):
        self.assertIsNot(runtime.Detector, Detector30b)
        row = dict(id="test", text="auth_user=alex status=200")
        detector = Detector30b.__new__(Detector30b)
        detector.categories = runtime.categories()
        with patch.object(runtime.Detector, "spans", return_value=[]):
            self.assertEqual(runtime.Detector.text(runtime.Detector.__new__(runtime.Detector), row)["entities"], [])
            entities = detector.text(row)["entities"]
            self.assertEqual([(e["start"], e["end"], e["type"]) for e in entities], [(10, 14, "ЛОГИН")])
            self.assertEqual(set(entities[0]), {"start", "end", "type", "category", "confidence"})
            subtypes.validate(row["text"], [(e["start"],e["end"],e["type"]) for e in entities],
                              detector.categories)


class PageTests(unittest.TestCase):
    @staticmethod
    def page(count, operation=None):
        im = Image.new("L", (1110, 906), 255)
        draw = ImageDraw.Draw(im)
        for i in range(count):
            draw.rectangle((46, 30+i*34, 840, 48+i*34), fill=0)
        if operation is not None:
            im = im.transpose(operation)
        buf = io.BytesIO()
        im.save(buf, "PNG")
        return (buf.getvalue(), *im.size, None, True)

    def test_sideways_scan(self):
        for count, margin in [(3, 0), (22, .2)]:
            for op in [Image.Transpose.ROTATE_90, Image.Transpose.ROTATE_270]:
                page = self.page(count, op)
                self.assertEqual(policy(page), (False, 0))
                corrected, angle = horizontal(page)
                self.assertEqual(angle, 90)
                self.assertEqual(corrected[1:3], (1110, 906))
                self.assertEqual(policy(corrected), (True, margin))

    def test_bypass(self):
        raw, w, h, _, _ = self.page(3, Image.Transpose.ROTATE_270)
        for page in [(raw,w,h,None,False), (raw,w,h,("layer", []),True), (raw,512,512,None,True)]:
            self.assertEqual(horizontal(page), (page, 0))
            self.assertEqual(policy(page), (False, 0))

    def test_reverse_mapping(self):
        w,h = 906,1110
        for rect in [(0,0,w,h),(0,0,1,1),(w-2,h-2,w,h),(12,17,27,83)]:
            x,y,r,b = rect
            self.assertEqual(orientation.restore((y,w-r,b,w-x),90,w,h), rect)

    def test_second_pass(self):
        self.assertTrue(reread("Login: abcd", []))
        self.assertFalse(reread("abcd", [(0,4,{})]))
        primary = [{"bbox":[0,1,5,4]}]
        other = [{"bbox":[3,2,9,3]}, {"bbox":[5,1,10,4]}]
        self.assertEqual(merge(primary, other), primary + other[1:])


if __name__ == "__main__":
    unittest.main()
