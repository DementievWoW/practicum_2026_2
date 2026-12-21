"""CPU checks for the additive text-only reader."""

import unittest
from unittest.mock import patch
from cpu90_candidate import anchor
from cpu90_candidate.detector import Detector30b, Detector40a
import cpu90_runtime


class AnchorTests(unittest.TestCase):
    def assert_field(self, text, value, kind):
        a = text.rindex(value)
        result = anchor.apply(text, set())
        self.assertIn((a, a + len(value), kind), result)
        self.assertEqual(anchor.apply(text, result), result)

    def test_numeric(self):
        for heading, kind in [
            ("Номер водительского удостоверения", "ВУ_НОМЕР"),
            ("Номер паспорта", "ПАСПОРТ_НОМЕР"),
            ("Почтовый индекс", "ИНДЕКС"),
        ]:
            self.assert_field(
                "🚗 055123\r\nСпросили — «" + heading + "»?\r\nОтвет — 055123",
                "055123",
                kind,
            )
        for key in [
            "Номер заказа",
            "Код товара",
            "login attempts",
            "password reset",
            "password_hash",
            "token expiry",
            "Номер строки",
        ]:
            self.assertFalse(anchor.apply("[" + key + "] Xk12889937we", set()))

    def test_original_offsets(self):
        self.assert_field(
            "📩\nEmail | Номер паспорта\n--- | ---\na@example.org | 056721",
            "056721",
            "ПАСПОРТ_НОМЕР",
        )
        self.assert_field(
            "Заполнено\nИмя\tОлег\r\nОтчество\tОлегович", "Олегович", "ОТЧЕСТВО"
        )
        self.assert_field(
            'SELECT 1\n"Password": "H3llo_world!"', "H3llo_world!", "ПАРОЛЬ"
        )

    def test_no_overwrite(self):
        text = "[Пароль] abc12345"
        a = text.index("abc")
        old = {(a, a + 6, "ЛОГИН")}
        self.assertEqual(anchor.apply(text, old), old)
        self.assertFalse(
            anchor.apply('{"password":"abc12345","Password":"abc12346"}', set())
        )
        self.assertFalse(
            anchor.apply(
                "Email | Номер паспорта\n--- | ---\n\na@example.org | 056721", set()
            )
        )

    def test_output_contract(self):
        detector = Detector40a.__new__(Detector40a)
        detector.categories = cpu90_runtime.categories()
        row = {"text": "[Пароль] abc12345", "id": "sample"}
        with patch.object(
            Detector30b, "text", return_value={"id": "sample", "entities": []}
        ):
            output = detector.text(row)
        self.assertEqual(set(output), {"entities", "id"})
        self.assertEqual(
            set(output["entities"][0]),
            {"start", "end", "type", "category", "confidence"},
        )
        self.assertIs(Detector40a.image, Detector30b.image)


if __name__ == "__main__":
    unittest.main()
