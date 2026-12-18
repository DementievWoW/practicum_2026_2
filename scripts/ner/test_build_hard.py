import unittest

from build_hard import correct, parse


class HardTest(unittest.TestCase):
    def test_unicode(self):
        text, spans = parse("名: [[ИМЯ|Лев]] / [[ИМЯ|Лев]]", {"ИМЯ"})
        self.assertEqual(text, "名: Лев / Лев")
        self.assertEqual([(s["start"], s["end"]) for s in spans], [(3, 6), (9, 12)])

    def test_reject_bad_markup(self):
        for marked in ("[[X|abc]]", "[[ИМЯ| a]]", "[[ИМЯ|abc"):
            with self.assertRaises(ValueError):
                parse(marked, {"ИМЯ"})

    def test_extended_classes(self):
        self.assertEqual(
            correct("ocr", "age_login", "[[ЛОГИН|18]]", "возраст 18 лет"),
            "возраст [[ВОЗРАСТ|18 лет]]",
        )
        self.assertEqual(
            correct("docs", "company_inn_client_id", "[[ИНН_ЮЛ|000]]", "ID=000"),
            "ID=000",
        )
        self.assertEqual(
            correct("docs", "person_inn_client_id", "[[ИНН_ФЛ|000]]", "ID=000"),
            "ID=[[ID_КЛИЕНТА|000]]",
        )
