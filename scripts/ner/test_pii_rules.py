"""Unit tests for the deterministic detectors.

    python3 -m unittest discover -s scripts/ner -p 'test_pii_rules.py'
"""
import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from pii_checks import iban_valid, inn_valid, luhn_valid, ogrn_valid, snils_valid  # noqa: E402
from pii_names import find_names  # noqa: E402
from pii_rules import JOB, JOB_HEADS, RULES, _FIELD_START, predict, scan  # noqa: E402
from reference_pipeline import CLASSES_FILE, read_classes  # noqa: E402

CLASSES = read_classes(CLASSES_FILE)


def spans(text):
    return [(text[item["start"]:item["end"]], item["type"]) for item in predict(text, CLASSES)]


def types(text):
    return {kind for _, kind in spans(text)}


def roles(text):
    """Name classes in text order."""
    return [kind for _, _, kind in sorted(find_names(text))]


class ScannerTest(unittest.TestCase):
    def test_prefilter_keeps_nested_labels(self):
        text = 'Родился в Казани; паспорт выдан: отдел; фамилия имя отчество: А Б В\n' \
               'НОМЕР_ТЕЛЕФОНА: 123; "first_name": "А"; user: user: test'
        expected = {m.start() for regex, _, _ in RULES for m in regex.finditer(text)}
        positions = {m.start() for m in _FIELD_START.finditer(text)}
        self.assertTrue(expected <= positions)
        self.assertIn(text.index('выдан'), positions)
        self.assertEqual(sum(c.rule == 'passport.issuer' for c in scan(text)), 1)

    def test_grouped_job_alternatives_preserve_priority(self):
        text = '\n'.join(JOB_HEADS.replace(r'[ \t]+', ' ').split('|')).upper()
        original = re.compile(rf'(?<![\w-])(?i:{JOB_HEADS})(?:-[а-яёa-z]+)?(?!\w)')
        self.assertEqual([m.span() for m in original.finditer(text)],
                         [m.span() for m in JOB.finditer(text)])


class ChecksumTest(unittest.TestCase):
    def test_inn(self):
        self.assertTrue(inn_valid("7426489930"))
        self.assertTrue(inn_valid("636996054638"))
        self.assertFalse(inn_valid("7426489931"))
        self.assertFalse(inn_valid("742648993"))

    def test_ogrn(self):
        self.assertTrue(ogrn_valid("1853467391787"))
        self.assertFalse(ogrn_valid("1853467391788"))
        self.assertFalse(ogrn_valid("0853467391787"))

    def test_snils(self):
        self.assertTrue(snils_valid("284-116-417 65"))
        self.assertFalse(snils_valid("284-116-417 66"))

    def test_luhn(self):
        self.assertTrue(luhn_valid("2202201355443"))
        self.assertFalse(luhn_valid("2202201355444"))

    def test_iban(self):
        self.assertTrue(iban_valid("AT753002867770678202"))
        self.assertTrue(iban_valid("ES06 6300 2128 8339 8854 5373"))
        self.assertFalse(iban_valid("AT753002867770678203"))
        self.assertFalse(iban_valid("AT75300286777067820"))


class FieldTest(unittest.TestCase):
    def test_label_and_value(self):
        text = "ИНН: 7426489930\nОГРН: 1853467391787\nБИК: 049977442"
        self.assertEqual(spans(text), [("7426489930", "ИНН_ЮЛ"), ("1853467391787", "ОГРН"), ("049977442", "БИК")])

    def test_underscore_and_quoted_labels(self):
        self.assertEqual(spans('{"snils": "284-116-417 65", "birth_date": "1971-05-22"}'),
                         [("284-116-417 65", "СНИЛС"), ("1971-05-22", "ДАТА_РОЖДЕНИЯ")])

    def test_plain_snils_in_field(self):
        self.assertEqual(spans('"snils": "28411641765"'), [("28411641765", "СНИЛС")])

    def test_value_without_label(self):
        text = "ИНН 7426489930, ОГРН 1853467391787, БИК 049977442, СНИЛС 284-116-417 65"
        self.assertEqual(spans(text), [("7426489930", "ИНН_ЮЛ"), ("1853467391787", "ОГРН"), ("049977442", "БИК"),
                                      ("284-116-417 65", "СНИЛС")])

    def test_longest_label_wins(self):
        self.assertEqual(spans("Р/счёт: 40703810130818879039"), [("40703810130818879039", "РАСЧЕТНЫЙ_СЧЕТ")])
        self.assertEqual(spans("к/с 30101810775824598442"), [("30101810775824598442", "КОРР_СЧЕТ")])

    def test_passport_series_and_number_are_separate(self):
        self.assertEqual(spans("Паспорт: 7124-282054"), [("7124", "ПАСПОРТ_СЕРИЯ"), ("282054", "ПАСПОРТ_НОМЕР")])

    def test_empty_and_placeholder_values(self):
        for text in ("Телефон: не указан", "Пароль: <secret>", "Логин: null", "Email: —"):
            self.assertEqual(spans(text), [], text)

    def test_salary_variants(self):
        for value in ("370 000 руб./мес.", "213 000,00 руб.", "3,5 млн руб.", "120000 руб", "5 500 $"):
            self.assertEqual(spans(f"Оклад: {value}"), [(value, "ЗАРПЛАТА")], value)

    def test_address_parts(self):
        text = "Юридический адрес: 375815, Россия, Пермский край, г.Пермь, ул. Мира д. 59, оф. 485"
        self.assertEqual(spans(text), [("375815", "ИНДЕКС"), ("Россия", "СТРАНА"), ("Пермский край", "МЕСТОПОЛОЖЕНИЕ"),
                                      ("г.Пермь", "ГОРОД"), ("ул. Мира", "УЛИЦА"), ("д. 59, оф. 485", "ДОМ_КВАРТИРА")])

    def test_street_names_with_numbers_and_honorifics(self):
        for street in ("улица 1905 года", "ул. 8 Марта", "ул. 50 лет Октября", "пр-т 60-летия Октября",
                       "улица им. Гагарина", "ул. Академика Королёва"):
            self.assertEqual(spans(f"Адрес: г. Омск, {street}, д. 1"),
                             [("г. Омск", "ГОРОД"), (street, "УЛИЦА"), ("д. 1", "ДОМ_КВАРТИРА")], street)

    def test_region_outside_address_is_not_published(self):
        self.assertNotIn("МЕСТОПОЛОЖЕНИЕ", types("Место рождения: с. Ивановка, Ивановский р-н, Ивановская обл."))
        self.assertEqual(spans("Регион: Пермский край"), [("Пермский край", "МЕСТОПОЛОЖЕНИЕ")])

    def test_entrepreneur_name_is_one_organisation(self):
        self.assertEqual(spans("— ИП Иванов Иван Иванович, ИНН 9430185286"),
                         [("ИП Иванов Иван Иванович", "ОРГАНИЗАЦИЯ"), ("9430185286", "ИНН_ЮЛ")])

    def test_quoted_organisation_forms(self):
        self.assertEqual(spans('Организация: ООО "Вектор"'), [('ООО "Вектор"', "ОРГАНИЗАЦИЯ")])
        self.assertEqual(spans("Банк: ПАО Банк «Северный»"), [("ПАО Банк «Северный»", "БАНК")])

    def test_cookie_header_variants(self):
        self.assertEqual(spans("Cookie header: gd_session=tHjO23gDFywIxpMHxREJ3fFtr1XEGklt1nsEaJMb"),
                         [("gd_session=tHjO23gDFywIxpMHxREJ3fFtr1XEGklt1nsEaJMb", "COOKIE")])


class ShapeTest(unittest.TestCase):
    def test_checksum_shapes_without_labels(self):
        text = "оплата 2202201355443 и IBAN AT753002867770678202, почта a.b@example.ru, адрес 10.251.176.220"
        self.assertEqual(spans(text), [("2202201355443", "КАРТА_PAN"), ("AT753002867770678202", "IBAN"),
                                      ("a.b@example.ru", "EMAIL"), ("10.251.176.220", "IP")])

    def test_invalid_checksums_are_dropped(self):
        self.assertEqual(spans("2202201355444, 7426489931, 1853467391788"), [])

    def test_version_and_class_names_are_not_addresses(self):
        for text in ("версия 1.2.3.4", "v. 10.0.0.1", "org.apache.commons.lang3", "User-Agent: okhttp/4.7.0"):
            self.assertEqual(spans(text), [], text)

    def test_digits_inside_longer_numbers(self):
        self.assertEqual(spans("счёт 40817810399320908049, тел 89261234567"), [("40817810399320908049", "СЧЕТ"),
                                                                                 ("89261234567", "ТЕЛЕФОН")])

    def test_bare_url_needs_a_known_tld_and_path_or_port(self):
        self.assertEqual(spans("docs-public.gdcloud.org/api/v1/objects/44418"),
                         [("docs-public.gdcloud.org/api/v1/objects/44418", "URL")])
        self.assertEqual(spans("lk.example.com:8080"), [("lk.example.com:8080", "URL")])
        self.assertEqual(spans("c.g.etl.ProcedureRunner"), [])

    def test_job_titles_need_context(self):
        self.assertEqual(spans("Должность: ведущий специалист"), [("ведущий специалист", "ДОЛЖНОСТЬ")])
        self.assertEqual(spans("Ваш персональный менеджер Татьяна"), [("персональный менеджер", "ДОЛЖНОСТЬ")])
        self.assertEqual(spans("position: QA-инженер"), [("QA-инженер", "ДОЛЖНОСТЬ")])
        self.assertEqual(spans("встреча с директором и бухгалтером"), [])


class NameTest(unittest.TestCase):
    def test_known_first_names(self):
        self.assertEqual(roles("Сидорова Лариса Геннадьевна"), ["ФАМИЛИЯ", "ИМЯ", "ОТЧЕСТВО"])
        self.assertEqual(roles("Илья Александрович Миронов"), ["ИМЯ", "ОТЧЕСТВО", "ФАМИЛИЯ"])

    def test_initials(self):
        self.assertEqual(roles("В.А. Иванова"), ["ИМЯ", "ОТЧЕСТВО", "ФАМИЛИЯ"])
        self.assertEqual(roles("Иванов И.О."), ["ФАМИЛИЯ", "ИМЯ", "ОТЧЕСТВО"])

    def test_unknown_first_name_next_to_a_surname(self):
        self.assertEqual(roles("Трубицыну Пимену"), ["ФАМИЛИЯ", "ИМЯ"])
        self.assertEqual(roles("Иеронима Шубина"), ["ИМЯ", "ФАМИЛИЯ"])

    def test_patronymic_position_settles_the_order(self):
        self.assertEqual(roles("Ксенофонт Ксенофонтович Гайдай"), ["ИМЯ", "ОТЧЕСТВО", "ФАМИЛИЯ"])
        self.assertEqual(roles("Добронравова Параскева Параскевичны"), ["ФАМИЛИЯ", "ИМЯ", "ОТЧЕСТВО"])

    def test_first_names_that_look_like_surnames(self):
        self.assertEqual(roles("Марина Смирнова"), ["ИМЯ", "ФАМИЛИЯ"])
        self.assertEqual(roles("Смирнова Марина"), ["ФАМИЛИЯ", "ИМЯ"])

    def test_honorifics_and_organisation_names_are_not_people(self):
        self.assertEqual(find_names("Академика Королёва"), [])
        self.assertEqual(find_names("Московский Кредитный"), [])
        self.assertEqual(find_names("Банк России"), [])

    def test_names_are_not_taken_from_addresses(self):
        self.assertEqual(spans("Проживаю по адресу г. Тобольск, ул. Академика Королёва д. 40"),
                         [("г. Тобольск", "ГОРОД"), ("ул. Академика Королёва", "УЛИЦА"), ("д. 40", "ДОМ_КВАРТИРА")])

    def test_anchored_field_uses_the_surname_shape(self):
        self.assertEqual(spans("Пользователь: Разумник Свечин"), [("Свечин", "ФАМИЛИЯ")])
        self.assertEqual(spans("Пользователь: Иеронима Шубина"), [("Иеронима", "ИМЯ"), ("Шубина", "ФАМИЛИЯ")])

    def test_a_label_in_front_of_the_name_does_not_hide_it(self):
        self.assertEqual(roles("Выдана Воронцову Аверьяну Ефстафьевичу"),
                         ["ФАМИЛИЯ", "ИМЯ", "ОТЧЕСТВО"])
        self.assertEqual(roles("Пациент: Пахомов Август Якубович"),
                         ["ФАМИЛИЯ", "ИМЯ", "ОТЧЕСТВО"])

    def test_a_verb_in_front_of_a_surname_is_not_a_first_name(self):
        self.assertEqual(roles("Выдана Воронцову"), ["ФАМИЛИЯ"])

    def test_unknown_first_name_in_front_of_a_patronymic(self):
        self.assertEqual(roles("Уважаемый Остромир Геннадиевич"), ["ИМЯ", "ОТЧЕСТВО"])

    def test_role_words_are_not_names(self):
        self.assertEqual(roles("Гражданин Рустам Юрьевич"), ["ИМЯ", "ОТЧЕСТВО"])

    def test_a_street_owns_the_words_inside_it(self):
        self.assertEqual(spans("проспект Льва Толстого"), [("проспект Льва Толстого", "УЛИЦА")])


if __name__ == "__main__":
    unittest.main()
