import pytest

import cpu90_pairs as pairs
import cpu90_glyphs as glyphs


def resolve(t, old=(), **kw):
    return pairs.apply(t, old, list(pairs.candidates(t)), **kw)


def values(t, output):
    return [(t[a:b], k) for a, b, k in sorted(output)]


@pytest.mark.parametrize("s,expected", [
    ("Паспорт получен, номер 345678, серия 34\u200912.", [("345678", "ПАСПОРТ_НОМЕР"), ("34\u200912", "ПАСПОРТ_СЕРИЯ")]),
    ("Passport no. 100200. Office code is 331‑632.", [("100200", "ПАСПОРТ_НОМЕР"), ("331‑632", "ПАСПОРТ_КОД_ПОДРАЗДЕЛЕНИЯ")]),
    ("Паспорт выдан ОТДЕЛОМ МВД РФ (район).", [("ОТДЕЛОМ МВД РФ", "ПАСПОРТ_КЕМ_ВЫДАН")]),
    ("Паспорт серии 1234 и ВУ серии 87 АВ за номером 654321.",
     [("1234", "ПАСПОРТ_СЕРИЯ"), ("87 АВ", "ВУ_СЕРИЯ"), ("654321", "ВУ_НОМЕР")]),
    ("Driver's license, series 98AD, number 112233.", [("98AD", "ВУ_СЕРИЯ"), ("112233", "ВУ_НОМЕР")]),
    ("ВУ\nномер\tсерия\r\n800010\t11 АС\r\n001234\t22 СЕ",
     [("800010", "ВУ_НОМЕР"), ("11 АС", "ВУ_СЕРИЯ"), ("001234", "ВУ_НОМЕР"), ("22 СЕ", "ВУ_СЕРИЯ")]),
    ('🙂 Импорт\r\npassword;enabled;login\r\n"AbC!1#";y;"m.ray9"',
     [("AbC!1#", "ПАРОЛЬ"), ("m.ray9", "ЛОГИН")]),
    ("card_number | expiry | CVC2 | PIN\n1111\u00a02222\u00a03333\u00a04444 | 12/27 | 019 | 0022",
     [("1111\u00a02222\u00a03333\u00a04444", "КАРТА_PAN"), ("12/27", "КАРТА_СРОК"),
      ("019", "КАРТА_CVV"), ("0022", "КАРТА_PIN")]),
    ("Паспорт / серия | номер\n88 19 | 832275", [("88 19", "ПАСПОРТ_СЕРИЯ"), ("832275", "ПАСПОРТ_НОМЕР")]),
    ("IBAN получателя DE89\u00a03704 0044 0532 0130 00.", [("DE89\u00a03704 0044 0532 0130 00", "IBAN")]),
    ("Позвонить +44\u202f20\u202f1234\u202f5678.", [("+44\u202f20\u202f1234\u202f5678", "ТЕЛЕФОН")]),
    ("Оставить в д.\u00a06, кв. 8.", [("д.\u00a06, кв. 8", "ДОМ_КВАРТИРА")]),
    ("Use light.day2 as your username.", [("light.day2", "ЛОГИН")]),
    ("Под учётным именем «sky-zero»", [("sky-zero", "ЛОГИН")]),
    ("API key [abc_1234567]", [("abc_1234567", "ТОКЕН")]),
    ("Пришёл cookie [accountId=test_001]", [("accountId=test_001", "COOKIE")]),
    ("Банк ПАО «Мой банк»", [("ПАО «Мой банк»", "БАНК")]),
    ("Manager Igor Romanovich Lisov.", [("Igor", "ИМЯ"), ("Romanovich", "ОТЧЕСТВО"), ("Lisov", "ФАМИЛИЯ")]),
])
def test_original_offsets(s, expected):
    assert values(s, resolve(s)) == expected


@pytest.mark.parametrize("s", [
    "Паспорт изделия / серия | номер\n45 21 | 876543",
    "Серия;номер\n12 АА;242424", "Паспорт транспортного средства серии 55 АА номер 776655",
    "Не паспорт серии 2211, номер 001122.", "Device passport number 123456.",
    "Внесены данные ВУ. Заказ номер 909090.", "Паспорт. Договор номер 000011.",
    "IBAN банка DE89 3704 0044 0532 0130 01", "Паспорт. Код 123456.", "Пароль не задан.",
    "Login: my_id@demo.invalid", "sales.order2@foo.com as your username", "логин неизвестен",
    "Номер: 2900188822334455", "Бонусная карта с номером 1234567890123456", "Срок истекает 01/26",
    "not login: example_01", "username,password\nuser_99", 'username,password\n"abc_01","abc,def!"',
    "username,active\nuser9,true", "код;ID\n092;222222", "Технический паспорт серии 4411.",
])
def test_no_guesses(s):
    assert not resolve(s)


def test_scoped_replacement_preserves_neighbors():
    s = "Карта с номером 1155 2244 3322 4411, CVV 847."
    a = s.index("1155")
    b = s.index("847")
    part = (a, a+4, "КАРТА_PIN")
    cvv = (b, b+3, "КАРТА_CVV")
    old = {part, cvv}
    assert resolve(s, old) == {(a, a+19, "КАРТА_PAN"), cvv}
    assert resolve(s, old, replace=False) == old == {part, cvv}
    assert resolve(s, old, skip="finance") == old


@pytest.mark.parametrize("s,k", [
    ("Серийный номер двигателя 4155822244441234", "КАРТА_PAN"),
    ("firmware_build=12.3.2.7", "IP"),
    ("номер протокола 0123456789", "ИНН_ЮЛ"),
])
def test_non_personal_field(s, k):
    old = {(max(s.rfind(" "), s.rfind("="))+1, len(s), k)}
    assert not resolve(s, old)
    assert resolve(s, old, skip="labels") == old


@pytest.mark.parametrize("s,k,v", [
    ("Карта. РАМ 1199 4433 8844 2211.", "КАРТА_PAN", "1199 4433 8844 2211"),
    ("РИМ карты 4321.", "КАРТА_PIN", "4321"),
    ("СУС 756 карты.", "КАРТА_CVV", "756"),
    ("MAC 10:11:43: 5А:bc:9a", "MAC", "10:11:43: 5А:bc:9a"),
    ("Зарплата составит 95 000 Р в месяц.", "ЗАРПЛАТА", "95 000 Р в месяц"),
    ("ТВАМ ВЕ62 5100 0754 7061.", "IBAN", "ВЕ62 5100 0754 7061"),
    ("БИК и SWIFT XYZBRU4ZXXX", "SWIFT", "XYZBRU4ZXXX"),
    ("Новое 000 «Камера»", "ОРГАНИЗАЦИЯ", "000 «Камера»"),
])
def test_ocr_only(s, k, v):
    assert values(s, glyphs.extend(s, set())) == [(v, k)]


@pytest.mark.parametrize("s", [
    "OTP SMS, РИМ карты 7733", "РИМ 1234", "Bonus loyalty card РАМ 1111222233334444",
    "Тариф 12 000 Р в месяц", "Отчёт 01:15:40:00:00:00", "номер 5500991122448811",
])
def test_ocr_guard(s):
    assert not glyphs.extend(s, set())


def test_height_filter_retains_width_and_skips_short_or_multiline():
    from cpu90_scan_eval import envelope
    row = [(i, 12, i+6, 22) for i in range(0, 68, 7)]
    noisy = [*row, (70, 5, 76, 33)]
    assert envelope(noisy) == (0, 12, 76, 22)
    assert envelope(noisy[-3:]) == (56, 5, 76, 33)
    assert envelope([*noisy, (0, 41, 5, 50)]) == (0, 5, 76, 50)
    assert envelope([None]) is None
