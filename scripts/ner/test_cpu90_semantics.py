import pytest
import cpu90_semantics as semantics


@pytest.mark.parametrize("text, value, kind", [
    ("🍀 На обратной стороне моей карты стоит 062.", "062","КАРТА_CVV"),
    ("Мой CVC2 для неё — 407.", "407","КАРТА_CVV"),
    ("442 — защитный код моей карты.", "442","КАРТА_CVV"),
    ("На обороте карты рядом с подписью указан код 009.", "009","КАРТА_CVV"),
    ("The digits 430 are on the reverse of the card.", "430","КАРТА_CVV"),
    ("The card security box contains 9002.", "9002","КАРТА_CVV"),
    ("Card verification. The CVV underneath reads 331.", "331","КАРТА_CVV"),
    ("The terminal rejected card PIN 0374.", "0374","КАРТА_PIN"),
    ("Номер карты скрыт. ПИН, 0001, помню.", "0001","КАРТА_PIN"),
    ("🧭 47.6912° N, 3.4827° W.", "47.6912° N, 3.4827° W","ГЕОЛОКАЦИЯ"),
    ("GPS — S41.5717 E174.7042", "S41.5717 E174.7042","ГЕОЛОКАЦИЯ"),
    ("GPS\nN\u202f15.11 E 76.55", "N\u202f15.11 E 76.55","ГЕОЛОКАЦИЯ"),
    ("Сессионную пару sid=Fo9876.", "sid=Fo9876","COOKIE"),
    ("IBAN unavailable. BIC AGCTGB2M.", "AGCTGB2M","SWIFT"),
    ("Wallet ID: 004-8005161300", "004-8005161300","ЭСП"),
    ("The card ending date shows 01.2030.", "01.2030","КАРТА_СРОК"),
    ("Пользователь: silent_2.", "silent_2","ЛОГИН"),
])
def test_local_fields(text, value, kind):
    a = text.index(value)
    assert semantics.extend(text, set()) == {(a,a+len(value),kind)}


@pytest.mark.parametrize("text", [
    "При оплате картой пришёл код подтверждения 9004.",
    "Укажите ПИН телефона 0123 для перевода с карты.",
    "Платёж картой, одноразовый PIN 2222.", "The code on the back of the card is 100 USD.",
    "Это не CVV 044.", "Проверьте код с оборота 429887.", "Card PIN 4723 2024 2024 2024",
    "Карта: 4929 4824 0131 1283.", "Номер заказа 008, карта в пути.", "SIM PIN 1074",
    "GPS 90.01 N 82.40 W", "GPS S44.50 E181.00", "GPS 2.20 N 4.00 S", "User mail.box@example.test",
    "Номер карты 2000-3042-0912-4831. PIN требуется.", "Version 2.10.101.117.",
])
def test_reject_lookalikes(text):
    assert not semantics.extend(text, set())


@pytest.mark.parametrize("label,value,kind", [
    ("Build number is ", "10.0.5.11", "IP"), ("Версия ", "10.0.5.11", "ДОМ_КВАРТИРА"),
    ("Последовательность байт ", "02:1C:FF:20:EE:17", "MAC"),
    ("Timecode ", "15:31:22:05:10:01", "MAC"),
    ("Размеры панели ", "24.00003, 32.31891", "ГЕОЛОКАЦИЯ"),
    ("Изделие годно. Срок годности ", "01/33", "КАРТА_СРОК"),
    ("Квитанция ", "7218513", "КАРТА_CVV"),
    ("Получен одноразовый PIN ", "7231", "КАРТА_PIN"),
])
def test_reject_existing(label, value, kind):
    t = label+value
    assert not semantics.extend(t, {(len(label),len(t),kind)})


def test_separate_fields():
    t = "Version 2.0. IP address 192.0.2.1, card PIN 4200, SMS 1121."
    a = t.index("192")
    b = t.index("4200")
    orig = {(a,a+9,"IP")}
    assert semantics.extend(t, orig) == orig | {(b,b+4,"КАРТА_PIN")}


def test_dont_split_or_overlap():
    t = "CVV 314"
    kept = {(0,7,"ПАРОЛЬ")}
    assert semantics.extend(t,kept) == kept


def test_repeated_numeric_page():
    assert not semantics.extend("1234 " * 5000, set())


def test_preserve_long_pin_and_card_expiry():
    t = "Card slip: 4000 0000 0000 0002 | годен до 09/27\nPIN: 012345"
    a, b = t.index("09/27"), t.index("012345")
    keep = {(a,a+5,"КАРТА_СРОК"),(b,b+6,"КАРТА_PIN")}
    assert semantics.extend(t,keep) == keep
