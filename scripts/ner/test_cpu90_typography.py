import pytest

import cpu90_typography as ty


@pytest.mark.parametrize("text,label,value", [
    ("Оклад 119\u202f700 ₽/мес. до вычета", "ЗАРПЛАТА","119\u202f700 ₽/мес."),
    ("Annual salary: USD 84,900 per year.", "ЗАРПЛАТА","USD 84,900 per year"),
    ("Salary of €5400 monthly", "ЗАРПЛАТА","€5400 monthly"),
    ("Команда получает 45\u2009000 рублей в месяц.", "ЗАРПЛАТА","45\u2009000 рублей в месяц"),
    ("Card number: 0000\u00a00000\u00a01234\u00a04567", "КАРТА_PAN","0000\u00a00000\u00a01234\u00a04567"),
    ("Card valid thru: 5/29", "КАРТА_СРОК","5/29"),
    ("У карты истекает срок 07 / 29.", "КАРТА_СРОК","07 / 29"),
    ("Expiration on the payment card: DEC 2032", "КАРТА_СРОК","DEC 2032"),
    ("CVC(031)", "КАРТА_CVV","031"),
    ("Card PIN use 0012.", "КАРТА_PIN","0012"),
    ("Паспортная серия «00-98»", "ПАСПОРТ_СЕРИЯ","00-98"),
    ("Серия паспорта РФ 00\u202f23", "ПАСПОРТ_СЕРИЯ","00\u202f23"),
    ("Код подразделения паспорта 000‑459", "ПАСПОРТ_КОД_ПОДРАЗДЕЛЕНИЯ","000‑459"),
    ("ВУ серия 00–ЯЯ", "ВУ_СЕРИЯ","00–ЯЯ"),
    ("Driving permit no. is 000 017.", "ВУ_НОМЕР","000 017"),
    ("Passport issued by Passport Office of Meadow.", "ПАСПОРТ_КЕМ_ВЫДАН","Passport Office of Meadow"),
    ("Входит как blue.lantern, вечером.", "ЛОГИН","blue.lantern"),
    ("Cookie was key=violet_94;", "COOKIE","key=violet_94"),
    ("Password is «!purple clouds!»", "ПАРОЛЬ","!purple clouds!"),
    ("Password: mix?Test:77!", "ПАРОЛЬ","mix?Test:77!"),
    ("Укажите [42 00] в поле серия паспорта.", "ПАСПОРТ_СЕРИЯ","42 00"),
    ("Entered [Atlas!790] under sign-in password.", "ПАРОЛЬ","Atlas!790"),
    ("Emoji 🙂\r\nАдрес. Postal code is 010 400.", "ИНДЕКС","010 400"),
])
def test_original_slice(text,label,value):
    a = text.index(value)
    assert (a,a+len(value),label) in ty.apply(text,set(),ty.candidates(text))


@pytest.mark.parametrize("text", [
    "Salary field missing. Monthly price USD 8,000 per month.",
    "Зарплата неизвестна, аренда 35000 ₽/мес.",
    "Salary: unknown. Next record: 3500 USD per year.",
    "Карта получена 10/04/2025.",
    "Карта поставки, срок годности 09/28.",
    "Card expires 12/24/2029.",
    "Карта до 13/25.",
    "Промокод: 0047",
    "PIN use 0777", "Password is unknown", "Пароль: требуется",
    "Доставка 02/34, номер накладной 000987",
    "Не код подразделения 555‑555", "Без паспорта 00-12",
    "Почтовый индекс выпуска: 100099", "OTP card PIN 5555",
])
def test_reject(text):
    assert not list(ty.candidates(text))


def test_override_respects_other_types():
    text = "Пароль → [Lime!895]"
    i = text.index("[")
    assert ty.apply(text,{(i,len(text),"ПАРОЛЬ")},ty.candidates(text)) == {(i+1,len(text)-1,"ПАРОЛЬ")}
    other = {(i+1,len(text)-1,"ТОКЕН")}
    assert ty.apply(text,other,ty.candidates(text)) == other
