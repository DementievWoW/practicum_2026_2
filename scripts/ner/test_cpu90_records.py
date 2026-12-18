"""Offset and context checks for structured record cues."""
import pytest
import cpu90_records as records


def pairs(text, base=()):
    return {(k, text[a:b]) for a,b,k in records.apply(text, set(base), records.candidates(text))}


@pytest.mark.parametrize("s,kind,value", [
    ("Серия и номер ВУ / 77 АР 003001", "ВУ_СЕРИЯ", "77 АР"),
    ("ВУ: 31 АП и номер 111200.", "ВУ_НОМЕР", "111200"),
    ('passport_rf_series="32 11" number="112244"', "ПАСПОРТ_НОМЕР", "112244"),
    ("Паспорт РФ?\r\n— 13 53 № 119966.", "ПАСПОРТ_СЕРИЯ", "13 53"),
    ("Сфера деятельности?\n— производство одежды.", "ОТРАСЛЬ", "производство одежды"),
    ("Sector recorded as mining.", "ОТРАСЛЬ", "mining"),
    ("Born where?\n— дер. Светлое.", "МЕСТО_РОЖДЕНИЯ", "дер. Светлое"),
    ("место рождения: г. Тула\nПаспорт РФ 22 17 № 123321", "МЕСТО_РОЖДЕНИЯ", "г. Тула"),
    ("Birthplace = Green Hill\nWeb address = local", "МЕСТО_РОЖДЕНИЯ", "Green Hill"),
    ("The job title is senior analyst.", "ДОЛЖНОСТЬ", "senior analyst"),
    ("Страна       CA", "СТРАНА", "CA"),
    ("Срок действия карты   08/31.", "КАРТА_СРОК", "08/31"),
    ("Оклад сотрудника — 80 000 ₽ ежемесячно.", "ЗАРПЛАТА", "80 000 ₽ ежемесячно"),
    ("USERname: answer331", "ЛОГИН", "answer331"),
    ("IP-адрес 2001:db8:14::21.", "IP", "2001:db8:14::21"),
    ("паролем !wool52::aZ.", "ПАРОЛЬ", "!wool52::aZ"),
    ("ПИН карты?\n— 4319.", "КАРТА_PIN", "4319"),
    ("CVV карты             221", "КАРТА_CVV", "221"),
])
def test_exact(s, kind, value):
    assert (kind, value) in pairs(s)


@pytest.mark.parametrize("s", [
    "Паспорт РФ 35 14 № 0123456", "Логин: user77@example.com", "Не номер паспорта 123456",
    "Country: QQ", "Отрасль: не определена.", "Номер заявки 1234 123456.", "Должность и зарплата — не указаны.",
    "Use this under employee job title before closing the form.", "not a company sector field.",
    "MAC: 06:3C:BC:E1:B4:C0", "Сведения о рождении: 31/02/2003", "Код карты: 101",
    "OTP PIN: 1299", "Мой паспорт ТС: 71 02 111000", "Дата отправки 09.11.2025.",
])
def test_negative(s):
    assert not pairs(s)


def test_controlled_override():
    text = "Улица               проспект Славы"
    end = text.index(" Славы")
    wrong = (0, end, "УЛИЦА")
    assert pairs(text, [wrong]) == {("УЛИЦА", "проспект Славы")}
    other = (0, end, "ОРГАНИЗАЦИЯ")
    assert pairs(text, [other]) == {("ОРГАНИЗАЦИЯ", text[:end])}


def test_serialized_roles_do_not_cross_records():
    s = 'passport_rf_series="37 14" number="001111"\ndriver_license_series="55 НУ" number="001111"'
    assert pairs(s) == {("ПАСПОРТ_СЕРИЯ", "37 14"), ("ВУ_СЕРИЯ", "55 НУ"),
                        ("ПАСПОРТ_НОМЕР", "001111"), ("ВУ_НОМЕР", "001111")}
