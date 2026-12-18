import pytest

import cpu90_places as places


def extract(text, initial=(), **options):
    return places.apply(text, initial, places.candidates(text), **options)


def span(text, value, label):
    a = text.index(value)
    return a, a + len(value), label


@pytest.mark.parametrize("text, value, label", [
    ("Местность — мыс Лунный.", "мыс Лунный", "МЕСТОПОЛОЖЕНИЕ"),
    ("Мы уехали. Место сбора: остров Новый Свет.", "остров Новый Свет", "МЕСТОПОЛОЖЕНИЕ"),
    ("We travelled from Red Rock Bay.", "Red Rock Bay", "МЕСТОПОЛОЖЕНИЕ"),
    ("Регион Южная долина, почтовый индекс 000001.", "Южная долина", "МЕСТОПОЛОЖЕНИЕ"),
    ("Citizen of New Zealand since 2017.", "New Zealand", "СТРАНА"),
    ("Гражданство заявителя — Коста‑Рика.", "Коста‑Рика", "СТРАНА"),
    ("Адрес: ул. Грузовая, Старый Оскол.", "Старый Оскол", "ГОРОД"),
    ("000001 / г.\u00a0Астрахань / дом 51.", "г.\u00a0Астрахань", "ГОРОД"),
    ("Place of birth | пос. Новый Рассвет", "пос. Новый Рассвет", "МЕСТО_РОЖДЕНИЯ"),
    ("Он уроженец края Речных Зорь.", "края Речных Зорь", "МЕСТО_РОЖДЕНИЯ"),
    ("Birth date → [February 29, 2004]", "February 29, 2004", "ДАТА_РОЖДЕНИЯ"),
    ("We confirmed 2005-09-10 as the applicant’s DOB.", "2005-09-10", "ДАТА_РОЖДЕНИЯ"),
    ("Родилась 7\u202fиюля\u00a01989 года.", "7\u202fиюля\u00a01989 года", "ДАТА_РОЖДЕНИЯ"),
    ("Станкова Марина Павловна — заведующая архивом.", "заведующая архивом", "ДОЛЖНОСТЬ"),
    ("Пропуск мастеру цеха Борину Денису Петровичу.", "мастеру цеха", "ДОЛЖНОСТЬ"),
    ("Employee_position=\"senior research engineer\"", "senior research engineer", "ДОЛЖНОСТЬ"),
    ("В штате он бухгалтер.", "бухгалтер", "ДОЛЖНОСТЬ"),
    ("Фирма работает в отрасли «обработка сырья».", "обработка сырья", "ОТРАСЛЬ"),
    ("id;отрасль;контакт\n100;печать плакатов;111", "печать плакатов", "ОТРАСЛЬ"),
])
def test_original_offsets(text, value, label):
    assert extract(text) == {span(text, value, label)}


@pytest.mark.parametrize("text", [
    "Born 29 Feb 2003.", "Родился 2000-14-05.", "Birth date: 31 April 2001.",
    "Born 19 Aprİl 1950.", "Issue date: 2001-06-18.", "Не место рождения: Остров.",
    "Гражданство заявителя — неизвестно.", "Country | Unknown", "Not born in London.",
    "Слово «отрасль организации» пропуск.", "Nothing was entered under employee job title.",
    "Заявление на отпуск без содержания.", "Код ошибки 2717791.", "фонарь у дома 19.",
    "id;отрасль;сумма\n1;оплата", "Новая версия 10.02.2001 готова.",
])
def test_unrelated_or_missing(text):
    assert not extract(text)


def test_separate_fields_and_conflict_policy():
    text = "He was born in г. Новый Берег\non 29 Feb 2004."
    place = span(text, "г. Новый Берег", "МЕСТО_РОЖДЕНИЯ")
    date = span(text, "29 Feb 2004", "ДАТА_РОЖДЕНИЯ")
    wrong = span(text, "Новый Берег", "ГОРОД")
    assert extract(text, {wrong}) == {place, date}
    assert extract(text, {wrong}, replace=False) == {wrong, date}
    assert extract(text, {wrong}, skip="origins") == {wrong}
    assert extract(text, {place, date}) == {place, date}
    crossing = (place[0]-1, place[1], "ИМЯ")
    assert extract(text, {crossing}) == {crossing, date}


def test_trim_closing_bracket_only_on_the_same_field():
    text = "Supplier (industry: paper manufacturing)."
    sector = span(text, "paper manufacturing", "ОТРАСЛЬ")
    malformed = (sector[0], sector[1]+1, sector[2])
    assert extract(text, {malformed}) == {sector}
    unrelated = (sector[0], sector[1]+1, "ОРГАНИЗАЦИЯ")
    assert extract(text, {unrelated}) == {unrelated}
