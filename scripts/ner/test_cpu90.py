"""Focused tests independent of the model weights or E7 OCR cache."""
from collections import defaultdict

import numpy as np
import pytest

import cpu90_context as context
import cpu90_fields as fields
import cpu90_images as images
import cpu90_resample as resample
import v3_ocr as geometry


def values(text):
    return {(text[a:b], label) for a, b, label in context.extend(text, set())}


@pytest.mark.parametrize("text,label,expected", [
    ('🧭\r\n"passport_number": "010101", "city": "Port-au-Prince"', "ГОРОД", "Port-au-Prince"),
    ("Район\nКоординаты: -10.125, 179.741.", "ГЕОЛОКАЦИЯ", "-10.125, 179.741"),
    ("Кем выдан паспорт РФ: ОТДЕЛОМ МВД ПО Г. ТУЛЕ. Проверьте ещё раз.", "ПАСПОРТ_КЕМ_ВЫДАН",
     "ОТДЕЛОМ МВД ПО Г. ТУЛЕ"),
    ("Поле «имя» заполнили вчера. Given name: Ana.", "ИМЯ", "Ana"),
    ("Postal code: 12345-1234.", "ИНДЕКС", "12345-1234"),
    ("The note read [Avery] under surname.", "ФАМИЛИЯ", "Avery"),
    ("Банк: ПАО «Мой банк»", "БАНК", "ПАО «Мой банк»"),
    ("Счёт владельца: 40817 810 2 12345678901", "СЧЕТ", "40817 810 2 12345678901"),
    ("Account\nAPI key: abc_123456.", "ТОКЕН", "abc_123456"),
])
def test_fields(text, label, expected):
    assert (expected, label) in values(text)


@pytest.mark.parametrize("text", [
    "Координаты: 90.01, 50.23.", "Координаты: 40.12, -180.123.",
    "Номер заказа: 010101", "Срок годности: 12/24.", "Не номер паспорта РФ: 123456",
    "Второе имя: Jane. Код заказа: 010203.", "Имя: не указано.", "Фамилия: тест.",
    "Книгу назвали Банк «Маяк».", "Номер паспорта: 1234567", "PIN: 0000",
    "Отметка «второе личное имя» внесли [Лора].", "Вопрос о модели: 1.234, 5.678.",
    "", "a" * 25000,
], ids=lambda x: x[:30])
def test_reject(text):
    assert not values(text)


def test_same_value_different_roles():
    text = "Номер паспорта: 123456. Номер ВУ: 123456."
    assert context.extend(text, set()) == {
        (text.index("123456"), text.index("123456") + 6, "ПАСПОРТ_НОМЕР"),
        (text.rindex("123456"), text.rindex("123456") + 6, "ВУ_НОМЕР")}


def test_document_scope():
    text = "Паспорт РФ\nСерия: 76 41\nНомер: 987032\nВодительское удостоверение\nСерия: 01 АВ\nНомер: 902200"
    assert values(text) == {("76 41", "ПАСПОРТ_СЕРИЯ"), ("987032", "ПАСПОРТ_НОМЕР"),
                            ("01 АВ", "ВУ_СЕРИЯ"), ("902200", "ВУ_НОМЕР")}


def test_spans_never_become_global_replacements():
    text = "API key: test_014561. Логин: test_014561."
    base = {(9, 20, "ЛОГИН"), (text.rindex("test"), len(text) - 1, "ЛОГИН")}
    assert fields.variants(text, base)["add"] == base
    assert context.extend(text, base) == {(9, 20, "ТОКЕН"), (text.rindex("test"), len(text) - 1, "ЛОГИН")}
    assert (9, 20, "ЛОГИН") in base
    assert context.extend(text, {(7, 21, "URL")}) == {(7, 21, "URL")}


def test_original_offsets_at_long_tail():
    text = ("👋\r\n" + "x" * 24977 + "\n" + "Номер ВУ: 900112").rjust(25000)
    assert len(text) == 25000
    assert context.extend(text, set()) == {(24994, 25000, "ВУ_НОМЕР")}


def test_split_multiline():
    boxes = [(2, 0, 3, 5), (3, 1, 5, 6), None, (2, 8, 4, 12)]
    assert list(images.by_line("ab\nc", boxes, {(0, 4, "БАНК")})) == [
        ("БАНК", (2, 0, 5, 6)), ("БАНК", (2, 8, 4, 12))]


@pytest.mark.parametrize("end,matched", [(49, 0), (50, 1), (100, 1)])
def test_threshold_and_duplicates(end, matched):
    scores = images.Scores()
    scores.add([("X", (0, 100))], [("X", (0, end)), ("X", (0, end))], images.text_iou)
    scores.add([], [("UNKNOWN", (0, 10))], images.text_iou)
    assert scores.report()["micro"]["matched"] == matched
    assert scores.report()["Q_active"] == pytest.approx((end / 100) * matched / 3)


def test_matching_priorities():
    scores = defaultdict(lambda: [0, 0, 0, 0.0])
    weights = [[1, .5, 0], [0, 1, .5], [.5, 0, 0]]
    items = [("X", i) for i in range(3)]
    geometry._score(scores, items, items, lambda i, j: weights[i][j], .5)
    assert scores["X"] == [3, 3, 3, 1.5]


def test_resampling_keeps_clusters_and_drops_inactive_classes():
    row = np.array([[[1., 2.], [0, 0]], [[2., 2.], [0, 0]]])
    grouped = resample.aggregate([("a", "pair", row), ("b", "pair", row)], 1)
    assert len(grouped) == 1
    assert np.allclose(resample.macro(grouped), [[.5, 1.]])
