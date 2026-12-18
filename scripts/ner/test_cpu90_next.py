"""Independent checks for field evidence, OCR coordinate transfer and resampling."""
import io
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

import cpu90_lengths as lengths
import cpu90_relations as relations
import cpu90_reread as lines
import cpu90_reserve_eval as evaluation


@pytest.mark.parametrize("text,label,value", [
    ("PIN карты: 4821.", "КАРТА_PIN", "4821"),
    ("Логин теперь frost-8.", "ЛОГИН", "frost-8"),
    ("Жетон: sky_demo-470.", "ТОКЕН", "sky_demo-470"),
    ("County: Blue Falls,", "МЕСТОПОЛОЖЕНИЕ", "Blue Falls"),
    ("House and unit: 5, apt 7", "ДОМ_КВАРТИРА", "5, apt 7"),
    ("Born on 1991-04-11 in Water Valley.", "МЕСТО_РОЖДЕНИЯ", "Water Valley"),
    ("Серия ВУ: 14 АА и номер 010127.", "ВУ_НОМЕР", "010127"),
    ("Пароль сменили на Veil.99!.", "ПАРОЛЬ", "Veil.99!"),
    ("Доставка: 192837, г. Рыбинск, ул. Садовая, дом 8", "ИНДЕКС", "192837"),
    ("Должность работника: механик.", "ДОЛЖНОСТЬ", "механик"),
    ("Карта. Expiry: 08/31", "КАРТА_СРОК", "08/31"),
])
def test_fields(text, label, value):
    res = relations.apply(text, set(), relations.candidates(text))
    assert (label, value) in {(k, text[a:b]) for a,b,k in res}


@pytest.mark.parametrize("text", [
    "login: user@example.org", "Не логин: rose-44", "Position: vacant.",
    "Date of birth: 2020-02-31", "Токен: слово", "Expiry: 08/31", "No login: alex_12",
    "Пароль новый на вводе", "Код подтверждения: 4821.", "Номер заказа: 010127.",
])
def test_no_local_evidence(text):
    assert not relations.apply(text, set(), relations.candidates(text))


def test_override_protects_unrelated_or_crossing_spans():
    text = "Серия ВУ: 14 АА и номер 010127."
    start = text.index("010127")
    target = (start, start+6, "ВУ_НОМЕР")
    for existing in {(start-1, start+6, "ИНДЕКС"), (start, start+6, "ПАСПОРТ_НОМЕР")}:
        base = {existing}
        spans = relations.apply(text, base, relations.candidates(text))
        assert existing in spans and target not in spans
        assert base == {existing}
    base = {(start, start+6, "ИНДЕКС")}
    assert target in relations.apply(text, base, relations.candidates(text))
    assert target not in relations.apply(text, base, relations.candidates(text), replace=False)


def test_alternate_ocr_failure(monkeypatch):
    im = Image.new("RGB", (110, 30))
    for reply in [SimpleNamespace(returncode=1), SimpleNamespace(returncode=0, stdout=b"<broken")]:
        monkeypatch.setattr(lines.subprocess, "run", lambda *a, **k: reply)
        assert lines.replace_line(im, "РIN: 0000", [(12, 4, 97, 16)]) is None


def test_replacement_email_keeps_original_prefix(monkeypatch):
    im = Image.new("RGB", (230, 60))
    s = "я: a@е.co"
    boxes = [(40+10*i, 20, 50+10*i, 36) for i in range(len(s))]
    response = "a@e.co"
    alternate = [(34+10*i, 4, 44+10*i, 20) for i in range(len(response))]
    monkeypatch.setattr(lines.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=0, stdout=b""))
    monkeypatch.setattr(lines.v3_ocr, "_parse_hocr", lambda x: (response, alternate))
    assert lines.replace_line(im, s, boxes) == ("я: a@e.co", boxes)


def test_suspect_lines_limited(monkeypatch):
    image = io.BytesIO()
    Image.new("RGB", (30, 30)).save(image, "PNG")
    assert not lines.suspect("ИНН 0000000000")
    assert not lines.suspect("PIN 1234")
    assert lines.suspect("РIN 1234")
    s = "РIN 1234\n"*6
    boxes = [None] * len(s)
    monkeypatch.setattr(lines, "replace_line", lambda *a: None)
    assert lines.reread(image.getvalue(), s, boxes) == (s, boxes, 4, 0)


def test_window_centres():
    class Fake:
        def spans(self, text):
            return [(i, i+1, {"type": "x"}) for i in range(len(text))]
    for n in (1, 4, 7, 9, 20):
        for overlap in (0, 1, 3):
            assert lengths.windowed(Fake(), "я"*n, 4, overlap) == lengths.whole(Fake(), "я"*n)


def test_paired_sampling():
    # Always perfect for the candidate and always zero for the baseline.
    counts = np.zeros((2, 2, 1, 2))
    counts[..., 1] = 2
    counts[1, :, :, 0] = 2
    rows = [("one", "family", counts), ("two", "family", counts)]
    for linked in (True, False):
        out = evaluation.compare(rows, 1, ("base", "new"), linked)
        assert out["delta_interval"] == [1, 1] and out["share_better"] == 1
        assert out["groups"] == 1 and out["valid"] == 10000
