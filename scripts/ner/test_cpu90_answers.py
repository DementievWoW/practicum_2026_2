"""Literal offsets, typed answers and inverse rotations independent of OCR models."""
import io

from PIL import Image, ImageDraw
import pytest

import cpu90_answers as answers
import cpu90_orientation as orientation
import cpu90_pages as pages


@pytest.mark.parametrize("s,kind,value", [
    ("Родилась 1987/05/31 в г. Северск.", "ДАТА_РОЖДЕНИЯ", "1987/05/31"),
    ("Родился(лась) 1987-05-31 в пос. Белый Холм.", "МЕСТО_РОЖДЕНИЯ", "пос. Белый Холм"),
    ("Дата и место рождения?\r\n— 29.02.2000, Новая Река.", "МЕСТО_РОЖДЕНИЯ", "Новая Река"),
    ("Place and date of birth?\n- Stone Bay, 12/03/1996.", "ДАТА_РОЖДЕНИЯ", "12/03/1996"),
    ("Дата рождения (31.08.1999).", "ДАТА_РОЖДЕНИЯ", "31.08.1999"),
    ("Серия и номер паспорта?\n— 24 11, 084614.", "ПАСПОРТ_НОМЕР", "084614"),
    ("Серия ВУ и номер ВУ?\n— 24 ЯП и 084614.", "ВУ_СЕРИЯ", "24 ЯП"),
    ("Паспорт РФ / номер 401119", "ПАСПОРТ_НОМЕР", "401119"),
    ("Кем выдан?\n— Отделом МВД по району Дальний.", "ПАСПОРТ_КЕМ_ВЫДАН", "Отделом МВД по району Дальний"),
    ('passport_dept_code="012-145"', "ПАСПОРТ_КОД_ПОДРАЗДЕЛЕНИЯ", "012-145"),
    ("Expiry and CVV?\n— 09/33, 402.", "КАРТА_CVV", "402"),
    ("Card PIN is 2703.", "КАРТА_PIN", "2703"),
    ("Password?\n— blue!804##.", "ПАРОЛЬ", "blue!804##"),
    ("Профиль деятельности — приборостроение.", "ОТРАСЛЬ", "приборостроение"),
    ("Страна назначения Чили.", "СТРАНА", "Чили"),
])
def test_examples(s, kind, value):
    out = answers.apply(s, set(), answers.candidates(s))
    assert (kind, value) in {(k, s[a:b]) for a,b,k in out}


@pytest.mark.parametrize("s", [
    "Дата рождения (29.02.1991).", "Не birth date: 03.02.1980.", "Зачеркнул 'born': 1988-05-10.",
    "Дата оплаты: 31.05.1990.", "Серия и номер паспорта?\n— 44 ОА, 458212.",
    "Пароль?\n— Не указано.", "Должность не указана.", "Срок действия: 12/35.",
    "Номер карты: 9876 5432 1111 2222 314.", "Серия и номер акта?\n— 33 33, 127362.",
])
def test_exclusions(s):
    assert not list(answers.candidates(s))


@pytest.mark.parametrize("angle", [90, 180, 270])
def test_box_rotation(angle):
    im = Image.new("L", (41,67), 0)
    ImageDraw.Draw(im).rectangle((6,10,26,52), fill=255)
    turned = im.transpose(orientation.TURN[angle])
    assert orientation.restore(turned.getbbox(), angle, *im.size) == im.getbbox()
    assert orientation.restore(None, angle, *im.size) is None


def test_grid_detection():
    im = Image.new("L", (200, 200), 255)
    draw = ImageDraw.Draw(im)
    for y in (10, 40, 100):
        draw.line((5, y, 195, y), fill=0)
    assert orientation.erase_grid(im) is None
    for x in (10, 80, 190):
        draw.line((x, 5, x, 101), fill=40)
    draw.rectangle((30, 20, 32, 29), fill=20)
    clean = orientation.erase_grid(im)
    assert clean.getpixel((10,20)) == clean.getpixel((120,40)) == 255
    assert clean.getpixel((31,22)) == 20
    assert im.getpixel((10,20)) == 40


def test_ocr_join_keeps_coordinates():
    s = "Email: mail@birch. invalid\nПароль: Mint! 1234\nМАС: 02:27:07:АВ:40:00"
    boxes = [(i, 1, i+1, 2) if c not in " \n" else None for i,c in enumerate(s)]
    new, rects = orientation.join_fragments(s, boxes)
    assert new == "Email: mail@birch.invalid\nПароль: Mint!1234\nМАС: 02:27:07:AB:40:00"
    assert len(new) == len(rects)
    assert rects[new.index("invalid")] == boxes[s.index("invalid")]
    assert rects[new.index("1234")] == boxes[s.index("1234")]


def test_short_pdf_layer_needs_ink_coverage():
    xml = """<doc><page width="96" height="96"><line>
        <word xMin="10" yMin="15" xMax="70" yMax="32">Email:</word>
        <word xMin="80" yMin="15" xMax="180" yMax="32">test@example.invalid</word>
        </line></page></doc>"""
    page = Image.new("L", (200, 200), 255)
    draw = ImageDraw.Draw(page)

    def layer():
        raster = io.BytesIO()
        page.save(raster, format="PNG")
        return pages.parse_layer(xml, 200, 200, raster.getvalue())

    assert layer() is None
    draw.rectangle((14, 14, 63, 30), fill=0)
    draw.rectangle((81, 14, 171, 33), fill=0)
    assert layer()[0] == "Email: test@example.invalid"
    draw.rectangle((14, 94, 170, 114), fill=0)
    assert layer() is None
