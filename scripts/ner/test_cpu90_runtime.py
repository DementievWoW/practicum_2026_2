import pytest

import cpu90_links
import cpu90_pages
import cpu90_precision
import cpu90_prose
import cpu90_runtime as runtime


def test_catalogue():
    labels = runtime.categories()
    assert len(labels) == 51 and labels["БИК"] == "Общедоступные"
    assert labels["ПАСПОРТ_НОМЕР"] == "Иные"


def test_pages_preserve_empty_lines_and_clip():
    boxes = [[-1, 0, 3, 5], None, None, [3, 20, 12, 36]]
    results = runtime.project([(0, 4, {"type": "ГОРОД"})], "A\n\nБ", boxes, 10, 32)
    assert [r["bbox"] for r in results] == [[0, 0, 3, 5], [3, 20, 10, 32]]


@pytest.mark.parametrize("text,label,value", [
    ("— Впишите «Номер паспорта».\r\n— 009023.", "ПАСПОРТ_НОМЕР", "009023"),
    ("«Илья» — значение в поле «Имя».", "ИМЯ", "Илья"),
    ('"phone_number": "+1 202 555 0138"', "ТЕЛЕФОН", "+1 202 555 0138"),
    ("«Волна» — графа «Город».", "ГОРОД", "Волна"),
])
def test_links(text, label, value):
    assert [(text[a:b], k) for a, b, k in cpu90_links.linked(text)] == [(value, label)]


@pytest.mark.parametrize("text", [
    "«Номер паспорта»?\n— Не указано.", "«Роман» — не графа «Имя».",
    "«Должность»\n\n— экономист", "«Город»?\n— Нет данных.", "«IP»?\n— 300.1.1.1",
])
def test_unlinked(text):
    assert not list(cpu90_links.linked(text))


def test_retype_scoped_and_do_not_mutate():
    text = "«Номер паспорта»?\n— 123456.\nИндекс: 123456"
    a, b = text.index("123456"), text.rindex("123456")
    base = {(a, a + 6, "ИНДЕКС"), (b, b + 6, "ИНДЕКС")}
    assert runtime.publish(text, base) == {(a, a + 6, "ПАСПОРТ_НОМЕР"), (b, b + 6, "ИНДЕКС")}
    assert (a, a + 6, "ИНДЕКС") in base


def test_request_word():
    s = "— Назовите, пожалуйста, свой город."
    assert not runtime.publish(s, {(2, 10, "ФАМИЛИЯ")})
    assert not runtime.publish("...", {(0, 3, "URL")})


def test_cli_order_across_empty_directories(tmp_path):
    assert list(runtime.tasks(tmp_path)) == []
    (tmp_path / "text_input.jsonl").write_text('{"id":"empty","text":""}\n', encoding="utf-8")
    assert list(runtime.tasks(tmp_path)) == [("text", {"id": "empty", "text": ""})]


@pytest.mark.parametrize("device,available,workers,expected", [
    ("auto", False, None, ({}, 4)),
    ("auto", True, None, ({"device": "cuda"}, 1)),
    ("cuda", True, 2, None),
    ("cuda", False, None, None),
])
def test_cli_device_and_worker_policy(tmp_path, monkeypatch, device, available, workers, expected):
    output = tmp_path / "out"
    argv = ["predict.py", "--input", str(tmp_path), "--output", str(output), "--device", device]
    if workers is not None:
        argv.extend(["--workers", str(workers)])
    monkeypatch.setattr(runtime.sys, "argv", argv)
    monkeypatch.setattr(runtime.torch.cuda, "is_available", lambda: available)
    monkeypatch.setattr(runtime.torch, "set_num_threads", lambda _: None)
    monkeypatch.setattr(runtime.torch, "set_num_interop_threads", lambda _: None)
    monkeypatch.setattr(runtime, "available_cpus", lambda: 4)
    monkeypatch.setattr(runtime, "_detector", None)
    selected = []
    monkeypatch.setattr(runtime, "parallel", lambda tasks, n: selected.append(n) or ())
    if expected is None:
        with pytest.raises(SystemExit) as exc:
            runtime.main(lambda **kwargs: pytest.fail("initialized an invalid detector"))
        assert exc.value.code == 2
        assert not output.exists()
    else:
        runtime.main(lambda **kwargs: selected.append(kwargs))
        assert tuple(selected) == expected


@pytest.mark.parametrize("layout", ["images", "imgs"])
def test_image_tasks_for_contest_and_public_archive(tmp_path, monkeypatch, layout):
    folder = tmp_path / layout
    folder.mkdir()
    for name in ("a.PDF", "b.jpg", "c.JPEG", "d.png", "ignored.txt"):
        (folder / name).touch()
    monkeypatch.setattr(runtime, "page_count", lambda p: 2 if p.suffix.lower() == ".pdf" else 1)
    assert list(runtime.tasks(tmp_path)) == [
        ("img", folder / "a.PDF", 0), ("img", folder / "a.PDF", 1),
        ("img", folder / "b.jpg", 0), ("img", folder / "c.JPEG", 0),
        ("img", folder / "d.png", 0),
    ]


def test_contest_directory_takes_precedence_over_public_alias(tmp_path):
    for layout in ("images", "imgs"):
        (tmp_path / layout).mkdir()
        (tmp_path / layout / "one.png").touch()
    (tmp_path / "imgs" / "other.png").touch()
    assert list(runtime.tasks(tmp_path)) == [("img", tmp_path / "images" / "one.png", 0)]


def test_long_document_needs_context_for_neural_guesses():
    text = "Событие обработано. " * 35 + "Имя: Велерия"
    first = (0, 7, "ИМЯ")
    explicit = (len(text)-7, len(text), "ИМЯ")
    assert cpu90_precision.refine(text, {first, explicit}, set()) == {explicit}
    assert cpu90_precision.refine(text, {first}, {first}) == {first}
    assert cpu90_precision.refine("Велерия", {first}, set()) == {first}


def test_numerical_and_login_guesses():
    for kind, good, bad in [("MAC", "00:00:00:00:00:01", "00:00:0000"),
                            ("URL", "example.invalid", "----"),
                            ("ЛОГИН", "user=apple", "apple")]:
        for value, expected in ((good, True), (bad, False)):
            start = value.find("=") + 1
            span = (start, len(value), kind)
            assert bool(cpu90_precision.refine(value, {span}, set())) == expected


def test_poppler_geometry_fallback_and_mapping():
    line = '<line><word xMin="10" yMin="15" xMax="410" yMax="42">' + 'a' * 40 + '</word></line>'
    def xml(n):
        return '<doc><page width="240" height="480">' + line * n + '</page></doc>'
    assert cpu90_pages.parse_layer(xml(1), 500, 1000) is None
    assert cpu90_pages.parse_layer(xml(4), 1000, 500) is None
    assert cpu90_pages.parse_layer(xml(4).replace('410', '740'), 500, 1000) is None
    text, boxes = cpu90_pages.parse_layer(xml(4), 500, 1000)
    assert len(text) == len(boxes) == 163 and boxes[40] is None
    assert boxes[0] == (10, 15, 20, 42) and boxes[-1] == (400, 15, 410, 42)


def test_address_and_legal_form_wrap():
    text = "Акционерное общество\n«Розовый мел»\n000000, г. Тула, ул. Сосновая, дом 1 корп. 7 кв. 8"
    values = {(text[a:b], k) for a, b, k in cpu90_pages.extend(text, set())}
    assert ("Акционерное общество\n«Розовый мел»", "ОРГАНИЗАЦИЯ") in values
    assert ("000000", "ИНДЕКС") in values
    assert ("дом 1 корп. 7 кв. 8", "ДОМ_КВАРТИРА") in values
    assert not cpu90_pages.extend("Срок оплаты 120000 дней", set())


def test_scan_margin_clipped():
    row, = runtime.project([(0, 1, {})], "я", [[0, 1, 10, 21]], 10, 22, margin=.2)
    assert row["bbox"] == [0, 0, 10, 22]


@pytest.mark.parametrize("text,label,value", [
    ("Номер в паспорте?\n— Серия 00 47 № 130475.", "ПАСПОРТ_НОМЕР", "130475"),
    ("ВУ. Серия 47 ХЯ, номер 130475", "ВУ_СЕРИЯ", "47 ХЯ"),
    ("Паспорт РФ\nСерия 1234 № 012345, код 009-473", "ПАСПОРТ_КОД_ПОДРАЗДЕЛЕНИЯ", "009-473"),
    ("She logged in as fox-13.", "ЛОГИН", "fox-13"),
    ("Объект родился 8 февраля 1988 года в селе Синий Лес.", "МЕСТО_РОЖДЕНИЯ", "селе Синий Лес"),
    ("The GPS point is 15.7381, -30.8251.", "ГЕОЛОКАЦИЯ", "15.7381, -30.8251"),
    ("Отправление в г. Морев, пер. Речной", "ГОРОД", "г. Морев"),
])
def test_prose(text, label, value):
    assert (label, value) in {(k, text[a:b]) for a, b, k in cpu90_prose.extend(text, set())}


@pytest.mark.parametrize("text", [
    "Серия 1234, номер 123456.",
    "Паспорт ТС. Серия 1234 № 123456.",
    "Маршрут 95.6890, -55.9821.",
    "Он родился 31 февраля 2019 года в городе Синеград.",
    "Please sign in as member@example.invalid",
])
def test_prose_negatives(text):
    assert not cpu90_prose.extend(text, set())


def test_salary_expansion_respects_existing_spans():
    text = "123 500 ₽ в месяц"
    span = (4, len(text), "ЗАРПЛАТА")
    assert cpu90_prose.extend(text, {span}) == {(0, len(text), span[2])}
    both = {span, (0, 3, "КАРТА_CVV")}
    assert cpu90_prose.extend(text, both) == both
