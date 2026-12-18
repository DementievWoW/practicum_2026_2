import json
import shutil
import subprocess
from collections import defaultdict

import pytest
from PIL import Image, ImageChops

import v3_ocr


def test_geometry_assignment_maximizes_matches_before_iou():
    totals = defaultdict(lambda: [0, 0, 0, 0.0])
    gold = [("NAME", (0, 0, 10, 10)), ("NAME", (5, 0, 15, 10))]
    predictions = [("NAME", (2, 0, 12, 10)), ("NAME", (0, 0, 5, 10)),
                   ("WRONG", (0, 0, 10, 10)), ("NAME", None)]
    v3_ocr._score(totals, gold, predictions, v3_ocr._iou, 0.5)
    summary = v3_ocr._summary(totals)
    names = summary["per_class"]["NAME"]
    assert names["matched"] == 2
    assert names["recall"] == 1
    assert names["f1"] == pytest.approx(4 / 5)
    assert names["mean_matched_iou"] == pytest.approx((0.5 + 7 / 13) / 2)
    assert names["q"] == pytest.approx(names["f1"] * names["mean_matched_iou"])
    assert summary["per_class"]["WRONG"]["q"] == 0
    assert summary["micro"]["precision"] == 0.5


def test_alignment_and_whitespace():
    assert v3_ocr._normalize("  а\r\n\tб ") == ("а б", [2, 3, 6])
    assert v3_ocr._align("абвг", "абхг!") == (2, {0: 0, 1: 1, 2: 2, 3: 3})
    assert v3_ocr._align("абвг", "аг") == (2, {0: 0, 1: 3})
    assert v3_ocr._align("абвг", "") == (4, {})


def test_deleted_span_is_missed_and_image_scoring_is_independent(tmp_path, monkeypatch):
    text = "Ира Анна"
    clean_boxes = [(10 * i, 0, 10 * (i + 1), 10) for i in range(len(text))]
    monkeypatch.setattr(v3_ocr.shutil, "which", lambda _: "fake")
    monkeypatch.setattr(v3_ocr, "_render", lambda *_: clean_boxes)
    monkeypatch.setattr(v3_ocr, "_ocr", lambda *_: ("Анна", clean_boxes[:4]))
    rows = [{"text": text, "entities": [{"start": 0, "end": 3, "type": "A"},
                                        {"start": 4, "end": 8, "type": "B"}]}]

    def predictor(value):
        return {(0, 3, "A"), (4, 8, "B")} if value == text else {(0, 4, "B")}

    result = v3_ocr.evaluate(rows, {"toy": predictor}, tmp_path)
    model = result["predictors"]["toy"]
    assert result["cer"] == 0.5
    assert model["clean"]["micro"]["recall"] == 1
    assert model["ocr_text"]["micro"]["recall"] == 0.5
    assert model["ocr_text"]["per_class"]["A"]["gold"] == 1
    assert model["ocr_text"]["per_class"]["A"]["q"] == 0
    assert model["image"]["per_class"]["B"]["q"] == 0


def test_document_limit_and_ocr_shared_between_predictors(tmp_path, monkeypatch):
    calls = []

    def ocr(_, path):
        calls.append(path.name)
        return "", []

    monkeypatch.setattr(v3_ocr.shutil, "which", lambda _: "fake")
    monkeypatch.setattr(v3_ocr, "_render", lambda *_: [])
    monkeypatch.setattr(v3_ocr, "_ocr", ocr)
    rows = [{"text": "", "entities": []}] * 60 + [None]
    result = v3_ocr.evaluate(rows, {"a": lambda _: set(), "b": lambda _: set()}, tmp_path)
    assert result["documents"] == len(result["artifacts"]) == len(calls) == 60
    assert calls[-1] == "ocr_059.png"


def test_empty_input_and_invalid_output(tmp_path):
    result = v3_ocr.evaluate([], {"empty": lambda _: set()}, tmp_path)
    assert result["documents"] == result["cer"] == 0
    assert result["ocr_latency_ms"] is None
    assert result["artifacts"] == []
    assert not list(tmp_path.iterdir())
    json.dumps(result, allow_nan=False)
    with pytest.raises(ValueError, match="output directory"):
        v3_ocr.evaluate([], {}, tmp_path / "missing")


def test_real_russian_ocr_and_png(tmp_path):
    engine = shutil.which("tesseract")
    if not engine:
        pytest.skip("Tesseract is not installed")
    langs = subprocess.run([engine, "--list-langs"], capture_output=True, text=True, timeout=10)
    if "rus" not in langs.stdout.splitlines():
        pytest.skip("Tesseract has no Russian language data")

    text = "Имя: Анна\nГород: Казань"
    words = {"Анна": "NAME", "Казань": "CITY"}

    def predictor(value):
        return {(pos, pos + len(word), kind) for word, kind in words.items()
                if (pos := value.find(word)) >= 0}

    rows = [{"text": text, "entities": [{"start": a, "end": b, "type": label}
                                       for a, b, label in predictor(text)]}]
    result = v3_ocr.evaluate(rows, {"toy": predictor}, tmp_path)
    json.dumps(result, allow_nan=False)
    [artifact] = result["artifacts"]
    data = json.loads((tmp_path / artifact["json"]).read_text(encoding="utf-8"))
    assert data["ocr_text"] == text
    assert len(data["ocr_char_boxes"]) == len(data["ocr_text"])
    with Image.open(tmp_path / artifact["png"]) as image:
        assert image.format == "PNG"
        for item in data["gold"]:
            x1, y1, x2, y2 = item["box"]
            assert 0 <= x1 < x2 <= image.width and 0 <= y1 < y2 <= image.height
            crop = image.crop(item["box"])
            assert ImageChops.invert(crop).getbbox() == (0, 0, crop.width, crop.height)
    assert result["cer"] == 0
    assert result["ocr_latency_ms"] > 0
    model = result["predictors"]["toy"]
    assert model["clean"]["micro"]["f1"] == model["ocr_text"]["micro"]["f1"] == 1
    for kind in words.values():
        assert model["image"]["per_class"][kind]["recall"] == 1
        assert 0.5 <= model["image"]["per_class"][kind]["q"] <= 1
