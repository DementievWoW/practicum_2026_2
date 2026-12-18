"""Small unit tests plus optional replay of a CPU90-22 capture."""
import json
import os
from itertools import islice
from pathlib import Path

import pytest

import cpu90_ensemble_cli as cli
import cpu90_runtime as rt


@pytest.fixture
def stub(monkeypatch):
    def init(self):
        self.categories = rt.categories()

    monkeypatch.setattr(rt, "WEIGHTS", {})
    monkeypatch.setattr(rt.Detector, "__init__", init)
    monkeypatch.setattr(cli, "load_micro", lambda widths: ([], []))


def test_release_does_not_need_micro(stub, tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "MICRO", tmp_path)
    monkeypatch.setattr(cli, "load_micro", lambda widths: pytest.fail("loaded Micro"))
    detector = cli.Detector()
    assert detector.text({"id": "test", "text": " "}) == {"id": "test", "entities": []}
    with pytest.raises(FileNotFoundError, match=r"manifest.json.*w128.pt.*w256.pt"):
        cli.Detector("micro_union")


@pytest.mark.parametrize("mode,expected", [("micro_union", [0, 3, 6]), ("micro_agree", [0, 3])])
def test_vote_and_preserve_anchor(stub, monkeypatch, mode, expected):
    detector = cli.Detector()
    detector.mode = mode
    detector.models, detector.labels = [], []
    original = {"type": "EMAIL", "category": detector.categories["EMAIL"], "confidence": .85}

    def base(self, text, *, document_page, ocr):
        assert document_page and ocr
        return [(0, 2, original)]

    monkeypatch.setattr(rt.Detector, "spans", base)
    shared = {(1, 3, "EMAIL"), (3, 5, "EMAIL")}
    monkeypatch.setattr(cli, "ballots", lambda *_: [shared, shared | {(6, 8, "EMAIL")}])
    spans = detector.spans("aa bb cc", document_page=True, ocr=True)
    assert [a for a, b, d in spans] == expected
    assert spans[0][2] == original
    assert spans[1][2] == dict(original, confidence=.80)


@pytest.mark.skipif(not os.getenv("CPU90_REPLAY"), reason="Set CPU90_REPLAY to a CPU90-22 directory")
@pytest.mark.parametrize("mode", ["release", *cli.WIDTHS])
def test_capture(mode):
    from cpu90_fusion import combine, project

    def expected(values):
        if mode in values:
            return values[mode]
        base = set(map(tuple, values["release"]))
        vote = set(map(tuple, values["micro" + mode[3:]]))
        return list(map(list, sorted(combine(base, [vote], 1))))


    root = Path(os.environ["CPU90_REPLAY"])
    detector = cli.Detector(mode)
    with (root / "paired.jsonl").open(encoding="utf-8") as data, \
         (root / "predictions.jsonl").open(encoding="utf-8") as answers:
        pairs = list(islice(zip(map(json.loads, data), map(json.loads, answers)), 8))
    assert len(pairs) == 8
    for row, answer in pairs:
        assert row["id"] == answer["id"]
        c = row["capture"]
        entities = detector.text(row)["entities"]
        assert [[e["start"], e["end"], e["type"]] for e in entities] == expected(answer["text"])
        spans = detector.spans(c["ocr"], document_page=c["pdf"], ocr=True)
        assert [[a, b, d["type"]] for a, b, d in spans] == expected(answer["image"])
        boxes = rt.project(spans, c["ocr"], c["boxes"], c["width"], c["height"], c["margin"])
        assert [{"type": e["type"], "bbox": e["bbox"]} for e in boxes] == project(expected(answer["image"]), c)
        if mode == "release":
            assert entities == c["text_ref"]
            assert boxes == c["image_ref"]


@pytest.mark.skipif(not os.getenv("CPU90_REPLAY"), reason="Set CPU90_REPLAY to a CPU90-22 directory")
def test_cli_parallel(tmp_path):
    import subprocess
    import sys

    root = Path(os.environ["CPU90_REPLAY"])
    source, output = tmp_path / "input", tmp_path / "output"
    source.mkdir()
    with (root / "paired.jsonl").open(encoding="utf-8") as data:
        rows = [{"id": r["id"], "text": r["text"]} for r in islice(map(json.loads, data), 8)]
    (source / "text_input.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    subprocess.run([sys.executable, cli.__file__, "--input", source, "--output", output,
                    "--mode", "micro_agree", "--workers", "2"], check=True)
    assert (output / "img_pred.jsonl").read_bytes() == b""
    with (output / "text_pred.jsonl").open(encoding="utf-8") as data, \
         (root / "predictions.jsonl").open(encoding="utf-8") as answers:
        for row, answer in zip(map(json.loads, data), islice(map(json.loads, answers), 8), strict=True):
            assert row["id"] == answer["id"]
            assert [[e["start"], e["end"], e["type"]] for e in row["entities"]] == answer["text"]["micro_agree"]


@pytest.mark.parametrize("offsets", [[], [(0, 0)], [(0, 1)] * 513])
def test_micro_fallback(stub, monkeypatch, offsets):
    import paired_v3_train as paired

    detector = cli.Detector()
    detector.mode, detector.models, detector.labels = "add128", [None], []
    original = [(0, 1, {"type": "EMAIL", "category": detector.categories["EMAIL"], "confidence": .85})]
    monkeypatch.setattr(rt.Detector, "spans", lambda *args, **kwargs: original)
    monkeypatch.setattr(paired, "encode", lambda *_: (offsets, [], []))
    assert detector.spans("a " * 513) == original
