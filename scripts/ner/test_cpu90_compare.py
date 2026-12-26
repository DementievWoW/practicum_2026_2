import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import cpu90_compare as cc


CLASSES = cc.scorer.load_classes(cc.CLASSES)


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def read_rows(path):
    return [json.loads(row) for row in path.read_text(encoding="utf-8").splitlines()]


def span(start=3, end=5, kind="IP"):
    return dict(type=kind, start=start, end=end)


def box(coords=(0, 0, 4, 4)):
    return dict(type="IP", bbox=coords)


def truth(uid, entities=(), family="private-family", **extra):
    return dict(id=uid, family=family, entities=list(entities), **extra)


def prediction(row, entities):
    return {k: row[k] for k in ("id", "page") if k in row} | {
        "entities": [e | dict(category=CLASSES[e["type"]], confidence=0.8) for e in entities]}


@pytest.fixture
def corpus(tmp_path):
    input_dir, labels, base, candidate = folders = [tmp_path / name for name in
                                                    ("input", "labels", "base", "candidate")]
    for folder in folders:
        folder.mkdir()
    text = [truth("private-a", [span()]), truth("private-b", [span()]),
            truth("private-c", family="private-negative")]
    write_rows(input_dir / "text_input.jsonl", [dict(id=row["id"], text="\U0001f600\r\nxy private-text")
                                                for row in text])
    write_rows(labels / "text_labels.jsonl", text)
    for arm, answers in ((base, [[span()], [], []]),
                         (candidate, [[], [span(), span()], [span(kind="EMAIL")]])):
        write_rows(arm / "text_pred.jsonl", [prediction(row, es) for row, es in zip(text, answers)])
    image = [truth("private-pdf", [box()], page=0, width=8, height=8),
             truth("private-pdf", [box()], page=1, width=8, height=8),
             truth("private-img", family="private-negative", page=0, width=8, height=8)]
    write_rows(labels / "imgs_labels.jsonl", image)
    for arm, answers in ((base, [[box((-2, 0, 4, 4))], [], []]),
                         (candidate, [[], [box()], []])):
        write_rows(arm / "img_pred.jsonl", [prediction(row, es) for row, es in zip(image, answers)])
    return folders


def test_score_counts_and_repeatability(corpus):
    report = cc.compare(*corpus, samples=129)
    assert cc.compare(*corpus, samples=129) == report
    text, image = (report["parts"][name] for name in ("text", "image"))
    assert (text["documents"], text["families"], image["documents"], image["families"], image["pages"]) == (
        3, 2, 2, 2, 3)
    assert text["counts"] == {"base": dict(TP=1, FP=0, FN=1, emptyFP=0),
                              "candidate": dict(TP=1, FP=2, FN=1, emptyFP=1),
                              "lostTP": 1, "gainedTP": 1}
    assert text["by_class"]["EMAIL"]["candidate"]["emptyFP"] == 1
    assert image["counts"]["lostTP"] == image["counts"]["gainedTP"] == 1
    assert text["Q"] == pytest.approx({"base": 2 / 3, "candidate": 1 / 4})
    assert image["Q"] == pytest.approx({"base": 2 / 3, "candidate": 2 / 3})
    assert report["score"]["base"] == pytest.approx(2 / 3)
    assert report["score"]["candidate"] == pytest.approx(.7 / 4 + .3 * 2 / 3)
    for unit in report["bootstrap"].values():
        assert unit["image"]["tie_fraction"] == 1  # Opposite page outcomes always move together.
        assert unit["image"]["ci95"]["delta"] == [0, 0]
    assert "private-" not in json.dumps(report)
    assert report["sha256"]["input/text_input.jsonl"] == hashlib.sha256(
        (corpus[0] / "text_input.jsonl").read_bytes()).hexdigest()
    assert len(report["sha256"]) == 8


def test_bootstrap_against_resampling_keys(corpus):
    n = 137
    path = corpus[3] / "img_pred.jsonl"
    rows = read_rows(path)
    rows[1]["entities"][0]["bbox"] = [0, 0, 4, 2]  # Right at the IoU threshold.
    rows[2] = prediction(rows[2], [box()])  # Image score also varies with resampling.
    write_rows(path, rows)
    text_keys = [[0], [1], [2]]
    image_keys = [[2], [0, 1]]
    streams = np.random.SeedSequence(42).spawn(4)
    report = cc.compare(*corpus, samples=n)
    for index, (unit, t_groups, i_groups) in enumerate((
        ("document", text_keys, image_keys),
        ("family_diagnostic", [[0, 1], [2]], [[0, 1], [2]]),
    )):
        scores = []
        for image, groups, stream in ((False, t_groups, streams[index]), (True, i_groups, streams[2 + index])):
            label = "imgs_labels.jsonl" if image else "text_labels.jsonl"
            pred = "img_pred.jsonl" if image else "text_pred.jsonl"
            refs = read_rows(corpus[1] / label)
            arms = [read_rows(folder / pred) for folder in corpus[2:]]

            def coord(entity, key):
                if image:
                    return tuple(min(8, max(0, v)) for v in entity["bbox"])
                return entity["start"], entity["end"]

            values = []
            for draw in np.random.default_rng(stream).integers(len(groups), size=(n, len(groups)), dtype=np.int32):
                keys = [j for i in draw for j in groups[i]]
                gt = {i: [(e["type"], coord(e, i)) for e in refs[j]["entities"]] for i, j in enumerate(keys)}
                values.append([cc.scorer.evaluate(gt, {i: rows[j]["entities"] for i, j in enumerate(keys)},
                                                  CLASSES, coord, cc.scorer.iou_box if image else cc.scorer.iou_span)[0]
                               for rows in arms])
            scores.append(np.array(values))
        delta = np.diff(.7 * scores[0] + .3 * scores[1], axis=1).ravel()
        result = report["bootstrap"][unit]["score"]
        assert result["ci95"]["delta"] == pytest.approx(np.quantile(delta, [.025, .975]))
        assert result["strict_win_fraction"] == {"base": np.mean(delta < 0), "candidate": np.mean(delta > 0)}
    assert report["bootstrap"]["family_diagnostic"]["text"]["strict_win_fraction"]["candidate"] == 0
    assert report["bootstrap"]["document"]["text"]["strict_win_fraction"]["candidate"] > 0


def test_cli_default_and_exclusive_output(corpus, tmp_path):
    out = tmp_path / "report.json"
    cmd = [sys.executable, "-B", str(Path(cc.__file__).resolve())]
    for flag, path in zip(("input", "labels", "base", "candidate", "out"), (*corpus, out)):
        cmd += [f"--{flag}", str(path)]
    subprocess.run(cmd, check=True, capture_output=True)
    before = out.read_bytes()
    assert json.loads(before)["samples"] == 10000
    rerun = subprocess.run(cmd + ["--samples", "3"], check=False, capture_output=True)
    assert rerun.returncode != 0 and out.read_bytes() == before


def test_text_only_and_all_empty(corpus):
    (corpus[1] / "imgs_labels.jsonl").unlink()
    for directory, name in zip(corpus[1:], ("text_labels", "text_pred", "text_pred")):
        path = directory / (name + ".jsonl")
        write_rows(path, [row | dict(entities=[]) for row in read_rows(path)])
    report = cc.compare(*corpus, samples=7)
    assert report["mode"] == "text_only_dev" and "score" not in report and "comparison" not in report
    for unit in report["bootstrap"].values():
        assert set(unit) == {"text"}
        assert unit["text"]["tie_fraction"] == 1
        assert unit["text"]["ci95"]["delta"] == [0, 0]


def test_threshold_and_collapsed_box(corpus):
    for directory in corpus[2:]:
        t_path = directory / "text_pred.jsonl"
        i_path = directory / "img_pred.jsonl"
        t_labels = read_rows(corpus[1] / "text_labels.jsonl")
        i_labels = read_rows(corpus[1] / "imgs_labels.jsonl")
        write_rows(t_path, [prediction(row, row["entities"]) for row in t_labels])
        write_rows(i_path, [prediction(row, row["entities"]) for row in i_labels])
    # Completely outside the page: clipping leaves a counted FP and a missed TP.
    path = corpus[2] / "img_pred.jsonl"
    rows = read_rows(path)
    rows[0]["entities"][0]["bbox"] = [-5, -5, -1, -1]
    write_rows(path, rows)
    report = cc.compare(*corpus, samples=10000)
    assert report["parts"]["image"]["counts"]["base"] == dict(TP=1, FP=1, FN=1, emptyFP=0)
    assert .7 < report["bootstrap"]["document"]["score"]["strict_win_fraction"]["candidate"] < .8
    assert report["comparison"]["result"] == "comparable"
    for directory in corpus[2:]:
        for name in ("text", "img"):
            path = directory / f"{name}_pred.jsonl"
            rows = read_rows(path)
            if directory == corpus[2]:
                rows = [row | dict(entities=[]) for row in rows]
            else:
                rows[-1] = prediction(rows[-1], [span()] if name == "text" else [box()])
            write_rows(path, rows)
    # Candidate now detects at least one TP on any resampled positive document.
    assert cc.compare(*corpus, samples=1000)["comparison"]["result"] == "candidate"


def test_matching_prefers_cardinality(corpus):
    path = corpus[1] / "text_labels.jsonl"
    rows = read_rows(path)
    rows[0]["entities"] = [span(3, 5), span(5, 7)]
    write_rows(path, rows)
    path = corpus[2] / "text_pred.jsonl"
    rows = read_rows(path)
    rows[0] = prediction(rows[0], [span(3, 7), span(3, 6)])
    write_rows(path, rows)
    report = cc.compare(*corpus, samples=3)
    assert report["parts"]["text"]["counts"]["base"] == dict(TP=2, FP=0, FN=1, emptyFP=0)
    assert report["parts"]["text"]["Q"]["base"] == pytest.approx((2 / 3 + .5) * 2 / 5)


@pytest.mark.parametrize("bad, reason", [
    (lambda rows: rows[:-1], "missing keys"),
    (lambda rows: rows + rows[:1], "duplicate key"),
    (lambda rows: [rows[0] | dict(id="unseen")] + rows[1:], "unknown key"),
    (lambda rows: [rows[0] | dict(entities=None)] + rows[1:], "entities array"),
])
def test_bad_keys(corpus, bad, reason):
    path = corpus[2] / "text_pred.jsonl"
    write_rows(path, bad(read_rows(path)))
    with pytest.raises(ValueError, match=reason):
        cc.compare(*corpus, samples=2)


@pytest.mark.parametrize("part, change, reason", [
    ("text", dict(type="unknown"), "unknown class"),
    ("text", dict(confidence=True), "invalid confidence"),
    ("text", dict(confidence=1.5), "invalid confidence"),
    ("text", dict(category="wrong"), "invalid category"),
    ("text", dict(start=True), "invalid span"),
    ("text", dict(end=999), "invalid span"),
    ("img", dict(bbox=[0, 1, 0, 3]), "invalid bbox size"),
    ("img", dict(bbox=[0, 1, True, 3]), "finite bbox"),
])
def test_bad_entities(corpus, part, change, reason):
    path = corpus[2] / f"{part}_pred.jsonl"
    rows = read_rows(path)
    rows[0]["entities"][0].update(change)
    write_rows(path, rows)
    with pytest.raises(ValueError, match=reason):
        cc.compare(*corpus, samples=2)


@pytest.mark.parametrize("change, reason", [
    (dict(page=True), "zero-based integer page"),
    (dict(page=3), "page sequence"),
    (dict(family="different"), "inconsistent page family"),
    (dict(width=0), "invalid page size"),
    (dict(width=2), "reference bbox outside page"),
])
def test_bad_page_labels(corpus, change, reason):
    path = corpus[1] / "imgs_labels.jsonl"
    rows = read_rows(path)
    rows[1].update(change)
    write_rows(path, rows)
    with pytest.raises(ValueError, match=reason):
        cc.compare(*corpus, samples=2)


@pytest.mark.parametrize("line", [b"\n", b'{"id":"a","id":"b"}\n', b'{"x":NaN}\n', b"\xff\n"])
def test_bad_jsonl(corpus, line):
    (corpus[2] / "text_pred.jsonl").write_bytes(line)
    with pytest.raises(ValueError, match="base/text_pred.jsonl:1: invalid UTF-8/JSON object"):
        cc.compare(*corpus, samples=2)
