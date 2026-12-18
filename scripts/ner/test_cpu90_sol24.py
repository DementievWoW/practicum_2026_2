"""Small regressions independent of the model and of the external raw texts."""
from collections import Counter
import json

from cpu90_external_overlap import rows, values, digest, BASE
from cpu90_sol24 import GROUPS, render
from cpu90_sol_overlap import near_duplicates
from cpu90_sol_score import score

DIR = BASE/"ml_scraber/cpu90-23"


def test_repeated_values_and_unicode_boundaries():
    text, spans = render("🌿 {n3}, {pin} и {secret}.", {"n3": "123", "pin": "0123", "secret": "123"})
    assert [text[e["start"]:e["end"]] for e in spans] == ["0123", "123"]
    assert spans[1]["start"] == text.rindex("123")


def test_cross_split_identity():
    manifest = json.loads((DIR/"manifest.json").read_text())
    seen, typed, families, templates = set(), set(), set(), set()
    for split, authors in GROUPS.items():
        p = DIR/(split+".jsonl")
        assert digest(p) == manifest[split]["sha256"]
        data = list(rows(p))
        new = {v for r in data for v in values(r)}
        keys = Counter(e["type"] for r in data for e in r["entities"])
        assert len(keys) == 51 and set(keys.values()) == {224*len(authors)}
        assert len(data) == 4800*len(authors)
        assert not typed.intersection(new)
        typed.update(new)
        for pool, field in ((families, "family"), (templates, "template_id"), (seen, "id")):
            extra = {r[field] for r in data}
            assert not pool.intersection(extra)
            pool.update(extra)
    assert (len(seen), len(templates), len(families)) == (24000, 12000, 600)


def test_exact_jaccard_threshold():
    data = {"train": [set(range(20))], "test": [set(range(17)), set(range(16))]}
    assert near_duplicates(data) == {"train-test": 1}


def test_blind_packets():
    counts = Counter()
    seen = set()
    for group in ("consensus", "disputed"):
        for r in rows(DIR/f"external-{group}.jsonl"):
            assert r["sha256"] not in seen and "text" not in r
            seen.add(r["sha256"])
            counts[r["source"]] += 1
            if group == "disputed":
                a, b = r["votes"]
                assert a["reader"] != b["reader"] and a["entities"] != b["entities"]
    assert len(counts) == 3 and set(counts.values()) == {60}


def test_score_overlapping_spans(tmp_path):
    gold, pred = tmp_path/"gold", tmp_path/"pred"
    for path, end in ((gold, 4), (pred, 3)):
        path.write_text(json.dumps(dict(id="1", text="abcd", language="en",
                                        entities=[dict(type="ИМЯ", start=0, end=end)])))
    report = score(gold, pred)
    assert report["results"]["all"]["Q"] == .75 and report["exact_matches"] == 0
