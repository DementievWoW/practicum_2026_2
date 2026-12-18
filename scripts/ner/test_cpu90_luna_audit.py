"""Checks on isolated label-audit artifacts, no model fitting."""
from collections import Counter
import json

import pytest

from cpu90_context_pilot import OUT, PAIRS, VARIANTS, generate, panel, render, value_bank
from cpu90_external_overlap import digest, norm, rows
from cpu90_label_consistency import RULES
from cpu90_luna_audit import LABELS, audit, offsets, selection, unique_pairs


def test_overlapping_substring_occurrences():
    text = "0000 1234 1234 1234, CVV 000"
    pan = ["КАРТА_PAN", text[:19]]
    answer, inferred = offsets(text, [pan, ["КАРТА_CVV", "000"]])
    assert inferred == 1
    assert answer[-1]["start"] == text.rfind("000")
    assert offsets(text, [pan, ["КАРТА_CVV", "000", 3]]) == (answer, 0)
    with pytest.raises(ValueError):
        offsets(text, [["КАРТА_CVV", "000"]])
    with pytest.raises(ValueError):
        offsets(text, [pan, ["КАРТА_CVV", "000", 1]])


def test_wrong_alphabet_and_duplicate_keys_are_rejected():
    with pytest.raises(ValueError):
        offsets("1234", [["КАРТА_ПAN", "1234"]])
    with pytest.raises(ValueError):
        unique_pairs([("a", []), ("a", [])])


def test_blind_report_replay():
    index, docs = selection()
    replies = json.loads((OUT / "replies.json").read_text(), object_pairs_hook=unique_pairs)
    result = audit(index, docs, replies)
    report = json.loads((OUT / "blind-report.json").read_text())
    assert json.loads(json.dumps(result)) == report
    assert len(set(index.values())) == 45 + 160 + 96
    assert result["paired_train"].total() == 160
    assert len(result["automatic_occurrences"]) == 8


def test_generated_pilot_and_strata():
    data = list(generate(json.loads((OUT / "templates.json").read_text())))
    assert data == list(rows(OUT / "pilot.jsonl"))
    meta = json.loads((OUT / "pilot-manifest.json").read_text())
    assert digest(OUT / "pilot.jsonl") == meta["sha256"]
    assert len({norm(r["text"]) for r in data}) == len(data) == 1152
    assert Counter(r["language"] for r in data) == {"ru": 576, "en": 576}
    selected = panel(data, None)
    assert selected == meta["panel_index"]
    assert len({uid.rsplit("-", 1)[0] for uid in selected.values()}) == 96
    for r in data:
        end = 0
        for e in r["entities"]:
            assert end <= e["start"] < e["end"] <= len(r["text"])
            assert e["type"] in LABELS
            end = e["end"]


def test_paired_decoys_and_realistic_card_fields():
    for lang in ("ru", "en"):
        for i in range(VARIANTS):
            values = value_bank(lang, i)
            assert values["cvv"] != "000" and 1 <= int(values["expiry"][:2]) <= 12
            for key, target in PAIRS.items():
                assert values[key] == values[target]
                assert not render("{"+key+"}", values, False)[1]
                with pytest.raises(ValueError):
                    render("{"+key+"}", values, True)


def test_city_overlay_is_specific_to_address_context():
    assert not RULES[0][2].search("Город\nБерестовец")
    text = "Адрес в накладной: 001234, город Берестовец. Исправьте индекс."
    assert RULES[0][2].search(text)[1] == "город Берестовец"
    report = json.loads((OUT / "consistency.json").read_text())
    patches = list(rows(OUT / "city-patches.jsonl"))
    assert len(patches) == len({p["id"] for p in patches}) == report["flags"]["invoice_short"]
    assert all(p["before"][0] - p["after"][0] == len("город ") for p in patches)
    assert all(p["before"][1:] == p["after"][1:] for p in patches)


def test_overlay_applies_only_to_the_frozen_invoice(monkeypatch, tmp_path):
    import hashlib
    import cpu90_label_consistency as consistency

    text = "Адрес в накладной: 001234, город Берестовец. Исправьте индекс."
    start = text.index("город ")
    end = start+len("город Берестовец")
    record = dict(id="stub", text=text, entities=[dict(type="ГОРОД", start=start+6, end=end)])
    train = tmp_path / "train.jsonl"
    train.write_text(json.dumps(record)+"\n")
    monkeypatch.setattr(consistency, "TRAIN", train)
    info = {"train_sha256": digest(train), "flags": {"invoice_short": 1}}
    (tmp_path / "consistency.json").write_text(json.dumps(info))
    fix = dict(id="stub", before=[start+6, end, "ГОРОД"], after=[start, end, "ГОРОД"],
               text_sha256=hashlib.sha256(text.encode()).hexdigest())
    (tmp_path / "city-patches.jsonl").write_text(json.dumps(fix)+"\n")
    updated, = consistency.corrected_rows(tmp_path)
    assert updated["entities"][0]["start"] == start
    assert list(rows(train)) == [record]
    train.write_text(json.dumps(dict(record, text=text+"!"))+"\n")
    with pytest.raises(ValueError, match="Different input corpus"):
        list(consistency.corrected_rows(tmp_path))
