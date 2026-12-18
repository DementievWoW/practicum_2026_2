from collections import Counter

import pytest
from PIL import ImageChops

import cpu90_diversity as audit
import cpu90_multiformat as bench


def example(value="Чуйск", identifier="1"):
    return {"text":"Город "+value+"\nПоле №85.", "id":identifier,
            "entities":[{"start":6,"end":6+len(value),"type":"ГОРОД"}]}


def test_type_values_and_counts_are_separate():
    first = example("Чуйск")
    second = example("Чуйск", "2")
    second["text"] = second["text"].replace("85","12")
    third = example("ЧУЙСК", "3")
    fourth = example("Ветроград", "4")
    ref = audit.Reference()
    ref.add([audit.fingerprint(first)])
    report,_ = audit.summarize([first, second, third, fourth], {"train":ref})
    assert report["unique_texts"] == 3
    assert report["positive_typed_templates"] == 1
    assert report["unique_label_values"] == 2
    assert report["overlaps"]["train"]["mentions_with_known_typed_value"] == 3
    assert report["overlaps"]["train"]["positive_rows_with_all_values_new"] == 1


@pytest.mark.parametrize("a,b", [(-1,5),(5,5),(3,85),(2,6),(0.5,4),(True,4)])
def test_bad_intervals(a,b):
    row = example()
    row["entities"].append({"start":a, "end":b, "type":"ИМЯ"})
    if a == 2:
        row["entities"][-1]["end"] = 7
    with pytest.raises(ValueError):
        audit.fingerprint(row)


def test_same_pixels_without_gold():
    row = example()
    for name in bench.FONTS:
        for size in bench.SIZES:
            image, gold = bench.draw(row, name, size)
            other, _ = bench.draw({**row,"entities":[]}, name, size)
            assert not ImageChops.difference(image, other).getbbox()
            x,y,r,b = gold[0]["bbox"]
            assert ImageChops.invert(image.crop((x,y,r,b))).getbbox() == (0,0,r-x,b-y)


def test_multiline_entity_rejected():
    row = example()
    row["entities"][0]["end"] = len(row["text"])
    with pytest.raises(ValueError):
        bench.draw(row,bench.FONTS[0],24)


@pytest.mark.parametrize("fmt", bench.FORMATS)
def test_round_trip(fmt, tmp_path):
    kwargs = (tmp_path/("check."+fmt),example(), (fmt,"DejaVuSans",24))
    size, gold, digest = bench.render(kwargs)
    assert len(gold["entities"]) == 1
    assert bench.render(kwargs) == (size,gold,digest)


def test_balance():
    a = bench.assignment(1134)
    assert bench.assignment(1134) == a
    counts = Counter(a)
    assert len(counts) == 27 and set(counts.values()) == {42}
