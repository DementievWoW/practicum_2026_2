"""Reproducibility, annotation and synthetic value-bank checks."""
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict

from cpu90_diverse import DATASET, MANIFEST, generate, selfcheck


def _normalize(value):
    # Reject mere changes in punctuation, spacing, case, and typography.
    return "".join(ch for ch in unicodedata.normalize("NFC", value).casefold()
                   if ch.isalnum())


def _entities():
    for row in generate():
        for item in row["entities"]:
            yield row, item, row["text"][item["start"]:item["end"]]


def test_frozen_bytes_and_manifest():
    data = DATASET.read_bytes()
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    assert manifest == selfcheck()
    assert hashlib.sha256(data).hexdigest() == manifest["generated_jsonl_sha256"]
    from_disk = list(map(json.loads, data.decode("utf-8").split("\n")[:-1]))
    assert data.endswith(b"\n")
    assert from_disk == list(generate())
    assert len(from_disk) == 1080


def test_annotations_are_nonoverlapping_and_unique():
    distinct = defaultdict(set)
    by_document = defaultdict(list)
    for row,item,value in _entities():
        by_document[row["id"]].append((item["start"],item["end"]))
        assert value.strip()==value
        assert "\n" not in value and "\r" not in value
        distinct[item["type"]].add(_normalize(value))
    for spans in by_document.values():
        assert all(end<=start for (_,end),(start,_) in zip(spans,spans[1:]))
    assert len(distinct)==51
    assert all(len(values)==60 for values in distinct.values())


def test_independent_group_partitions():
    # Check the observable grouping, not a hard-coded assertion in the generator.
    by_case = defaultdict(Counter)
    combinations = defaultdict(set)
    for row in generate():
        if not row["entities"]:
            continue
        deck=row["id"].split("-")[1]
        index=row["id"].rsplit("-",1)[1]
        kinds = frozenset(item["type"] for item in row["entities"])
        by_case[deck,index].update(kinds)
        combinations[deck].add(kinds)
    assert len(by_case)==60
    assert all(len(counter)==51 and all(count==1 for count in counter.values())
               for counter in by_case.values())
    assert all(len(partition)==14 for partition in combinations.values())
    assert len({frozenset(partition) for partition in combinations.values()})==3


def test_render_and_negative_balance():
    rows=list(generate())
    negatives_by_domain=Counter()
    for row in rows:
        lines=row["text"].split("\n")
        assert 1<=len(lines)<=12
        assert max(map(len,lines))<=73
        assert "\r" not in row["text"] and "\t" not in row["text"]
        assert ".." not in row["text"]
        if not row["entities"]:
            negatives_by_domain[row["family"].split("/")[0]]+=1
    assert len(negatives_by_domain)==12
    assert sum(negatives_by_domain.values())==240
    assert .20<=240/len(rows)<=.25
    assert len({row["family"] for row in rows})==300


def test_payment_and_registration_numbers_plausible():
    # Only conventional checksums and lengths, no external register checks.
    for _,item,value in _entities():
        kind=item["type"]
        compact=re.sub(r"[ -]","",value)
        if kind=="КАРТА_PAN":
            assert compact.isdigit() and 13<=len(compact)<=19
            total=0
            for index,digit in enumerate(reversed(compact)):
                n=int(digit)*(2 if index%2 else 1)
                total+=n-9 if n>9 else n
            assert total%10==0
        elif kind=="IBAN":
            expected_length={"DE":22,"NL":18,"GB":22,"FR":27}
            assert len(compact)==expected_length[compact[:2]]
            reordered=compact[4:]+compact[:4]
            expanded="".join(str(ord(ch)-55) if ch.isalpha() else ch for ch in reordered)
            assert int(expanded)%97==1
        elif kind=="ОГРН":
            assert len(compact)==13
            assert int(compact[:-1])%11%10==int(compact[-1])
        elif kind=="VIN":
            assert re.fullmatch(r"[A-HJ-NPR-Z0-9]{17}",compact)
        elif kind in {"БИК","СЧЕТ","РАСЧЕТНЫЙ_СЧЕТ","КОРР_СЧЕТ"}:
            assert compact.isdigit() and len(compact)==(9 if kind=="БИК" else 20)
        elif kind=="ИНН_ЮЛ":
            assert len(compact)==10
            result=sum(int(d)*w for d,w in zip(compact,(2,4,10,3,5,9,4,6,8)))%11%10
            assert result==int(compact[-1])
        elif kind=="ИНН_ФЛ":
            assert len(compact)==12
            result=sum(int(d)*w for d,w in zip(compact,(7,2,4,10,3,5,9,4,6,8)))%11%10
            assert result==int(compact[-2])
            result=sum(int(d)*w for d,w in zip(compact,(3,7,2,4,10,3,5,9,4,6,8)))%11%10
            assert result==int(compact[-1])


def test_negative_annotation_never_claims_an_entity():
    # Dataset-level safeguards; semantic review is separately performed by
    # a human/independent annotator, not claimed by this structural test.
    for row in generate():
        if "/negative/" in row["family"]:
            assert not row["entities"]
        else:
            assert row["entities"]
