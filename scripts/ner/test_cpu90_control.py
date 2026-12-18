"""Reproducibility checks for research controls, outside the inference image."""
import json

import cpu90_audit as audit
import cpu90_cross as cross
import cpu90_diversity as diversity
import cpu90_multiformat as bench
import cpu90_samepage as samepage


def test_cross_replay():
    root = audit.BASE/"cpu90-15"
    rows = cross.generate()
    assert cross.serialize(rows) == (root/"cross.jsonl").read_bytes()
    assert cross.manifest(rows) == json.loads((root/"cross-manifest.json").read_text())
    summary,_ = diversity.summarize(rows,{})
    assert summary["unique_values_by_class"] == dict.fromkeys(audit.LABELS,20)
    assert summary["unique_texts"] == 450
    assert summary["positive"] == 300


def test_repeated_pages_share_reference(tmp_path):
    rows = [dict(id="i",family="doc",text="Имя: Ветер",entities=[dict(start=5,end=10,type="ИМЯ")]),
            dict(id="j",family="other",text="Бланк пуст",entities=[])]
    gold,labels,sizes,views,hashes,digest = samepage.prepare(tmp_path/"copies",rows)
    original,_,_,_,metadata = bench.prepare(tmp_path/"regular",rows)
    assert len(views)==2 and len(labels)==len(sizes)==6 and gold==original
    assert len(set(hashes.values()))==3
    assert metadata["ordered_page_digests_sha256"]==digest
    for group in views.values():
        assert set(group)==set(bench.FORMATS)
        assert len({sizes[k] for k in group.values()})==1


def test_paired_score_keeps_three_formats_separate(monkeypatch):
    monkeypatch.setattr(samepage.samples,"ITERATIONS",50)
    rows = [{"family":"demo"}]
    views = {0:{k:k for k in bench.FORMATS}}
    labels = {(k,0):{"entities":[dict(type="ИМЯ",bbox=[0,0,10,20])]} for k in bench.FORMATS}
    cat = bench.public.runtime.categories()["ИМЯ"]
    predictions = {(k,0):{"entities":[dict(type="ИМЯ",bbox=[0,0,x,20],category=cat,confidence=.8)]}
                   for k,x in zip(bench.FORMATS,[10,5,4],strict=True)}
    report = samepage.compare(rows,views,labels,predictions)
    assert report["valid_draws"] == 50
    assert report["delta_intervals"] == {"jpg-png":[-.5,-.5],"pdf-png":[-1.,-1.]}
