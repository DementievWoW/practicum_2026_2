"""Blind selection, secondary annotation and cross-corpus overlap checks."""
import argparse
import hashlib
import importlib
import json
import random
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path


D = Path(__file__).resolve().parent
ROOT = D.parents[3]
BASE = "sol-unseen-"
EXPERIMENTS = D.parent


def load_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def canonical(rows):
    return "".join(json.dumps(row,ensure_ascii=False,sort_keys=True,separators=(",",":"))+"\n"
                   for row in rows).encode()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(name,value):
    with (D/(BASE+name)).open("x",encoding="utf-8") as file:
        json.dump(value,file,ensure_ascii=False,indent=2)
        file.write("\n")


def write_jsonl(name,rows):
    payload=canonical(rows)
    with (D/(BASE+name)).open("xb") as file:
        file.write(payload)
    return hashlib.sha256(payload).hexdigest()


def categories():
    result={}
    for line in (ROOT/"extracted/docs/classes.md").read_text(encoding="utf-8").splitlines():
        match=re.match(r"^\|[^|]*\(`([^`]+)`\)",line)
        if match:
            result[match[1]]=line.rstrip("| ").rsplit("|",1)[-1].strip()
    assert len(result)==51
    return result


def structure(rows):
    labels=categories()
    ids=set(); texts=set(); errors=Counter(); counts=Counter()
    for row in rows:
        try:
            identifier,text,family,entities=(row[k] for k in ("id","text","family","entities"))
        except (KeyError,TypeError):
            errors["missing_or_invalid_document_fields"]+=1
            continue
        if not isinstance(identifier,str) or not isinstance(text,str) or not isinstance(family,str) or not isinstance(entities,list):
            errors["invalid_document_values"]+=1
            continue
        if identifier in ids: errors["duplicate_id"]+=1
        if text in texts: errors["duplicate_text"]+=1
        ids.add(identifier);texts.add(text)
        last=0
        for e in entities:
            if not isinstance(e,dict) or not {"start","end","type"}.issubset(e):
                errors["invalid_entity_fields"]+=1
                continue
            start,end,kind=e["start"],e["end"],e["type"]
            if not isinstance(kind,str) or kind not in labels:
                errors["unknown_type"]+=1
            else:
                counts[kind]+=1
            if type(start) is not int or type(end) is not int or not last<=start<end<=len(text):
                errors["invalid_or_overlapping_coordinates"]+=1
                continue
            if text[start:end].strip()!=text[start:end]:
                errors["edge_whitespace"]+=1
            last=end
    return {"errors":dict(errors),"classes":len(counts),"documents":len(rows),
            "entities":sum(counts.values()),"maximum_line_width":max((len(line) for r in rows for line in r["text"].splitlines()),default=0),
            "maximum_lines":max((len(r["text"].splitlines()) for r in rows),default=0)}


def normalized(text):
    return " ".join(unicodedata.normalize("NFC",text).casefold().split())


def overlap(rows):
    texts={r["text"] for r in rows}
    forms={normalized(text) for text in texts}
    references={}
    for name,file in (("cross",EXPERIMENTS/"cpu90-15/cross.jsonl"),
                      ("balanced",EXPERIMENTS/"cpu90-12/balanced.jsonl"),
                      ("contrast",EXPERIMENTS/"cpu90-12/contrast.jsonl"),
                      ("diverse",EXPERIMENTS/"cpu90-12/diverse.jsonl")):
        if file.is_file():
            references[name]=[r["text"] for r in load_jsonl(file)]
    sys.path.insert(0,str(ROOT/"scripts/ner"))
    for name in ("fresh","hold","reserve","transfer","generalization"):
        module=importlib.import_module("cpu90_"+name)
        references[name]=[r["text"] for r in module.generate()]
    results={}
    for name,other in references.items():
        old=set(other)
        old_forms={normalized(text) for text in old}
        results[name]={"prior_docs":len(other),"exact_text_matches":len(texts&old),
                       "case_whitespace_normalized_matches":len(forms&old_forms)}
    return results


def prepare(source, expected_sha):
    assert digest(source)==expected_sha
    rows=load_jsonl(source)
    integrity=structure(rows)
    assert not integrity["errors"],integrity
    results=overlap(rows)
    positives=[r for r in rows if r["entities"]]
    negatives=[r for r in rows if not r["entities"]]
    classes={e["type"] for r in positives for e in r["entities"]}
    assert len(classes)==51
    rng=random.Random(631421)
    rng.shuffle(positives)
    selected=[]
    counts=Counter()
    coverage=defaultdict(set)
    target=2 if all(sum(any(e["type"]==k for e in r["entities"]) for r in positives)>=2 for k in classes) else 1
    while min(counts[k] for k in classes)<target:
        def score(row):
            return sum((target-counts[k])*(2 if row["family"] not in coverage[k] else 1)
                       for k in {e["type"] for e in row["entities"]} if counts[k]<target)
        row=max(positives,key=score)
        assert score(row)>0
        positives.remove(row)
        selected.append(row)
        for k in {e["type"] for e in row["entities"]}:
            counts[k]+=1
            coverage[k].add(row["family"])
    mixed=negatives+selected
    rng.shuffle(mixed)
    index={}
    blind=[]
    for i,row in enumerate(mixed):
        identifier=f"U{i:03}"
        blind.append({"id":identifier,"text":row["text"]})
        index[identifier]=row["id"]
    blind_sha=write_jsonl("blind.jsonl",blind)
    write_json("index.json",index)
    report={"corpus_sha256":expected_sha,"source_documents":len(rows),
            "source_positive_documents":len(rows)-len(negatives),
            "selected_negatives":len(negatives),"selected_positives":len(selected),
            "selected_classes":len(classes),"minimum_selected_docs_per_class":min(counts.values()),
            "blind_documents":len(blind),"blind_sha256":blind_sha,"selection_seed":631421,
            "structure":integrity,"overlap":results}
    write_json("selection.json",report)
    print(report)


def freeze():
    labels=categories()
    blind=load_jsonl(D/(BASE+"blind.jsonl"))
    text_by_id={r["id"]:r["text"] for r in blind}
    entries=defaultdict(list)
    for line in (D/(BASE+"values.tsv")).read_text(encoding="utf-8").splitlines():
        identifier,kind,value=line.split("\t")
        text=text_by_id[identifier]
        assert kind in labels and text.count(value)==1,(identifier,kind)
        start=text.index(value)
        entries[identifier].append({"start":start,"end":start+len(value),"type":kind,
                                    "category":labels[kind]})
    result=[]
    classes=Counter()
    for row in blind:
        annotations=sorted(entries[row["id"]],key=lambda e:(e["start"],e["end"]))
        assert all(a["end"]<=b["start"] for a,b in zip(annotations,annotations[1:]))
        result.append({"id":row["id"],"entities":annotations})
        classes.update(e["type"] for e in annotations)
    sha=write_jsonl("second-annotation.jsonl",result)
    print("reviewed",len(result),"positive",sum(bool(r["entities"]) for r in result),
          "entities",sum(classes.values()),"classes",len(classes),"sha",sha)


def compare(source):
    selected=json.loads((D/(BASE+"selection.json")).read_text())
    assert digest(source)==selected["corpus_sha256"]
    gold={r["id"]:r for r in load_jsonl(source)}
    blind={r["id"]:r["text"] for r in load_jsonl(D/(BASE+"blind.jsonl"))}
    index=json.loads((D/(BASE+"index.json")).read_text())
    review=load_jsonl(D/(BASE+"second-annotation.jsonl"))
    counts=Counter()
    report={"corpus_sha256":selected["corpus_sha256"],
            "annotation_sha256":digest(D/(BASE+"second-annotation.jsonl")),
            "records":len(review),"negative_records":0,"positive_records":0,
            "exact_record_matches":0,"gold_entities":0,"independent_entities":0,
            "exact_matched":0,"negative_false_positive_docs":0,"differences":[]}
    for row in review:
        original=gold[index[row["id"]]]
        assert original["text"]==blind[row["id"]]
        expected={(e["start"],e["end"],e["type"]) for e in original["entities"]}
        actual={(e["start"],e["end"],e["type"]) for e in row["entities"]}
        report["negative_records" if not expected else "positive_records"]+=1
        report["exact_record_matches"]+=expected==actual
        report["gold_entities"]+=len(expected)
        report["independent_entities"]+=len(actual)
        report["exact_matched"]+=len(expected&actual)
        report["negative_false_positive_docs"]+=not expected and bool(actual)
        counts.update(kind for _,_,kind in expected)
        if expected!=actual:
            text=original["text"]
            report["differences"].append({"blind_id":row["id"],"source_id":original["id"],
                "source_only":[[k,text[a:b]] for a,b,k in sorted(expected-actual)],
                "review_only":[[k,text[a:b]] for a,b,k in sorted(actual-expected)]})
    report["covered_classes"]=len(counts)
    report["gold_class_counts"]=dict(sorted(counts.items()))
    write_json("comparison.json",report)
    print({k:v for k,v in report.items() if k!="gold_class_counts"})


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("command",choices=("prepare","freeze","compare"))
    parser.add_argument("--source",type=Path,default=D/"unseen.jsonl")
    parser.add_argument("--sha")
    args=parser.parse_args()
    if args.command=="prepare":
        prepare(args.source,args.sha)
    elif args.command=="freeze":
        freeze()
    else:
        compare(args.source)
