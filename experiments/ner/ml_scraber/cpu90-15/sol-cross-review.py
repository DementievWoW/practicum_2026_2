"""Blind selection, second annotation and comparison for Cross."""
import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path


D = Path(__file__).resolve().parent
BASE = "sol-cross-"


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


def prepare(source, expected_sha):
    assert digest(source)==expected_sha
    rows=load_jsonl(source)
    positives=[r for r in rows if r["entities"]]
    negatives=[r for r in rows if not r["entities"]]
    classes={e["type"] for r in positives for e in r["entities"]}
    assert len(classes)==51
    pending=set(classes)
    rng=random.Random(631417)
    rng.shuffle(positives)
    selected=[]
    while pending:
        row=max(positives,key=lambda r:len(pending & {e["type"] for e in r["entities"]}))
        hits=pending & {e["type"] for e in row["entities"]}
        assert hits
        pending-=hits
        selected.append(row)
        positives.remove(row)
    mixed=negatives+selected
    rng.shuffle(mixed)
    index={}
    blind=[]
    for i,row in enumerate(mixed):
        identifier=f"X{i:03}"
        blind.append({"id":identifier,"text":row["text"]})
        index[identifier]=row["id"]
    blind_sha=write_jsonl("blind.jsonl",blind)
    write_json("index.json",index)
    report={"corpus_sha256":expected_sha,"source_documents":len(rows),
            "source_positive_documents":len(rows)-len(negatives),
            "selected_negatives":len(negatives),"selected_positives":len(selected),
            "selected_classes":len(classes),"blind_documents":len(blind),
            "blind_sha256":blind_sha,"selection_seed":631417}
    write_json("selection.json",report)
    print(report)


def freeze():
    categories={}
    for line in Path("extracted/docs/classes.md").read_text(encoding="utf-8").splitlines():
        match=re.match(r"^\|[^|]*\(`([^`]+)`\)",line)
        if match:
            categories[match[1]]=line.rstrip("| ").rsplit("|",1)[-1].strip()
    assert len(categories)==51
    blind=load_jsonl(D/(BASE+"blind.jsonl"))
    text_by_id={r["id"]:r["text"] for r in blind}
    entries=defaultdict(list)
    for line in (D/(BASE+"values.tsv")).read_text(encoding="utf-8").splitlines():
        identifier,kind,value=line.split("\t")
        text=text_by_id[identifier]
        assert kind in categories and text.count(value)==1,(identifier,kind)
        start=text.index(value)
        entries[identifier].append({"start":start,"end":start+len(value),"type":kind,
                                    "category":categories[kind]})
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
    parser.add_argument("--source",type=Path,default=D/"cross.jsonl")
    parser.add_argument("--sha")
    args=parser.parse_args()
    if args.command=="prepare":
        prepare(args.source,args.sha)
    elif args.command=="freeze":
        freeze()
    else:
        compare(args.source)
