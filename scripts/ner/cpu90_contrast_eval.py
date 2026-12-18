"""Text-only safety check for incidental numbers and negation. No model-specific tuning."""
import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess

import cpu90_audit as audit
import cpu90_diversity as diversity
import cpu90_fresh
import cpu90_public as public
import cpu90_text as texts
import scraber80


def check(dataset, manifest, diverse):
    meta = json.loads(manifest.read_text())
    if meta["generated_jsonl_sha256"] != scraber80.file_hash(dataset):
        raise ValueError("Reference hash changed")
    rows = list(diversity.read(dataset))
    keys = {diversity.fingerprint(r)[0] for r in rows}
    if len(keys) != len(rows) or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate reference")
    def unique(source):
        if any(scraber80.text_hash(row["text"]) in keys for row in source):
            raise ValueError("Text previously seen")
    unique(diversity.read(audit.c200.DIRECTORY/"train.jsonl"))
    unique(public.rows(public.PUBLIC/"input/text_input.jsonl").values())
    unique(cpu90_fresh.generate())
    for name in texts.DATA:
        unique(texts.rows_for(name))
    for _,source in diversity.sources(diverse):
        unique(source)
    return rows


def summary(gold, labels):
    report = public.evaluate(gold,labels)
    positive = sum(bool(r["entities"]) for r in gold.values())
    overlapping = Counter()
    unexpected = Counter()
    correct, missing, extra = set(),set(),set()
    for key, row in gold.items():
        def entities(doc):
            last = 0
            result = set()
            for e in doc["entities"]:
                a,b = e["start"],e["end"]
                if not (type(a) is type(b) is int and last <= a < b <= len(row["text"])):
                    raise ValueError("Invalid span")
                last = b
                result.add((key,a,b,e["type"]))
            return result
        target, actual = entities(row), entities(labels[key])
        correct.update(target & actual)
        missing.update(target-actual)
        extra.update(actual-target)
        if not target:
            unexpected.update(t for _,a,b,t in actual)
        if target and target == actual:
            overlapping[row["family"]] += 1
    report.update(positive_documents=positive, positive_exact_documents=overlapping.total(),
                  false_alarm_types=unexpected, exact=dict(tp=len(correct),fp=len(extra),fn=len(missing)))
    return report, correct, extra


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("dataset","manifest","diverse","out"):
        parser.add_argument(key,type=Path)
    parser.add_argument("--baseline",default="practicum-cpu:cpu90-06")
    parser.add_argument("--candidate",default="practicum-cpu:cpu90-07")
    parser.add_argument("--context",default="default")
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    docker = ["docker","--context",args.context]
    image_ids = {name:subprocess.check_output([*docker,"image","inspect","--format","{{.Id}}",ref],
                                              text=True).strip()
                 for name,ref in [("baseline",args.baseline),("candidate",args.candidate)]}
    if len(set(image_ids.values())) != 2:
        raise ValueError("Expected distinct images")
    rows = check(args.dataset,args.manifest,args.diverse)
    with TemporaryDirectory() as work:
        root = Path(work)
        (root/"input/images").mkdir(parents=True)
        gold = {}
        with (root/"input/text_input.jsonl").open("x",encoding="utf-8") as inputs:
            for i,row in enumerate(rows):
                uid = f"doc-{i:04d}"
                gold[uid,None] = {**row,"id":uid}
                inputs.write(json.dumps({"id":uid,"text":row["text"]},ensure_ascii=False)+"\n")

        def run(arm):
            out = root/arm
            out.mkdir()
            subprocess.run([*docker,"run","--rm","--network","none",
                            "-v",f"{root}/input:/data/input:ro","-v",f"{out}:/data/output",
                            image_ids[arm],"python","predict.py","--input","/data/input",
                            "--output","/data/output"], check=True)
            if (out/"img_pred.jsonl").stat().st_size != 0:
                raise ValueError("Unexpected image results")
            score,tp,fp = summary(gold,public.rows(out/"text_pred.jsonl"))
            score.update(image_id=image_ids[arm],sha256=scraber80.file_hash(out/"text_pred.jsonl"))
            print(arm,score["Q_active"],score["exact"],score["negative_pages"],
                  score["empty_fp"],score["false_alarm_types"])
            return score,tp,fp

        with ThreadPoolExecutor(2) as pool:
            (before,old_tp,old_fp),(after,new_tp,new_fp) = pool.map(run,image_ids)
    audit.save(args.out,dict(arms=dict(baseline=before,candidate=after),
                             source_sha256=scraber80.file_hash(Path(__file__)),
                             gold_sha256=scraber80.file_hash(args.dataset),
                             exact_changes=dict(tp_gain=len(new_tp-old_tp),tp_loss=len(old_tp-new_tp),
                                                fp_gain=len(new_fp-old_fp),fp_loss=len(old_fp-new_fp))))


if __name__ == "__main__":
    main()
