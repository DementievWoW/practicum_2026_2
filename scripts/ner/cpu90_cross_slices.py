"""Text diagnostics for the two frozen Cross arms. No model or tuning input."""
import argparse
import json
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import cpu90_audit as audit
import cpu90_contrast_eval as diagnostic
import cpu90_diversity as diversity
import cpu90_public as public
import scraber80


def partitions(rows):
    train_path = audit.c200.DIRECTORY/"train.jsonl"
    train = {v for r in diversity.read(train_path) for v in diversity.fingerprint(r)[2]}
    flags = {key: not any(v in train for v in diversity.fingerprint(r)[2]) for key,r in rows.items()}
    negatives = re.compile(r"\b(?:не|not)\b",re.I)
    yield "all", rows
    # Retain ALL negatives, exclude whole positives with any previously seen typed value.
    yield "unseen_in_c200", {k:r for k,r in rows.items() if flags[k]}
    for lang in ("ru","en"):
        yield lang, {k:r for k,r in rows.items() if r["family"].endswith("/5") == (lang=="en")}
    for negated in (True,False):
        yield ("with_negation" if negated else "without_negation"), {
            k:r for k,r in rows.items() if bool(negatives.search(r["text"])) == negated}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--context",default="default")
    args = parser.parse_args()
    base = args.folder
    if args.out.exists():
        raise FileExistsError(args.out)
    src = base/"cross.jsonl"
    coverage = json.loads((base/"cross-coverage.json").read_text())
    if (scraber80.file_hash(src) != coverage["extra_sha256"] or
            scraber80.file_hash(audit.c200.DIRECTORY/"train.jsonl") != coverage["training_file_sha256"]):
        raise ValueError("Unverified data")
    docker = ["docker","--context",args.context]
    ids = {arm: subprocess.check_output([*docker,"image","inspect","--format","{{.Id}}",tag],
                                            text=True).strip() for arm,tag in
           [("baseline","practicum-cpu:cpu90-08"), ("candidate","practicum-cpu:cpu90-09")]}
    with TemporaryDirectory() as work:
        root = Path(work)
        (root/"input/images").mkdir(parents=True)
        gold = {}
        src_path = root/"input/text_input.jsonl"
        with src_path.open("x", encoding="utf-8") as h:
            for i,r in enumerate(diversity.read(src)):
                uid = f"doc-{i:05d}"
                gold[uid,None] = {**r,"id":uid}
                h.write(json.dumps({"id":uid,"text":r["text"]},ensure_ascii=False)+"\n")

        def run(arm):
            out = root/arm
            out.mkdir()
            subprocess.run([*docker,"run","--rm","--network","none",
                            "-v",f"{root}/input:/data/input:ro","-v",f"{out}:/data/output",
                            ids[arm],"python","predict.py","--input","/data/input",
                            "--output","/data/output"],check=True)
            return public.rows(out/"text_pred.jsonl")

        with ThreadPoolExecutor(2) as pool:
            answers = {k:pool.submit(run,k) for k in ids}
            groups = dict(partitions(gold))
        results = {}
        for arm,future in answers.items():
            output = future.result()
            if output.keys()!=gold.keys():
                raise ValueError("Output ID mismatch")
            scores = {}
            for name,subset in groups.items():
                score,_,_ = diagnostic.summary(subset,{k:output[k] for k in subset})
                score.pop("per_class")
                scores[name] = score
                print(arm,name,len(subset),score["Q_active"],score["exact"],score["empty_fp"])
            results[arm] = {"image_id":ids[arm],"scores":scores,
                            "sha256":scraber80.file_hash(root/arm/"text_pred.jsonl")}
        report = {"text_sha256":scraber80.file_hash(src_path), "arms":results,
                  "source_sha256":scraber80.file_hash(Path(__file__)),
                  "dataset_sha256":coverage["extra_sha256"],"training_sha256":coverage["training_file_sha256"]}
    audit.save(args.out,report)


if __name__ == "__main__":
    main()
