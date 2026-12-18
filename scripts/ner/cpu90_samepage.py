"""Measure the effect of format on the same pages with fixed fonts and glyph positions."""
import argparse
import hashlib
import json
import os
import subprocess
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import cpu90_audit as audit
import cpu90_multiformat as bench
import cpu90_resample as samples
import cpu90_reserve_eval as evaluation
import scraber80
import v3_ocr


def prepare(root, rows):
    folder = root/"input/images"
    folder.mkdir(parents=True)
    jobs, keys = [], []
    texts = {}
    styles = bench.assignment(len(rows))
    with (root/"input/text_input.jsonl").open("x", encoding="utf-8") as handle:
        for i, (row, (_, font, size)) in enumerate(zip(rows, styles, strict=True)):
            text_id = f"doc-{i:05d}"
            texts[text_id,None] = {**row, "id":text_id}
            handle.write(json.dumps({"id":text_id,"text":row["text"]},ensure_ascii=False)+"\n")
            for fmt in bench.FORMATS:
                uid = f"page-{len(keys):05d}"
                jobs.append((folder/(uid+"."+fmt),row,(fmt,font,size)))
                keys.append((uid,fmt,i))
    labels, sizes, views = {}, {}, defaultdict(dict)
    hashes = {fmt:hashlib.sha256() for fmt in bench.FORMATS}
    original = hashlib.sha256()
    with ProcessPoolExecutor(max_workers=min(len(jobs),len(os.sched_getaffinity(0)))) as pool:
        for (uid,fmt,i),(size,page,sha) in zip(keys,pool.map(bench.render,jobs,chunksize=3),strict=True):
            labels[uid,0] = page
            sizes[uid] = size
            views[i][fmt] = uid
            hashes[fmt].update(bytes.fromhex(sha))
            if styles[i][0] == fmt:
                original.update(bytes.fromhex(sha))
    for group in views.values():
        reference = group[bench.FORMATS[0]]
        for k in group.values():
            if labels[k,0] != labels[reference,0] or sizes[k] != sizes[reference]:
                raise ValueError("Reference geometry changed across formats")
    return texts, labels, sizes, views, {k:h.hexdigest() for k,h in hashes.items()}, original.hexdigest()


def compare(rows, views, labels, answers):
    def spans(row):
        return [(e["type"],e["bbox"]) for e in row["entities"]]

    counts, reports = [], {}
    for fmt in bench.FORMATS:
        ids = [(views[i][fmt],0) for i in range(len(rows))]
        reports[fmt] = bench.public.evaluate({k:labels[k] for k in ids},{k:answers[k] for k in ids},True)
    for i, row in enumerate(rows):
        keys = [(views[i][fmt],0) for fmt in bench.FORMATS]
        matrix = np.stack([samples.counts(spans(labels[k]),spans(answers[k]),v3_ocr._iou) for k in keys])
        counts.append((i,row["family"],matrix))
    groups = samples.aggregate(counts,1)
    np.testing.assert_allclose(samples.macro(groups.sum(axis=0)),
                               [r["Q_active"] for r in reports.values()],rtol=0,atol=1e-12)
    draws = samples.draws(groups,np.random.default_rng(samples.SEED))
    valid = draws[np.isfinite(draws).all(axis=1)]
    differences = {}
    for i, fmt in enumerate(bench.FORMATS[1:],1):
        diff = valid[:,i]-valid[:,0]
        differences[fmt+"-png"] = np.quantile(diff,[.025,.975]).tolist()
    return dict(pages_per_format=len(rows),scores=reports,seed=samples.SEED,
                families=len(groups), valid_draws=len(valid), delta_intervals=differences)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset","previous","out"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--image",required=True)
    parser.add_argument("--context",default="default")
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    previous = json.loads(args.previous.read_text())
    if (scraber80.file_hash(args.dataset) != previous["dataset_sha256"] or
            scraber80.file_hash(Path(bench.__file__)) != previous["source_sha256"]):
        raise ValueError("Dataset or renderer changed")
    docker = ["docker","--context",args.context]
    image_id = subprocess.check_output([*docker,"image","inspect","--format","{{.Id}}",args.image],
                                       text=True).strip()
    rows = list(bench.diversity.read(args.dataset))
    with TemporaryDirectory() as work:
        root = Path(work)
        gold,labels,sizes,views,hashes,original = prepare(root,rows)
        if (previous["inputs"]["ordered_page_digests_sha256"] != original or
                previous["inputs"]["text_sha256"] != scraber80.file_hash(root/"input/text_input.jsonl")):
            raise ValueError("Initial input hashes not reproduced")
        result, (_, answers) = evaluation.run(root,docker,image_id,"paired",gold,labels,sizes)
        report = compare(rows,views,labels,answers)
    report.update(image_id=image_id,source_sha256=scraber80.file_hash(Path(__file__)),
                  dataset_sha256=previous["dataset_sha256"], previous_sha256=scraber80.file_hash(args.previous),
                  ordered_page_digests_sha256=hashes, predictions_sha256=result["sha256"])
    print({k:v["Q_active"] for k,v in report["scores"].items()},report["delta_intervals"])
    audit.save(args.out,report)


if __name__ == "__main__":
    main()
