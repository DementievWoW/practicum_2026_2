"""Render paired controls and cache OCR + reference outputs inside frozen CPU90-11b."""
import argparse
import json
from pathlib import Path
import subprocess

import cpu90_multiformat as bench
from cpu90_external_overlap import rows, digest
from cpu90_sol_audit import PANEL, load, save

IMAGE = "sha256:6a55ddbf408dfe314e5b0b7a9fa215aad77b4ceff399058bac767fbdbffd5922"
KNOWN = {"reviewed": PANEL/"reviewed.jsonl", "unseen": PANEL.parent/"cpu90-16/unseen.jsonl",
         "cross": PANEL.parent/"cpu90-15/cross.jsonl"}
# Detector.image supplies the real rasterization, rotation, repeat reads and page options.
CAPTURE = """
import json
import multiprocessing as mp
from pathlib import Path
import torch
import cpu90_runtime as rt
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
model = rt.Detector()
project = rt.project

def capture(spans, text, boxes, width, height, margin=0):
    global cached
    cached = dict(ocr=text, boxes=boxes, width=width, height=height, margin=margin)
    return project(spans, text, boxes, width, height, margin)

rt.project = capture

def run(job):
    page, row = job
    assert row['id'] == page.stem
    img = model.image(page, 0)
    return dict(**cached, pdf=page.suffix=='.pdf', id=page.stem,
                text_ref=model.text(row)['entities'], image_ref=img['entities'])

root = Path('/data/input')
jobs = list(zip(sorted((root/'images').iterdir()),
                map(json.loads,(root/'text_input.jsonl').read_text().splitlines()),strict=True))
with mp.get_context('fork').Pool(min(len(jobs),rt.available_cpus())) as pool:
    for obj in pool.imap(run, jobs, chunksize=3):
        print(json.dumps(obj,ensure_ascii=False),flush=True)
"""


def prepare(work, name, source):
    dest = work.resolve()/name
    dest.mkdir()
    batch = list(rows(source))
    gold, pages, sizes, styles, inputs = bench.prepare(dest,batch)
    if name in KNOWN:
        expected = load(PANEL/f"{name}-11b.json")
        if (inputs != expected["inputs"] or digest(source) != expected["dataset_sha256"]
                or expected["score"]["image_id"] != IMAGE):
            raise ValueError(f"{name} reference inputs changed")
    with (dest/"ocr.jsonl").open("x") as handle:
        subprocess.run(["docker","--context","default","run","--rm","--network","none",
                        "-v",f"{dest}/input:/data/input:ro","-e","PYTHONPATH=/app/scripts/ner",
                        "-e","OMP_THREAD_LIMIT=1","-e","OMP_NUM_THREADS=1","-e","OPENBLAS_NUM_THREADS=1",
                        IMAGE,"python","-c",CAPTURE], check=True, stdout=handle)
    with (dest/"paired.jsonl").open("x") as handle:
        for i,(r, cache) in enumerate(zip(batch,rows(dest/"ocr.jsonl"),strict=True)):
            uid = f"doc-{i:05d}"
            if (cache["id"] != uid or len(cache["boxes"]) != len(cache["ocr"])
                    or [cache["width"],cache["height"]] != list(sizes[uid])):
                raise ValueError(uid)
            print(json.dumps(dict(**r, page=pages[uid,0]["entities"], style=styles[uid],
                                  capture=cache),ensure_ascii=False), file=handle)
    save(dest/"meta.json",dict(image=IMAGE,source_sha256=digest(source),inputs=inputs,
                               paired_sha256=digest(dest/"paired.jsonl"),code=digest(Path(__file__))))
    print(name,len(batch),"paired reference outputs",flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work",type=Path)
    p.add_argument("names",nargs="+")
    p.add_argument("--data",type=Path)
    args = p.parse_args()
    for name in args.names:
        prepare(args.work,name,KNOWN[name] if name in KNOWN else args.data/f"{name}.jsonl")
