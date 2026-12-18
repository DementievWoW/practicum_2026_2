"""Replay a previously opened multiformat control with a single frozen container."""
import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import cpu90_audit as audit
import cpu90_multiformat as bench
import cpu90_reserve_eval as evaluation
import scraber80


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("previous", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--context",default="default")
    parser.add_argument("--image",required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    previous = json.loads(args.previous.read_text())
    docker = ["docker","--context",args.context]
    image_id = subprocess.check_output([*docker,"image","inspect","--format","{{.Id}}",args.image],
                                       text=True).strip()
    if (scraber80.file_hash(args.dataset) != previous["dataset_sha256"]
            or scraber80.file_hash(Path(bench.__file__)) != previous["source_sha256"]):
        raise ValueError("Renderer or data changed")
    with TemporaryDirectory() as work:
        root = Path(work)
        rows = list(bench.diversity.read(args.dataset))
        gold, pages, sizes, styles, metadata = bench.prepare(root,rows)
        if metadata != previous["inputs"]:
            raise ValueError("Inputs differ from original comparison")
        summary, output = evaluation.run(root,docker,image_id,"replay",gold,pages,sizes)
        summary["page_groups"] = bench.breakdown(pages,output[1],styles)
    audit.save(args.out,{"development_replay":True, "inputs":metadata, "score":summary,
                         "dataset_sha256":previous["dataset_sha256"],
                         "previous_sha256":scraber80.file_hash(args.previous),
                         "source_sha256":scraber80.file_hash(Path(__file__))})


if __name__ == "__main__":
    main()
