"""Evaluate adjacent field links on the seen probes without changing their generators."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path

import torch

import cpu90_audit as audit
import cpu90_images as images
import cpu90_links as links
import cpu90_shift as shift
import cpu90_text as texts
import scraber80
import v3_ocr as geo


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=[*texts.DATA, "shift", "e7"])
    parser.add_argument("out", type=Path)
    parser.add_argument("--cache", type=Path)
    args = parser.parse_args()
    predict, _ = audit.load()
    if args.dataset == "e7":
        report = images.evaluate(images.read_pages(args.cache), "rus+eng", predict, links.variants)
        print({k: r["Q_active"] for k, r in report["results"].items() if k.endswith("/lines")})
    elif args.dataset == "shift":
        rows = list(shift.generate())
        with ThreadPoolExecutor(len(os.sched_getaffinity(0))) as pool:
            pages = list(pool.map(shift.render, rows))
        report = {}
        for group in (*shift.STYLES, "all"):
            use = [i for i, row in enumerate(rows) if group in (row["style"], "all")]
            result = texts.compare([rows[i] for i in use], predict, links.variants)["results"]
            scores = {name: images.Scores() for name in result}
            for i in use:
                truth, ocr = pages[i]
                text = ocr["text"]
                for name, spans in links.variants(text, predict(text)).items():
                    texts.validate(text, spans)
                    scores[name].add(truth, list(images.by_line(text, ocr["boxes"], spans)), geo._iou)
            report[group] = {}
            for name, stats in result.items():
                box = scores[name].report()
                report[group][name] = {
                    "text": {k: v for k, v in stats.items() if k != "per_class"},
                    "image": box, "local_mix": .7 * stats["Q_active"] + .3 * box["Q_active"]}
            print(group, {k: round(v["local_mix"], 4) for k, v in report[group].items()})
    else:
        report = texts.compare(texts.rows_for(args.dataset), predict, links.variants)
        print(args.dataset, {k: (r["Q_active"], r["TP"], r["FP"], r["FN"], r["empty_fp"])
                             for k, r in report["results"].items()})
    report["hashes"] = {p.name: scraber80.file_hash(p) for p in
                        (Path(links.__file__), Path(shift.__file__), Path(__file__))}
    audit.save(args.out, report)


if __name__ == "__main__":
    main()
