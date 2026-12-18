"""Evaluate the local public example. Store only aggregates, never example strings."""
import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import cpu90_audit as audit
import cpu90_images as scores
import cpu90_runtime as runtime
import scraber80
import v3_ocr as boxes


ROOT = Path(__file__).resolve().parents[2]
PUBLIC = ROOT / "extracted/example_dataset/public"


def rows(path):
    data = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        obj = json.loads(line)
        key = (obj["id"], obj.get("page"))
        if key in data:
            raise ValueError("Duplicate record")
        data[key] = obj
    return data


def evaluate(labels, predictions, images=False):
    if labels.keys() != predictions.keys():
        raise ValueError("Output and gold identifiers differ")
    meter = scores.Scores()
    categories = runtime.categories()

    def spans(row):
        return [(e["type"], e["bbox"] if images else (e["start"], e["end"]))
                for e in row["entities"]]

    for key, row in labels.items():
        pred = predictions[key]
        for e in pred["entities"]:
            if e["category"] != categories[e["type"]] or not 0 <= e["confidence"] <= 1:
                raise ValueError("Invalid prediction")
        meter.add(spans(row), spans(pred), boxes._iou if images else scores.text_iou)
    return meter.report(True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--context")
    parser.add_argument("--image", default="practicum-cpu:local")
    args = parser.parse_args()
    docker = ["docker"] + (["--context", args.context] if args.context else [])
    iid = subprocess.check_output([*docker, "image", "inspect", "--format", "{{.Id}}", args.image],
                                  text=True).strip()
    src = PUBLIC / "input/text_input.jsonl"
    # The original example uses imgs/. Mount this directory as images/ without copying data.
    with TemporaryDirectory() as output:
        subprocess.run([*docker, "run", "--rm", "--network", "none",
                        "-v", f"{src}:/data/input/text_input.jsonl:ro",
                        "-v", f"{PUBLIC}/input/imgs:/data/input/images:ro",
                        "-v", f"{output}:/data/output", iid, "python", "predict.py",
                        "--input", "/data/input", "--output", "/data/output"], check=True)
        predictions = rows(Path(output) / "text_pred.jsonl")
        pages = rows(Path(output) / "img_pred.jsonl")
    labels = PUBLIC / "labels"
    text = rows(src)
    gold = rows(labels / "text_labels.jsonl")
    mismatches = sum(text[key]["text"][e["start"]:e["end"]] != e["text"]
                     for key, row in gold.items() for e in row["entities"])
    image = evaluate(rows(labels / "imgs_labels.jsonl"), pages, True)
    reports = {"as_distributed": evaluate(gold, predictions)}
    corrected = ROOT / "work/oracle_fixed/text_pred.jsonl"
    if corrected.exists():
        reports["previously_corrected_offsets"] = evaluate(rows(corrected), predictions)
    result = {"image_id": iid, "input_sha256": scraber80.file_hash(src),
              "documents": len(text), "pages": len(pages), "offset_mismatches": mismatches,
              "image": image, "text": reports, "local_mix": {}}
    for name, report in reports.items():
        mix = .7 * report["Q_active"] + .3 * image["Q_active"]
        result["local_mix"][name] = mix
        print(name, report["Q_active"], image["Q_active"], mix)
    audit.save(args.out, result)


if __name__ == "__main__":
    main()
