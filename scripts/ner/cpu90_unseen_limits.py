"""Replay the frozen candidate and bound the payoff from removing false alarms. No training."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cpu90_audit as audit
import cpu90_multiformat as bench
import cpu90_public as public
import scraber80


def limits(labels, predictions, images):
    raw = public.evaluate(labels, predictions, images)
    silenced = {k: row if labels[k]["entities"] else dict(row, entities=[])
                for k, row in predictions.items()}
    negatives = public.evaluate(labels, silenced, images)
    # The official assignment is frozen. Removing all unmatched predictions
    # retains the identical matched set, so summed IoU is unchanged.
    clean = [2*v["matched"]*v["mean_matched_iou"]/(v["gold"]+v["matched"])
             for v in raw["per_class"].values() if v["gold"]]
    return {"actual": raw["Q_active"], "none_on_negative_documents": negatives["Q_active"],
            "remove_all_unmatched_predictions": sum(clean)/len(clean),
            "perfect_match_boundaries_only": sum(v["f1"] for v in raw["per_class"].values())/raw["classes"],
            "predictions_on_negatives": raw["micro"]["predicted"]-negatives["micro"]["predicted"],
            "all_unmatched_predictions": raw["micro"]["predicted"]-raw["micro"]["matched"],
            "all_unmatched_labels": raw["micro"]["gold"]-raw["micro"]["matched"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    base = audit.BASE/"cpu90-16"
    reference = json.loads((base/"unseen-09-10.json").read_text())
    candidate = reference["arms"]["candidate"]
    dataset = base/"unseen.jsonl"
    if reference["dataset_sha256"] != scraber80.file_hash(dataset):
        raise ValueError("Dataset changed")
    with TemporaryDirectory() as work:
        root = Path(work)
        rows = list(bench.diversity.read(dataset))
        gold, pages, sizes, _, meta = bench.prepare(root, rows)
        if meta != reference["inputs"]:
            raise ValueError("Rendering changed")
        summary, (texts, images) = bench.evaluation.run(
            root, ["docker", "--context", "default"], candidate["image_id"], "replay", gold, pages, sizes)
        if summary["sha256"] != candidate["sha256"]:
            raise ValueError("Replay predictions changed")
    text, image = limits(gold, texts, False), limits(pages, images, True)
    mix = {k: .7*text[k]+.3*image[k] for k in (
        "actual", "none_on_negative_documents", "remove_all_unmatched_predictions", "perfect_match_boundaries_only")}
    audit.save(args.out, {"text": text, "image": image, "mix": mix, "image_id": summary["image_id"],
                          "sha256": summary["sha256"], "source_sha256": scraber80.file_hash(Path(__file__)),
                          "oracle_only": True, "dataset_sha256": reference["dataset_sha256"]})


if __name__ == "__main__":
    main()
