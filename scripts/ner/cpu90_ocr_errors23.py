"""Audit text and page transitions on the same Reviewed annotations. No inference."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import isclose
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "experiments/ner/ml_scraber"
REFERENCE = ROOT / "cpu90-20/reviewed-11b.json"
OUTPUT = ROOT / "cpu90-23/ocr-reviewed.json"


def iou(a, b):
    if "bbox" not in a:
        left, right = max(a["start"], b["start"]), min(a["end"], b["end"])
        return max(0, right-left) / (max(a["end"], b["end"])-min(a["start"], b["start"]))
    x, y, r, d = a["bbox"]
    u, v, s, t = b["bbox"]
    area = max(0, min(r, s)-max(x, u)) * max(0, min(d, t)-max(y, v))
    return area / ((r-x)*(d-y) + (s-u)*(t-v) - area)


def matches(gold, preds, meter):
    # Reject ambiguous graphs instead of assuming greedy assignment is optimal.
    hits = {}
    used = set()
    for i, g in enumerate(gold):
        for j, p in enumerate(preds):
            if g["type"] == p["type"] and (score := iou(g, p)) >= 0.5:
                if i in hits or j in used:
                    raise ValueError("Non-unique IoU matching requires assignment")
                hits[i] = score
                used.add(j)
    meter.update(gold=len(gold), predicted=len(preds), matched=len(hits),
                 iou_sum=sum(hits.values()))
    return hits


def compact(s):
    return "".join(s.split())


def evidence(row, span, page):
    c = row["capture"]
    x, y, r, d = page["bbox"]
    indices = [i for i, b in enumerate(c["boxes"]) if b and
               2*x <= b[0]+b[2] < 2*r and 2*y <= b[1]+b[3] < 2*d]
    value = row["text"][span["start"]:span["end"]]
    if not indices:
        status = "no_centers"
    else:
        fragment = c["ocr"][indices[0]:indices[-1]+1]
        if fragment == value:
            status = "exact"
        elif compact(fragment) == compact(value):
            status = "whitespace"
        elif compact(fragment).casefold() == compact(value).casefold():
            status = "case_or_whitespace"
        else:
            status = "different"
    overlap = [(p["type"] == page["type"], iou(page, p)) for p in c["image_ref"]]
    if any(not same and score >= .5 for same, score in overlap):
        region = "other_type_iou_ge_half"
    elif any(same and score > 0 for same, score in overlap):
        region = "same_type_below_half"
    elif any(score > 0 for _, score in overlap):
        region = "other_type_below_half"
    else:
        region = "no_prediction_overlap"
    return status, region


def audit(source):
    raw = source.read_bytes()
    meta = json.loads(source.with_name("meta.json").read_bytes())
    ref = json.loads(REFERENCE.read_bytes())
    score = ref["score"]
    if (sha256(raw).hexdigest() != meta["paired_sha256"] or meta["inputs"] != ref["inputs"]
            or meta["source_sha256"] != ref["dataset_sha256"] or meta["image"] != score["image_id"]):
        raise ValueError("Cache does not match Reviewed 11b")
    meters = {"text": Counter(), "image": Counter()}
    totals = Counter()
    groups = defaultdict(lambda: defaultdict(Counter))
    misses = defaultdict(lambda: defaultdict(Counter))
    ids = set()
    for line in raw.splitlines():
        row = json.loads(line)
        c = row["capture"]
        if c["id"] in ids or len(c["ocr"]) != len(c["boxes"]):
            raise ValueError("Invalid cache record")
        ids.add(c["id"])
        text = matches(row["entities"], c["text_ref"], meters["text"])
        image = matches(row["page"], c["image_ref"], meters["image"])
        for i, (span, page) in enumerate(zip(row["entities"], row["page"], strict=True)):
            if span["type"] != page["type"]:
                raise ValueError("Gold order mismatch")
            key = ("both_hit" if i in image else "lost_on_page") if i in text else (
                "gained_on_page" if i in image else "both_missed")
            totals[key] += 1
            for axis, group in (("class", span["type"]), ("format", row["style"][0])):
                groups[axis][group][key] += 1
            if i not in image:
                status, region = evidence(row, span, page)
                diag = misses[key]
                diag["ocr_inside_box"][status] += 1
                diag["prediction_overlap"][region] += 1
                diag["ocr_by_class"][span["type"] + "|" + status] += 1
                diag["page_text"]["exact" if row["text"] == c["ocr"] else "different"] += 1
    if len(ids) != 240 or sum(totals.values()) != 231 or meters["image"]["matched"] != 131:
        raise ValueError("Unexpected Reviewed counts")
    for axis, meter in meters.items():
        expected = score[axis]["micro"]
        meter["mean_matched_iou"] = meter.pop("iou_sum") / meter["matched"]
        if not all(isclose(v, expected[k], abs_tol=1e-12, rel_tol=0) for k, v in meter.items()):
            raise ValueError("Mismatch with reference " + axis)
    return dict(records=len(ids), paired_sha256=meta["paired_sha256"], image_id=meta["image"],
                reference_sha256=sha256(REFERENCE.read_bytes()).hexdigest(), checked=meters,
                transitions=totals, groups=groups, page_miss_evidence=misses,
                method="Same class, IoU >= 0.5, unique edges checked. Gold pairs by render order. "
                       "OCR slice from first to last glyph centered inside gold box.",
                limits="Open development data. Differences include geometry and context effects. "
                       "No causal attribution. Counts concern gold mentions, excluding false positives.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paired", type=Path)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args()
    result = audit(args.paired)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    print(result["transitions"], result["groups"]["format"], dict(result["page_miss_evidence"]["lost_on_page"]))
