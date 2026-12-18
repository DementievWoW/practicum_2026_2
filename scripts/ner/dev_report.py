"""Dev views over the public example: gold contexts and per-class errors.

    python scripts/ner/dev_report.py context [--class ТЕЛЕФОН] [--left 50] [--right 25]
    python scripts/ner/dev_report.py errors --pred work/rules_out/text_pred.jsonl [--class IP]

Gold offsets come from work/oracle_fixed/text_pred.jsonl, i.e. the positions that
index the real input text (the shipped labels are shifted after the "fake." insert).
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = ROOT / "extracted/example_dataset/public/input/text_input.jsonl"
DEFAULT_GOLD = ROOT / "work/oracle_fixed/text_pred.jsonl"


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def load(input_path, gold_path):
    texts = {row["id"]: row["text"] for row in read_jsonl(input_path)}
    gold = {row["id"]: row["entities"] for row in read_jsonl(gold_path)}
    return texts, gold


def visible(value):
    return value.replace("\r", "\\r").replace("\n", "\\n").replace("\t", "\\t")


def show(text, start, end, left, right):
    return f"{visible(text[max(0, start - left):start])}<<{visible(text[start:end])}>>{visible(text[end:end + right])}"


def iou(a, b):
    inter = max(0, min(a[1], b[1]) - max(a[0], b[0]))
    return inter / (max(a[1], b[1]) - min(a[0], b[0]))


def cmd_context(args):
    texts, gold = load(args.input, args.gold)
    rows = []
    for doc_id, entities in gold.items():
        text = texts[doc_id]
        for entity in entities:
            if args.klass and args.klass not in entity["type"]:
                continue
            rows.append((entity["type"], doc_id, entity["start"], entity["end"], text))
    for kind, doc_id, start, end, text in sorted(rows):
        print(f"{kind:26s} {doc_id} {start:6d} {show(text, start, end, args.left, args.right)}")


def cmd_errors(args):
    texts, gold = load(args.input, args.gold)
    predictions = {row["id"]: row["entities"] for row in read_jsonl(args.pred)}
    stats = defaultdict(lambda: [0, 0, 0])
    for doc_id, entities in gold.items():
        text = texts[doc_id]
        predicted = predictions.get(doc_id, [])
        by_class_gold = defaultdict(list)
        by_class_pred = defaultdict(list)
        for entity in entities:
            by_class_gold[entity["type"]].append((entity["start"], entity["end"]))
        for entity in predicted:
            by_class_pred[entity["type"]].append((entity["start"], entity["end"]))
        for kind in sorted(set(by_class_gold) | set(by_class_pred)):
            if args.klass and args.klass not in kind:
                continue
            used_gold, used_pred = set(), set()
            pairs = sorted(
                ((iou(p, g), pi, gi) for pi, p in enumerate(by_class_pred[kind])
                 for gi, g in enumerate(by_class_gold[kind]) if iou(p, g) >= 0.5),
                reverse=True,
            )
            for score, pi, gi in pairs:
                if pi not in used_pred and gi not in used_gold:
                    used_pred.add(pi)
                    used_gold.add(gi)
                    if score < 1.0:
                        stats[kind][2] += 1
                        if args.verbose:
                            p, g = by_class_pred[kind][pi], by_class_gold[kind][gi]
                            print(f"BOUNDARY {kind:26s} {doc_id} iou={score:.2f} "
                                  f"pred={show(text, p[0], p[1], 0, 0)} gold={show(text, g[0], g[1], 0, 0)}")
            for pi, p in enumerate(by_class_pred[kind]):
                if pi not in used_pred:
                    stats[kind][1] += 1
                    print(f"FP       {kind:26s} {doc_id} {show(text, p[0], p[1], args.left, args.right)}")
            for gi, g in enumerate(by_class_gold[kind]):
                if gi not in used_gold:
                    stats[kind][0] += 1
                    print(f"FN       {kind:26s} {doc_id} {show(text, g[0], g[1], args.left, args.right)}")
    print("\nclass                      FN  FP  boundary")
    for kind, (fn, fp, boundary) in sorted(stats.items()):
        print(f"{kind:26s} {fn:3d} {fp:3d} {boundary:3d}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("context", "errors"))
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--gold", type=Path, default=DEFAULT_GOLD)
    parser.add_argument("--pred", type=Path)
    parser.add_argument("--class", dest="klass", default="")
    parser.add_argument("--left", type=int, default=50)
    parser.add_argument("--right", type=int, default=25)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    if args.mode == "context":
        cmd_context(args)
    else:
        if args.pred is None:
            parser.error("--pred is required for errors")
        cmd_errors(args)


if __name__ == "__main__":
    main()
