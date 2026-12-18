"""Check the URL and IP rules against public parser vectors.

    python check_vectors.py --data DATA_DIR --out OUT_DIR [--classes classes.md]

WPT URL vectors: an absolute input that the browser accepts should be one URL
span; a rejected input and a relative input should give none.
CPython and Go IP vectors: a string that the standard library accepts as an
address should be one IP span; anything else should give none.
"""
import argparse
import ipaddress
import json
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from eval_external import read_classes  # noqa: E402
from pii_rules import predict  # noqa: E402

SCHEME = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*:")
LITERAL = re.compile(r"\"([^\"\\\n]{3,80})\"|'([^'\\\n]{3,80})'|`([^`\n]{3,80})`")
IP_LIKE = re.compile(r"[0-9A-Fa-f:.%_/-]+")


def whole_span(text, kind, classes):
    return any(item["type"] == kind and item["start"] == 0 and item["end"] == len(text) for item in predict(text, classes))


def any_span(text, kind, classes):
    return any(item["type"] == kind for item in predict(text, classes))


def check_url_vectors(path, classes, examples):
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    buckets = {"absolute_valid": [0, 0, []], "absolute_valid_partial": [], "rejected_detected": [0, 0, []],
               "relative_detected": [0, 0, []]}
    for row in rows:
        if not isinstance(row, dict) or "input" not in row:
            continue
        text = row["input"]
        absolute = SCHEME.match(text) is not None
        if absolute and not row.get("failure"):
            if whole_span(text, "URL", classes):
                buckets["absolute_valid"][0] += 1
            elif any_span(text, "URL", classes):
                buckets["absolute_valid"][1] += 1
                buckets["absolute_valid_partial"].append(text)
            else:
                buckets["absolute_valid"][2].append(text)
        elif absolute:
            buckets["rejected_detected"][0] += 1
            if any_span(text, "URL", classes):
                buckets["rejected_detected"][1] += 1
                buckets["rejected_detected"][2].append(text)
        else:
            buckets["relative_detected"][0] += 1
            if any_span(text, "URL", classes):
                buckets["relative_detected"][1] += 1
                buckets["relative_detected"][2].append(text)
    lines = ["## WPT URL", "",
             f"Абсолютных валидных {buckets['absolute_valid'][0] + buckets['absolute_valid'][1] + len(buckets['absolute_valid'][2])}: "
             f"целиком {buckets['absolute_valid'][0]}, частично {buckets['absolute_valid'][1]}, "
             f"не найдено {len(buckets['absolute_valid'][2])}.",
             f"Отклонённых {buckets['rejected_detected'][0]}: найдено {buckets['rejected_detected'][1]}.",
             f"Относительных {buckets['relative_detected'][0]}: найдено {buckets['relative_detected'][1]}.", ""]
    for title, items in (("Валидные, не найдены", buckets["absolute_valid"][2]),
                         ("Валидные, найдены частично", buckets["absolute_valid_partial"]),
                         ("Отклонённые, но найдены", buckets["rejected_detected"][2]),
                         ("Относительные, но найдены", buckets["relative_detected"][2])):
        lines += [f"### {title} ({len(items)})", ""]
        lines += [f"- `{item}`" for item in items[:examples]]
        lines.append("")
    return lines


def check_ip_vectors(path, classes, examples, title):
    source = Path(path).read_text(encoding="utf-8")
    seen, valid, valid_missed, invalid, invalid_detected = set(), 0, [], 0, []
    for match in LITERAL.finditer(source):
        text = next(group for group in match.groups() if group is not None).strip()
        if text in seen or not IP_LIKE.fullmatch(text) or not any(char.isdigit() for char in text):
            continue
        if ":" not in text and "." not in text:
            continue
        seen.add(text)
        try:
            ipaddress.ip_address(text)
            is_valid = True
        except ValueError:
            is_valid = False
        if is_valid:
            valid += 1
            if not whole_span(text, "IP", classes):
                valid_missed.append(text)
        else:
            invalid += 1
            if any_span(text, "IP", classes):
                invalid_detected.append(text)
    lines = [f"## {title}", "",
             f"Валидных адресов {valid}: не найдено {len(valid_missed)}.",
             f"Невалидных строк {invalid}: найдено {len(invalid_detected)}.", "",
             f"### Валидные, не найдены ({len(valid_missed)})", ""]
    lines += [f"- `{item}`" for item in valid_missed[:examples]]
    lines += ["", f"### Невалидные, но найдены ({len(invalid_detected)})", ""]
    lines += [f"- `{item}`" for item in invalid_detected[:examples]]
    lines.append("")
    return lines, valid, len(valid_missed), invalid, len(invalid_detected)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--classes", type=Path, default=HERE / "classes.md")
    parser.add_argument("--examples", type=int, default=30)
    args = parser.parse_args()
    classes = read_classes(args.classes)
    args.out.mkdir(parents=True, exist_ok=True)
    random.seed(0)
    lines = ["# Векторы парсеров URL и IP", ""]
    lines += check_url_vectors(args.data / "wpt/urltestdata.json", classes, args.examples)
    summary = {}
    for name, title in (("cpython/test_ipaddress.py", "CPython ipaddress"), ("go/netip_test.go", "Go netip")):
        part, valid, missed, invalid, wrong = check_ip_vectors(args.data / name, classes, args.examples, title)
        lines += part
        summary[title] = {"valid": valid, "missed": missed, "invalid": invalid, "wrong": wrong}
    (args.out / "vectors.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
