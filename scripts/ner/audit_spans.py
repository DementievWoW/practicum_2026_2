"""Audit the shape of what the rules predict, independent of any gold labels.

    python audit_spans.py <dataset> --data DATA_DIR --out OUT_DIR [--workers N] [--limit N]

For every prediction the audit records the rule anchor (field label, context, none) and the
checksum status, and checks two things that need no labels:

* an IP span must be a valid address for the standard library;
* a URL span must have a scheme, no whitespace, balanced brackets and no trailing punctuation.
"""
import argparse
import collections
import ipaddress
import json
import multiprocessing
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import eval_external  # noqa: E402
from pii_rules import scan, select  # noqa: E402

URL_PUNCTUATION = ",.;:!?)]}'\"»«"
STATE = {}


def verdict(span, kind, gold, mapping):
    """Where a prediction falls relative to the gold spans of one document."""
    length = max(1, span[1] - span[0])
    mapped = [(start, end, mapping[label]) for start, end, label in gold if label in mapping]
    negative = [(start, end) for start, end, label in gold if label not in mapping and label == eval_external.NEGATIVE]
    other = [(start, end) for start, end, label in gold if label not in mapping and label != eval_external.NEGATIVE]
    best, best_share = None, 0.0
    for index, (start, end, _) in enumerate(mapped):
        share = eval_external.overlap(span, (start, end)) / length
        if share > best_share:
            best, best_share = index, share
    if best is not None and best_share >= 0.5:
        return "внутри золота" if kind in mapped[best][2] else "чужой класс"
    if any(eval_external.overlap(span, item) / length >= 0.5 for item in negative):
        return "размеченный негатив"
    if any(eval_external.overlap(span, item) / length >= 0.5 for item in other):
        return "метка без класса"
    return "вне разметки"


def url_problem(value):
    if not value.split(":", 1)[0].isalnum() and "." not in value.split(":", 1)[0] and "+" not in value.split(":", 1)[0] and "-" not in value.split(":", 1)[0]:
        return "нет схемы"
    if any(char.isspace() for char in value):
        return "пробел внутри"
    if value != value.strip():
        return "пробел по краям"
    if value[-1] in URL_PUNCTUATION:
        return "пунктуация в конце"
    if value.count("[") != value.count("]"):
        return "несбалансированные скобки"
    if value.count("(") != value.count(")"):
        return "несбалансированные круглые скобки"
    return ""


def audit(text, gold, mapping):
    result = {"anchors": collections.Counter(), "bad_ip": collections.Counter(), "bad_url": collections.Counter(),
              "examples": collections.defaultdict(list), "verdicts": collections.Counter()}
    for candidate in select(scan(text)):
        value = text[candidate.start:candidate.end]
        result["anchors"][(candidate.type, candidate.anchor or "нет", candidate.checksum or "нет")] += 1
        result["verdicts"][(candidate.type, candidate.anchor or "нет", candidate.checksum or "нет",
                            verdict((candidate.start, candidate.end), candidate.type, gold, mapping))] += 1
        problem = ""
        if candidate.type == "IP":
            try:
                ipaddress.ip_address(value)
            except ValueError:
                problem = "невалидный адрес"
        elif candidate.type == "URL":
            problem = url_problem(value)
        if problem:
            key = (candidate.type, problem, candidate.rule)
            result["bad_ip" if candidate.type == "IP" else "bad_url"][key] += 1
            if len(result["examples"][key]) < 6:
                result["examples"][key].append(eval_external.show(text, (candidate.start, candidate.end)))
    return result


def _init(mapping):
    STATE["mapping"] = mapping


def _work(batch):
    result = {"anchors": collections.Counter(), "bad_ip": collections.Counter(), "bad_url": collections.Counter(),
              "examples": collections.defaultdict(list), "verdicts": collections.Counter()}
    for _, text, gold in batch:
        part = audit(text, gold, STATE["mapping"])
        result["anchors"].update(part["anchors"])
        result["verdicts"].update(part["verdicts"])
        result["bad_ip"].update(part["bad_ip"])
        result["bad_url"].update(part["bad_url"])
        for key, items in part["examples"].items():
            room = 6 - len(result["examples"][key])
            if room > 0:
                result["examples"][key].extend(items[:room])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", choices=sorted(eval_external.LOADERS))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    loader, relative, mapping_name = eval_external.LOADERS[args.dataset]
    mapping = eval_external.MAPPINGS[mapping_name]
    args.out.mkdir(parents=True, exist_ok=True)
    total = {"anchors": collections.Counter(), "bad_ip": collections.Counter(), "bad_url": collections.Counter(),
             "examples": collections.defaultdict(list), "verdicts": collections.Counter()}
    documents = 0

    def batched():
        nonlocal documents
        batch = []
        for doc_id, text, gold in loader(args.data / relative, args.limit):
            if doc_id is None:
                break
            documents += 1
            batch.append((doc_id, text, gold))
            if len(batch) >= 200:
                yield batch
                batch = []
        if batch:
            yield batch

    with multiprocessing.Pool(args.workers, initializer=_init, initargs=(mapping,)) as pool:
        for part in pool.imap_unordered(_work, batched()):
            total["anchors"].update(part["anchors"])
            total["verdicts"].update(part["verdicts"])
            total["bad_ip"].update(part["bad_ip"])
            total["bad_url"].update(part["bad_url"])
            for key, items in part["examples"].items():
                room = 6 - len(total["examples"][key])
                if room > 0:
                    total["examples"][key].extend(items[:room])

    lines = [f"# Аудит предсказаний: {args.dataset}", "", f"Документов {documents}.", "",
             "## По источнику", "", "| Класс | Подпись поля | Контрольная сумма | Предсказаний |", "|---|---|---|---:|"]
    for (kind, anchor, checksum), count in sorted(total["anchors"].items(), key=lambda item: (item[0][0], -item[1])):
        lines.append(f"| {kind} | {anchor} | {checksum} | {count} |")
    if total["verdicts"]:
        lines += ["", "## Куда попадают предсказания", "",
                  "| Класс | Подпись поля | Контрольная сумма | Внутри золота | Чужой класс | Метка без класса | Размеченный негатив | Вне разметки |",
                  "|---|---|---|---:|---:|---:|---:|---:|"]
        names = ("внутри золота", "чужой класс", "метка без класса", "размеченный негатив", "вне разметки")
        keys = sorted({key[:3] for key in total["verdicts"]}, key=lambda item: (item[0], item[1], item[2]))
        for key in keys:
            counts = [total["verdicts"][(*key, name)] for name in names]
            lines.append(f"| {key[0]} | {key[1]} | {key[2]} | " + " | ".join(str(count) for count in counts) + " |")
    for title, counter in (("IP", total["bad_ip"]), ("URL", total["bad_url"])):
        lines += ["", f"## Проблемы формы: {title}", ""]
        if not counter:
            lines.append("Нет.")
        for (kind, problem, rule), count in counter.most_common():
            lines += [f"### {problem} — {rule} — {count}", ""]
            lines += [f"- `{item}`" for item in total["examples"][(kind, problem, rule)]]
            lines.append("")
    (args.out / f"audit_{args.dataset}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{args.dataset}: documents {documents}, bad IP {sum(total['bad_ip'].values())}, "
          f"bad URL {sum(total['bad_url'].values())}")


if __name__ == "__main__":
    main()
