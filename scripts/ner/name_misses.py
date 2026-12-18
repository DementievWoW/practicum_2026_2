"""Break down the missed name spans of the external datasets by cause.

    python name_misses.py <dataset> --data DATA_DIR --out OUT_DIR [--workers N] [--limit N]

Cause buckets for a gold span of the name group that the rules do not cover:

* context: the span alone is recognised by the name rules, the document context hides it;
* morphology: the span becomes recognisable once the -ия and -ь first name forms are fixed;
* case: a token is written in upper, lower or mixed case;
* single known: one token that is a known first name or has a surname shape;
* single unknown: one token that is neither;
* other: everything else, mostly two unknown tokens.
"""
import argparse
import collections
import multiprocessing
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import eval_external  # noqa: E402
import pii_names  # noqa: E402
from pii_rules import predict  # noqa: E402

WORD = re.compile(r"[А-ЯЁа-яё]+(?:-[А-ЯЁа-яё]+)*")
PROPER = re.compile(r"[А-ЯЁ][а-яё]+(?:-[А-ЯЁ][а-яё]+)*")
STATE = {}


def fixed_forms(name):
    if name.endswith("ия"):
        stem = name[:-1]
        return {name, stem + "и", stem + "ю", stem + "ей", stem + "ею", stem + "ям", stem + "ях"}
    if name in ("Игорь", "Лазарь"):
        stem = name[:-1]
        return {name, stem + "я", stem + "ю", stem + "ем", stem + "е", stem + "и"}
    return pii_names._forms(name)


FIXED = frozenset(form.lower() for name in (*pii_names.MASCULINE, *pii_names.FEMININE) for form in fixed_forms(name))


def classify(span_text):
    if pii_names.find_names(span_text):
        return "context"
    tokens = WORD.findall(span_text)
    if any(PROPER.fullmatch(token) is None for token in tokens):
        return "case"
    if any(token.lower() in FIXED and token.lower() not in pii_names.FIRST_NAMES for token in tokens):
        return "morphology"
    if len(tokens) == 1:
        token = tokens[0]
        known = (token.lower() in pii_names.FIRST_NAMES or pii_names.is_patronymic(token)
                 or pii_names.is_surname(token) or pii_names.is_strong_surname(token))
        return "single_known" if known else "single_unknown"
    return "other"


def _init(classes_path, mapping):
    STATE["classes"] = eval_external.read_classes(classes_path)
    STATE["mapping"] = mapping


def _work(batch):
    causes = collections.Counter()
    examples = collections.defaultdict(list)
    for _, text, gold in batch:
        mapping = STATE["mapping"]
        preds = predict(text, STATE["classes"])
        for start, end, label in gold:
            allowed = mapping.get(label)
            if allowed is None or not (set(allowed) & set(eval_external.NAMES)):
                continue
            covered = any(pred["type"] in allowed
                          and eval_external.overlap((pred["start"], pred["end"]), (start, end))
                          >= 0.5 * max(1, pred["end"] - pred["start"]) for pred in preds)
            if covered:
                continue
            cause = classify(text[start:end])
            causes[(label, cause)] += 1
            if len(examples[(label, cause)]) < 12:
                examples[(label, cause)].append(eval_external.show(text, (start, end), 40, 15))
    return causes, examples


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", choices=sorted(eval_external.LOADERS))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--classes", type=Path, default=HERE / "classes.md")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    loader, relative, mapping_name = eval_external.LOADERS[args.dataset]
    args.out.mkdir(parents=True, exist_ok=True)
    total, samples = collections.Counter(), collections.defaultdict(list)

    def batched():
        batch = []
        for doc_id, text, gold in loader(args.data / relative, args.limit):
            if doc_id is None:
                break
            batch.append((doc_id, text, gold))
            if len(batch) >= 200:
                yield batch
                batch = []
        if batch:
            yield batch

    with multiprocessing.Pool(args.workers, initializer=_init,
                              initargs=(str(args.classes), eval_external.MAPPINGS[mapping_name])) as pool:
        for causes, examples in pool.imap_unordered(_work, batched(), chunksize=1):
            total.update(causes)
            for key, items in examples.items():
                room = 12 - len(samples[key])
                if room > 0:
                    samples[key].extend(items[:room])
    titles = {"context": "контекст", "morphology": "морфология", "case": "регистр",
              "single_known": "одно известное слово", "single_unknown": "одно неизвестное слово", "other": "прочее"}
    lines = [f"# Причины пропусков имён: {args.dataset}", "", "| Метка | Причина | Пропусков |", "|---|---|---:|"]
    for (label, cause), count in sorted(total.items()):
        lines.append(f"| {label} | {titles[cause]} | {count} |")
    for (label, cause), count in sorted(total.items()):
        lines += ["", f"## {label}: {titles[cause]} ({count})", ""]
        lines += [f"- `{item}`" for item in samples[(label, cause)]]
    (args.out / f"names_{args.dataset}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(args.dataset, dict(total))


if __name__ == "__main__":
    main()
