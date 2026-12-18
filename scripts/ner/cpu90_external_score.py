"""Paired text evaluation using each corpus' supported class inventory, with an optional coarse view."""
import argparse
from collections import Counter, defaultdict
from itertools import chain
import json
from pathlib import Path
import re
import unicodedata

import numpy as np

import cpu90_audit as audit
import cpu90_external_run as runner
import cpu90_images as scores
import cpu90_runtime as runtime
import v3_ocr


ARMS = ("baseline", "candidate")
SUITES = {"original": ("pow", "sanorian", "nerel", "multi"),
          "additional": ("alexen", "scrub", "nemotron")}
NEREL = {"CITY": "ГОРОД", "COUNTRY": "СТРАНА", "ORGANIZATION": "ОРГАНИЗАЦИЯ"}
EXTRA = {"PERSON": "PERSON", "DISTRICT": "МЕСТОПОЛОЖЕНИЕ", "LOCATION": "МЕСТОПОЛОЖЕНИЕ",
         "STATE_OR_PROVINCE": "МЕСТОПОЛОЖЕНИЕ", "PROFESSION": "ДОЛЖНОСТЬ"}
MERGE = {"ИМЯ": "PERSON", "ОТЧЕСТВО": "PERSON", "ФАМИЛИЯ": "PERSON",
         "ПАСПОРТ_СЕРИЯ": "PASSPORT", "ПАСПОРТ_НОМЕР": "PASSPORT",
         "ИНН_ФЛ": "INN", "ИНН_ЮЛ": "INN"}


def normalize(t):
    return " ".join(unicodedata.normalize("NFKC", t).casefold().split())


def template(t, truth):
    end = 0
    masked = []
    for k, (a, b) in sorted(truth, key=lambda x: (x[1][0], -x[1][1])):
        if a >= end:
            masked += [t[end:a], "<"+k+">"]
            end = b
    return re.sub(r"\d+", "#", normalize("".join([*masked, t[end:]])))


def projected(entities, corpus, coarse):
    labels = {k: k for k in audit.LABELS}
    if coarse:
        labels.update({v: v for v in MERGE.values()})
    if corpus.startswith("nerel"):
        labels = {**NEREL, **(EXTRA if coarse else {})}
    return [(labels[e["type"]], (e["start"], e["end"])) for e in entities if e["type"] in labels]


def predicted(t, entities, support, coarse):
    spans = []
    previous = set()
    for e in sorted(entities, key=lambda span: (span["start"], span["end"])):
        a, b, raw = e["start"], e["end"], e["type"]
        label = MERGE.get(raw, raw) if coarse else raw
        if label not in support:
            continue
        if (coarse and spans and spans[-1][0] == label and label in ("PERSON", "PASSPORT")
                and raw in MERGE and raw not in previous and spans[-1][1][1] <= a
                and re.fullmatch(r"[ №\t-]{0,4}", t[spans[-1][1][1]:a])):
            spans[-1] = label, (spans[-1][1][0], b)
            previous.add(raw)
        else:
            spans.append((label, (a, b)))
            previous = {raw}
    return spans


def interval(groups, iterations=2000):
    blocks = np.stack(list(groups.values()))
    rng = np.random.default_rng(42)
    n = len(blocks)
    flat = blocks.reshape(n, -1)
    deltas = []
    for start in range(0, iterations, 100):
        weights = rng.multinomial(n, np.full(n, 1/n), size=min(100, iterations-start))
        sums = (weights @ flat).reshape(-1, *blocks.shape[1:])
        num, den = sums[..., 0], sums[..., 1]
        q = np.divide(num, den, out=np.zeros_like(num), where=den > 0)
        # A rare class missing from a draw contributes zero in both arms.
        # Use the same fixed support as the point statistic.
        macro = q.mean(axis=-1)
        deltas.extend(macro[:, 1]-macro[:, 0])
    return {"iterations": iterations, "seed": 42, "delta_95": np.quantile(deltas, [.025, .975]).tolist()}


def evaluate(dataset, rows, coarse, exclude=()):
    support = sorted({k for r, _ in rows for k, _ in projected(r["entities"], dataset, coarse)} - set(exclude))
    if not support:
        raise ValueError("No compatible labels")
    if coarse and set(support).intersection(MERGE):
        raise ValueError("Coarse view expects source annotations already grouped")
    index = {k: i for i, k in enumerate(support)}
    totals = [defaultdict(lambda: [0, 0, 0, 0.]) for _ in ARMS]
    exact, empty_fires = [0, 0], [0, 0]
    groups, frequencies = {}, Counter()
    empty = changes = 0
    edits_by_document = Counter()
    errors = defaultdict(lambda: [0, 0])
    outside = [0, 0]
    edits = np.zeros(4, dtype=int)
    for row, answers in rows:
        t = row["text"]
        truth = [span for span in projected(row["entities"], dataset, coarse) if span[0] in index]
        empty += not truth
        key = template(t, truth)
        frequencies[key] += 1
        counts = groups.setdefault(key, np.zeros((2, len(support), 2)))
        sets = []
        for j, entities in enumerate(answers):
            spans = predicted(t, entities, index, coarse)
            outside[j] += sum((MERGE.get(e["type"], e["type"]) if coarse else e["type"])
                              not in index for e in entities)
            empty_fires[j] += int(not truth and bool(spans))
            local = defaultdict(lambda: [0, 0, 0, 0.])
            v3_ocr._score(local, truth, spans, scores.text_iou, .5)
            for k, values in local.items():
                for i, value in enumerate(values):
                    totals[j][k][i] += value
                counts[j, index[k]] += (2*values[3], values[0]+values[1])
            sets.append(set(spans))
            if len(sets[-1]) != len(spans) or len(set(truth)) != len(truth):
                raise ValueError("Duplicate typed interval in evaluation")
            exact[j] += len(sets[-1] & set(truth))
            errors[key][j] += len(sets[-1] ^ set(truth))
        a, b = sets
        changes += a != b
        if a != b:
            diff = len(b ^ set(truth)) - len(a ^ set(truth))
            edits_by_document["worse" if diff > 0 else "better" if diff < 0 else "tie"] += 1
        edits += [len((b-a) & set(truth)), len((a-b) & set(truth)),
                  len(b-a-set(truth)), len(a-b-set(truth))]
    report = {"documents": len(rows), "without_mapped_gold": empty, "classes": support,
              "changed_document_exact_errors": dict(edits_by_document),
              "changed_documents": changes, "exact_added_lost_extra_added_lost": edits.tolist(),
              "masked_templates": len(groups), "top10_documents": sum(v for _, v in frequencies.most_common(10)),
              "template_bootstrap": interval(groups)}
    for j, arm in enumerate(ARMS):
        out = v3_ocr._summary(totals[j])
        out["macro_q"] = sum(v["q"] for v in out["per_class"].values())/len(support)
        out["exact_tp"] = exact[j]
        out["excluded_predictions"] = outside[j]
        out["template_mean_exact_fp_plus_fn"] = sum(
            v[j]/frequencies[k] for k, v in errors.items()) / len(groups)
        out["exact_micro_f1"] = 2*exact[j]/(out["micro"]["gold"]+out["micro"]["predicted"])
        out["predictions_on_documents_without_mapped_gold"] = empty_fires[j]
        report[arm] = out
    report["delta"] = report["candidate"]["macro_q"]-report["baseline"]["macro_q"]
    return report


def negative_audit(rows, classes, raw_path=None):
    """Assess genuinely unlabelled source records, including out-of-projection predictions."""
    if raw_path:
        import pyarrow.parquet as pq
        import cpu90_luna_pow as pow_source
        if runner.sha(raw_path) != pow_source.SHA:
            raise ValueError("Unknown validation data")
        raw = pq.read_table(raw_path, columns=["id", "text", "entities"]).to_pylist()
    else:
        raw = [r for r, _ in rows]
    fires = {scope: [set(), set()] for scope in ("all", "comparable")}
    n = 0
    for i, (src, (row, answers)) in enumerate(zip(raw, rows, strict=True)):
        if src["text"] != row["text"] or row["id"] != src["id"]:
            raise ValueError("Raw records misaligned")
        if src["entities"]:
            continue
        n += 1
        for j, pred in enumerate(answers):
            if pred:
                fires["all"][j].add(i)
            if any(e["type"] in classes for e in pred):
                fires["comparable"][j].add(i)
    return {"source_unlabelled_documents": n, **{
        k: {"baseline": len(a), "candidate": len(b), "added": len(b-a), "removed": len(a-b)}
        for k, (a, b) in fires.items()}}


def records(path):
    with path.open(encoding="utf-8") as file:
        yield from map(json.loads, file)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("datasets", type=Path, nargs="+")
    parser.add_argument("--suite", choices=SUITES, default="original", help=str(SUITES))
    args = parser.parse_args()
    manifest = json.loads((args.work/"manifest.json").read_text())
    source = args.work/"input/text_input.jsonl"
    files = [args.work/k/"text_pred.jsonl" for k in ARMS]
    if (runner.sha(source) != manifest["inputs_sha256"]
            or any(runner.sha(f) != manifest["arms"][arm]["sha256"] for arm, f in zip(ARMS, files))
            or [runner.sha(f) for f in args.datasets] != [d["sha256"] for d in manifest["datasets"]]):
        raise ValueError("Run and score files differ")
    splits, seen = defaultdict(list), set()
    gold = chain.from_iterable(((name, row) for row in records(f)) for name, f in
                               zip(SUITES[args.suite], args.datasets, strict=True))
    categories = runtime.categories()
    for i, ((name, r), inp, *preds) in enumerate(zip(gold, records(source), *map(records, files), strict=True), 1):
        t = r["text"]
        if inp != {"text": t, "id": str(i)} or any(p["id"] != str(i) for p in preds):
            raise ValueError("Gold and predictions are not aligned")
        key = normalize(t)
        if key in seen:
            raise ValueError("Duplicate normalized text")
        seen.add(key)
        for p in [r, *preds]:
            for e in p["entities"]:
                a, b, k = e["start"], e["end"], e["type"]
                if type(a) is not int or type(b) is not int or not 0 <= a < b <= len(t):
                    raise ValueError("Out-of-range interval")
                if p is not r and (categories[k] != e["category"] or not 0 <= e["confidence"] <= 1):
                    raise ValueError("Invalid prediction")
        if name == "multi":
            name = {"ru": "rmr", "en": "gretel"}[r["lang"]]
        pair = r, [p["entities"] for p in preds]
        splits[name].append(pair)
        if name == "nerel" and r["split"] == "test":
            splits["nerel_test"].append(pair)
    reports = {}
    for name, rows in splits.items():
        reports[name] = {}
        variants = ["direct"]
        if name in ("pow", "sanorian", "nerel", "nerel_test"):
            variants.append("coarse")
        if name == "pow":
            variants.append("without_phone_and_department")
        for variant in variants:
            exclude = ("ТЕЛЕФОН", "ПАСПОРТ_КОД_ПОДРАЗДЕЛЕНИЯ") if variant.startswith("without_") else ()
            result = evaluate(name, rows, variant == "coarse", exclude)
            if variant == "direct" and name in ("pow", "scrub"):
                raw = args.datasets[0].with_name("source.parquet") if name == "pow" else None
                result["negative_audit"] = negative_audit(rows, result["classes"], raw)
            reports[name][variant] = result
            print(name, variant, len(rows), len(result["classes"]), result["baseline"]["micro"]["gold"],
                  [round(result[arm]["macro_q"], 5) for arm in ARMS],
                  result["exact_added_lost_extra_added_lost"], result["template_bootstrap"]["delta_95"], flush=True)
    audit.save(args.report, {"run": manifest, "normalized_unique_texts": len(seen),
                             "source_sha256": runner.sha(Path(__file__)), "results": reports})


if __name__ == "__main__":
    main()
