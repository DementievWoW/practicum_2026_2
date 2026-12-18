"""Generalization stress test for the rule registry.

The public example is the only labelled data, and the rules were written on it,
so its score says nothing about unseen values, labels or formats. This harness
rewrites the example and measures what the rules still find.

    python scripts/ner/stress_generalization.py values      # new values, new format variants
    python scripts/ner/stress_generalization.py names       # names outside the built-in list
    python scripts/ner/stress_generalization.py synonyms    # labels the rules were not written against
    python scripts/ner/stress_generalization.py nolabel     # labels removed, shape rules alone
    python scripts/ner/stress_generalization.py all --seeds 5

Each mode prints Q_text as the scorer defines it, per-class recall, and missed
values with their context. Gold offsets are recomputed for every rewrite.
"""
import argparse
import collections
import json
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]

import stress_pool as pool  # noqa: E402
from pii_rules import predict, scan  # noqa: E402
from reference_pipeline import CLASSES_FILE, read_classes  # noqa: E402
from score import iou_span, match  # noqa: E402

ROOT = HERE.parents[1]
DEFAULT_INPUT = ROOT / "extracted/example_dataset/public/input/text_input.jsonl"
DEFAULT_GOLD = ROOT / "work/oracle_fixed/text_pred.jsonl"
NAME_CLASSES = ("ФАМИЛИЯ", "ИМЯ", "ОТЧЕСТВО")


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def generate(kind, rng, original):
    """A fresh value of one class, in a random format variant."""
    if kind == "ИНН_ЮЛ":
        return pool.inn(rng, 10)
    if kind == "ИНН_ФЛ":
        return pool.inn(rng, 12)
    if kind == "ОГРН":
        return pool.ogrn(rng)
    if kind == "СНИЛС":
        return pool.snils(rng)
    if kind == "КАРТА_PAN":
        return pool.card(rng)
    if kind == "IBAN":
        return pool.iban(rng)
    if kind == "СЧЕТ":
        return pool.account(rng, rng.choice(["40817", "40820", "40821", "42301", "42305", "42307"]))
    if kind == "РАСЧЕТНЫЙ_СЧЕТ":
        return pool.account(rng, rng.choice(["40502", "40603", "40702", "40703", "40802"]))
    if kind == "КОРР_СЧЕТ":
        return pool.account(rng, rng.choice(["30101", "30102"]))
    if kind == "БИК":
        return pool.bik(rng)
    if kind == "SWIFT":
        return pool.swift(rng)
    if kind == "ЭСП":
        return pool.esp(rng)
    if kind == "ТЕЛЕФОН":
        return pool.phone(rng)
    if kind == "EMAIL":
        return pool.email(rng)
    if kind == "URL":
        return pool.url(rng)
    if kind == "IP":
        return pool.ipv4(rng) if ":" not in original else pool.ipv6(rng)
    if kind == "MAC":
        return pool.mac(rng)
    if kind == "ТОКЕН":
        return pool.token(rng)
    if kind == "COOKIE":
        name = original.split("=", 1)[0]
        return f"{name}={pool.cookie_value(rng, original.split('=', 1)[1])}"
    if kind == "ЛОГИН":
        return pool.login(rng)
    if kind == "ПАРОЛЬ":
        return pool.password(rng)
    if kind == "ДАТА_РОЖДЕНИЯ":
        return pool.date(rng)
    if kind == "КАРТА_СРОК":
        return pool.expiry(rng)
    if kind == "КАРТА_CVV":
        return pool.digits(rng, rng.choice([3, 3, 4]))
    if kind == "КАРТА_PIN":
        return pool.digits(rng, rng.choice([4, 4, 6]))
    if kind == "VIN":
        return pool.vin(rng)
    if kind == "ГОСНОМЕР":
        return pool.plate(rng)
    if kind == "ПТС":
        return pool.pts(rng, original)
    if kind == "ОСАГО":
        return pool.osago(rng)
    if kind == "ГЕОЛОКАЦИЯ":
        return pool.geo(rng)
    if kind == "ЗАРПЛАТА":
        return pool.salary(rng)
    if kind == "ПАСПОРТ_СЕРИЯ":
        return pool.digits(rng, 4) if " " not in original else f"{pool.digits(rng, 2)} {pool.digits(rng, 2)}"
    if kind == "ПАСПОРТ_НОМЕР":
        return pool.digits(rng, 6)
    if kind == "ПАСПОРТ_КОД_ПОДРАЗДЕЛЕНИЯ":
        return pool.digits(rng, 6) if "-" not in original else f"{pool.digits(rng, 3)}-{pool.digits(rng, 3)}"
    if kind == "ПАСПОРТ_КЕМ_ВЫДАН":
        return rng.choice(pool.ISSUER_POOL)
    if kind == "ВУ_СЕРИЯ":
        if original.isdigit():
            return pool.digits(rng, 4)
        return pool.digits(rng, 2) + "".join(rng.choice("АВЕКМНОРСТУХ") for _ in range(2))
    if kind == "ВУ_НОМЕР":
        return pool.digits(rng, 6)
    if kind == "ИНДЕКС":
        return pool.digits(rng, 6)
    if kind == "ГОРОД":
        prefix = re.match(r"(?i)(г\.|гор\.|город)[ \t]*", original)
        return (prefix[0] if prefix else "") + rng.choice(pool.CITY_POOL)
    if kind == "УЛИЦА":
        return rng.choice(pool.STREET_POOL)
    if kind == "ДОМ_КВАРТИРА":
        return rng.choice(pool.HOUSE_POOL)
    if kind == "МЕСТОПОЛОЖЕНИЕ":
        return rng.choice(pool.REGION_POOL)
    if kind == "СТРАНА":
        return rng.choice(pool.COUNTRY_POOL)
    if kind == "МЕСТО_РОЖДЕНИЯ":
        return rng.choice(pool.BIRTHPLACE_POOL)
    if kind == "ОРГАНИЗАЦИЯ":
        return rng.choice(pool.ORG_POOL)
    if kind == "БАНК":
        return rng.choice(pool.BANK_POOL)
    if kind == "ДОЛЖНОСТЬ":
        return rng.choice(pool.JOB_POOL)
    if kind == "ОТРАСЛЬ":
        return rng.choice(pool.INDUSTRY_POOL)
    raise KeyError(kind)


def name_groups(text, entities):
    """Runs of adjacent name entities: [(indexes)], split at anything but a plain space."""
    groups, current = [], []
    for index, entity in enumerate(entities):
        if entity["type"] not in NAME_CLASSES:
            if current:
                groups.append(current)
                current = []
            continue
        if current and text[entities[current[-1]]["end"]:entity["start"]] != " ":
            groups.append(current)
            current = []
        current.append(index)
    if current:
        groups.append(current)
    return groups


def find_label(text, start, spans):
    """(label_start, core_end, separator_end, label_text, opening_quote) for the label right before start."""
    position = start
    while position > 0 and text[position - 1] in " \t":
        position -= 1
    quote = ""
    if position > 0 and text[position - 1] in "\"«":
        quote = text[position - 1]
        position -= 1
    while position > 0 and text[position - 1] in " \t":
        position -= 1
    if position == 0 or text[position - 1] not in ":=":
        return None
    label_end = position - 1
    label_start = label_end
    while label_start > 0 and text[label_start - 1] not in "\n:;,{" and label_end - label_start < 45:
        label_start -= 1
    label = text[label_start:label_end]
    if not label.strip():
        return None
    if any(label_start < end and begin < label_end for begin, end in spans):
        return None
    return label_start, label_end, position, label, quote


def normalize_label(label):
    return re.sub(r"^[\s{\"'«—–-]+|[\s\"'»]+$", "", label).lower()


def rewrite(text, edits):
    """Apply non-overlapping (start, end, new) edits; return the text and an offset map."""
    edits = sorted(edits)
    pieces, position = [], 0
    for start, end, new in edits:
        pieces.append(text[position:start])
        pieces.append(new)
        position = end
    pieces.append(text[position:])

    def move(offset, is_end):
        delta = 0
        for start, end, new in edits:
            if offset < start:
                return offset + delta
            if offset < end or (is_end and offset == end):
                return delta + (start if offset < end else end + len(new) - (end - start))
            delta += len(new) - (end - start)
        return offset + delta

    return "".join(pieces), move


def mutate(text, entities, mode, rng):
    """Return (new_text, new_entities) for one document under one mode."""
    spans = [(entity["start"], entity["end"]) for entity in entities]
    groups = name_groups(text, entities)
    grouped = {index for group in groups for index in group}
    edits = []
    if mode in ("values", "names"):
        for group in groups:
            parts = {entities[index]["type"]: entities[index] for index in group}
            if len(parts) != len(group):
                continue
            surname, first, patronymic, _ = pool.name_triple(rng, "rare" if mode == "names" else "common")
            for kind, value in (("ФАМИЛИЯ", surname), ("ИМЯ", first), ("ОТЧЕСТВО", patronymic)):
                if kind in parts:
                    original = text[parts[kind]["start"]:parts[kind]["end"]]
                    if len(original) == 2 and original.endswith("."):
                        value = value[0] + "."
                    edits.append((parts[kind]["start"], parts[kind]["end"], value))
        for index, entity in enumerate(entities):
            if index in grouped:
                continue
            if mode == "names":
                continue
            edits.append((entity["start"], entity["end"], generate(entity["type"], rng, text[entity["start"]:entity["end"]])))
    elif mode == "nolabel":
        removed = set()
        for entity in entities:
            found = find_label(text, entity["start"], spans)
            if found and (found[0], found[2]) not in removed:
                removed.add((found[0], found[2]))
                edits.append((found[0], found[2], ""))
    elif mode == "synonyms":
        chosen = {}
        for entity in entities:
            found = find_label(text, entity["start"], spans)
            if found is None or found[:3] in chosen:
                continue
            label = found[3]
            options = pool.SYNONYMS.get(normalize_label(label))
            if not options:
                continue
            core = label.strip()
            prefix = label[:len(label) - len(label.lstrip())]
            suffix = core[-1] if core[-1:] in "\"'«" else ""
            new_label = prefix + rng.choice(options) + suffix
            chosen[found[:3]] = new_label
            edits.append((found[0], found[1], new_label))
    else:
        raise ValueError(mode)
    edits = [edit for edit in edits if text[edit[0]:edit[1]] != edit[2]]
    new_text, move = rewrite(text, edits)
    new_entities = []
    for entity in entities:
        item = dict(entity)
        item["start"], item["end"] = move(entity["start"], False), move(entity["end"], True)
        if 0 <= item["start"] < item["end"] <= len(new_text):
            new_entities.append(item)
    return new_text, new_entities


def score_documents(documents):
    """Q_text as the scorer defines it, plus per-class counters and missed gold."""
    tp, fp, fn, siou = (collections.Counter() for _ in range(4))
    missed, wrong = [], []
    for doc_id, text, gold in documents:
        by_gold = collections.defaultdict(list)
        for entity in gold:
            by_gold[entity["type"]].append(entity)
        by_pred = collections.defaultdict(list)
        for entity in predict(text, CLASSES):
            by_pred[entity["type"]].append(entity)
        for kind in set(by_gold) | set(by_pred):
            golds, preds = by_gold[kind], by_pred[kind]
            hits, total = match([(p["start"], p["end"]) for p in preds], [(g["start"], g["end"]) for g in golds], iou_span)
            tp[kind] += hits
            siou[kind] += total
            fp[kind] += len(preds) - hits
            fn[kind] += len(golds) - hits
            for gold in golds:
                best = max((iou_span((p["start"], p["end"]), (gold["start"], gold["end"])) for p in preds), default=0.0)
                if best < 0.5:
                    missed.append((kind, doc_id, text, gold))
            for pred in preds:
                best = max((iou_span((p["start"], p["end"]), (gold["start"], gold["end"])) for p in golds), default=0.0)
                if best < 0.5:
                    wrong.append((kind, doc_id, text, pred))
    per_class = {}
    for kind in set(tp) | set(fp) | set(fn):
        f1 = 2 * tp[kind] / (2 * tp[kind] + fp[kind] + fn[kind]) if tp[kind] + fp[kind] + fn[kind] else 0.0
        per_class[kind] = {"tp": tp[kind], "fp": fp[kind], "fn": fn[kind], "f1": f1,
                           "iou": siou[kind] / tp[kind] if tp[kind] else 0.0,
                           "q": f1 * (siou[kind] / tp[kind]) if tp[kind] else 0.0}
    q_text = sum(item["q"] for item in per_class.values()) / len(per_class) if per_class else 0.0
    return q_text, per_class, missed, wrong


def show(text, start, end, left=45, right=18):
    def visible(value):
        return value.replace("\r", "\\r").replace("\n", "\\n").replace("\t", "\\t")
    return f"{visible(text[max(0, start - left):start])}<<{visible(text[start:end])}>>{visible(text[end:end + right])}"


def hint_at(text, entity):
    """Rules that already see the missed value, published or not."""
    return sorted({f"{item.rule}{'' if item.publish else ' (скрыто)'}" for item in scan(text)
                   if item.type == entity["type"] and iou_span((item.start, item.end), (entity["start"], entity["end"])) >= 0.5})


def run(mode, texts, gold, seed, examples):
    rng = random.Random(seed)
    documents = []
    for doc_id, text in texts.items():
        new_text, new_gold = mutate(text, gold[doc_id], mode, rng) if mode != "none" else (text, gold[doc_id])
        documents.append((doc_id, new_text, new_gold))
    q_text, per_class, missed, wrong = score_documents(documents)
    return q_text, per_class, missed, wrong, documents


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=["none", "values", "names", "synonyms", "nolabel", "all"])
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--gold", type=Path, default=DEFAULT_GOLD)
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--first-seed", type=int, default=0)
    parser.add_argument("--examples", type=int, default=3, help="missed values shown per class")
    parser.add_argument("--verbose", action="store_true", help="show every miss and every false positive")
    args = parser.parse_args()
    CLASSES.update(read_classes(CLASSES_FILE))
    texts = {row["id"]: row["text"] for row in read_jsonl(args.input)}
    gold = {row["id"]: row["entities"] for row in read_jsonl(args.gold)}
    modes = ["none", "values", "names", "synonyms", "nolabel"] if args.mode == "all" else [args.mode]
    for mode in modes:
        scores = []
        for seed in range(args.first_seed, args.first_seed + args.seeds):
            q_text, per_class, missed, wrong, documents = run(mode, texts, gold, seed, args.examples)
            scores.append(q_text)
            if seed != args.first_seed:
                continue
            total = sum(len(row[2]) for row in documents)
            print(f"\n=== {mode}: Q_text {q_text:.4f} (seed {seed}, gold {total}, classes {len(per_class)})"
                  + (f", среднее по {args.seeds} seed: {sum(scores) / len(scores):.4f}" if args.seeds > 1 else ""))
            broken = {kind: item for kind, item in per_class.items() if item["fn"] or item["fp"]}
            for kind in sorted(broken, key=lambda name: (-broken[name]["fn"] - broken[name]["fp"], name)):
                item = broken[kind]
                print(f"  {kind:26s} tp {item['tp']:3d}  fn {item['fn']:3d}  fp {item['fp']:3d}  F1 {item['f1']:.3f}")
            seen = collections.Counter()
            for kind, doc_id, text, entity in sorted(missed, key=lambda row: (row[0], row[1])):
                if not args.verbose and seen[kind] >= args.examples:
                    continue
                seen[kind] += 1
                print(f"  FN {kind:24s} {doc_id} {show(text, entity['start'], entity['end'])}"
                      + (f"   подсказки: {', '.join(hint_at(text, entity))}" if hint_at(text, entity) else ""))
            seen = collections.Counter()
            for kind, doc_id, text, entity in sorted(wrong, key=lambda row: (row[0], row[1])):
                if not args.verbose and seen[kind] >= args.examples:
                    continue
                seen[kind] += 1
                print(f"  FP {kind:24s} {doc_id} {show(text, entity['start'], entity['end'])}")
        if args.seeds > 1:
            print(f"  Q_text по seed: {' '.join(f'{value:.4f}' for value in scores)}")


CLASSES = {}

if __name__ == "__main__":
    main()
