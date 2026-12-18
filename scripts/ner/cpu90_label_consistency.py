"""Audit original annotations against unambiguous slots. Never edit frozen train or held-out files."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import sys

from cpu90_context_pilot import OUT, TRAIN
from cpu90_external_overlap import BASE, ROOT, digest, norm, rows
from cpu90_luna_audit import spans
from dual_label import LABELS, decode, extended_schema


# Only fixed patterns of synthetic56. Capture whole values, independent of the two readers.
INVOICE = r"Адрес в накладной: \d{6}, (город [А-Яа-яЁё]+)\. Исправьте индекс\."
PATTERNS = [
    ("invoice_city", "ГОРОД", INVOICE),
    ("move_city", "ГОРОД", r"В заявке на переезд: (г\. [А-Яа-яЁё]+), ул\. "),
    ("move_street", "УЛИЦА", r"В заявке на переезд: г\. \w+, (ул\. \w+), д\. "),
    ("move_house", "ДОМ_КВАРТИРА", r"В заявке на переезд: г\. \w+, ул\. \w+, (д\. \d+, кв\. \d+)\."),
    ("salary_ru", "ЗАРПЛАТА", r"Оклад по новой ставке: (\d+ рублей в месяц)\."),
    ("salary_en", "ЗАРПЛАТА", r"Annual salary for the employee: (USD \d+ per year)\."),
    ("employment_ru", "ДОЛЖНОСТЬ", r"Должность сотрудника: ([^.\n]+)\."),
    ("employment_en", "ДОЛЖНОСТЬ", r"Employee role: ([^.\n]+)\. The position"),
    ("birthplace_ru", "МЕСТО_РОЖДЕНИЯ", r"Из графы «место рождения» перенесите (\w+)\."),
    ("birthplace_en", "МЕСТО_РОЖДЕНИЯ", r"Copy (\w+) from the place of birth box\."),
    ("coordinates", "ГЕОЛОКАЦИЯ", r"(0\.\d{5}, -0\.\d{5})\."),
    ("mail", "EMAIL", r"(demo_\w+@sample\.invalid)"),
    ("account_name", "ЛОГИН", r"(?:Логин сотрудника|Account name): (demo_\w+)\."),
    ("network", "IP", r"IP (192\.0\.2\.\d+),"),
    ("hardware", "MAC", r"(02:00:00:\d\d:\d\d:\d\d)\."),
]
RULES = [(name, k, re.compile(p)) for name, k, p in PATTERNS]


def current():
    manifest = json.loads((TRAIN.parent / "manifest.json").read_text())
    sha = digest(TRAIN)
    if sha != manifest["train_sha"]:
        raise ValueError("Frozen training corpus changed")
    schema = extended_schema()
    ids, seen, annotations = set(), set(), Counter()
    flagged, patches, subset = Counter(), [], {}
    for r in rows(TRAIN):
        key, t = r["id"], r["text"]
        signature = hashlib.sha256(norm(t).encode()).digest()
        if not t.strip() or key in ids or signature in seen:
            raise ValueError(f"Duplicate or empty document {key}")
        ids.add(key)
        seen.add(signature)
        prev = 0
        for e in sorted(r["entities"], key=lambda x: x["start"]):
            a, b, k = e["start"], e["end"], e["type"]
            value = t[a:b]
            if not prev <= a < b <= len(t) or k not in schema or value != value.strip():
                raise ValueError(f"Malformed span in {key}")
            if "category" in e and e["category"] != schema[k]["category"]:
                raise ValueError(f"Category mismatch in {key}")
            prev = b
            annotations[k] += 1
            if (k, value) in {("КАРТА_CVV", "000"), ("КАРТА_PIN", "0000"), ("SWIFT", "ZZZZZZ00XXX")}:
                flagged[k+"_constant"] += 1
            if k == "КАРТА_СРОК" and value.startswith("00/"):
                flagged["expiry_zero_month"] += 1
            if k == "МЕСТОПОЛОЖЕНИЕ" and key.startswith("c1:"):
                flagged["c1_location_scope_review"] += 1
        if r.get("family_id") == "fin:22":
            flagged["underspecified_beneficiary"] += 1
        if key.startswith("syn56:"):
            subset[key] = (t, spans(r["entities"]))
            for match in RULES[0][2].finditer(t):
                start, end = match.span(1)
                full = (start, end, "ГОРОД")
                short = (start+len("город "), end, "ГОРОД")
                gold = subset[key][1]
                if full in gold:
                    flagged["invoice_included"] += 1
                elif short in gold and all(b <= start or a >= end for a, b, k in gold-{short}):
                    flagged["invoice_short"] += 1
                    patches.append(dict(id=key, before=short, after=full,
                                        text_sha256=hashlib.sha256(t.encode()).hexdigest()))
                else:
                    raise ValueError(f"Unexpected city annotation {key}")
    if len(ids) != manifest["documents"] or annotations != manifest["spans"]:
        raise ValueError("Training manifest counts changed")
    return dict(train_sha256=sha, documents=len(ids), labels=len(annotations), spans=annotations.total(),
                official_spans=sum(annotations[k] for k in LABELS), syn56_documents=len(subset),
                per_type=annotations, flags=flagged), subset, patches


def raw_readers(subset):
    source = BASE / "dual-v3"
    labels = json.loads((source / "labels.json").read_text())
    names = [labels[str(i+1)] for i in range(len(labels))]
    totals, count = defaultdict(Counter), 0
    verified, prefix_only = set(), defaultdict(Counter)
    for part in json.loads((source / "manifest.json").read_text()):
        name = part["batch"] + ".jsonl"
        path = source / "input" / name
        if digest(path) != part["sha256"]:
            raise ValueError(f"Changed input {name}")
        packets = dict(rows(path))
        answers = {}
        for role in ("luna", "sol"):
            data = list(rows(source / role / name))
            answers[role] = {i: spans(decode(packets[i], arr, names)) for i, arr, *rest in data}
            if len(data) != len(packets) or answers[role].keys() != packets.keys():
                raise ValueError(f"Incomplete answers {name}")
        for i, (src, number, language) in enumerate(part["refs"], 1):
            t = packets[i]
            key = f"{src}:{number}"
            a, b = answers["luna"][i], answers["sol"][i]
            count += 1
            if key in subset:
                if subset[key] != (t, a) or a != b:
                    raise ValueError(f"Train vs source disagreement {key}")
                verified.add(key)
            for tag, k, rule in RULES:
                for m in rule.finditer(t):
                    target = (*m.span(1), k)
                    if tag in {"invoice_city", "move_city", "move_street"}:
                        without = (m.start(1)+m[1].index(" ")+1, m.end(1), k)
                        prefix_only[tag].update(luna=int(without in a), sol=int(without in b))
                    totals[tag].update(mentions=1, luna=int(target in a), sol=int(target in b),
                                       both_match=int(target in a and target in b),
                                       both_miss=int(target not in a and target not in b),
                                       kept=int(key in subset), kept_miss=int(key in subset and target not in a))
    if verified != subset.keys() or count != 56000:
        raise ValueError("Incomplete source coverage")
    aggregate = Counter()
    for sub in totals.values():
        aggregate.update(sub)
    return {"panel_documents": count, "verified_train": len(verified), "slots": totals,
            "totals": aggregate, "only_prefix_omitted": prefix_only}


def corrected_rows(folder=OUT):
    """Stream a derived candidate retaining original fold assignments for paired experiments."""
    manifest = json.loads((folder / "consistency.json").read_text())
    if digest(TRAIN) != manifest["train_sha256"]:
        raise ValueError("Different input corpus")
    changes = {r["id"]: r for r in rows(folder / "city-patches.jsonl")}
    if len(changes) != manifest["flags"]["invoice_short"]:
        raise ValueError("Incomplete patch set")
    for r in rows(TRAIN):
        fix = changes.pop(r["id"], None)
        if fix:
            t = r["text"]
            if hashlib.sha256(t.encode()).hexdigest() != fix["text_sha256"]:
                raise ValueError("Different input document")
            a, b, k = fix["after"]
            if (k != "ГОРОД" or fix["before"] != [a+len("город "), b, k]
                    or not any(m.span(1) == (a, b) for m in RULES[0][2].finditer(t))):
                raise ValueError("Unrecognized correction")
            match, = [e for e in r["entities"] if [e["start"], e["end"], e["type"]] == fix["before"]]
            match["start"] = a
            if any(e is not match and e["start"] < b and e["end"] > a for e in r["entities"]):
                raise ValueError("Overlap after correction")
        yield r
    if changes:
        raise ValueError("Unused corrections")


def public_city():
    base = ROOT / "extracted/example_dataset/public"
    texts = {r["id"]: r["text"] for r in rows(base / "input/text_input.jsonl")}
    count = Counter()
    for r in rows(base / "labels/text_labels.jsonl"):
        for e in r["entities"]:
            if e["type"] == "ГОРОД" and e["text"].startswith("город "):
                count["word_city_included"] += 1
                count["offset_confirmed"] += texts[r["id"]][e["start"]:e["end"]] == e["text"]
    return count


def main(out):
    stats, subset, patches = current()
    stats["original_panels"] = raw_readers(subset)
    stats["public"] = public_city()
    for key, path in [("dual_v2", "dual-v2"), ("dual_v3", "dual-v3"),
                      ("third", "dual-v2/third50")]:
        stats[key] = json.loads((BASE / path / "counts.json").read_text())
    out.mkdir(exist_ok=True, parents=True)
    with (out / "city-patches.jsonl").open("x", encoding="utf-8") as f:
        for record in patches:
            print(json.dumps(record, ensure_ascii=False), file=f)
    with (out / "consistency.json").open("x", encoding="utf-8") as f:
        print(json.dumps(stats, ensure_ascii=False, indent=2), file=f)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
