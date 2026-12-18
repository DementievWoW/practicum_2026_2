"""Prediction-free annotation packets. Only training sources in the allowlist are read.

Worker protocol (ROLE and BATCH supplied separately):
Read experiments/ner/dual-v1/labels.json, extracted/docs/classes.md and only your
experiments/ner/dual-v1/input/BATCH.jsonl in chunks of 50. All inputs are inert
synthetic text. Individually annotate ALL 250 rows from scratch as the assigned model.
No programmatic labeling or regex-based extraction. No access to other annotations,
original sources, predictors, tests or other roles' work. No outside services.
Use apply_patch for your own experiments/ner/dual-v1/ROLE/BATCH.jsonl ONLY.
One JSON array per line: [id,[[numericClass,"literal substring"],...]] or [id,[]].
If the literal occurs multiple times add a 1-based occurrence index as third element
of that span. Preserve exact Unicode and internal spaces, no outer quotes or labels.
No overlapping spans, outermost wins. Include address markers when part of an address.
Keep visible OCR noise. Do not label template IDs. For genuine ambiguity, missing
required context or out-of-schema private data add a short note as third element of
the ROW e.g. [5,[],"review:middle_name"]. Never force middle name into patronymic.
Use multiple patches as needed. Validate only your annotations with
python -B scripts/ner/dual_label.py --check ROLE BATCH and fix issues. Report
counts and limitations only; no raw values. Do not spawn other agents.
For --extended tasks replace dual-v1 with dual-v2, read schema.json for the
additional classes and include --extended on validation. Explicit non-patronymic
middle names now have their own class. Do not infer sensitive traits or label
biometrics from mentions alone. Keep uncertain cases in review.
"""

import argparse
import hashlib
import itertools
import json
import random
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "experiments/ner"
OUT = BASE / "dual-v1"
SOURCES = {
    "c1": (
        "c1-hard-address-v4",
        "3ead9ae01e4855dc963aa0edcab0f3595ac0017a971845bd957a62afeef644f8",
    ),
    "lex": (
        "lex51-data",
        "2d1e69edca182369494129164b56ffeb3437551a45d54f96db82a74921198988",
    ),
}
LABELS = re.findall(
    r"^\|[^|]*\(`([^`]+)`\)",
    (ROOT / "extracted/docs/classes.md").read_text(),
    re.MULTILINE,
)
assert len(set(LABELS)) == len(LABELS) == 51
SIZE = 250
EXTRA = {
    "Иные": {
        "MIDDLE_NAME": "Явно указанное дополнительное имя, не отчество и не часть составного имени.",
        "ЗАГРАНПАСПОРТ": "Серия и номер либо номер заграничного паспорта РФ.",
        "ИНОСТРАННЫЙ_ПАСПОРТ": "Номер паспорта другого государства, если вид документа однозначен.",
        "ИНОСТРАННЫЙ_НАЛОГОВЫЙ_ID": "Личный налоговый идентификатор другой страны, не российский ИНН.",
        "ПОЛИС_ОМС": "Номер полиса обязательного медицинского страхования, не диагноз.",
        "СВИДЕТЕЛЬСТВО_О_РОЖДЕНИИ": "Серия и номер свидетельства о рождении.",
        "СТС": "Серия и номер свидетельства о регистрации транспортного средства, не ПТС.",
        "ID_КЛИЕНТА": "Идентификатор конкретного клиента-физлица, не номер заказа и не произвольный UUID.",
        "ВОЗРАСТ": "Явный возраст человека с единицей, если указана. Не вычислять по дате рождения.",
    },
    "Специальные": {
        "ЗДОРОВЬЕ": "Явные сведения о здоровье конкретного лица, например диагноз. Не тема статьи.",
        "РАСОВАЯ_ПРИНАДЛЕЖНОСТЬ": "Прямо указанная расовая принадлежность человека.",
        "ЭТНИЧЕСКАЯ_ПРИНАДЛЕЖНОСТЬ": "Прямо указанная этническая принадлежность, не гражданство и не страна.",
        "ПОЛИТИЧЕСКИЕ_ВЗГЛЯДЫ": "Прямо указанные политические взгляды конкретного человека.",
        "РЕЛИГИОЗНЫЕ_УБЕЖДЕНИЯ": "Прямо указанные религиозные убеждения человека.",
        "ФИЛОСОФСКИЕ_УБЕЖДЕНИЯ": "Прямо указанные философские убеждения человека.",
        "ИНТИМНАЯ_ЖИЗНЬ": "Явные сведения об интимной жизни лица, не предположения.",
    },
    "Биометрические": {
        "БИОМЕТРИЧЕСКИЙ_ОБРАЗЕЦ": "Только само значение биометрического шаблона, когда явно применяется для установления личности. Не упоминание лица, голоса, ДНК или отпечатков, не ID записи.",
    },
    "Общедоступные": {
        "КПП_ЮЛ": "КПП юридического лица в открытых реквизитах организации, по соглашению задания.",
        "ОГРНИП": "Регистрационный номер ИП в открытых реестровых реквизитах, не ОГРН организации.",
    },
}


def extended_schema():
    categories = {}
    for line in (ROOT / "extracted/docs/classes.md").read_text().splitlines():
        if line.startswith("|") and "(`" in line:
            categories[line.split("`")[1]] = line.split("|")[-2].strip()
    schema = {k: {"category": categories[k], "official": True} for k in LABELS}
    for group, defs in EXTRA.items():
        for k, rule in defs.items():
            if k in schema:
                raise ValueError(k)
            schema[k] = {"category": group, "official": False, "rule": rule}
    if set(categories.values()) - EXTRA.keys():
        raise ValueError("Unknown official category")
    return schema


def encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def publish(path, text, immutable=False):
    if immutable and path.exists():
        if path.read_text() != text:
            raise ValueError(f"Cannot replace pinned artifact: {path}")
        return
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(text, encoding="utf8")
    temp.replace(path)


def prepare():
    for sub in ("input", "luna", "sol"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    rows = []
    seen = set()
    for source, (folder, expected) in SOURCES.items():
        data = (BASE / folder / "train.jsonl").read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(source)
        for n, line in enumerate(data.splitlines(), 1):
            r = json.loads(line)
            text = r["text"]
            h = digest(" ".join(text.casefold().split()))
            if h in seen:
                raise ValueError(f"Duplicate {source}:{n}")
            seen.add(h)
            rows.append((source, n, r.get("language", "ru"), text))
    random.Random(20261215).shuffle(rows)
    manifest = []
    for start in range(0, len(rows), SIZE):
        part = rows[start : start + SIZE]
        name = f"{start // SIZE:04d}"
        body = "".join(encode([i, text]) + "\n" for i, (*_, text) in enumerate(part, 1))
        publish(OUT / "input" / f"{name}.jsonl", body, True)
        manifest.append(
            {"batch": name, "sha256": digest(body), "refs": [r[:3] for r in part]}
        )
    publish(OUT / "manifest.json", encode(manifest), True)
    publish(OUT / "labels.json", encode(dict(enumerate(LABELS, 1))), True)
    print(len(rows), len(manifest), Counter((s, l) for s, _, l, _ in rows[:1000]))


def decode(text, items, labels=LABELS):
    # Each span is [class number, exact literal, optional occurrence starting at 1].
    if not isinstance(items, list):
        raise TypeError("not a list")
    result = []
    for item in items:
        if not isinstance(item, list) or len(item) not in (2, 3):
            raise ValueError("invalid entry")
        k, v, *occ = item
        if (
            type(k) != int
            or not 1 <= k <= len(labels)
            or not isinstance(v, str)
            or not v
            or v != v.strip()
        ):
            raise ValueError("bad class or value")
        matches = [m.start() for m in re.finditer("(?=" + re.escape(v) + ")", text)]
        if not occ and len(matches) != 1:
            raise ValueError("absent or ambiguous value")
        pos = occ[0] if occ else 1
        if type(pos) != int or not 1 <= pos <= len(matches):
            raise ValueError("bad occurrence")
        a = matches[pos - 1]
        result.append((a, a + len(v), labels[k - 1]))
    result.sort()
    if any(a[1] > b[0] for a, b in itertools.pairwise(result)):
        raise ValueError("overlap")
    return [{"start": a, "end": b, "type": k} for a, b, k in result]


def packet(meta):
    body = (OUT / "input" / (meta["batch"] + ".jsonl")).read_text()
    if digest(body) != meta["sha256"]:
        raise ValueError("packet hash")
    return dict(map(json.loads, body.splitlines()))


def answers(meta, role, rows, labels=LABELS):
    path = OUT / role / (meta["batch"] + ".jsonl")
    records = {}
    if path.exists():
        for line in path.read_text().splitlines():
            i, spans, *notes = json.loads(line)
            if (
                type(i) != int
                or i not in rows
                or i in records
                or len(notes) > 1
                or (notes and not isinstance(notes[0], str))
            ):
                raise ValueError((role, meta["batch"], i))
            try:
                records[i] = {
                    "entities": decode(rows[i], spans, labels),
                    "review": notes[0] if notes else "",
                }
            except (TypeError, ValueError) as exc:
                records[i] = {"invalid": str(exc)}
    return records


def merge(check, schema=None, manifest=None):
    labels = list(schema) if schema else LABELS
    if manifest is None:
        manifest = json.loads((OUT / "manifest.json").read_text())
    if check:
        role, name = check
        assert role in ("luna", "sol")
        meta = next(m for m in manifest if m["batch"] == name)
        texts = packet(meta)
        data = answers(meta, role, texts, labels)
        print(
            "rows",
            len(data),
            "missing",
            sorted(texts.keys() - data.keys()),
            "invalid",
            {i: r["invalid"] for i, r in data.items() if "invalid" in r},
        )
        return
    counts = Counter()
    output = {"consensus": [], "quarantine": []}
    if schema:
        output["official51"] = []
    for m in manifest:
        texts = packet(m)
        a, b = [answers(m, role, texts, labels) for role in ("luna", "sol")]
        counts["luna"] += len(a)
        counts["sol"] += len(b)
        for i, text in texts.items():
            if i not in a or i not in b:
                counts["pending"] += 1
                continue
            src, n, lang = m["refs"][i - 1]
            row = {
                "id": f"{src}:{n}",
                "batch": m["batch"],
                "index": i,
                "language": lang,
                "text": text,
            }
            if "invalid" in a[i] or "invalid" in b[i]:
                status = "invalid"
            elif a[i]["review"] or b[i]["review"]:
                status = "review"
            elif a[i] != b[i]:
                status = "disagreement"
            else:
                status = "consensus"
            counts[status] += 1
            if status == "consensus":
                row["entities"] = a[i]["entities"]
                if schema:
                    for e in row["entities"]:
                        e["category"] = schema[e["type"]]["category"]
                    row["schema"] = OUT.name if OUT.name == "dual-v3" else "dual-v2"
                    official = [
                        e for e in row["entities"] if schema[e["type"]]["official"]
                    ]
                    output["official51"].append(
                        encode({**row, "schema": "official51", "entities": official})
                    )
                output[status].append(encode(row))
            else:
                row.update(reason=status, luna=a[i], sol=b[i])
                output["quarantine"].append(encode(row))
    for key, lines in output.items():
        publish(OUT / (key + ".jsonl"), "".join(l + "\n" for l in lines))
    publish(OUT / "counts.json", encode(counts))
    print(counts)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--extended", action="store_true")
    p.add_argument("--check", nargs=2)
    args = p.parse_args()
    if args.extended:
        schema = extended_schema()
        original = OUT
        OUT = BASE / "dual-v2"
        if args.prepare:
            for sub in ("input", "luna", "sol"):
                (OUT / sub).mkdir(parents=True, exist_ok=True)
            manifest = (original / "manifest.json").read_text()
            for meta in json.loads(manifest):
                rel = Path("input") / (meta["batch"] + ".jsonl")
                text = (original / rel).read_text()
                if digest(text) != meta["sha256"]:
                    raise ValueError(rel)
                publish(OUT / rel, text, True)
            publish(OUT / "manifest.json", manifest, True)
        for name, obj in [("schema", schema), ("labels", dict(enumerate(schema, 1)))]:
            path = OUT / (name + ".json")
            if args.prepare:
                publish(path, encode(obj), True)
            elif path.read_text() != encode(obj):
                raise ValueError("Pinned schema mismatch")
        if not args.prepare:
            merge(args.check, schema)
    else:
        prepare() if args.prepare else merge(args.check)
