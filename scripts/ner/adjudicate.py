"""Third-pass protocol: read experiments/ner/dual-v2/labels.json, schema.json and
extracted/docs/classes.md. Read only your own experiments/ner/dual-v2/third50/input/NNNN.jsonl
in chunks of 50. Independently annotate each synthetic text from scratch as the model,
no scripts for labeling, no prior answers, no generator, test or network access.
Apply_patch experiments/ner/dual-v2/third50/judge/NNNN.jsonl only, 50 rows per patch.
One JSON array per row: [id,[[numericClass,"literal substring"],...]] or [id,[]].
If repeated, add 1-based occurrence as third item of span. Exact Unicode, no overlaps,
outermost entity only, preserve visible noise, include intrinsic address markers, no
field labels, no template IDs. For ambiguous data append a nonempty note as third
item of row. No inferred sensitive traits. Validate and correct via
python -B scripts/ner/adjudicate.py --check NNNN. Counts only. No helpers.
"""

import argparse
import json
import re
from collections import Counter

import dual_label as dl

BASE = dl.BASE / "dual-v2"
OUT = BASE / "third50"
SIZE = 80


def load(name):
    return [json.loads(line) for line in (BASE / name).read_text().splitlines()]


def decide(row, judge):
    if (
        row["reason"] != "disagreement"
        or not judge
        or "invalid" in judge
        or judge["review"]
    ):
        return None
    for role in ("luna", "sol"):
        if row[role] == judge:
            return role
    return None


def evidence(row, judge):
    votes = {}
    for role, response in [
        ("luna", row["luna"]),
        ("sol", row["sol"]),
        ("judge", judge),
    ]:
        for e in (response or {}).get("entities", []):
            key = e["start"], e["end"], e["type"]
            votes.setdefault(key, []).append(role)
    return [
        {
            "start": a,
            "end": b,
            "type": k,
            "voters": roles,
            "confidence": {3: "unanimous", 2: "majority", 1: "single"}[len(roles)],
        }
        for (a, b, k), roles in sorted(votes.items())
    ]


def review_policy(text, candidates):
    # These dispositions are specific to the reviewed synthetic families, not detector rules.
    rules = [
        (
            "Дата в анкете:",
            "date_unspecified",
            "Дата анкеты не подтверждает дату рождения.",
        ),
        (
            "Код с экрана",
            "otp_vs_pin",
            "Одноразовый код не PIN; верно только вхождение после PIN карты.",
        ),
        (
            "у въезда в ",
            "city_not_address",
            "Вне адреса выделять сам топоним как МЕСТОПОЛОЖЕНИЕ.",
        ),
        (
            "На посылку:",
            "parcel",
            "Неизвестный первый элемент может быть страной или получателем; индекс не повторять в коде заказа.",
        ),
        (
            "Документ удостоверяющий личность",
            "issuer",
            "Тип документа не установлен: паспорт РФ не подтверждён.",
        ),
        ("identity document", "issuer", "Identity document не обязательно паспорт РФ."),
        (
            "Ищите представителя",
            "indoor",
            "Ориентир внутри здания не обязательно географическая точка.",
        ),
        (
            "can be found",
            "indoor",
            "Внутреннее помещение не подтверждает географическую привязку.",
        ),
        (
            "Реквизиты для перевода:",
            "bank",
            "Счёт фирмы и держателя различны; отрицание не удаляет сам реквизит.",
        ),
        (
            "Получателю в банк",
            "bank",
            "Не смешивать корреспондентский и расчётный счета; проверить границу названия банка.",
        ),
        ("оттуда он родом", "origin", "Происхождение не гарантирует место рождения."),
        (
            "Пакет получит",
            "recipient",
            "Без контекста не угадывать роль вымышленного имени получателя.",
        ),
        (
            "Ник в соседнем сервисе",
            "nickname",
            "Адрес входа относится к EMAIL; ник не обязательно является логином.",
        ),
        (
            "Где теперь?",
            "landmark",
            "Разделить географическую точку и словесный ориентир.",
        ),
        (
            "Координаты встречи:",
            "landmark",
            "Проверить знак, скобки и границы словесного ориентира отдельно.",
        ),
    ]
    reasons = {key: reason for marker, key, reason in rules if marker in text}
    if not reasons:
        reasons["context"] = "Нужна индивидуальная проверка контекста, OCR или границ."
    confirmed = [e for e in candidates if e["confidence"] == "unanimous"]
    if "issuer" in reasons:
        confirmed = [e for e in confirmed if e["type"] != "ПАСПОРТ_КЕМ_ВЫДАН"]
    if "date_unspecified" in reasons:
        confirmed = [e for e in confirmed if e["type"] != "ДАТА_РОЖДЕНИЯ"]
    if "indoor" in reasons:
        confirmed = [e for e in confirmed if e["type"] != "МЕСТОПОЛОЖЕНИЕ"]
    if "otp_vs_pin" in reasons:
        confirmed = [
            e
            for e in confirmed
            if e["type"] != "КАРТА_PIN"
            or re.search(r"PIN самой карты\s*$", text[: e["start"]])
        ]
    return reasons, confirmed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check")
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    dl.OUT = OUT
    schema = dl.extended_schema()
    source = BASE / "quarantine.jsonl"
    if args.prepare:
        for folder in ("input", "judge"):
            (OUT / folder).mkdir(parents=True, exist_ok=True)
        manifest = []
        rows = load("quarantine.jsonl")
        for i in range(0, len(rows), SIZE):
            name = f"{i // SIZE:04d}"
            part = rows[i : i + SIZE]
            text = "".join(
                dl.encode([n, r["text"]]) + "\n" for n, r in enumerate(part, 1)
            )
            dl.publish(OUT / "input" / f"{name}.jsonl", text, True)
            manifest.append(
                {
                    "batch": name,
                    "sha256": dl.digest(text),
                    "ids": [r["id"] for r in part],
                }
            )
        dl.publish(
            OUT / "manifest.json",
            dl.encode({"source": dl.digest(source.read_text()), "parts": manifest}),
            True,
        )
        print(len(rows), len(manifest), len(manifest[-1]["ids"]))
        return
    meta = json.loads((OUT / "manifest.json").read_text())
    if args.check:
        m = next(p for p in meta["parts"] if p["batch"] == args.check)
        texts = dl.packet(m)
        answers = dl.answers(m, "judge", texts, list(schema))
        print(
            len(answers),
            "missing",
            sorted(texts.keys() - answers.keys()),
            "invalid",
            [i for i, a in answers.items() if "invalid" in a],
        )
        return
    if dl.digest(source.read_text()) != meta["source"]:
        raise ValueError("Quarantine changed since preparation")
    rows = {r["id"]: r for r in load("quarantine.jsonl")}
    accepted = []
    hard = []
    remaining = []
    counts = Counter()
    for m in meta["parts"]:
        texts = dl.packet(m)
        answers = dl.answers(m, "judge", texts, list(schema))
        for i, key in enumerate(m["ids"], 1):
            row = rows.pop(key)
            if row["text"] != texts[i]:
                raise ValueError(key)
            judge = answers.get(i)
            role = decide(row, judge)
            spans = evidence(row, judge)
            reasons, confirmed = review_policy(row["text"], spans)
            hard.append(
                {
                    "id": key,
                    "text": row["text"],
                    "votes": spans,
                    "decision": role or "hold",
                    "confidence": "majority" if role else "uncertain",
                    "reasons": reasons if not role else {},
                    "confirmed_subset": confirmed,
                    "unlabeled_is_negative": False,
                }
            )
            if not role:
                reason = (
                    "missing"
                    if not judge
                    else "invalid"
                    if "invalid" in judge
                    else "review"
                    if judge["review"] or row["reason"] == "review"
                    else "no_match"
                )
                counts[reason] += 1
                remaining.append({**row, "judge": judge, "decision": reason})
                continue
            counts[role] += 1
            entities = [
                {**e, "category": schema[e["type"]]["category"]}
                for e in judge["entities"]
            ]
            clean = {k: row[k] for k in ("id", "batch", "index", "language", "text")}
            accepted.append(
                {
                    **clean,
                    "schema": "dual-v2",
                    "entities": entities,
                    "decision": role + "+judge",
                    "confidence": "majority",
                }
            )
    if rows:
        raise ValueError("Incomplete manifest")
    merged = load("consensus.jsonl") + accepted
    if len({r["id"] for r in merged + remaining}) != len(merged) + len(remaining):
        raise ValueError("Duplicated IDs")
    for name, data in [
        ("resolved", accepted),
        ("remaining", remaining),
        ("combined", merged),
        ("hard_cases", hard),
    ]:
        dl.publish(OUT / f"{name}.jsonl", "".join(dl.encode(r) + "\n" for r in data))
    counts.update(
        resolved=len(accepted), remaining=len(remaining), combined=len(merged)
    )
    dl.publish(OUT / "counts.json", dl.encode(counts))
    print(counts)


if __name__ == "__main__":
    main()
