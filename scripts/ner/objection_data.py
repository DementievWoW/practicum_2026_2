#!/usr/bin/env python3
"""Fresh synthetic context-only NER contrasts; stdlib only, no input data.

Run from any directory. Offsets are half-open Python Unicode codepoint indices.
Only the candidate is annotated; the eight types are defined here, not imported
from an existing corpus. A negative means absence of the specified target role,
not a universal claim that the literal could never be sensitive.
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random


ROLES = (
    "BIRTH_DATE", "CARD_EXPIRY", "LOGIN", "TOKEN",
    "BIRTH_PLACE", "PERSON", "PHONE", "EMAIL",
)
# Explicitly authored, split-exclusive sense-bearing families. Each quartet is
# (affirmative role A, affirmative role B, negated role A, negated role B).
# Role B is background except for LOGIN versus TOKEN: both are annotated.
# Shared center sentences below intentionally carry NO role information.
FAMILIES = {
    "fit": (
        ("arrival-register", "BIRTH_DATE", (
            "The entry records when the fictional applicant was born.",
            "The entry records when the fictional warehouse opened.",
            "This is not the warehouse opening date but the applicant's birth date.",
            "This is not anyone's birth date but the warehouse opening date.")),
        ("plastic-validity", "CARD_EXPIRY", (
            "Это срок действия учебной банковской карты.",
            "Это срок хранения вымышленного йогурта.",
            "Это не срок хранения йогурта, а срок действия учебной карты банка.",
            "Это не срок действия банковской карты, а срок хранения йогурта.")),
        ("account-entry", "LOGIN", (
            "This is the username for a fictional account.",
            "This is a fictional account's nonfunctional access token.",
            "This is not an access token; it is a fictional account username.",
            "This is not an account username; it is a nonfunctional access token.")),
        ("sandbox-bearer", "TOKEN", (
            "API note: это учебный bearer token для авторизации.",
            "API note: это артикул декоративной плитки.",
            "API note: это не артикул плитки, а учебный bearer token.",
            "API note: это не bearer token, а артикул плитки.")),
        ("natal-town", "BIRTH_PLACE", (
            "The town is the birthplace of the invented passenger.",
            "The town is the destination of an invented freight shipment.",
            "The town is not a freight destination but the passenger's birthplace.",
            "The town is not the passenger's birthplace but a freight destination.")),
        ("signatory", "PERSON", (
            "Так зовут вымышленного человека, подписавшего акт.",
            "Так называется вымышленная модель чайника.",
            "Это не модель чайника, а имя вымышленного подписанта.",
            "Это не имя человека, а название модели чайника.")),
        ("callback-line", "PHONE", (
            "This is the fictional receptionist's telephone number.",
            "This is a non-dialable layout specimen in a typography catalogue.",
            "This is not typography artwork but a fictional receptionist phone number.",
            "This is not a telephone number; it is non-dialable typography artwork.")),
        ("reply-mailbox", "EMAIL", (
            "Reply field: это адрес учебного почтового ящика.",
            "Reply field: это текст узора на вымышленной футболке.",
            "Reply field: это не узор футболки, а адрес учебной электронной почты.",
            "Reply field: это не адрес почты, а текст узора на футболке.")),
    ),
    "cal": (
        ("civil-anniversary", "BIRTH_DATE", (
            "The fictional biography uses this for the subject's birthday.",
            "The fictional museum uses this for its renovation day.",
            "Do not read this as a renovation day: it gives the subject's birthday.",
            "Do not read this as a birthday: it gives the museum renovation day.")),
        ("payment-cutoff", "CARD_EXPIRY", (
            "После этого месяца учебный платёжный пластик больше не принимается.",
            "После этого месяца заканчивается годность вымышленной мази.",
            "Речь не о годности мази: после этого месяца учебная платёжная карта недействительна.",
            "Речь не о действии платёжной карты: после этого месяца мазь непригодна.")),
        ("signin-alias", "LOGIN", (
            "The pretend user types this into the sign-in name box.",
            "The pretend client submits this as its authorization credential.",
            "No authorization credential is given here; this is what the user enters as a sign-in name.",
            "No user signs in under this name; this is a pretend authorization credential.")),
        ("request-credential", "TOKEN", (
            "Header review: этим учебным секретом клиент подтверждает право на API-запрос.",
            "Header review: этим обозначением маркируют рулон ткани.",
            "Header review: не ткань маркируют, а API-запрос авторизуют этим учебным секретом.",
            "Header review: не API-запрос авторизуют, а рулон ткани маркируют этим обозначением.")),
        ("origin-certificate", "BIRTH_PLACE", (
            "The invented citizen's natal locality is given here.",
            "The weather bulletin's observation locality is given here.",
            "Rather than a weather station location, this gives the citizen's natal locality.",
            "Rather than the citizen's natal locality, this gives a weather station location.")),
        ("cast-member", "PERSON", (
            "В учебной пьесе это полное имя актёра.",
            "В учебной пьесе это название осветительного прибора.",
            "Не осветительный прибор имеется в виду, а актёр с таким полным именем.",
            "Не актёр имеется в виду, а осветительный прибор с таким названием.")),
        ("voice-contact", "PHONE", (
            "The simulation routes a voice call to this contact number.",
            "The simulation displays this character string as a wallpaper ornament.",
            "Ignore the wallpaper interpretation: this is a simulated voice-call contact number.",
            "Ignore the contact-number interpretation: this is merely a wallpaper ornament.")),
        ("delivery-address", "EMAIL", (
            "Mail demo: на этот электронный адрес отправляется учебное письмо.",
            "Mail demo: эта надпись украшает обложку учебного альбома.",
            "Mail demo: это не надпись на обложке; сюда доставляют учебную электронную почту.",
            "Mail demo: сюда не доставляют почту; это надпись на обложке альбома.")),
    ),
    "final": (
        ("newborn-record", "BIRTH_DATE", (
            "In this invented maternity record, the value dates the baby's delivery.",
            "In this invented orchard record, the value dates the apple harvest.",
            "The value dates no apple harvest; it dates the fictional baby's birth.",
            "The value dates no baby's birth; it dates the fictional apple harvest.")),
        ("wallet-renewal", "CARD_EXPIRY", (
            "Учебный банк требует перевыпустить карту к указанному месяцу из-за истечения её действия.",
            "Учебная пекарня требует списать печенье к указанному месяцу из-за истечения его годности.",
            "Печенье списывать не надо: месяц относится к истечению действия учебной банковской карты.",
            "Банковскую карту перевыпускать не надо: месяц относится к истечению годности печенья.")),
        ("profile-handle", "LOGIN", (
            "The fictional profile owner authenticates under this handle.",
            "The fictional service accepts this as a mock session secret.",
            "Not a session secret: this is the handle used to authenticate the profile owner.",
            "Not an authentication handle: this is a mock session secret.")),
        ("service-grant", "TOKEN", (
            "Service memo: это фиктивный ключ доступа, который сервис проверяет перед выдачей данных.",
            "Service memo: это код оттенка, который маляр сверяет перед окраской.",
            "Service memo: маляр его не сверяет; сервис проверяет этот фиктивный ключ доступа.",
            "Service memo: сервис его не проверяет; маляр сверяет этот код оттенка.")),
        ("first-locality", "BIRTH_PLACE", (
            "The imaginary memoir identifies this settlement as where its author came into the world.",
            "The imaginary railway map identifies this settlement as where the branch line terminates.",
            "This is no railway terminus; it is where the memoir's author came into the world.",
            "This is not where the author came into the world; it is a railway terminus.")),
        ("jury-roster", "PERSON", (
            "В вымышленном конкурсе так представили члена жюри.",
            "В вымышленном конкурсе так назвали сорт декоративной розы.",
            "Это не сорт розы: так представили человека из состава жюри.",
            "Это не человек из жюри: так назвали сорт розы.")),
        ("handset-destination", "PHONE", (
            "Within the mock switchboard this sequence reaches the caretaker's handset.",
            "Within the mock engraving workshop this sequence is decorative lettering on a plaque.",
            "The sequence is not plaque lettering: it reaches the mock caretaker by telephone.",
            "The sequence reaches nobody by telephone: it is decorative plaque lettering.")),
        ("correspondence-route", "EMAIL", (
            "Dispatch log: это электронный контакт вымышленного корреспондента.",
            "Dispatch log: это декоративная строка на сувенирной кружке.",
            "Dispatch log: кружка здесь ни при чём; строка задаёт электронный контакт корреспондента.",
            "Dispatch log: контакта корреспондента здесь нет; строка служит украшением кружки.")),
    ),
}

CENTERS = ("The entry reads «{}».", "В строке указано «{}».",
           "Record value: «{}».", "Значение записи: «{}».")
FILLERS = ("The sheet is a synthetic exercise.", "Лист создан для учебного примера.")
ORDINARY = {
    "fit": ("Bake the imaginary loaf for {} minutes.",
            "На учебном складе осталось {} пустых коробок.",
            "Workshop note: затяните {} винтов равномерно.",
            "The fictional report contains {} charts."),
    "cal": ("Stir the pretend soup {} times.",
            "В макете теплицы предусмотрено {} грядок.",
            "Packing memo: сложите {} листов пополам.",
            "The model bridge uses {} beams."),
    "final": ("Knead the demonstration dough for {} seconds.",
              "Для учебной мозаики подготовлено {} квадратов.",
              "Stage cue: поднимите {} картонных флажков.",
              "The imaginary survey has {} questions."),
}
SIZES = {"fit": (80, 160), "cal": (10, 40), "final": (16, 64)}


def digest(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def value_pools(seed):
    """Shuffle before partitioning: no split-specific prefixes or date ranges."""
    rng = random.Random(seed)
    values = {
        "BIRTH_DATE": [f"{d:02d}/{m:02d}/{y}" for y in range(1971, 2003)
                       for m in (2, 5, 9) for d in (7,)],
        "CARD_EXPIRY": [f"{m:02d}/{y}" for y in range(31, 39) for m in range(1, 13)],
        "LOGIN": ["SYNTHETIC_NOT_VALID_" + digest(str(n))[:16] for n in range(96, 192)],
        "TOKEN": ["SYNTHETIC_NOT_VALID_" + digest(str(n))[:16] for n in range(96)],
        "BIRTH_PLACE": [f"Небылоград-{n:03d}" for n in range(101, 197)],
        "PERSON": [f"Лада Синтетическая-{n:03d}" for n in range(101, 197)],
        "PHONE": [f"+1 202 555 01{n:02d}" for n in range(96)],
        "EMAIL": [f"sample{n:03d}@example.invalid" for n in range(96)],
    }
    pools = {split: {} for split in SIZES}
    for role, literals in values.items():
        rng.shuffle(literals)
        for i, split in enumerate(SIZES):
            pools[split][role] = literals[i * 32:(i + 1) * 32]
    return pools


def build(seed):
    rng = random.Random(seed)
    pools = value_pools(seed)
    documents = {}
    groups = {}
    numbers = list(range(101, 1101))
    rng.shuffle(numbers)
    number_cursor = 0
    for split, (units, ordinary_count) in SIZES.items():
        rows, checks = [], []
        for family, role, cues in FAMILIES[split]:
            for n in range(units):
                literal = pools[split][role][n % 32]
                center = CENTERS[n // 32].format(literal)
                previous = n % 2 == 0
                filler = FILLERS[n % 2]
                members = []
                for variant, cue in enumerate(cues):
                    sentences = [cue, center, filler] if previous else [filler, center, cue]
                    text = " ".join(sentences)
                    start = len(sentences[0]) + 1 + center.index(literal)
                    target = role if variant in (0, 2) else ("TOKEN" if role == "LOGIN" else None)
                    entities = ([{"start": start, "end": start + len(literal), "type": target}]
                                if target else [])
                    row = {"id": digest(text)[:24], "family": family,
                           "text": text, "entities": entities}
                    rows.append(row)
                    members.append(row)
                checks.append((literal, center, previous, members))
        for n in range(ordinary_count):
            text = ORDINARY[split][n % 4].format(numbers[number_cursor])
            number_cursor += 1
            rows.append({"id": digest(text)[:24], "family": f"ordinary-{digest(ORDINARY[split][n % 4])[:12]}",
                         "text": text, "entities": []})
        rng.shuffle(rows)
        documents[split], groups[split] = rows, checks
    return documents, pools, groups


def validate(documents, pools, groups):
    seen_ids, seen_texts, seen_families, seen_values, seen_cues = set(), set(), set(), set(), set()
    summary = {}
    for split, rows in documents.items():
        families = {r["family"] for r in rows}
        values = {v for literals in pools[split].values() for v in literals}
        cues = {cue for _, _, quartet in FAMILIES[split] for cue in quartet}
        assert not families & seen_families, "family overlap"
        assert not values & seen_values, "value pool overlap"
        assert not cues & seen_cues, "sense-bearing paraphrase overlap"
        seen_families.update(families)
        seen_values.update(values)
        seen_cues.update(cues)
        for row in rows:
            assert set(row) == {"id", "family", "text", "entities"}
            assert row["id"] not in seen_ids and row["text"] not in seen_texts
            assert row["id"] == digest(row["text"])[:24]
            seen_ids.add(row["id"])
            seen_texts.add(row["text"])
            for entity in row["entities"]:
                assert set(entity) == {"start", "end", "type"}
                a, b = entity["start"], entity["end"]
                assert 0 <= a < b <= len(row["text"])
                assert entity["type"] in ROLES
                assert row["text"][a:b] in values
        for literal, center, previous, members in groups[split]:
            role = members[0]["entities"][0]["type"]
            other = "TOKEN" if role == "LOGIN" else None
            assert [r["entities"][0]["type"] if r["entities"] else None
                    for r in members] == [role, other, role, other]
            assert len({r["family"] for r in members}) == 1
            # Decimal-free sentence boundaries: candidate punctuation stays in center.
            for row in members:
                assert row["text"].count(literal) == 1
                assert row["text"].count(center) == 1
                if previous:
                    assert row["text"].endswith(" " + center + " " + FILLERS[0])
                else:
                    assert row["text"].startswith(FILLERS[1] + " " + center + " ")
                for entity in row["entities"]:
                    assert entity["start"] == row["text"].index(center) + center.index(literal)
                    assert row["text"][entity["start"]:entity["end"]] == literal
        counts = Counter(r["family"] for r in rows)
        units, ordinary_count = SIZES[split]
        assert len(rows) == 8 * units * 4 + ordinary_count
        assert len(rows) >= {"fit": 2500, "cal": 300, "final": 500}[split]
        summary[split] = {
            "rows": len(rows), "positive_rows": sum(bool(r["entities"]) for r in rows),
            "negative_rows": sum(not r["entities"] for r in rows),
            "ordinary_negative_rows": ordinary_count, "contrast_quartets": 8 * units,
            "matched_opposite_label_pairs": 16 * units,
            "previous_cue_quartets": sum(g[2] for g in groups[split]),
            "following_cue_quartets": sum(not g[2] for g in groups[split]),
            "family_counts": dict(sorted(counts.items())),
            "max_rows_per_family": max(counts.values()),
            "entity_counts": dict(sorted(Counter(e["type"] for r in rows for e in r["entities"]).items())),
        }
    return summary


def encode(rows):
    return "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[2]
                        / "experiments/ner/ml_scraber/objections")
    args = parser.parse_args()
    documents, pools, groups = build(args.seed)
    summary = validate(documents, pools, groups)
    repeated, repeated_pools, repeated_groups = build(args.seed)
    assert documents == repeated and pools == repeated_pools
    assert summary == validate(repeated, repeated_pools, repeated_groups)
    payloads = {split: encode(rows) for split, rows in documents.items()}
    # Validate exactly the serialized schema and offsets, not just live objects.
    restored = {split: [json.loads(line) for line in payload.splitlines()]
                for split, payload in payloads.items()}
    assert validate(restored, pools, groups) == summary
    manifest = {
        "seed": args.seed, "schema_version": 1,
        "source": "hand-authored synthetic templates and algorithmic fictitious values only",
        "offsets": "zero-based half-open Unicode codepoints",
        "types": list(ROLES), "splits": summary,
        "sha256": {split: digest(payload) for split, payload in payloads.items()},
        "value_pools": pools,
        "sense_bearing_families": FAMILIES,
        "ordinary_templates": ORDINARY,
        "checks": {name: True for name in (
            "offsets", "schema", "unique_ids_and_texts", "disjoint_families",
            "disjoint_sense_bearing_cues", "disjoint_value_pools",
            "identical_candidate_and_center_in_quartets", "same_seed_reproducibility",
            "serialized_round_trip", "minimum_counts")},
        "evaluation_contract": {
            "context": "Three sentences: score center candidates with +/- one sentence versus center alone.",
            "pairing": "Group by (family, exact neutral center sentence); four labels are A,B,A,B before shuffling.",
            "negation": "Each quartet has affirmative and explicitly negated versions of both roles.",
            "login_token": "LOGIN versus TOKEN labels both roles; the other seven contrasts have empty role-B annotations.",
            "labels": "Only candidate spans in the eight declared roles are targets; ornament/product interpretations are empty.",
            "ids": "Content hashes; neither split, target label nor pair position is encoded.",
        },
        "limits": [
            "Eight hand-authored dispute families plus four ordinary families per split; volume is not linguistic diversity.",
            "One sense-bearing quartet per role per split; value pools contain 32 values per role, of which fit uses 32, cal 10, final 16.",
            "Fit reuses values with different neutral centers; nominal pairs within a quartet are not independent samples.",
            "Roles are shared by design; sense-bearing wording and family identifiers are explicitly split-exclusive.",
            "Neutral center/filler wording is shared deliberately to remove center-only role cues.",
            "Role-language association and conspicuously synthetic value shapes limit natural-language generalization.",
            "This is a controlled context ablation set, not a representative privacy corpus or an independent model evaluation.",
            "Dates are fictional; phones use NANP fictional 555-01xx; email uses example.invalid; tokens cannot authenticate.",
        ],
    }
    args.output.mkdir(parents=True, exist_ok=True)
    for split, payload in payloads.items():
        path = args.output / f"{split}.jsonl"
        path.write_text(payload, encoding="utf-8")
        assert path.read_bytes() == payload.encode("utf-8")
    (args.output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "splits": summary,
                      "sha256": manifest["sha256"], "checks": manifest["checks"]},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
