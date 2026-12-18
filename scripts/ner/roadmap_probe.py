#!/usr/bin/env python3
"""Build or byte-verify the isolated, synthetic E0 NER controls."""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[2]
TAXONOMY = ROOT / "experiments/ner/dual-v3/labels.json"
SCHEMA = TAXONOMY.with_name("schema.json")
OUT = ROOT / "experiments/ner/ml_scraber/roadmap"
VERSION = "e0-v1"

# Taxonomy-ID order. The alternative roles describe non-PII uses of lookalikes.
FIELDS = (
    ("фамилия", "surname", "alias"),
    ("имя", "given name", "alias"),
    ("отчество", "patronymic", "alias"),
    ("дата рождения", "date of birth", "date"),
    ("место рождения", "birthplace", "place"),
    ("логин", "sign-in username", "alias"),
    ("пароль", "sign-in password", "code"),
    ("токен доступа", "access token", "code"),
    ("город проживания", "city of residence", "place"),
    ("улица проживания", "residential street", "place"),
    ("дом и квартира", "house and apartment", "place"),
    ("почтовый индекс", "postal code", "code"),
    ("страна проживания", "country of residence", "place"),
    ("текущее местоположение", "current location", "place"),
    ("лицевой счёт", "personal account number", "code"),
    ("номер карты", "payment card number", "code"),
    ("код безопасности карты", "card security code", "code"),
    ("ПИН карты", "card PIN", "code"),
    ("срок действия карты", "card expiration", "date"),
    ("БИК банка", "Russian bank identifier (BIK)", "code"),
    ("наименование банка", "bank name", "alias"),
    ("расчётный счёт", "settlement account number", "code"),
    ("корреспондентский счёт", "correspondent account number", "code"),
    ("международный номер счёта", "IBAN", "code"),
    ("код SWIFT банка", "bank SWIFT code", "code"),
    ("номер электронного кошелька", "e-wallet number", "code"),
    ("VIN автомобиля", "vehicle VIN", "code"),
    ("номер ПТС", "vehicle title number", "code"),
    ("госномер автомобиля", "vehicle registration plate", "code"),
    ("номер полиса ОСАГО", "motor liability policy number", "code"),
    ("серия водительского удостоверения", "driver's licence series", "code"),
    ("номер водительского удостоверения", "driver's licence number", "code"),
    ("серия внутреннего паспорта", "domestic passport series", "code"),
    ("номер внутреннего паспорта", "domestic passport number", "code"),
    ("кем выдан паспорт", "passport issuing authority", "alias"),
    ("код подразделения в паспорте", "passport office code", "code"),
    ("название организации", "organization name", "alias"),
    ("отрасль организации", "industry sector", "description"),
    ("ИНН организации", "organization tax ID (INN)", "code"),
    ("ИНН физлица", "individual tax ID (INN)", "code"),
    ("ОГРН организации", "company registration number (OGRN)", "code"),
    ("СНИЛС", "Russian pension insurance number (SNILS)", "code"),
    ("должность сотрудника", "employee job title", "description"),
    ("зарплата сотрудника", "employee salary", "amount"),
    ("электронная почта", "email address", "network"),
    ("контактный телефон", "contact telephone", "code"),
    ("IP-адрес устройства", "device IP address", "network"),
    ("MAC-адрес устройства", "device MAC address", "network"),
    ("веб-адрес страницы", "page URL", "network"),
    ("значение cookie сеанса", "session cookie value", "code"),
    ("точные координаты пользователя", "user GPS coordinates", "place"),
    ("второе личное имя", "middle name", "alias"),
    ("номер российского загранпаспорта", "Russian international passport number", "code"),
    ("номер иностранного паспорта", "foreign passport number", "code"),
    ("налоговый номер за рубежом", "foreign taxpayer ID", "code"),
    ("номер полиса ОМС", "public health insurance policy number", "code"),
    ("номер свидетельства о рождении", "birth certificate number", "code"),
    ("номер СТС", "vehicle registration certificate number", "code"),
    ("идентификатор клиента", "customer identifier", "code"),
    ("возраст человека", "person's age", "age"),
    ("состояние здоровья", "health status", "description"),
    ("расовая самоидентификация", "racial self-identification", "description"),
    ("этническая принадлежность", "ethnic affiliation", "description"),
    ("политические взгляды", "political views", "description"),
    ("религиозные убеждения", "religious beliefs", "description"),
    ("философские убеждения", "philosophical beliefs", "description"),
    ("сведения об интимной жизни", "intimate-life information", "description"),
    ("биометрический образец", "biometric sample", "code"),
    ("КПП организации", "organization tax registration reason code (KPP)", "code"),
    ("ОГРНИП предпринимателя", "sole proprietor registry number (OGRNIP)", "code"),
)

DISTRACTORS = {
    "alias": ("название шрифта в каталоге", "catalog font family"),
    "date": ("дата издания атласа", "atlas publication date"),
    "place": ("подпись тайла вымышленной карты", "fictional map tile caption"),
    "code": ("артикул крепежа на складе", "fastener stock-keeping code"),
    "description": ("тема карточки настольной игры", "board game card theme"),
    "amount": ("цена комплекта болтов", "price of a bolt kit"),
    "network": ("неинтерпретируемый литерал на тесте верстки", "inert string in a typography test"),
    "age": ("срок службы станка", "machine service life"),
}

# Each split holds out entire discourse forms, not just cue/value substitutions.
# Templates have one value slot; multi-span controls join two independently framed slots.
FRAMES = {
    "dev": {
        "ru": ("В строку «{role}» внесли [{value}]; соседние строки не заполняли.",
               "В рубрике «{cue}» пропуск. Под «{other}» осталось [{value}]."),
        "en": ("The clerk entered [{value}] under {role} before closing the form.",
               "Nothing was entered under {cue}. Line item {other}: [{value}]."),
        "mixed": ("Из формы сохранили только одно поле: {role} → [{value}].",
                  "Первая строка ({cue}) пустая. Next entry, {other}: [{value}]."),
    },
    "calibration": {
        "ru": ("— Что приняли как {role}?\n— «{value}». Больше ничего.",
               "— Это {cue}?\n— Нет, «{value}» прозвучало в ответе про {other}."),
        "en": ("‘And the {role}?’\n‘[{value}],’ came the reply after a pause.",
               "‘Is this the {cue}?’\n‘No. They only gave the {other}, [{value}].’"),
        "mixed": ("— Can you read back the {role}?\n— Да: «{value}».",
                  "— The {cue}, please?\n— Его не указали. Назвали только {other}: «{value}»."),
    },
    "final": {
        "ru": ("На обороте осталась пометка: «{value}» относится к графе «{role}», не к этой странице.",
               "Правка на полях: «{value}» перенести в «{other}»; помету «{cue}» зачеркнуть."),
        "en": ("As filed, ({value}) was indexed in the appendix as {role} rather than in the main ledger.",
               "Correction to the index: move ({value}) into {other}; strike out the heading {cue}."),
        "mixed": ("В примечании на полях ({value}) should be read as {role}, not as a heading.",
                  "После сверки заголовок «{cue}» сняли; keep ({value}) only in the {other} appendix."),
    },
}

RU_NAMES = ("Элвент", "Норвиан", "Фареллум", "Ирмолес", "Тавриэль", "Велорин")
EN_NAMES = ("Elvintro", "Norvianth", "Farellum", "Irmolesk", "Tavriell", "Velorinth")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def value_for(field, lane, english):
    """Use reserved routes and invalid identifiers, not sampled real records."""
    n = 18 * field + lane
    name = (EN_NAMES if english else RU_NAMES)[lane % 6]
    suffix = ("ар", "ин", "ель")[lane // 6] if not english else ("is", "en", "or")[lane // 6]
    word = name + suffix
    code = f"{n:04d}"
    letter = chr(ord("A") + lane)
    # Make the PAN fail Luhn even in the event of a coincidental check digit.
    pan_stem = f"0000{n * 713:011d}"
    luhn_sum = sum(sum(divmod(2 * int(c), 10)) if i % 2 == 0 else int(c) for i, c in enumerate(pan_stem))
    claim = {
        61: ("recurrent vertigo", "intermittent tinnitus", "postural dizziness", "limited peripheral vision", "chronic fatigue", "mild light sensitivity") if english else (
            "повторное головокружение", "эпизодический шум в ушах", "нарушение равновесия", "суженное поле зрения", "хроническая усталость", "светочувствительность"),
        64: ("direct democracy", "municipal autonomy", "citizen assemblies", "public budgeting", "federal reform", "local self-governance") if english else (
            "прямая демократия", "автономия муниципалитетов", "собрания граждан", "открытый бюджет", "реформа федерализма", "местное самоуправление"),
        65: ("solitary observance", "seasonal fasting", "silent worship", "communal prayer", "ritual candles", "symbolic offerings") if english else (
            "уединённая обрядность", "сезонный пост", "молчаливое богослужение", "общинная молитва", "обрядовые свечи", "символические подношения"),
        66: ("ethical naturalism", "pragmatism", "moral realism", "stoicism", "phenomenology", "critical rationalism") if english else (
            "этический натурализм", "прагматизм", "моральный реализм", "стоицизм", "феноменология", "критический рационализм"),
        67: ("no intimate contact", "exclusive intimate relationship", "non-exclusive intimate relationship", "voluntary celibacy", "no current intimate partner", "long-distance intimate relationship") if english else (
            "отсутствие интимных контактов", "интимная связь с одним партнёром", "неэксклюзивная интимная связь", "добровольное воздержание", "нет постоянного интимного партнёра", "интимные отношения на расстоянии"),
    }.get(field)
    if claim:
        qualifiers = {
            61: ("at rest", "under strain", "after exercise") if english else ("в покое", "при нагрузке", "после тренировки"),
            64: ("supports", "leans toward", "is undecided about") if english else ("поддержка", "склонность к идее", "сомнения по поводу идеи"),
            65: ("observes", "values", "occasionally practices") if english else ("следование практике", "уважение к практике", "эпизодическое следование практике"),
            66: ("broadly sympathetic to", "committed to", "critical of") if english else ("близость к течению", "приверженность течению", "критика течения"),
            67: ("currently", "formerly", "by choice") if english else ("в настоящее время", "в прошлом", "по личному выбору"),
        }[field]
        phrase, qualifier = claim[lane % 6], qualifiers[lane // 6]
        return f"{phrase} ({qualifier})" if field in (61, 67) or not english else f"{qualifier} {phrase}"
    age = 22 + lane
    year_word = ("год" if age % 10 == 1 else "года" if 2 <= age % 10 <= 4 else "лет")
    return {
        1: word + ("feld" if english else "ов"),
        2: word,
        3: word + "ович",
        4: f"{5 + lane:02d}.{2 + lane % 9:02d}.{1974 + lane}",
        5: f"{word} Basin" if english else f"Долина {word}",
        6: f"{EN_NAMES[lane % 6].lower()}_{code}",
        7: f"not-a-secret!{letter}{n * 17:x}",
        8: f"stub_{n * 19739:012x}.{n * 82231:016x}",
        9: f"{word}ton" if english else f"{word}град",
        10: f"{word} Crescent" if english else f"пер. {word}овый",
        11: f"unit {lane + 7}, number {n % 100}" if english else f"д. {n % 100}, кв. {lane + 7}",
        12: f"000{n:03d}",
        13: f"{word} Commonwealth" if english else f"Республика {word}ия",
        14: f"upper gallery of {word}" if english else f"верхняя галерея {word}",
        15: f"00000{n * 31:07d}",
        16: pan_stem + str((1 - luhn_sum) % 10),
        17: str(310 + lane),
        18: str(6500 + lane),
        19: f"{1 + lane % 12:02d}/{31 + lane // 12}",
        20: f"00000{code}",
        21: f"{word} Mutual Bank" if english else f"Банк «{word}»",
        22: f"00022{n * 7919:015d}",
        23: f"00023{n * 7919:015d}",
        24: f"ZZ00{letter}VXQ{n * 139:014d}",
        25: f"VXQ{letter}ZZ0X",
        26: f"00026{n * 21:010d}",
        27: f"0ZZI00QX0A0{n * 11:06d}",
        28: f"00 ЖЩ {n * 13:06d}",
        29: f"Ж{n % 1000:03d}ЩЮ00",
        30: f"ЩЮЖ {n * 113:010d}",
        31: f"00 {40 + lane:02d}",
        32: f"{n * 23:06d}",
        33: f"00 {70 + lane:02d}",
        34: f"{n * 29:06d}",
        35: f"{word} District Test Office" if english else f"Модельное УВД округа {word}",
        36: f"000-{lane:03d}",
        37: f"{word} Paperworks Ltd" if english else f"ООО «{word}-Бумага»",
        38: f"production of {word.lower()} composite panels" if english else f"производство {word.lower()}овых панелей",
        39: f"0000{n * 37:06d}",
        40: f"0000{n * 41:08d}",
        41: f"000000{n * 43:07d}",
        42: f"000-000-{100 + lane:03d} 00",
        43: f"{word} line shift supervisor" if english else f"начальник смены линии {word}",
        44: f"{38 + lane * 3} 750 ₽" if not english else f"USD {3 + lane},450 per month",
        45: f"inbox-{code}@letterbox.invalid",
        46: f"+1 (202) 555-{100 + lane:04d}",
        47: f"{('192.0.2', '198.51.100', '203.0.113')[lane // 6]}.{40 + lane}",
        48: f"02:00:5e:00:00:{lane:02x}",
        49: f"https://catalog.invalid/items/{n * 23:x}",
        50: f"fiction_sid_{n * 6517:016x}",
        51: f"{-46.2 - lane / 1000:.3f}, {-124.1 - lane / 1000:.3f}",
        52: f"{word}ell",
        53: f"00 {n * 73:07d}",
        54: f"ZX{n * 79:07d}",
        55: f"ZZ-{n * 83:09d}",
        56: f"000000{n * 89:010d}",
        57: f"XX-ЩЖ № {n * 97:06d}",
        58: f"00 ЩЮ {n * 101:06d}",
        59: f"client-{n:06d}-{letter}",
        60: f"{age} years" if english else f"{age} {year_word}",
        62: f"{word} ancestry group" if english else f"группа происхождения {word}",
        63: f"{word} diaspora" if english else f"диаспора {word}ов",
        68: f"ridge-stub:{n * 113:08x}:{n * 1193:012x}",
        69: f"0000{n * 11:05d}",
        70: f"000000{n * 127:09d}",
    }[field]


def serialize(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"


def canonical(value):
    return " ".join(value.casefold().split())


def build():
    labels = json.loads(TAXONOMY.read_bytes())
    taxonomy = json.loads(SCHEMA.read_bytes())
    if set(labels) != {str(i) for i in range(1, len(FIELDS) + 1)} or set(labels.values()) != set(taxonomy):
        raise ValueError("E0 field table does not match the taxonomy")
    artifacts = {}
    manifest = {
        "version": VERSION,
        "synthetic_only": True,
        "offsets": "zero-based Unicode code points; end exclusive",
        "hashes": "SHA-256 of exact UTF-8 bytes; text hashes exclude JSON framing",
        "inputs": {str(p.relative_to(ROOT)): sha(p.read_bytes()) for p in (TAXONOMY, SCHEMA, Path(__file__).resolve())},
        "schema": {
            "id": "string", "split": "dev|calibration|final", "language": "ru|en|mixed",
            "kind": "positive|hard_negative|multi", "template_id": "string", "text": "string",
            "entities": [{"start": "int", "end": "int", "label": "taxonomy label string"}],
            "sha256": "hex string",
        },
        "splits": {},
    }
    prior_values, prior_frames, prior_text_hashes = set(), set(), set()
    for split_index, (split, frames) in enumerate(FRAMES.items()):
        values, shapes, text_hashes = set(), set(), set()
        rows = []

        def fragment(field, language, negative=False):
            language_index = tuple(frames).index(language)
            lane = split_index * 6 + language_index * 2 + negative
            english_value = language == "en" or (language == "mixed" and field % 2 == 0)
            value = value_for(field, lane, english_value)
            values.add(canonical(value))
            ru, en, role = FIELDS[field - 1]
            other_ru, other_en = DISTRACTORS[role]
            cue = ru if language == "ru" else en
            other = other_ru if language == "ru" else other_en
            # Some negatives share the exact positive frame with a different semantic role.
            frame_index = int(negative and (field + language_index) % 2 == 0)
            frame = frames[language][frame_index]
            shapes.add(canonical(re.sub(r"\{\w+\}", "{}", frame)))
            left, right = frame.split("{value}")
            args = dict(role=other if negative else cue, cue=cue, other=other)
            left, right = left.format(**args), right.format(**args)
            spans = [] if negative else [{"start": len(left), "end": len(left) + len(value), "label": labels[str(field)]}]
            return left + value + right, spans, f"{split}.{language}.{frame_index}"

        def add(text, spans, language, kind, template):
            digest = sha(text.encode("utf-8"))
            if digest in text_hashes or digest in prior_text_hashes:
                raise ValueError(f"duplicate text in {split}")
            text_hashes.add(digest)
            end = 0
            for span in spans:
                start = span["start"]
                if not end <= start < span["end"] <= len(text):
                    raise ValueError(f"invalid span in {split}")
                end = span["end"]
                lane = split_index * 6 + tuple(frames).index(language) * 2
                field = label_ids[span["label"]]
                if text[start:end] != value_for(field, lane, language == "en" or (language == "mixed" and field % 2 == 0)):
                    raise ValueError(f"span round-trip failed in {split}")
            rows.append(dict(id=f"{VERSION}-{split}-{len(rows) + 1:04d}", split=split, language=language,
                             kind=kind, template_id=template, text=text, entities=spans, sha256=digest))

        label_ids = {label: int(i) for i, label in labels.items()}
        for language in frames:
            for field in range(1, len(FIELDS) + 1):
                for negative in (False, True):
                    text, spans, template = fragment(field, language, negative)
                    add(text, spans, language, "hard_negative" if negative else "positive", template)
        separator = ("\n---\n", "\n— Later / Позже —\n", "\n[Обратная сторона / Reverse]\n")[split_index]
        for field in range(1, len(FIELDS) // 2 + 1):
            left, first, frame = fragment(field, "mixed")
            right, second, _ = fragment(field + len(FIELDS) // 2, "mixed")
            offset = len(left) + len(separator)
            spans = first + [dict(s, start=s["start"] + offset, end=s["end"] + offset) for s in second]
            add(left + separator + right, spans, "mixed", "multi", frame + ".pair")

        if prior_values & values or prior_frames & shapes:
            raise ValueError(f"cross-split fixture or context overlap: {split}")
        prior_values.update(values)
        prior_frames.update(shapes)
        prior_text_hashes.update(text_hashes)
        counts = Counter(s["label"] for row in rows for s in row["entities"])
        if counts != {label: 4 for label in taxonomy} or len(values) != 6 * len(FIELDS):
            raise ValueError(f"coverage or fixture uniqueness failure: {split}")
        path = f"controls/{split}.jsonl"
        data = "".join(map(serialize, rows)).encode("utf-8")
        artifacts[path] = data
        manifest["splits"][split] = dict(
            path=path, sha256=sha(data), rows=len(rows), spans=sum(counts.values()), labels=len(counts),
            by_label=dict(counts), by_kind=dict(Counter(row["kind"] for row in rows)),
            by_language=dict(Counter(row["language"] for row in rows)),
            distinct_values=len(values), base_context_templates=len(shapes),
        )
    artifacts["manifest.json"] = serialize(manifest).encode("utf-8")
    return artifacts, manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="compare existing artifacts without rewriting")
    args = parser.parse_args()
    artifacts, manifest = build()
    if not args.check:
        OUT.mkdir(mode=0o700, exist_ok=True)
        (OUT / "controls").mkdir(mode=0o700, exist_ok=True)
    for name, data in artifacts.items():
        path = OUT / name
        if args.check:
            if not path.is_file() or path.read_bytes() != data:
                parser.exit(1, f"artifact missing or differs: {name}\n")
        else:
            with open(path, "wb", opener=lambda name, flags: os.open(name, flags, 0o600)) as output:
                output.write(data)
    summary = {split: {key: counts[key] for key in ("rows", "spans", "labels", "by_kind", "by_language")}
               for split, counts in manifest["splits"].items()}
    print(serialize(summary), end="")


if __name__ == "__main__":
    main()
