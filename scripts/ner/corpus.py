"""Versioned bilingual synthetic corpus for the 15 context-dependent PII classes."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random

LABELS = (
    "ФАМИЛИЯ", "ИМЯ", "ОТЧЕСТВО", "ДАТА_РОЖДЕНИЯ", "МЕСТО_РОЖДЕНИЯ",
    "ГОРОД", "УЛИЦА", "ДОМ_КВАРТИРА", "СТРАНА", "МЕСТОПОЛОЖЕНИЕ",
    "ПАСПОРТ_КЕМ_ВЫДАН", "ОРГАНИЗАЦИЯ", "ОТРАСЛЬ", "ДОЛЖНОСТЬ", "ЗАРПЛАТА",
)
FIELDS = {
    "ru": ("фамилия", "имя", "отчество", "дата рождения", "место рождения", "город",
           "улица", "дом и квартира", "страна", "местоположение", "кем выдан паспорт",
           "организация", "отрасль", "должность", "зарплата"),
    "en": ("surname", "given name", "middle name", "date of birth", "birthplace", "city",
           "street", "house and unit", "country", "location", "passport issuer",
           "organization", "industry", "job title", "salary"),
}
POOLS = {
    "ru": (
        ("Кленов", "Орехова", "Ветлин", "Тихонова", "Долин", "Лескова"),
        ("Ирина", "Лев", "Роман", "Ольга", "Нина", "Павел"),
        ("Андреевич", "Игоревна", "Львович", "Олеговна", "Петрович", "Ильинична"),
        (), ("посёлок Янтарный", "село Липовое", "станица Речная", "деревня Кедровая", "аул Степной", "село Лесное"),
        ("Берёзовск", "Сосновск", "Белогорск", "Каменск", "Дубровск", "Озерск"),
        ("Лесная", "Полевая", "Садовая", "Речная", "Северная", "Дачная"), (),
        ("Кыргызстан", "Казахстан", "Грузия", "Финляндия", "Монголия", "Армения"),
        ("у северных ворот", "при станции", "в здании архива", "у склада", "на первом этаже", "в корпусе Б"),
        ("районный отдел № 2", "управление Лесного округа", "отдел № 5", "служба Северного района", "бюро № 3", "городское управление"),
        ("ООО Лазурный Клён", "АО Лесной Маяк", "ООО Медный Сад", "фонд Тихий Берег", "ООО Синий Холм", "артель Зелёный Лист"),
        ("логистика", "машиностроение", "лесное хозяйство", "образование", "связь", "пищевая промышленность"),
        ("инженер", "технолог", "архивариус", "закупщик", "аналитик", "диспетчер"), (),
    ),
    "en": (
        ("Brook", "Oakley", "Hawthorn", "Sable", "Thorn", "Briar"),
        ("Mira", "Owen", "Eden", "Reed", "Nora", "Iris"),
        ("Ivy", "Lee", "Robin", "Drew", "Sage", "Ray"),
        (), ("West Hamlet", "Cedar Village", "Stone Vale", "Fern Hill", "North Meadow", "Ash County"),
        ("Brookmere", "Ashford", "Cedarwick", "Lakeport", "Fairbrook", "Oakbridge"),
        ("Elm Lane", "Oak Street", "Mill Road", "Maple Drive", "Grove Lane", "Ridge Road"), (),
        ("Canada", "Ireland", "Iceland", "Australia", "Norway", "New Zealand"),
        ("north gate", "rear annex", "station lobby", "warehouse", "room B", "upper floor"),
        ("Bureau Seven", "Northern Passport Office", "District Office One", "Cedar Registry", "City Records Bureau", "Office Twelve"),
        ("Blue Orchard Ltd", "Fern Gate LLC", "Copper Lake Ltd", "North Lantern LLC", "Maple Bridge Ltd", "Willow Coast LLC"),
        ("logistics", "farming", "publishing", "education", "textiles", "telecom"),
        ("engineer", "buyer", "archivist", "technician", "analyst", "dispatcher"), (),
    ),
}
# Each row is a distinct family. The same genres appear across languages and splits.
FRAMES = {
    "ru": (
        ("Карточка № {id}\r\n", "{key}: {value}", "\r\n"),
        ("Тема: Заявление № {id}\nЗдравствуйте! ", "Указываю {key} — {value}.", " "),
        ("Запись #{id}: ", "{key} = {value}", " | "),
        ("Анкета, лист {id}\n", "поле {key} [{value}]", "\n"),
        ("Коллеги, по делу №{id} пришло уточнение. ", "{value} указано в графе «{key}».", " "),
        ("Проверка {id}\nформуляр:", "{key} → «{value}»", "; "),
    ),
    "en": (
        ("Intake form {id}\r\n", "{key}: {value}", "\r\n"),
        ("Subject: Case {id}\nHello, ", "please record {value} under {key}.", " "),
        ("Event #{id}: ", "{key} = {value}", " | "),
        ("Application, page {id}\n", "field {key} [{value}]", "\n"),
        ("Team, update for ticket {id}. ", "The {key} entry reads {value}.", " "),
        ("Audit {id}\nrecord:", "{key} → “{value}”", "; "),
    ),
}
DEFAULT_SIZES = {"train": 32_000, "dev": 4_000, "test": 4_000}
VERSION = "bilingual-v1"


def value_for(lang, field, split_index, rng):
    pool = POOLS[lang][field]
    if pool:
        return rng.choice(pool[2 * split_index:2 * split_index + 2])
    if field == 3:
        year = rng.randrange(1960 + 20 * split_index, 1980 + 20 * split_index)
        day, month = rng.randint(1, 28), rng.randint(1, 12)
        return f"{day:02}.{month:02}.{year}" if lang == "ru" else f"{year}-{month:02}-{day:02}"
    number = rng.randrange(20 + split_index * 100, 90 + split_index * 100)
    if field == 7:
        return (f"д. {number}, кв. {rng.randint(1, 70)}" if lang == "ru"
                else f"{number}, Unit {rng.randint(1, 70)}")
    return f"{number} 000 ₽" if lang == "ru" else f"${number},000"


def generate(seed, sizes):
    rng = random.Random(seed)
    for split_index, (split, size) in enumerate(sizes.items()):
        if size <= 0 or size % 5:
            raise ValueError("Each split size must be positive and divisible by five")
        for index in range(size):
            lang = "en" if index % 5 == 4 else "ru"
            family = 2 * split_index + ((index // 5) % 2)
            prefix, pattern, separator = FRAMES[lang][family]
            doc_id = f"{split}-{index:06d}"
            text = prefix.format(id=doc_id)
            entities = []
            fields = rng.sample(range(len(LABELS)), rng.randint(1, 5))
            if index % 10 == 0:
                text += "Записей нет. Узел 192.0.2.1" if lang == "ru" else "No records. Node 192.0.2.1"
                fields = []
            if index % 23 == 0:
                text += " 📄 "
            for field in fields:
                key = FIELDS[lang][field]
                if index % 7 == 0:
                    key = key.replace("о", "0").replace("e", "3")
                value = value_for(lang, field, split_index, rng)
                before, after = pattern.format(key=key, value="\0").split("\0")
                start = len(text) + len(before)
                end = start + len(value)
                text += before + value + after + separator
                entities.append({"start": start, "end": end, "type": LABELS[field], "value": value})
            yield {"id": doc_id, "text": text, "entities": entities, "split": split,
                   "language": lang, "family_id": f"{lang}-{family}", "source": "synthetic",
                   "generator_version": VERSION, "seed": seed}


def write_corpus(out, seed):
    out.mkdir(parents=True, exist_ok=False)
    digests = {split: hashlib.sha256() for split in DEFAULT_SIZES}
    counts = defaultdict(Counter)
    support = defaultdict(Counter)
    from contextlib import ExitStack
    with ExitStack() as stack:
        files = {split: stack.enter_context((out / f"{split}.jsonl").open("wb"))
                 for split in DEFAULT_SIZES}
        for row in generate(seed, DEFAULT_SIZES):
            split, language = row["split"], row["language"]
            counts[split][language] += 1
            support[(split, language)].update(span["type"] for span in row["entities"])
            line = (json.dumps(row, ensure_ascii=False) + "\n").encode()
            files[split].write(line)
            digests[split].update(line)
    manifest = {
        "version": VERSION, "source": "project-generated synthetic corpus",
        "license": None, "seed": seed,
        "splits": {split: {"documents": counts[split], "sha256": digests[split].hexdigest(),
                           "label_support": {lang: support[(split, lang)] for lang in FIELDS}}
                   for split in DEFAULT_SIZES},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    write_corpus(args.out, args.seed)
