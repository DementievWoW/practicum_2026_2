"""Expand only the training split while freezing the bilingual-v1 evaluation splits."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random

from corpus import DEFAULT_SIZES, FIELDS, FRAMES, LABELS, POOLS, value_for, write_corpus

VERSION = "bilingual-c1-v2"
ADDED_FRAMES = {
    "ru": (
        ("Выписка из реестра №{id}\n", "│ {key} │ {value} │", "\n"),
        ("Дело {id}. С протоколом ознакомлен. ", "По пункту «{key}» сообщили: {value}.", " "),
        ("Карточка сотрудника {id}\n", "  - {key}: '{value}'", "\n"),
        ("Запись разговора {id}\n", "— Назовите {key}.\n— {value}.", "\n"),
        ("Внутренняя записка {id}. ", "Просьба внести {value} в раздел «{key}».", " "),
        ("Проверочный журнал {id}: ", "[{key}]=>{value}", "; "),
        ("Регистрационный лист {id}\r\n", "{value}\t({key})", "\r\n"),
        ("Скан страницы {id}:\n", "{key}\n     {value}", "\n\n"),
        ("Запрос в архив {id}\n", "Уточнение: {value} (категория — {key}).", "\n"),
        ("Сверка {id}. ", "Запрашиваем исправление: {key} следует читать «{value}».", " "),
    ),
    "en": (
        ("Register extract {id}\n", "| {key} | {value} |", "\n"),
        ("Case {id}. Minutes reviewed. ", "Under '{key}', the witness reported {value}.", " "),
        ("Employee record {id}\n", "  - {key}: '{value}'", "\n"),
        ("Call transcript {id}\n", "Q: What is your {key}?\nA: {value}.", "\n"),
        ("Internal memo {id}. ", "Please file {value} in the section headed {key}.", " "),
        ("Reconciliation log {id}: ", "[{key}]=>{value}", "; "),
        ("Registration sheet {id}\r\n", "{value}\t({key})", "\r\n"),
        ("Scanned page {id}:\n", "{key}\n     {value}", "\n\n"),
        ("Archive request {id}\n", "Correction: {value} (category — {key}).", "\n"),
        ("Review {id}. ", "Please amend {key} to read “{value}”.", " "),
    ),
}
ADDED_VALUES = {
    "ru": (
        "Арсеньев|Крылова|Сорокин|Белова|Синицын|Жукова|Волков|Яровая|Лукин|Голубева",
        "Вера|Дарья|Егор|Илья|Марк|София|Виктор|Алиса|Антон|Таисия",
        "Валерьевич|Сергеевна|Фёдорович|Антоновна|Михайлович|Глебовна|Максимович|Романовна|Юрьевич|Денисовна",
        "",
        "посёлок Волна|село Гранитное|станица Полынная|деревня Ольховая|аул Солнечный|хутор Ивовый|село Ясное|посёлок Ключевой|Крутой Лог|Сухая Балка",
        "Луговск|Рудный|Дальнереченск|Ветрогорск|Ярцево|Заречье|Серпухов|Таруса|Боровичи|Выборг",
        "Каштановая|Луговая|Рябиновая|Центральная|Почтовая|Береговая|Набережная|Кирпичная|Мирная|Тихая",
        "",
        "Узбекистан|Таджикистан|Япония|Австрия|Чили|Португалия|Словакия|Кипр|Мексика|Молдова",
        "на антресоли|у запасного выхода|в кабинете № 7|в восточном крыле|около проходной|в павильоне 4|у эскалатора|возле лифта|в серверной|в переговорной",
        "отдел миграции № 8|районное бюро № 1|территориальный отдел № 6|паспортная служба Берега|управление по делам миграции|центральное бюро документов|отдел регистрации № 9|бюро гражданства|сектор учёта № 4|служба регистрации Севера",
        "ООО Медный Ветер|АО Клевер Плюс|фонд Ясный Мост|ООО Серый Кедр|ПК Южный Луг|ГК Светлый Порт|ООО Второй Маяк|артель Тёплый Дом|АО Вектор Поля|союз Речной Круг",
        "строительство|туризм|энергетика|медицина|полиграфия|добыча руды|автомобилестроение|радиотехника|страхование|производство стекла",
        "редактор|бухгалтер|лаборант|кладовщик|администратор|сметчик|координатор|электрик|переводчик|картограф",
        "",
    ),
    "en": (
        "Vale|Quill|Alder|Shaw|Merrick|Rowan|Walsh|Reeve|Ames|Fenn",
        "Maya|Oliver|Eva|Noah|Liam|Ella|Nina|Leo|Max|Ada",
        "Wren|June|Blythe|Grace|Cove|Hope|Morgan|Jude|Lane|Pearl",
        "",
        "Clover Parish|Amber Vale|Birch Hamlet|Iron Creek|Bright Farm|Lower Meadow|Fox Crossing|Juniper County|Spring Hill|Silver Village",
        "Redford|Westhaven|Northwell|Bellwick|Graybank|Birchport|Springmere|Foxbridge|Mapleton|Elmford",
        "Birch Avenue|Meadow Road|Cedar Close|North Wharf|Spruce Lane|Harbor Way|Orchard Walk|Pine Crescent|Willow Road|South Park Drive",
        "",
        "Slovenia|Japan|Portugal|Estonia|Chile|Austria|Mexico|Belgium|Greece|Latvia",
        "loading bay|west wing|second floor|office 17|south stairwell|packing room|main reception|service tunnel|studio C|ticket hall",
        "Records Office Four|West District Bureau|Travel Document Desk|Civil Registry Unit Nine|Northern Records Branch|Regional Issuing Office|Identity Services Desk|Document Office Six|City Registry West|Passport Division East",
        "Silver Harbor LLC|Juniper Works Ltd|Bright Field Co|Amber Vale Trust|Green Arch Inc|Meridian Quill Ltd|Foxmill Group|Fenn Orchard LLC|Clover Bridge Ltd|North Pine Co",
        "healthcare|mining|construction|tourism|insurance|manufacturing|biotechnology|education services|printing|renewable energy",
        "editor|accountant|chemist|caretaker|coordinator|translator|mechanic|designer|librarian|survey assistant",
        "",
    ),
}
NEGATIVES = {
    "ru": ("Записей нет.", "Дата договора: 17 мая. Номер заявки не присвоен.",
           "Сумма счёта: 48 000 ₽. Образец для сверки.",
           "Маршрут к узлу 192.0.2.1 изменён.", "Автоматическая отметка. Поля пропущены."),
    "en": ("No entries.", "Contract date: May 17. Ticket number pending.",
           "Invoice total: $48,000. Verification copy.",
           "Updated route to node 192.0.2.1.", "Automatic entry. Fields omitted."),
}


def train_rows(seed):
    rng = random.Random(seed)
    counts = Counter()
    for index in range(DEFAULT_SIZES["train"]):
        lang = "en" if index % 5 == 4 else "ru"
        ordinal = counts[lang]
        counts[lang] += 1
        frames = FRAMES[lang][:2] + ADDED_FRAMES[lang]
        family = ordinal % len(frames)
        prefix, pattern, separator = frames[family]
        doc_id = f"train-{index:06d}"
        text = prefix.format(id=doc_id)
        entities = []
        if ordinal % 10 == 0:
            text += rng.choice(NEGATIVES[lang])
        else:
            for field in rng.sample(range(len(LABELS)), rng.randint(1, 5)):
                pool = ADDED_VALUES[lang][field]
                value = rng.choice(POOLS[lang][field][:2] + tuple(pool.split("|"))) if pool else value_for(lang, field, 0, rng)
                key = FIELDS[lang][field]
                if ordinal % 7 == 0:
                    key = key.replace("о", "0").replace("e", "3")
                before, after = pattern.format(key=key, value="\0").split("\0")
                start = len(text) + len(before)
                text += before + value + after + separator
                entities.append({"start": start, "end": start + len(value), "type": LABELS[field], "value": value})
        yield {"id": doc_id, "text": text, "entities": entities, "split": "train",
               "language": lang, "family_id": f"c1-{lang}-{family}", "source": "synthetic",
               "generator_version": VERSION, "seed": seed}


def build(out, seed):
    write_corpus(out, seed)
    manifest_path = out / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    reserved = defaultdict(set)
    for split in ("dev", "test"):
        with (out / f"{split}.jsonl").open() as stream:
            for row in map(json.loads, stream):
                for span in row["entities"]:
                    reserved[row["language"], span["type"]].add(span["value"].casefold())
    counts, negatives = Counter(), Counter()
    families, values = defaultdict(set), defaultdict(set)
    support = defaultdict(Counter)
    digest = hashlib.sha256()
    seen = set()
    with (out / "train.jsonl").open("wb") as stream:
        for row in train_rows(seed):
            lang = row["language"]
            counts[lang] += 1
            negatives[lang] += not row["entities"]
            families[lang].add(row["family_id"])
            assert row["text"] not in seen
            seen.add(row["text"])
            previous_end = 0
            for span in row["entities"]:
                label, value = span["type"], span["value"]
                start, end = span["start"], span["end"]
                assert previous_end <= start < end <= len(row["text"])
                assert row["text"][start:end] == value
                assert value.casefold() not in reserved[lang, label], (lang, label, value)
                previous_end = end
                values[lang, label].add(value)
                support[lang][label] += 1
            line = (json.dumps(row, ensure_ascii=False) + "\n").encode()
            stream.write(line)
            digest.update(line)
    manifest["version"] = VERSION
    manifest["splits"]["train"] = {
        "documents": counts, "without_entities": negatives,
        "families": {lang: len(families[lang]) for lang in FIELDS},
        "sha256": digest.hexdigest(), "label_support": support,
        "distinct_values": {lang: {label: len(values[lang, label]) for label in LABELS} for lang in FIELDS},
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    build(args.out, args.seed)
