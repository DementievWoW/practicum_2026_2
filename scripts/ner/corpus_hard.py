"""Training-only augmentation. Read no challenge examples."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import shutil

from corpus import LABELS

VERSION = "c1-hard-v3"
FOIL = {
    "ru": ("Имя: в образце опущено; ", "Город: название колонки, значение ниже не заполнено; ",
           "Зарплата: не приводится в копии; ", "Организация: служебный заголовок; ",
           "Дата рождения: строка перенесена без значения; ", "Страна: поле отключено; ",
           "Техкарточка: MAC 02-11-22-33-44-55; адрес узла 192.0.2.14; "),
    "en": ("Given name: blank in the sample; ", "City: column header, field left blank; ",
           "Salary: omitted from the copy; ", "Organization: internal heading; ",
           "Date of birth: moved without its value; ", "Country: field disabled; ",
           "System note: MAC 02-11-22-33-44-55; address 192.0.2.14; "),
}
# Independently authored context cues; no literal challenge templates or pools.
CONTEXTS = {
    "ru": (
        "С ней связались под фамилией {}.", "Представился как {}.",
        "При обращении использует отчество {}.", "Днём его рождения называют {}.",
        "В свидетельстве местом появления на свет указан населённый пункт {}.",
        "Адрес для пересылки начинается с города {}.", "В маршрутном листе просят проехать по улице {}.",
        "Почту принимают в помещении по адресу {}.", "У заявителя гражданство страны {}.",
        "Ищите представителя {}.", "Документ удостоверяющий личность оформлял {}.",
        "Исполнителем по соглашению выступает {}.", "Основное направление деятельности — {}.",
        "Его приняли в штат на должность {}.", "Оклад по трудовому договору составляет {}.",
    ),
    "en": (
        "They filed the case under the surname {}.", "She introduced herself as {}.",
        "For formal notices she uses the middle name {}.", "Her birthday is recorded as {}.",
        "Her certificate lists {} as the place where she was born.",
        "The mailing address starts with the city of {}.", "The route continues along the street named {}.",
        "Correspondence can be delivered to the dwelling at {}.", "He holds nationality of {}.",
        "The contact person can be found {}.", "The identity document was issued by {}.",
        "The contracting organization is {}.", "The business operates in the {} sector.",
        "He was hired into the role of {}.", "The employment agreement lists pay at {}.",
    ),
}
GLYPHS = dict(zip("аеорсхАЕОРСХoOlI1", "aeopcxAEOPCX0O1lI", strict=True))


def augment(row):
    language = row["language"]
    number = int(row["id"].rsplit("-", 1)[-1])
    rng = random.Random(row["seed"] * 100_003 + number)
    entities = row["entities"]
    text = row["text"]
    mode = "unchanged"
    if not entities:
        mode = "hard_negative"
        text = f"[{row['id']}] " + rng.choice(FOIL[language])
    else:
        draw = rng.random()
        if draw < 0.18:
            mode = "false_anchor"
            prefix = rng.choice(FOIL[language])
            text = prefix + text
            entities = [e | {"start": e["start"] + len(prefix), "end": e["end"] + len(prefix)} for e in entities]
        elif draw < 0.36:
            mode = "ocr"
            chars = list(text)
            updated = []
            for span in entities:
                start, end = span["start"], span["end"]
                eligible = [i for i in range(start, end) if chars[i] in GLYPHS]
                if eligible:
                    pos = rng.choice(eligible)
                    chars[pos] = GLYPHS[chars[pos]]
                else:
                    chars[rng.randrange(start, end)] = "?"
                updated.append(span | {"value": "".join(chars[start:end])})
            text, entities = "".join(chars), updated
        elif draw < 0.54:
            mode = "free_context"
            text = f"[{row['id']}] "
            updated = []
            for span in entities:
                template = CONTEXTS[language][LABELS.index(span["type"])]
                before, after = template.split("{}")
                start = len(text) + len(before)
                value = span["value"]
                text += before + value + after + " "
                updated.append(span | {"start": start, "end": start + len(value)})
            entities = updated
    return row | {"text": text, "entities": entities, "augmentation": mode, "generator_version": VERSION}


def add_address_context(row):
    if row["language"] != "ru":
        return row
    ordinal = int(row["id"].rsplit("-", 1)[-1])
    if not row["entities"]:
        if (ordinal // 5) % 3 == 0:
            phrase = ("Договорились добиваться мира. Это обсуждение без адресов.",
                      "Подборка картин о культуре мира. Адрес выставки не указан.",
                      "Обсудили, почему без мира трудно строить планы.")[ordinal % 3]
            return row | {"text": f"[{row['id']}] {phrase}", "address_context": "negative"}
        return row
    if (ordinal // 5) % 3:
        return row
    target = next((e for e in row["entities"] if e["type"] == "УЛИЦА"), None)
    if target is None:
        return row
    prefix = "ул. " if ordinal % 2 else "улица "
    start = target["start"]
    text = row["text"][:start] + prefix + row["text"][start:]
    entities = []
    for entity in row["entities"]:
        if entity is target:
            entities.append(entity | {"end": entity["end"] + len(prefix), "value": prefix + entity["value"]})
        elif entity["start"] > start:
            entities.append(entity | {"start": entity["start"] + len(prefix), "end": entity["end"] + len(prefix)})
        else:
            entities.append(entity)
    return row | {"text": text, "entities": entities, "address_context": "positive"}


def build(base, out, *, address_context=False):
    out.mkdir(parents=True, exist_ok=False)
    metadata = json.loads((base / "manifest.json").read_text())
    for split in ("dev", "test"):
        shutil.copyfile(base / f"{split}.jsonl", out / f"{split}.jsonl")
    modes = defaultdict(Counter)
    address_counts = Counter()
    digest = hashlib.sha256()
    with (base / "train.jsonl").open(encoding="utf-8") as source, (out / "train.jsonl").open("wb") as dest:
        for old in map(json.loads, source):
            row = augment(old)
            if address_context:
                row = add_address_context(row)
                address_counts[row.get("address_context", "unchanged")] += 1
                for entity in row["entities"]:
                    assert row["text"][entity["start"]:entity["end"]] == entity["value"]
            modes[row["language"]][row["augmentation"]] += 1
            line = (json.dumps(row, ensure_ascii=False) + "\n").encode()
            dest.write(line)
            digest.update(line)
    metadata["version"] = "c1-hard-address-v4" if address_context else VERSION
    if address_context:
        metadata["splits"]["train"]["address_context"] = address_counts
    metadata["splits"]["train"].pop("distinct_values", None)
    metadata["splits"]["train"]["sha256"] = digest.hexdigest()
    metadata["splits"]["train"]["augmentation"] = modes
    (out / "manifest.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--address-context", action="store_true")
    args = parser.parse_args()
    build(args.base, args.out, address_context=args.address_context)
