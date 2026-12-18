"""Generate a deterministic, entirely fictional general-purpose NER set."""

import collections
import json
import sys
from pathlib import Path

OUTPUT = "experiments/ner/ml_scraber/roadmap/general-b.jsonl"

# Each context is a distinct form or record, rather than a targeted entity prompt.
CONTEXTS = [
    ("RU", "Складской акт", "Партия", "единиц"),
    ("RU", "Карточка читателя", "Раздел", "книг"),
    ("RU", "Ведомость мастерской", "Инструмент", "комплектов"),
    ("RU", "Заявка на пропуск", "Маршрут", "этапов"),
    ("RU", "Протокол выставки", "Экспонат", "витрин"),
    ("RU", "Лист доставки", "Упаковка", "коробок"),
    ("RU", "Реестр аренды", "Оборудование", "дней"),
    ("RU", "Карта экскурсии", "Остановка", "минут"),
    ("RU", "Журнал ремонта", "Деталь", "штук"),
    ("RU", "Анкета участника", "Секция", "мест"),
    ("EN", "Museum accession sheet", "Object", "cases"),
    ("EN", "Workshop booking form", "Bench", "hours"),
    ("EN", "Garden inventory", "Seed tray", "packs"),
    ("EN", "Volunteer roster", "Shift", "slots"),
    ("EN", "Equipment return receipt", "Cable", "pieces"),
    ("EN", "Archive request slip", "Folder", "pages"),
    ("EN", "Studio hire record", "Room", "sessions"),
    ("EN", "Parcel intake manifest", "Container", "boxes"),
    ("EN", "Course attendance form", "Module", "lessons"),
    ("EN", "Exhibition loan register", "Frame", "items"),
    ("Mixed", "Заявка / service ticket", "Материал / material", "units"),
    ("Mixed", "Инвентаризация / stocktake", "Полка / shelf", "мест"),
    ("Mixed", "Акт / handover record", "Прибор / device", "items"),
    ("Mixed", "Маршрут / travel sheet", "Остановка / stop", "минут"),
    ("Mixed", "Каталог / catalog card", "Образец / specimen", "boxes"),
    ("Mixed", "Программа / event schedule", "Сессия / session", "часов"),
    ("Mixed", "Журнал / maintenance log", "Узел / assembly", "parts"),
    ("Mixed", "Реестр / dispatch ledger", "Тара / container", "мест"),
    ("Mixed", "Ведомость / studio checklist", "Реквизит / prop", "units"),
    ("Mixed", "Карточка / library form", "Том / volume", "страниц"),
]

# Values deliberately use fictional names, documentation networks, and invalid domains.
FIELDS = [
    ("Имя / Given name", "ИМЯ", ["Зорелла", "Веларин", "Lumivo", "Norevia"]),
    ("Фамилия / Surname", "ФАМИЛИЯ", ["Квельникова", "Зоревский", "Vellorin", "Quenwick"]),
    ("Отчество / Patronymic", "ОТЧЕСТВО", ["Велировна", "Зорельевич"]),
    ("Дата рождения / Date of birth", "ДАТА_РОЖДЕНИЯ", ["31.02.1900", "1900-02-31"]),
    ("Город / City", "ГОРОД", ["Вымышленноград", "Lumenwick"]),
    ("Улица / Street", "УЛИЦА", ["улица Туманных Фонарей", "Imaginary Lantern Lane"]),
    ("Дом / Address unit", "ДОМ_КВАРТИРА", ["дом 0, кв. 0", "0 Lantern Lane, unit 0"]),
    ("Организация / Organisation", "ОРГАНИЗАЦИЯ", ["ООО «Вымышленный Маяк»", "Fictional Lantern Cooperative"]),
    ("Должность / Role", "ДОЛЖНОСТЬ", ["хранитель макетов", "model archive custodian"]),
    ("Контакт / Email", "EMAIL", ["fixture@sample.invalid", "no-reply@demo.invalid"]),
    ("Адрес узла / Host IP", "IP", ["192.0.2.17", "198.51.100.42", "203.0.113.8"]),
    ("Страница / URL", "URL", ["https://catalog.invalid/item", "https://forms.invalid/demo"]),
    ("Логин / Login", "ЛОГИН", ["FICTIONAL-LOGIN-NOT-VALID", "DISABLED-DEMO-USER"]),
    ("Банк / Bank", "БАНК", ["Вымышленный Банк Макетов", "Fictional Prototype Bank"]),
    ("Страна / Country", "СТРАНА", ["Вымышленная Республика Фонарей", "Imaginary Lantern Republic"]),
    ("Место / Location", "МЕСТОПОЛОЖЕНИЕ", ["павильон выдуманного маяка", "imaginary northern pavilion"]),
    ("Отрасль / Sector", "ОТРАСЛЬ", ["изготовление макетов", "fictional model making"]),
    ("Оклад / Salary", "ЗАРПЛАТА", ["0 условных единиц", "0 fictional credits"]),
]

# Extended labels are included only in records explicitly marked as fiction.
EXTENDED = [
    ("Возраст / Age", "ВОЗРАСТ", ["137 лет", "137 years"]),
    ("Здоровье персонажа / Character health", "ЗДОРОВЬЕ", ["синдром бумажных крыльев", "paper-wing syndrome"]),
    ("Фантастическая раса / Fictional race", "РАСОВАЯ_ПРИНАДЛЕЖНОСТЬ", ["звёздный народ", "starlight folk"]),
    ("Вымышленный этнос / Fictional ethnicity", "ЭТНИЧЕСКАЯ_ПРИНАДЛЕЖНОСТЬ", ["жители Лунного Архипелага", "Moon Archipelago people"]),
    ("Взгляды персонажа / Character politics", "ПОЛИТИЧЕСКИЕ_ВЗГЛЯДЫ", ["партия бумажных маяков", "paper lighthouse party"]),
    ("Вера персонажа / Character religion", "РЕЛИГИОЗНЫЕ_УБЕЖДЕНИЯ", ["культ картонной луны", "cardboard moon faith"]),
    ("Философия персонажа / Character philosophy", "ФИЛОСОФСКИЕ_УБЕЖДЕНИЯ", ["учение о танцующих камнях", "dancing stones philosophy"]),
    ("Биометрия персонажа / Character biometrics", "БИОМЕТРИЧЕСКИЙ_ОБРАЗЕЦ", ["НЕСУЩЕСТВУЮЩИЙ ОТПЕЧАТОК", "NONEXISTENT FINGERPRINT"]),
    ("Клиент персонаж / Character client", "ID_КЛИЕНТА", ["FICTIONAL-CLIENT-NO-ID", "NOT-A-REAL-CLIENT"]),
]

NEGATIVES = [
    "Код детали: IP-42; это номер изделия, не адрес сети.",
    "Label: EMAIL is a column heading, not a contact address.",
    "Город в названии книги: «Город и ветер»; это название книги.",
    "The word Bank refers to the river bank, not an institution.",
    "Количество 12; дата печати формы 01.01.2000, не дата рождения.",
    "URL: отсутствует; marker NONE is an inventory status.",
    "ИМЯ поля: пусто; образец не содержит имя человека.",
    "Model PAN-001 is a pan model, not a payment card.",
    "Статус: пароль не установлен; секреты не выдавались.",
    "City is the title of a chapter; shelf number 203 is a count.",
]


def make_document(index):
    language, title, item, unit = CONTEXTS[index % len(CONTEXTS)]
    negative_only = index % 10 == 0
    lines = ["FICTIONAL DATA / ВЫМЫШЛЕННЫЕ ДАННЫЕ", f"{title} | #{index:04d}",
             f"{item} | quantity / количество | unit / ед.",
             f"макет-{index % 37:02d} | {index % 19 + 1} | {unit}"]
    entities = []
    text = "\n".join(lines) + "\n"

    def field(label, kind, value):
        nonlocal text
        # Insert a placeholder, then replace it while recording Unicode positions.
        marker = "\uFFF0ENTITY\uFFF1"
        prefix = f"{label}: "
        line = prefix + marker + "\n"
        start = len(text) + line.index(marker)
        text += line.replace(marker, value, 1)
        entities.append({"start": start, "end": start + len(value), "type": kind})
        assert text[start:start + len(value)] == value

    if not negative_only:
        # Co-prime strides rotate pairings independently of the 30 contexts.
        for offset in (0, 7, 11):
            label, kind, values = FIELDS[(index * 5 + offset) % len(FIELDS)]
            field(label, kind, values[(index // 3 + offset) % len(values)])
        if index % 4 == 1:
            label, kind, values = EXTENDED[(index // 4) % len(EXTENDED)]
            field(label, kind, values[(index // 36) % len(values)])
    text += NEGATIVES[(index // 10 + index) % len(NEGATIVES)]
    return {"id": f"gen-b-{index:04d}", "text": text,
            "family_id": f"gen-b-family-{index % len(CONTEXTS):02d}", "entities": entities}, language


def main():
    documents = [make_document(i) for i in range(2500)]
    records = [record for record, _ in documents]
    assert len({r["id"] for r in records}) == 2500
    assert len({r["family_id"] for r in records}) == len(CONTEXTS)
    assert len({r["text"] for r in records}) == 2500
    for record in records:
        previous = 0
        for entity in record["entities"]:
            assert previous <= entity["start"] < entity["end"] <= len(record["text"])
            previous = entity["end"]
    payload = "".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n" for r in records)
    saved = [json.loads(line) for line in payload.splitlines()]
    assert saved == records
    types = collections.Counter(e["type"] for r in saved for e in r["entities"])
    languages = collections.Counter(lang for _, lang in documents)
    print(json.dumps({"documents": len(saved), "contexts": len(CONTEXTS),
                      "languages": dict(sorted(languages.items())),
                      "empty": sum(not r["entities"] for r in saved),
                      "entities": sum(types.values()), "types": dict(sorted(types.items()))},
                     ensure_ascii=False, sort_keys=True), file=sys.stderr)
    dest = Path(__file__).resolve().parents[2] / OUTPUT
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("x", encoding="utf-8") as stream:
        stream.write(payload)


if __name__ == "__main__":
    main()
