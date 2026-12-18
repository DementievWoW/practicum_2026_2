#!/usr/bin/env python3
"""Generate deterministic, fictional targeted NER examples."""

import json
import random
import re
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "experiments/ner/ml_scraber/roadmap/targeted-b.jsonl"
SCHEMA = ROOT / "experiments/ner/dual-v3/schema.json"
COUNT = 2500

# Each entry is one fixed context template, not a bucket of variants.
TEMPLATES = [
    ("name_ru_form", "Карточка участника: имя {name:ИМЯ}; название проекта {homonym}.") ,
    ("name_en_form", "Participant given name: {name:ИМЯ}; project label: {homonym}.") ,
    ("name_mixed_form", "Given name сотрудника: {name:ИМЯ}; имя тестового стенда: {homonym}.") ,
    ("name_ru_competing", "Рассказчик {name:ИМЯ} передал эстафету человеку по имени {other:ИМЯ}; проект называется {homonym}.") ,
    ("name_en_competing", "The reviewer {name:ИМЯ} thanked the author {other:ИМЯ}; the build is named {homonym}.") ,
    ("name_mixed_competing", "Ведущий: {name:ИМЯ}; backup person: {other:ИМЯ}; backup job: {homonym}.") ,
    ("name_ru_homonym", "Участницу зовут {name:ИМЯ}, а слово «{name}» в заголовке обозначает название вымышленного изделия.") ,
    ("name_en_homonym", "A person called {name:ИМЯ} reviewed the fictional product also called {name}.") ,
    ("name_negative_ru", "Имя вымышленного изделия: {homonym}; имя параметра: {parameter}. Это не люди.") ,
    ("name_negative_en", "Fictional product name: {homonym}; parameter name: {parameter}. Neither is a person.") ,
    ("license_ru_fields", "Водительское удостоверение: серия {series:ВУ_СЕРИЯ}, номер {number:ВУ_НОМЕР}; номер заказа {order}.") ,
    ("license_en_fields", "Driver licence series {series:ВУ_СЕРИЯ}; licence number {number:ВУ_НОМЕР}; order number {order}.") ,
    ("license_mixed_fields", "ВУ series={series:ВУ_СЕРИЯ}; driving licence number={number:ВУ_НОМЕР}; ticket={order}.") ,
    ("license_ru_reversed", "Номер водительского удостоверения {number:ВУ_НОМЕР}; его серия {series:ВУ_СЕРИЯ}. Код детали {order}.") ,
    ("license_en_reversed", "Driving licence number {number:ВУ_НОМЕР} belongs to series {series:ВУ_СЕРИЯ}; part code {order}.") ,
    ("license_ru_passport", "У водительского удостоверения серия {series:ВУ_СЕРИЯ}, номер {number:ВУ_НОМЕР}; у паспорта серия {passport_series:ПАСПОРТ_СЕРИЯ}, номер {passport_number:ПАСПОРТ_НОМЕР}.") ,
    ("license_en_passport", "Driver licence: series {series:ВУ_СЕРИЯ}, number {number:ВУ_НОМЕР}. Internal passport: series {passport_series:ПАСПОРТ_СЕРИЯ}, number {passport_number:ПАСПОРТ_НОМЕР}.") ,
    ("license_mixed_passport", "Паспорт РФ: серия {passport_series:ПАСПОРТ_СЕРИЯ}, № {passport_number:ПАСПОРТ_НОМЕР}; driver licence: series {series:ВУ_СЕРИЯ}, no. {number:ВУ_НОМЕР}.") ,
    ("license_only_number", "Водительское удостоверение, номер: {number:ВУ_НОМЕР}; номер макета: {order}.") ,
    ("license_only_series", "Серия водительского удостоверения: {series:ВУ_СЕРИЯ}; серия образца ткани: {fabric}.") ,
    ("license_negative_ru", "Серия товара {fabric}; номер заявки {order}. Это реквизиты макета, не документы.") ,
    ("license_negative_en", "Product series {fabric}; order number {order}. Neither is an identity document.") ,
    ("geo_ru_pair", "Координаты условной точки в океане: {geo:ГЕОЛОКАЦИЯ}; размер холста {dimensions} пикселей.") ,
    ("geo_en_pair", "Fictional ocean waypoint coordinates: {geo:ГЕОЛОКАЦИЯ}; canvas size {dimensions} pixels.") ,
    ("geo_mixed_pair", "GPS точки макета: {geo:ГЕОЛОКАЦИЯ}; screen resolution: {dimensions} pixels.") ,
    ("geo_ru_contrast", "Значения графика {chart} не являются координатами; координаты буя: {geo:ГЕОЛОКАЦИЯ}.") ,
    ("geo_en_contrast", "Chart values {chart} are not coordinates; buoy coordinates are {geo:ГЕОЛОКАЦИЯ}.") ,
    ("geo_mixed_contrast", "Температуры датчиков: {chart}; location coordinates: {geo:ГЕОЛОКАЦИЯ}.") ,
    ("geo_negative_ru", "Пара значений графика: {chart}; ширина и высота: {dimensions} пикселей. Геоданных нет.") ,
    ("geo_negative_en", "Chart values: {chart}; image width and height: {dimensions} pixels. No location is given.") ,
    ("job_ru_roster", "В штатном расписании сотруднику назначена должность {job:ДОЛЖНОСТЬ}; название инициативы {homonym}.") ,
    ("job_en_roster", "The employee holds the position of {job:ДОЛЖНОСТЬ}; the initiative is called {homonym}.") ,
    ("job_mixed_roster", "Employee position в команде: {job:ДОЛЖНОСТЬ}; project title: {homonym}.") ,
    ("job_ru_sentence", "В вымышленной организации {name:ИМЯ} работает как {job:ДОЛЖНОСТЬ}, а не как название проекта {homonym}.") ,
    ("job_en_sentence", "In the fictional organization, {name:ИМЯ} is employed as {job:ДОЛЖНОСТЬ}; {homonym} is a project.") ,
    ("job_mixed_sentence", "Для сотрудника {name:ИМЯ} указана роль в штате: {job:ДОЛЖНОСТЬ}; task label: {parameter}.") ,
    ("job_ru_contrast", "Должность в штате: {job:ДОЛЖНОСТЬ}. Действие в задаче: {action}; это не должность.") ,
    ("job_en_contrast", "Staff position: {job:ДОЛЖНОСТЬ}. Task action: {action}; the action is not a job title.") ,
    ("job_negative_ru", "Задача: {action}; название функции интерфейса: {parameter}. Сотрудник и его должность не указаны.") ,
    ("job_negative_en", "Task: {action}; interface function: {parameter}. No employee or position is specified.") ,
]

NAMES = ["Ася", "Лада", "Мира", "Вера", "Майя", "Роза", "Лев", "Марк", "Сава", "Яна", "Alex", "Robin", "Jordan", "Sasha", "Morgan", "Avery", "Taylor", "Casey", "Riley", "Noel"]
HOMONYMS = ["Мира", "Вера", "Лада", "Роза", "Лев", "Майя", "Robin", "Jordan", "Alex", "Morgan", "Sasha", "Avery"]
JOBS = [
    "куратор доступности звуковых маршрутов", "смотритель цифровых коллекций запахов",
    "координатор восстановления контурных архивов", "редактор тактильных сценариев выставки",
    "специалист по сверке музейных текстур", "проектировщик маршрутов звуковой навигации",
    "методист по адаптации тактильных экспонатов", "оператор инвентаризации виртуальных декораций",
    "наставник по разметке звуковых ландшафтов", "инспектор согласованности сценических сигналов",
    "архивист моделей несуществующих механизмов", "планировщик смен лаборантов текстур",
    "auditory wayfinding accessibility curator", "fictional scent collection archivist",
    "tactile exhibition narrative editor", "virtual scenery inventory coordinator",
    "museum texture reconciliation specialist", "acoustic landscape annotation mentor",
    "stage signal consistency inspector", "adaptive exhibit materials planner",
    "контролёр качества воображаемых текстур", "специалист по локализации tactile exhibits",
    "координатор accessibility для звуковых экспозиций", "редактор сценариев interactive museum",
]
PARAMETERS = ["render_mode", "слой_альфа", "grid_step", "контур", "panel_state", "режим_печати"]
ACTIONS = ["сверить фактуру", "проверить звуковой маршрут", "sort the textures", "review the exhibit", "обновить макет", "measure the contour"]
MARKER = re.compile(r"\{([a-z_]+)(?::([^{}]+))?\}")


def build(seed):
    rng = random.Random(seed)
    schema = json.loads(SCHEMA.read_text(encoding="utf-8"))
    records = []
    for i in range(COUNT):
        family, template = TEMPLATES[i % len(TEMPLATES)]
        name, other = rng.sample(NAMES, 2)
        values = {
            "name": name, "other": other, "homonym": rng.choice(HOMONYMS),
            "job": rng.choice(JOBS), "parameter": rng.choice(PARAMETERS),
            "action": rng.choice(ACTIONS),
            "series": f"{rng.randrange(10, 100)} {rng.choice(['АА', 'ВВ', 'ММ', 'ТТ'])}",
            "number": f"{rng.randrange(100000, 1000000):06d}",
            "passport_series": f"{rng.randrange(10, 100)} {rng.randrange(10, 100)}",
            "passport_number": f"{rng.randrange(100000, 1000000):06d}",
            "order": f"{rng.randrange(100000, 1000000):06d}",
            "fabric": f"{rng.randrange(10, 100)} {rng.choice(['АА', 'ВВ', 'ММ', 'ТТ'])}",
            # Southern Pacific sample points, used as fictional buoy positions.
            "geo": f"-{rng.randrange(40, 50)}.{rng.randrange(100000, 1000000):06d}, -{rng.randrange(120, 130)}.{rng.randrange(100000, 1000000):06d}",
            "chart": f"{rng.randrange(10, 90)}.{rng.randrange(100, 1000)}, {rng.randrange(10, 90)}.{rng.randrange(100, 1000)}",
            "dimensions": f"{rng.randrange(300, 900)} x {rng.randrange(300, 900)}",
        }
        parts = []
        entities = []
        cursor = 0
        length = 0
        for match in MARKER.finditer(template):
            literal = template[cursor:match.start()]
            value = values[match.group(1)]
            parts.append(literal)
            length += len(literal)
            parts.append(value)
            if match.group(2):
                entity_type = match.group(2)
                assert entity_type in schema
                entities.append({"start": length, "end": length + len(value), "type": entity_type})
            length += len(value)
            cursor = match.end()
        parts.append(template[cursor:])
        text = "".join(parts)
        records.append({"id": f"target-b-{i + 1:04d}", "text": text,
                        "family_id": f"target-b-{family}", "entities": entities})
    return records


def main():
    assert len({family for family, _ in TEMPLATES}) == len(TEMPLATES) >= 25
    records = build(620261217)
    assert records == build(620261217)
    assert len(records) == COUNT
    assert len({r["id"] for r in records}) == COUNT
    counts = Counter()
    families = Counter()
    empty = 0
    for record in records:
        assert set(record) == {"id", "text", "family_id", "entities"}
        families[record["family_id"]] += 1
        empty += not record["entities"]
        previous_end = 0
        for entity in record["entities"]:
            assert set(entity) == {"start", "end", "type"}
            start, end = entity["start"], entity["end"]
            assert isinstance(start, int) and isinstance(end, int)
            assert previous_end <= start < end <= len(record["text"])
            assert record["text"][start:end].strip() == record["text"][start:end]
            assert record["text"][start:end]
            previous_end = end
            counts[entity["type"]] += 1
    assert all(counts[t] for t in ("ИМЯ", "ВУ_СЕРИЯ", "ВУ_НОМЕР", "ГЕОЛОКАЦИЯ", "ДОЛЖНОСТЬ"))
    payload = "".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n" for r in records)
    OUTPUT.write_text(payload, encoding="utf-8")
    # Check serialization and the exact on-disk bytes, including Unicode offsets.
    assert OUTPUT.read_bytes() == payload.encode("utf-8")
    assert [json.loads(line) for line in payload.splitlines()] == records
    print(json.dumps({"records": len(records), "families": len(families),
                      "family_min": min(families.values()), "family_max": max(families.values()),
                      "empty_records": empty, "entities": dict(sorted(counts.items())),
                      "deterministic": True, "validated": True}, ensure_ascii=False))


if __name__ == "__main__":
    main()
