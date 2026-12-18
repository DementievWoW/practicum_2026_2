#!/usr/bin/env python3
"""Generate fictional employment NER examples without external dependencies."""

import json
import random
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "experiments/ner/ml_scraber/c200/work.jsonl"
SCHEMA = ROOT / "experiments/ner/dual-v3/schema.json"
RNG = random.Random(200_2026)
COUNT = 34_000

# Each placeholder is either a labeled value or an explicitly unlabeled context.
VALUES = {
    "org_ru": ("ОРГАНИЗАЦИЯ", [f'ООО «{a} {b}»' for a in ("Зорелла", "Велуния", "Норивель", "Таверика", "Элвория", "Миреллан", "Фарелис", "Лунарика") for b in ("Лаб", "Проект", "Мастерская", "Системы", "Артель", "Ресурс")]),
    "org_en": ("ОРГАНИЗАЦИЯ", [f"{a} {b}" for a in ("Zorevia", "Velunara", "Norivelle", "Tavirova", "Elvorina", "Miravelle", "Farelune", "Lunavira") for b in ("Works", "Labs", "Collective", "Systems", "Studio", "Cooperative")]),
    "bank_ru": ("БАНК", [f'банк «{x}»' for x in ("Зореллия", "Велунар", "Норивея", "Тавирон", "Элварис", "Мирелуна", "Фарелия", "Луновель", "Искрель", "Радовия", "Зевирон", "Корелия")]),
    "bank_en": ("БАНК", [f"{x} Bank" for x in ("Zorellia", "Velunar", "Noriveya", "Taviron", "Elvaris", "Mireluna", "Farelia", "Lunovell", "Iskrel", "Radovia", "Zeviron", "Corelia")]),
    "job_ru": ("ДОЛЖНОСТЬ", ["аналитик смены", "ведущий архивист", "редактор каталога", "инженер по качеству", "мастер участка", "специалист по закупкам", "координатор поставок", "дизайнер упаковки", "оператор линии", "наставник стажёров", "руководитель группы", "тестировщик оборудования", "менеджер склада", "художник по свету", "инспектор качества", "консультант проекта", "пекарь", "водитель погрузчика", "главный технолог", "ассистент редактора"]),
    "job_en": ("ДОЛЖНОСТЬ", ["shift analyst", "lead archivist", "catalog editor", "quality engineer", "floor supervisor", "purchasing specialist", "supply coordinator", "packaging designer", "line operator", "trainee mentor", "team lead", "equipment tester", "warehouse manager", "lighting artist", "quality inspector", "project consultant", "baker", "forklift driver", "chief technologist", "editorial assistant"]),
    "industry_ru": ("ОТРАСЛЬ", ["пищевая промышленность", "разработка программного обеспечения", "издательское дело", "производство упаковки", "возобновляемая энергетика", "складская логистика", "обработка древесины", "приборостроение", "текстильное производство", "переработка материалов", "сельское хозяйство", "производство мебели"]),
    "industry_en": ("ОТРАСЛЬ", ["food manufacturing", "software development", "publishing", "packaging production", "renewable energy", "warehouse logistics", "wood processing", "instrument manufacturing", "textile manufacturing", "materials recycling", "agriculture", "furniture manufacturing"]),
    "salary_ru": ("ЗАРПЛАТА", [f"{n} {unit}" for n in ("48 000", "62 000", "75 000", "89 000", "105 000", "126 000", "143 000", "168 000", "192 000", "215 000", "238 000", "267 000") for unit in ("руб. в месяц", "рублей в месяц", "руб./мес.")]),
    "salary_en": ("ЗАРПЛАТА", [f"{n} {unit}" for n in ("2,400", "2,800", "3,200", "3,600", "4,100", "4,500", "4,900", "5,300", "5,700", "6,100", "6,500", "6,900") for unit in ("credits per month", "credits monthly", "credits a month")]),
    "price_ru": (None, [f"{n} {item}" for n in ("180", "240", "360", "480", "720", "950", "1 200", "1 500", "2 100", "2 800", "3 400", "4 600") for item in ("рублей за коробку", "рублей за билет", "рублей за упаковку", "рублей за комплект")]),
    "price_en": (None, [f"{n} credits per {item}" for n in ("12", "18", "24", "36", "48", "65", "80", "95", "110", "140", "175", "220") for item in ("box", "ticket", "pack", "kit")]),
    "thing_ru": (None, ["макет", "образец", "каталог", "плакат", "станок", "проект", "черновик", "архив", "отчёт", "эскиз", "прибор", "сценарий"]),
    "thing_en": (None, ["model", "sample", "catalog", "poster", "machine", "project", "draft", "archive", "report", "sketch", "device", "script"]),
    "shift_ru": (None, ["утренней", "вечерней", "ночной", "первой", "второй", "дневной"]),
    "shift_en": (None, ["morning", "evening", "night", "first", "second", "day"]),
}

# Families are distinct natural contexts, not identifiers embedded in the text.
TEMPLATES = [
    ("ru", "В {org_ru} принят сотрудник на должность {job_ru}; оклад составляет {salary_ru}."),
    ("ru", "Кадровая карточка: организация {org_ru}; должность {job_ru}; зарплата {salary_ru}."),
    ("ru", "Вакансия {org_ru}: {job_ru}, оплата {salary_ru}, график обсуждается."),
    ("ru", "После обучения сотрудник работает как {job_ru} в {org_ru}; получает {salary_ru}."),
    ("ru", "Работодатель {org_ru} относится к отрасли {industry_ru}; позиция сотрудника: {job_ru}."),
    ("ru", "В справке указано: {job_ru}, место работы {org_ru}, месячная выплата {salary_ru}."),
    ("ru", "В {bank_ru} открыта вакансия: {job_ru}; вознаграждение {salary_ru}."),
    ("ru", "Работодатель: {bank_ru}. Сотрудник занимает должность {job_ru}."),
    ("ru", "Для {shift_ru} смены {org_ru} ищет сотрудника на позицию {job_ru}."),
    ("ru", "Сфера деятельности {org_ru}: {industry_ru}. В команде работает {job_ru}."),
    ("ru", "Выписка из договора: должность — {job_ru}, заработная плата — {salary_ru}."),
    ("ru", "По ведомости {org_ru} сотруднику начисляют {salary_ru}; его позиция — {job_ru}."),
    ("ru", "Зарплата сотрудника {org_ru} — {salary_ru}, а стоимость товара — {price_ru}."),
    ("ru", "Цена указана как {price_ru}; к оплате труда это не относится. Продавец: {org_ru}."),
    ("ru", "Обсуждали {thing_ru}: слово «мастер» здесь означает качество исполнения, а не должность."),
    ("ru", "В инструкции к предмету {thing_ru} написано: оператор сложения применяется первым."),
    ("ru", "На афише {thing_ru} слово «директор» обозначает название пьесы, а не сотрудника."),
    ("ru", "Скан кадровой формы\nРАБОТОДАТЕЛЬ: {org_ru}\nДОЛЖН.: {job_ru}\nОКЛАД: {salary_ru}"),
    ("ru", "Распознано с бланка: ОРГАНИЗАЦИЯ | {org_ru}\nОТРАСЛЬ | {industry_ru}\nДОЛЖНОСТЬ | {job_ru}"),
    ("ru", "Из протокола: {bank_ru} обслуживает {org_ru}; это разные организации."),
    ("ru", "Рынок: {industry_ru} развивается; {org_ru} нанимает на должность {job_ru}."),
    ("ru", "В прайсе {org_ru}: {thing_ru}, цена {price_ru}; заработная плата не указана."),
    ("ru", "Сотрудник {job_ru} получает {salary_ru}; стоимость набора составляет {price_ru}."),
    ("ru", "В {bank_ru} сотруднику на позиции {job_ru} установлена выплата {salary_ru}."),
    ("en", "Employment record: {org_en} hired a {job_en} at {salary_en}."),
    ("en", "At {org_en}, the employee works as a {job_en}; monthly pay is {salary_en}."),
    ("en", "Vacancy from {org_en}: {job_en}, compensation {salary_en}, flexible schedule."),
    ("en", "Employer: {bank_en}. Position held by the employee: {job_en}."),
    ("en", "The {job_en} at {bank_en} earns {salary_en}; training is provided."),
    ("en", "Industry profile: {org_en} operates in {industry_en} and employs a {job_en}."),
    ("en", "Payroll entry for {org_en}: position {job_en}; salary {salary_en}."),
    ("en", "The {shift_en} shift at {org_en} needs a {job_en}."),
    ("en", "Offer letter: the role is {job_en}, with pay of {salary_en}."),
    ("en", "A {job_en} earns {salary_en}, whereas the kit costs {price_en}."),
    ("en", "Price list from {org_en}: the {thing_en} costs {price_en}; no wage is stated."),
    ("en", "In the {thing_en}, the word operator refers to a mathematical symbol, not a worker."),
    ("en", "The {thing_en} is titled Director; the word is not an employee's job title."),
    ("en", "OCR transcript\nEMPLOYER: {org_en}\nPOSITION: {job_en}\nPAY: {salary_en}"),
    ("en", "Scanned field | INDUSTRY: {industry_en} | COMPANY: {org_en} | ROLE: {job_en}"),
    ("en", "In the contract, {bank_en} serves {org_en} as its banking provider."),
    ("en", "The {thing_en} is a master copy, not a reference to a person's occupation."),
    ("en", "For the {shift_en} shift, {org_en} lists a {job_en} role in {industry_en}."),
    ("mixed", "Employer {org_en}: должность {job_ru}, salary {salary_en}."),
    ("mixed", "Работодатель {org_ru}; position: {job_en}; оклад {salary_ru}."),
    ("mixed", "OCR / кадровая запись\nCOMPANY: {org_en}\nДОЛЖНОСТЬ: {job_ru}\nPAY: {salary_en}"),
    ("mixed", "Банк {bank_en} нанимает на позицию {job_ru}; monthly pay: {salary_en}."),
    ("mixed", "Компания {org_ru} работает в отрасли {industry_ru}; employee role: {job_en}."),
    ("mixed", "Salary сотрудника: {salary_ru}; цена набора: {price_en}."),
    ("mixed", "Price {price_en} относится к товару {thing_ru}, не к зарплате."),
    ("mixed", "В тексте про {thing_ru} слово operator означает символ, а не должность."),
    ("mixed", "Employer {bank_ru}; position {job_en}; зарплата {salary_ru}."),
    ("mixed", "Выписка: {org_en} / industry {industry_en} / должность {job_ru}."),
    ("mixed", "Прайс {org_ru}: {thing_en} стоит {price_ru}; wage не указан."),
    ("mixed", "For the {shift_en} shift компания {org_ru} ищет сотрудника: {job_en}."),
]

TOKEN = re.compile(r"\{([a-z_]+)\}")


def render(template):
    pieces, entities = [], []
    offset = 0
    last = 0
    for match in TOKEN.finditer(template):
        literal = template[last:match.start()]
        pieces.append(literal)
        offset += len(literal)
        entity_type, options = VALUES[match.group(1)]
        value = RNG.choice(options)
        pieces.append(value)
        if entity_type:
            entities.append({"start": offset, "end": offset + len(value), "type": entity_type})
        offset += len(value)
        last = match.end()
    pieces.append(template[last:])
    return "".join(pieces), entities


def main():
    schema = json.loads(SCHEMA.read_text(encoding="utf-8"))
    seen = set()
    records = []
    languages, types, families = Counter(), Counter(), Counter()
    # Cycle families so hard-negative families remain represented despite their
    # smaller combinatorial spaces; retry elsewhere if one is exhausted.
    exhausted = set()
    while len(records) < COUNT:
        family = len(records) % len(TEMPLATES)
        if family in exhausted:
            family = RNG.choice([i for i in range(len(TEMPLATES)) if i not in exhausted])
        language, template = TEMPLATES[family]
        for _ in range(250):
            text, entities = render(template)
            key = " ".join(text.casefold().split())
            if key not in seen:
                break
        else:
            exhausted.add(family)
            if len(exhausted) == len(TEMPLATES):
                raise RuntimeError("Template space exhausted")
            continue
        seen.add(key)
        previous_end = 0
        for entity in entities:
            start, end = entity["start"], entity["end"]
            assert entity["type"] in schema and previous_end <= start < end <= len(text)
            assert text[start:end] and not text[start:end].isspace()
            previous_end = end
            types[entity["type"]] += 1
        records.append({"id": f"work:{len(records)}", "family_id": f"work:{family}", "language": language, "text": text, "entities": entities})
        languages[language] += 1
        families[family] += 1
    assert len(records) == len(seen) == COUNT
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", encoding="utf-8", newline="\n") as output:
        for record in records:
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(json.dumps({"documents": len(records), "families": len(families), "languages": dict(languages), "entities": dict(types), "empty_entities": sum(not r["entities"] for r in records)}, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
