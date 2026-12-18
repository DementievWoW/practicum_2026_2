#!/usr/bin/env python3
"""Generate a reproducible, fictional extended-entity NER corpus."""

import json
import random
from collections import Counter
from pathlib import Path

SEED = 200_2026
COUNT = 34_000
OUTPUT = Path("experiments/ner/ml_scraber/c200/extra.jsonl")

# Each entry has Russian and English statements; the placeholder is the exact span.
# Synthetic identifiers deliberately use zeroed or otherwise invalid test values.
TYPES = {
    "MIDDLE_NAME": ("Дополнительное имя в анкете: {v}", "The form lists the middle name as {v}", ["Aster", "Briar", "Cedar", "Dovetail", "Elowen", "Fable", "Hollis", "Indigo", "Juniper", "Linden", "Marigold", "Nightingale"]),
    "ЗАГРАНПАСПОРТ": ("Номер российского загранпаспорта в учебной анкете: {v}", "The training form lists the Russian international passport number as {v}", [f"00 {i:07d}" for i in range(120)]),
    "ИНОСТРАННЫЙ_ПАСПОРТ": ("Номер вымышленного иностранного паспорта в форме: {v}", "The fictional foreign passport number on the form is {v}", [f"TESTP{i:06d}" for i in range(120)]),
    "ИНОСТРАННЫЙ_НАЛОГОВЫЙ_ID": ("Иностранный личный налоговый идентификатор в учебной форме: {v}", "The fictional foreign personal tax identifier is {v}", [f"TEST-TIN-{i:05d}" for i in range(120)]),
    "ПОЛИС_ОМС": ("Номер учебного полиса ОМС в карточке: {v}", "The mock Russian compulsory health insurance policy number is {v}", [f"0000 0000 0000 {i:04d}" for i in range(120)]),
    "СВИДЕТЕЛЬСТВО_О_РОЖДЕНИИ": ("В учебном свидетельстве о рождении указаны серия и номер {v}", "The mock birth certificate has series and number {v}", [f"I-АА 00{i:04d}" for i in range(120)]),
    "СТС": ("В учебном СТС указаны серия и номер {v}", "The mock vehicle registration certificate has series and number {v}", [f"00 00 00{i:04d}" for i in range(120)]),
    "ID_КЛИЕНТА": ("Идентификатор клиента-физлица в тестовой системе: {v}", "The test system identifies this individual customer as {v}", [f"TEST-CLIENT-{i:04d}" for i in range(120)]),
    "ВОЗРАСТ": ("Возраст участника опроса: {v}", "The survey participant's age is {v}", [(f"{i} лет", f"{i} years old") for i in range(21, 91)]),
    "ЗДОРОВЬЕ": ("У участника прямо указан диагноз: {v}", "The participant explicitly reports a diagnosis of {v}", [("астма", "asthma"), ("мигрень", "migraine"), ("диабет", "diabetes"), ("экзема", "eczema"), ("анемия", "anemia"), ("артрит", "arthritis"), ("эпилепсия", "epilepsy"), ("псориаз", "psoriasis")]),
    "РАСОВАЯ_ПРИНАДЛЕЖНОСТЬ": ("Участник прямо указал расовую принадлежность: {v}", "The participant explicitly identifies their race as {v}", [("белая раса", "White"), ("чёрная раса", "Black"), ("азиатская раса", "Asian"), ("смешанная раса", "mixed race")]),
    "ЭТНИЧЕСКАЯ_ПРИНАДЛЕЖНОСТЬ": ("Участник прямо указал этническую принадлежность: {v}", "The participant explicitly identifies their ethnicity as {v}", [("татарин", "Tatar"), ("армянин", "Armenian"), ("бурят", "Buryat"), ("якут", "Sakha"), ("кореец", "Korean"), ("баск", "Basque")]),
    "ПОЛИТИЧЕСКИЕ_ВЗГЛЯДЫ": ("Участник прямо описал политические взгляды как {v}", "The participant explicitly describes their political views as {v}", [("либеральные", "liberal"), ("консервативные", "conservative"), ("социалистические", "socialist"), ("анархистские", "anarchist"), ("социал-демократические", "social democratic")]),
    "РЕЛИГИОЗНЫЕ_УБЕЖДЕНИЯ": ("Участник прямо указал своё вероисповедание: {v}", "The participant explicitly states that their religion is {v}", [("буддизм", "Buddhism"), ("ислам", "Islam"), ("христианство", "Christianity"), ("иудаизм", "Judaism"), ("индуизм", "Hinduism"), ("сикхизм", "Sikhism")]),
    "ФИЛОСОФСКИЕ_УБЕЖДЕНИЯ": ("Участник прямо назвал своё философское убеждение: {v}", "The participant explicitly states their philosophical belief is {v}", [("стоицизм", "Stoicism"), ("гуманизм", "humanism"), ("экзистенциализм", "existentialism"), ("прагматизм", "pragmatism"), ("материализм", "materialism"), ("нигилизм", "nihilism")]),
    "ИНТИМНАЯ_ЖИЗНЬ": ("Участник прямо сообщил о своей интимной жизни: {v}", "The participant explicitly reports this about their intimate life: {v}", [("состоит в интимных отношениях", "is in an intimate relationship"), ("не состоит в интимных отношениях", "is not in an intimate relationship"), ("ведёт половую жизнь", "is sexually active"), ("не ведёт половую жизнь", "is not sexually active")]),
    "БИОМЕТРИЧЕСКИЙ_ОБРАЗЕЦ": ("Для установления личности сравнивают учебный шаблон отпечатка {v}", "To identify the person, the system compares the mock fingerprint template {v}", [f"MOCK-BIO-{i:06d}" for i in range(120)]),
    "КПП_ЮЛ": ("Учебный КПП юридического лица в реквизитах: {v}", "The fictional organization's registration reason code (KPP) is {v}", [f"00000{i:04d}" for i in range(120)]),
    "ОГРНИП": ("Учебный ОГРНИП индивидуального предпринимателя: {v}", "The fictional sole proprietor's OGRNIP registration number is {v}", [f"00000000000{i:04d}" for i in range(120)]),
}

NEGATIVES = [
    ("В статье обсуждают астму, а не здоровье участника", "The article discusses asthma, not a participant's health"),
    ("Политические взгляды в учебнике сравниваются без описания человека", "The textbook compares political views without describing a person"),
    ("В библиотеке каталогизируют книги о религии", "The library catalogs books about religion"),
    ("На лекции обсуждают стоицизм как философское течение", "The lecture discusses Stoicism as a philosophical movement"),
    ("Камера показывает лицо, но биометрический шаблон не используется", "The camera shows a face, but no biometric template is used"),
    ("В журнале упомянут голос, идентификация не выполняется", "The log mentions a voice; no identification is performed"),
    ("Отпечаток пальца обсуждается как пример, образец не приведён", "A fingerprint is discussed as an example; no template is provided"),
    ("Номер заказа TEST-ORDER-0000 не является идентификатором клиента", "Order number TEST-ORDER-0000 is not a customer identifier"),
    ("Срок хранения архива составляет 25 лет, это не возраст человека", "The archive retention period is 25 years, not a person's age"),
    ("Код ошибки 000000000 не является КПП организации", "Error code 000000000 is not an organization's KPP"),
    ("Запись MOCK-BIO-000000 является идентификатором файла, а не биометрическим шаблоном", "The record MOCK-BIO-000000 is a file identifier, not a biometric template"),
    ("Гражданство не определяет этническую принадлежность", "Citizenship does not establish ethnicity"),
]

RU_CONTEXT = ["В учебном архиве", "При проверке макета", "В демонстрационной анкете", "На семинаре", "В тестовом интерфейсе", "В примере для аудитора", "При разборе формы", "В песочнице", "В тренировочной карточке", "При проверке разметки", "В вымышленном сценарии", "На занятии", "В учебном протоколе", "В демонстрационной системе", "При внутреннем тестировании"]
EN_CONTEXT = ["In the training archive", "During the mock review", "On the demonstration form", "At the workshop", "In the test interface", "In the auditor's example", "During form review", "In the sandbox", "On the practice card", "During annotation review", "In the fictional scenario", "In class", "In the training protocol", "In the demonstration system", "During internal testing"]
RU_END = ["запись оставили без изменений", "поле доступно для проверки", "пример относится к учебному набору", "форму проверили вручную", "этот фрагмент показали на занятии", "данные не отправляются наружу", "доступ ограничен стендом", "строку сверили с макетом", "контекст сохранён в карточке", "формат проверили отдельно", "образец используют на семинаре", "результат виден в интерфейсе", "обработка выполняется локально", "проверка касается только формы", "разметку проверяют повторно", "пример обсуждают в группе", "запись относится к демонстрации", "поле видно в режиме просмотра", "в журнале отметили проверку", "редактор открыл карточку"]
EN_END = ["the record remains unchanged", "the field is available for review", "the example belongs to a training set", "the form was checked manually", "the excerpt was shown in class", "the data is not sent outside", "access is limited to the sandbox", "the line was checked against the mockup", "the context remains on the card", "the format was checked separately", "the example is used at the workshop", "the result appears in the interface", "processing stays local", "the review concerns only the form", "the annotation is checked again", "the group discusses the example", "the record is for demonstration", "the field is visible in preview", "the review was noted in the log", "the editor opened the card"]


def main():
    rng = random.Random(SEED)
    seen = set()
    counts = Counter()
    languages = Counter()
    families = Counter()
    rows = []
    kinds = list(TYPES) + ["negative"] * 3
    while len(rows) < COUNT:
        kind = kinds[len(rows) % len(kinds)]
        language = rng.choice(("ru", "en", "mixed"))
        style = rng.randrange(2)
        if kind == "negative":
            index = rng.randrange(len(NEGATIVES))
            ru, en = NEGATIVES[index]
            statement = en if language == "en" else ru
            value = None
            family = f"negative_{index}_{language}_{style}"
        else:
            ru, en, values = TYPES[kind]
            raw = rng.choice(values)
            english_statement = language == "en" or (language == "mixed" and style == 1)
            value = raw[1 if english_statement else 0] if isinstance(raw, tuple) else raw
            statement = (en if english_statement else ru).format(v="{value}")
            family = f"{kind}_{language}_{style}"
        if language == "ru":
            prefix, suffix = rng.choice(RU_CONTEXT), rng.choice(RU_END)
        elif language == "en":
            prefix, suffix = rng.choice(EN_CONTEXT), rng.choice(EN_END)
        else:
            prefix, suffix = rng.choice(EN_CONTEXT), rng.choice(RU_END)
        template = ("{prefix}: {statement}; {suffix}." if style == 0 else "{statement}. {prefix}: {suffix}.")
        marked = template.format(prefix=prefix, statement=statement, suffix=suffix)
        if value is None:
            text, entities = marked, []
        else:
            start = marked.index("{value}")
            text = marked.replace("{value}", value)
            entities = [{"start": start, "end": start + len(value), "type": kind}]
            assert text[start:start + len(value)] == value
        key = " ".join(text.casefold().split())
        if key in seen:
            continue
        seen.add(key)
        rows.append({"id": f"extra:{len(rows)}", "family_id": f"extra:{family}", "language": language, "text": text, "entities": entities})
        counts[kind] += 1
        languages[language] += 1
        families[family] += 1
    assert len(seen) == COUNT and len(TYPES) == 19
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"documents={len(rows)} unique={len(seen)} families={len(families)} seed={SEED}")
    print("languages=" + json.dumps(dict(sorted(languages.items())), ensure_ascii=False))
    print("types=" + json.dumps(dict(sorted(counts.items())), ensure_ascii=False))


if __name__ == "__main__":
    main()
