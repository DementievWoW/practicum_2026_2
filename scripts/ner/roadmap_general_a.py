#!/usr/bin/env python3
"""Generate a deterministic, self-contained general conversation corpus."""

import collections
import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = "experiments/ner/ml_scraber/roadmap/general-a.jsonl"

# Each context is independently written; placeholders alone determine spans.
# Names and places are invented. Network identifiers use reserved namespaces.
CONTEXTS = [
    ("RU", "— {name}, ты принесёшь {thing} на встречу?\n— Да, после обеда.", {"name": "ИМЯ"}),
    ("RU", "Письмо для {name}: спасибо за {thing}. Завтра отвечу подробнее.", {"name": "ИМЯ"}),
    ("RU", "В анкете дата рождения: {date}. Дата встречи {date} относится только к расписанию.", {"date": ("ДАТА_РОЖДЕНИЯ", None)}),
    ("RU", "— Куда отправить {thing}?\n— На {email}, я проверю вечером.", {"email": "EMAIL"}),
    ("RU", "Вход в учебный кабинет: логин {login}. Слово «вход» на табличке логином не является.", {"login": "ЛОГИН"}),
    ("RU", "Адрес для доставки {thing}: {city}, {street}, {house}.", {"city": "ГОРОД", "street": "УЛИЦА", "house": "ДОМ_КВАРТИРА"}),
    ("RU", "Мы обсуждали {city} в рассказе про поездку. А {thing} уже готово?", {"city": "МЕСТОПОЛОЖЕНИЕ"}),
    ("RU", "Организатор выставки — {org}. В программе есть {thing}; приходите без регистрации.", {"org": "ОРГАНИЗАЦИЯ"}),
    ("RU", "У {name} новая должность: {job}. Про {thing} она расскажет команде позже.", {"name": "ИМЯ", "job": "ДОЛЖНОСТЬ"}),
    ("RU", "Зарплата сотрудника составляет {salary}. Бюджет на {thing} — {salary}; это не зарплата.", {"salary": ("ЗАРПЛАТА", None)}),
    ("RU", "— Открыл страницу {url}?\n— Да, там описание: {thing}.", {"url": "URL"}),
    ("RU", "В журнале стенда адрес узла {ip}; для {thing} это всего лишь пример из документации.", {"ip": "IP"}),
    ("RU", "На полке лежит {thing}. Код коробки {code}, но это не номер документа.", {}),
    ("RU", "В субботу обсудим {thing}. Время уточним после репетиции; список гостей пока пуст.", {}),
    ("EN", "Hi {name}, could you bring {thing} to the rehearsal? Thanks for checking.", {"name": "ИМЯ"}),
    ("EN", "Dear team, the contact for {thing} is {email}. Please send the draft there.", {"email": "EMAIL"}),
    ("EN", "My date of birth is {date}; the workshop is also on {date}, but that is an event date.", {"date": ("ДАТА_РОЖДЕНИЯ", None)}),
    ("EN", "The parcel containing {thing} goes to {house}, {street}, {city}.", {"house": "ДОМ_КВАРТИРА", "street": "УЛИЦА", "city": "ГОРОД"}),
    ("EN", "I read a travel story set in {city}. Let's put {thing} on the agenda instead.", {"city": "МЕСТОПОЛОЖЕНИЕ"}),
    ("EN", "From {org}: we have finished the exhibit notes on {thing}. Can you review them?", {"org": "ОРГАНИЗАЦИЯ"}),
    ("EN", "For the demo, sign in as {login}; the word sign-in on the poster is not an account.", {"login": "ЛОГИН"}),
    ("EN", "The test server uses {ip}. The address is reserved for documentation, just like our notes on {thing}.", {"ip": "IP"}),
    ("EN", "The recipe calls for {thing}. Put it by the window, not in the cupboard.", {}),
    ("Mixed", "Привет, {name}! Your notes about {thing} are ready; отправлю после встречи.", {"name": "ИМЯ"}),
    ("Mixed", "Ссылка на описание {thing}: {url}. Please use the page, not the printed draft.", {"url": "URL"}),
]

NAMES = ["Арива", "Белина", "Велора", "Галир", "Дорена", "Elarae", "Fennelra", "Lunivo", "Norevia", "Talorin"]
THINGS_RU = ["макет", "фонарь", "рисунок", "термос", "плед", "каталог", "альбом", "мольберт", "фонарик", "буклет"]
THINGS_EN = ["the sketch", "a lantern", "the paper model", "a thermos", "the blanket", "a catalogue", "the album", "an easel", "a small lamp", "the booklet"]
JOBS = ["архивариус", "редактор", "куратор", "техник", "координатор", "иллюстратор", "переводчик", "библиотекарь", "смотритель", "реставратор"]
ENDINGS_RU = ["До связи!", "Спасибо заранее.", "Хорошего дня!", "Напиши, когда сможешь.", "Без спешки.", "Буду ждать ответа.", "Договорились?", "Всё остальное обсудим потом.", "Мне подходит любой день.", "Береги себя."]
ENDINGS_EN = ["Talk soon!", "Thanks in advance.", "Have a good day!", "Write when you can.", "No rush.", "I'll wait for your reply.", "Does that work?", "We can discuss the rest later.", "Any day works for me.", "Take care."]
TOKEN = re.compile(r"\{([a-z]+)\}")


def document(context, variant):
    language, template, types = CONTEXTS[context]
    a, b = divmod(variant, 10)
    values = {
        "name": NAMES[a],
        "thing": (THINGS_EN if language == "EN" else THINGS_RU)[b],
        "date": f"{b + 1:02d}.{a + 1:02d}.19{70 + b:02d}",
        "email": f"guest{a}{b}@mail.invalid",
        "login": f"demo_user_{a}{b}",
        "city": f"г. Вымоград-{a}",
        "street": f"ул. Выдуманная-{b}",
        "house": f"д. {a + 1}, кв. {b + 1}",
        "org": f"студия «Вымысел-{a}»",
        "job": JOBS[b],
        "salary": f"{40 + b} 000 руб./мес.",
        "url": f"https://guide.invalid/exhibit/{a}/{b}",
        "ip": f"192.0.2.{1 + a * 10 + b}",
        "code": f"BOX-{a}{b}",
    }
    parts, entities, occurrences = [], [], collections.Counter()
    cursor = length = 0
    for match in TOKEN.finditer(template):
        literal = template[cursor:match.start()]
        parts.append(literal)
        length += len(literal)
        key = match.group(1)
        value = values[key]
        label = types.get(key)
        if isinstance(label, tuple):
            label = label[occurrences[key]]
        if label:
            entities.append({"start": length, "end": length + len(value), "type": label})
        occurrences[key] += 1
        parts.append(value)
        length += len(value)
        cursor = match.end()
    parts.append(template[cursor:] + " " + (ENDINGS_EN if language == "EN" else ENDINGS_RU)[a])
    text = "".join(parts)
    number = context * 100 + variant
    return {"id": f"gen-a-{number:04d}", "text": text,
            "family_id": f"gen-a-family-{context:02d}-{variant:02d}", "entities": entities}


def main():
    docs = [document(c, v) for c in range(len(CONTEXTS)) for v in range(100)]
    assert len(docs) == 2500
    assert len({d["id"] for d in docs}) == len(docs)
    assert len({d["family_id"] for d in docs}) == len(docs)
    assert len({d["text"] for d in docs}) == len(docs)
    counts = collections.Counter()
    for doc in docs:
        previous = 0
        for entity in doc["entities"]:
            start, end = entity["start"], entity["end"]
            assert previous <= start < end <= len(doc["text"])
            assert doc["text"][start:end].strip() == doc["text"][start:end]
            previous = end
            counts[entity["type"]] += 1
    lines = [json.dumps(doc, ensure_ascii=False, separators=(",", ":")) for doc in docs]
    dest = ROOT / OUTPUT
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("x", encoding="utf-8") as stream:
        stream.write("\n".join(lines) + "\n")
    print(json.dumps({"documents": len(docs), "contexts": len(CONTEXTS),
                      "languages": dict(collections.Counter(lang for lang, _, _ in CONTEXTS for _ in range(100))),
                      "empty_documents": sum(not d["entities"] for d in docs),
                      "entities": dict(sorted(counts.items()))}, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
