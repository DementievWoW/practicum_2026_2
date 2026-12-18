#!/usr/bin/env python3
"""Generate a reproducible synthetic people-focused NER corpus."""

import collections
import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "experiments/ner/ml_scraber/c200/people.jsonl"
SCHEMA = ROOT / "experiments/ner/dual-v3/schema.json"
RNG = random.Random(200_2026)
COUNT = 34_000

# Each tuple contains nominative, genitive, dative and instrumental forms.
RU_NAMES = [
    ("Алиса", "Алисы", "Алисе", "Алисой"),
    ("Мирон", "Мирона", "Мирону", "Мироном"),
    ("Лада", "Лады", "Ладе", "Ладой"),
    ("Тимур", "Тимура", "Тимуру", "Тимуром"),
    ("Ника", "Ники", "Нике", "Никой"),
    ("Егор", "Егора", "Егору", "Егором"),
    ("Вера", "Веры", "Вере", "Верой"),
    ("Роман", "Романа", "Роману", "Романом"),
    ("Майя", "Майи", "Майе", "Майей"),
    ("Лев", "Льва", "Льву", "Львом"),
]
RU_SURNAMES = [
    ("Зорин", "Зорина", "Зорину", "Зориным"),
    ("Белкин", "Белкина", "Белкину", "Белкиным"),
    ("Сомов", "Сомова", "Сомову", "Сомовым"),
    ("Мирский", "Мирского", "Мирскому", "Мирским"),
    ("Яров", "Ярова", "Ярову", "Яровым"),
    ("Лесков", "Лескова", "Лескову", "Лесковым"),
]
RU_FEMALE_SURNAMES = [
    ("Зорина", "Зориной", "Зориной", "Зориной"),
    ("Белкина", "Белкиной", "Белкиной", "Белкиной"),
    ("Сомова", "Сомовой", "Сомовой", "Сомовой"),
    ("Мирская", "Мирской", "Мирской", "Мирской"),
    ("Ярова", "Яровой", "Яровой", "Яровой"),
    ("Лескова", "Лесковой", "Лесковой", "Лесковой"),
]
PATRONYMICS = [
    (("Андреевич", "Андреевича", "Андреевичу", "Андреевичем"),
     ("Андреевна", "Андреевны", "Андреевне", "Андреевной")),
    (("Ильич", "Ильича", "Ильичу", "Ильичом"),
     ("Ильинична", "Ильиничны", "Ильиничне", "Ильиничной")),
    (("Павлович", "Павловича", "Павловичу", "Павловичем"),
     ("Павловна", "Павловны", "Павловне", "Павловной")),
]
EN_FIRST = ["Robin", "Morgan", "Taylor", "Jordan", "Casey", "Avery", "Rowan", "Quinn", "Alex", "Jamie"]
EN_LAST = ["Vale", "Morrow", "Briar", "Marlow", "Bellamy", "Quill", "Hollis", "Linden", "Wren", "Fenwick"]
PLACES_RU = ["г. Зореченск", "посёлок Тихолесье", "город Луногорск", "село Речеград", "деревня Светлоярка", "г. Берёзовск"]
PLACES_EN = ["Moonhaven", "Briar Hollow", "Silvermere", "Northwillow", "Cloudmere", "Amberwick"]
STREETS_RU = ["ул. Лунная", "пер. Тихий", "проспект Звёздный", "бульвар Сосновый", "ул. Речная"]
STREETS_EN = ["Moonflower Lane", "Silverleaf Road", "Briar Street", "Cloudberry Avenue", "Willow Path"]
COUNTRIES = ["Exampleland", "Fictionia", "Выдумляндия", "Сказания"]
JOBS_RU = ["редактор", "архивариус", "инженер", "куратор выставки", "диспетчер", "переводчик"]
JOBS_EN = ["editor", "archivist", "engineer", "exhibition curator", "dispatcher", "translator"]

# Placeholders are replaced with individually labelled spans, never searched in text.
TEMPLATES = [
    ("ru", "Анкета: {surname} {name} {patronymic}; дата рождения: {dob}; место рождения: {birth_ru}."),
    ("ru", "Подскажите дату рождения {name_g} {surname_g}? В карточке стоит {dob}, а место рождения указано как {birth_ru}."),
    ("ru", "Для {name_g} {surname_g} уточнили дату рождения: {dob}. Запись о встрече датирована {event} и к рождению не относится."),
    ("ru", "Передайте {name_d} {patronymic_d} письмо: адрес электронной почты {email}."),
    ("ru", "Мы говорили с {name_i} {surname_i} о поездке в {location_ru} на {event}; билеты пока не куплены."),
    ("ru", "Кто отвечает за архив на {event}? {name} {surname}, должность: {job_ru}. Слово «архив» в названии папки не является человеком."),
    ("ru", "Адрес для связи с {name_i}: {city_ru}, {street_ru}, {house_ru}. Место рождения в анкете не заполнено."),
    ("ru", "В графе рождения {name_g} записано {birth_ru}, а нынешний адрес: {city_ru}, {street_ru}, {house_ru}."),
    ("ru", "Мама попросила позвонить {name_d}: {phone}. Номер комнаты {room} к телефону не относится."),
    ("ru", "Это не фамилия автора: роман называется «Тихий берег». Его читатель {name} {surname} оставил почту {email}."),
    ("ru", "У {name_g} {patronymic_g} день рождения {dob}; ежегодный фестиваль начинается {event}."),
    ("ru", "Встречу перенесли. — Где сейчас {name}? — В {location_en}; напиши на {email}."),
    ("ru", "Контактное лицо: {surname} {name}. Телефон: {phone}; почта: {email}."),
    ("ru", "Город в адресе: {city_ru}; улица: {street_ru}; дом и квартира: {house_ru}. Получатель: {name} {surname}."),
    ("ru", "Отправитель {name} {surname} указал страну {country}, а местом рождения назвал {birth_en}."),
    ("ru", "— {name}, твой логин? — {login}. — А почта? — {email}."),
    ("ru", "Получено от {surname_g} {name_g}: телефон {phone}, обратный адрес {email}; дата письма {event}."),
    ("ru", "Адрес {name_g} {surname_g}: {street_ru}, {house_ru}; ориентир — остановка «Северная», это не часть адреса."),
    ("ru", "В семейном альбоме: {name} {patronymic}, родился или родилась {dob} в месте {birth_ru}."),
    ("ru", "Попросите {name_d} {surname_d} проверить профиль: место рождения {birth_en}, город проживания {city_en}."),
    ("en", "Profile: {en_first} {en_last}, born on {dob} in {birth_en}."),
    ("en", "Where was {en_first} {en_last} born? The form says {birth_ru}; the interview took place on {event}."),
    ("en", "Please write to {en_first} {en_last} at {email}; the meeting room is {room}."),
    ("en", "Call {en_first} on {phone}. The number of pages, {room}, is not a phone number."),
    ("en", "Mailing address for {en_first} {en_last}: {house_en}, {street_en}, {city_en}, {country}."),
    ("en", "Birthplace: {birth_en}. Current city in the address: {city_en}. Contact: {en_first} {en_last}."),
    ("en", "The contributor is {en_first} {en_last}; their job title is {job_en}, not the name of the book published on {event}."),
    ("en", "I met {en_first} {en_last} in {location_en} on {event}; we discussed the exhibition, not an address."),
    ("en", "Who signed the note on {event}? {en_first} {en_last}; the robin outside is a bird, not a person."),
    ("en", "Login for {en_first}: {login}. Email for the same account: {email}."),
    ("en", "For {en_first} {en_last}, date of birth is {dob}; the appointment date is {event}."),
    ("en", "From: {en_first} {en_last}\nReply to: {email}\nPhone: {phone}\nSubject: a quiet afternoon"),
    ("en", "We asked {en_first} {en_last} about {location_ru}. Their birthplace, according to the form, is {birth_en}."),
    ("en", "The package for {en_first} goes to {house_en}, {street_en}, {city_en}; the street name is not the recipient's surname."),
    ("en", "A visitor called {en_first} {en_last} left no telephone number. The entry was made on {event}."),
    ("en", "The word May is a month in this sentence, not a person. {en_first} {en_last} was born on {dob}."),
    ("mixed", "Contact для {name_g} {surname_g}: {email}; телефон для ответа {phone}."),
    ("mixed", "Birthplace в анкете {en_first} {en_last}: {birth_ru}; current city: {city_en}."),
    ("mixed", "{name} {surname}: date of birth {dob}; дата записи {event} к рождению не относится."),
    ("mixed", "Please передайте {name_d} {patronymic_d}: адрес {city_ru}, {street_ru}, {house_ru}."),
    ("mixed", "{en_first} {en_last} работает как {job_ru}; email для связи: {email}."),
    ("mixed", "Где встретить {en_first} {en_last} {event}? In {location_en}, у входа в музей; это не почтовый адрес."),
    ("mixed", "Имя пользователя {login}, но email пользователя {email}; владелец профиля {name} {surname}."),
    ("mixed", "{en_first} {en_last} родился или родилась in {birth_en}; сейчас живёт по адресу {house_en}, {street_en}, {city_en}."),
    ("mixed", "— Кто дежурит? — {name} {surname}, our {job_en}. — Позвонить? — Да, {phone}."),
    ("mixed", "В журнале указано: {en_last}, {en_first}; born {dob}; country of residence {country}."),
    ("mixed", "Мы говорили с {name_i} {surname_i} about {location_en}; a later appointment is on {event}."),
    ("mixed", "От {en_first} {en_last}: my address is {house_en}, {street_en}, {city_en}; место рождения {birth_ru}."),
]


def values():
    index = RNG.randrange(len(RU_NAMES))
    female = index in (0, 2, 4, 6, 8)
    name = RU_NAMES[index]
    surname = RNG.choice(RU_FEMALE_SURNAMES if female else RU_SURNAMES)
    patronymic = RNG.choice(PATRONYMICS)[int(female)]
    first, last = RNG.choice(EN_FIRST), RNG.choice(EN_LAST)
    dob = f"{RNG.randrange(1, 29):02d}.{RNG.randrange(1, 13):02d}.{RNG.randrange(1950, 2006)}"
    event = f"{RNG.randrange(1, 29):02d}.{RNG.randrange(1, 13):02d}.{RNG.randrange(2020, 2031)}"
    result = {}
    for key, forms, label in (("name", name, "ИМЯ"), ("surname", surname, "ФАМИЛИЯ"),
                              ("patronymic", patronymic, "ОТЧЕСТВО")):
        for suffix, value in zip(("", "_g", "_d", "_i"), forms):
            result[key + suffix] = (value, label)
    result.update({
        "en_first": (first, "ИМЯ"), "en_last": (last, "ФАМИЛИЯ"),
        "dob": (dob, "ДАТА_РОЖДЕНИЯ"), "event": (event, None),
        "birth_ru": (RNG.choice(PLACES_RU), "МЕСТО_РОЖДЕНИЯ"),
        "birth_en": (RNG.choice(PLACES_EN), "МЕСТО_РОЖДЕНИЯ"),
        "city_ru": (RNG.choice(PLACES_RU), "ГОРОД"),
        "city_en": (RNG.choice(PLACES_EN), "ГОРОД"),
        "location_ru": (RNG.choice(PLACES_RU), "МЕСТОПОЛОЖЕНИЕ"),
        "location_en": (RNG.choice(PLACES_EN), "МЕСТОПОЛОЖЕНИЕ"),
        "street_ru": (RNG.choice(STREETS_RU), "УЛИЦА"),
        "street_en": (RNG.choice(STREETS_EN), "УЛИЦА"),
        "house_ru": (f"д. {RNG.randrange(1, 90)}, кв. {RNG.randrange(1, 200)}", "ДОМ_КВАРТИРА"),
        "house_en": (str(RNG.randrange(1, 900)), "ДОМ_КВАРТИРА"),
        "country": (RNG.choice(COUNTRIES), "СТРАНА"),
        "job_ru": (RNG.choice(JOBS_RU), "ДОЛЖНОСТЬ"),
        "job_en": (RNG.choice(JOBS_EN), "ДОЛЖНОСТЬ"),
        "email": (f"{first.lower()}.{last.lower()}{RNG.randrange(100)}@example.com", "EMAIL"),
        "phone": (f"+1 202 555 {RNG.randrange(100, 200):04d}", "ТЕЛЕФОН"),
        "login": (f"{first.lower()}_{last.lower()}{RNG.randrange(100)}", "ЛОГИН"),
        "room": (str(RNG.randrange(1, 500)), None),
    })
    return result


def render(template, fields):
    parts, entities = [], []
    position = 0
    for match in re.finditer(r"\{([a-z_]+)\}", template):
        prefix = template[position:match.start()]
        parts.append(prefix)
        value, label = fields[match.group(1)]
        start = sum(map(len, parts))
        parts.append(value)
        if label:
            entities.append({"start": start, "end": start + len(value), "type": label})
        position = match.end()
    parts.append(template[position:])
    return "".join(parts), entities


def main():
    schema = json.loads(SCHEMA.read_text(encoding="utf-8"))
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    seen = set()
    languages = collections.Counter()
    labels = collections.Counter()
    families = collections.Counter()
    attempts = 0
    with OUTPUT.open("w", encoding="utf-8", newline="\n") as out:
        while len(seen) < COUNT:
            attempts += 1
            if attempts > COUNT * 50:
                raise RuntimeError(f"Unable to generate enough unique documents; family {len(seen) % len(TEMPLATES) + 1}, count {len(seen)}")
            template_id = len(seen) % len(TEMPLATES)
            language, template = TEMPLATES[template_id]
            text, entities = render(template, values())
            normalized = " ".join(text.casefold().split())
            if normalized in seen:
                continue
            previous_end = 0
            for entity in entities:
                start, end = entity["start"], entity["end"]
                assert previous_end <= start < end <= len(text)
                assert entity["type"] in schema and text[start:end].strip() == text[start:end]
                previous_end = end
                labels[entity["type"]] += 1
            seen.add(normalized)
            family = f"people:{template_id + 1}"
            record = {"id": f"people:{len(seen)}", "family_id": family,
                      "language": language, "text": text, "entities": entities}
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            languages[language] += 1
            families[family] += 1
    print(json.dumps({"documents": len(seen), "unique_normalized": len(seen),
                      "templates": len(families), "attempts": attempts,
                      "languages": dict(sorted(languages.items())),
                      "entity_types": dict(sorted(labels.items()))}, ensure_ascii=False))


if __name__ == "__main__":
    main()
