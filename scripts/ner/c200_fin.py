#!/usr/bin/env python3
"""Generate deterministic, fictional financial and official NER examples."""

import json
import random
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "experiments/ner/ml_scraber/c200/fin.jsonl"
SCHEMA = ROOT / "experiments/ner/dual-v3/schema.json"
COUNT = 34_000
RNG = random.Random(200_2026)

# Each field is inserted as a single span; literal numbers in the surrounding
# text are intentionally not entities. Zero prefixes make identifiers invalid.
TEMPLATES = [
    ("ru", "Анкета клиента: личный счёт {personal}; банк {bank}. Основание: {reason}."),
    ("ru", "Платёжное поручение: получатель {org}, расчётный счёт {business}, БИК {bik}. Назначение: {purpose}."),
    ("ru", "Карточка банка {bank}: корреспондентский счёт {corr}, БИК {bik}; раздел {section}."),
    ("ru", "Учебная форма карты: PAN {pan}, срок {expiry}, CVV {cvv}. Статус: {status}."),
    ("ru", "Образец закрытого конверта: PIN карты {pin}; операция {action}; основание {reason}; назначение {purpose}."),
    ("ru", "Международный перевод: IBAN {iban}; SWIFT {swift}; назначение {purpose}."),
    ("ru", "Реестр электронных средств платежа: номер ЭСП {esp}; основание {reason}."),
    ("ru", "Договор организации {org}: ИНН юрлица {tin_org}, ОГРН {ogrn}; предмет {purpose}."),
    ("ru", "Налоговая анкета физлица: ИНН {tin_person}, СНИЛС {snils}; раздел {section}."),
    ("ru", "Ведомость: должность {job}, зарплата {salary}; примечание {reason}; действие {action}."),
    ("ru", "ПТС: VIN {vin}, номер ПТС {pts}; проверка {action}."),
    ("ru", "Страховая карточка: госномер {plate}, полис ОСАГО {policy}; статус {status}."),
    ("ru", "Водительское удостоверение: серия {lic_series}, номер {lic_number}; действие {action}."),
    ("ru", "Удостоверение личности: серия паспорта {passport_series}, номер {passport_number}; раздел {section}."),
    ("ru", "Паспорт выдан {issuer}, код подразделения {division}; основание {reason}."),
    ("ru", "Организация {org}, отрасль {industry}; счёт для расчётов {business}."),
    ("ru", "Сверка: личный счёт {personal}, а расчётный счёт организации {business}; проверено: {action}."),
    ("ru", "Маршрут платежа: банк {bank}, корреспондентский счёт {corr}, затем счёт клиента {personal}. Цель: {purpose}."),
    ("ru", "Проверка автомобиля: VIN {vin}; регистрационный знак {plate}; документ {pts}. Итог: {status}."),
    ("ru", "Полис {policy} относится к машине с VIN {vin}; отметка {action}."),
    ("ru", "Заявление: ИНН физлица {tin_person}; для связи указан {email}. Тема: {purpose}."),
    ("ru", "Контакт организации {org}: {email}; сайт {url}; запрос {reason}."),
    ("ru", "Платёж {amount} не является номером счёта. В поле получателя указан счёт {business}; назначение {purpose}."),
    ("ru", "Сумма {amount}, срок исполнения {days} дней; номер счёта не представлен. Причина: {reason}."),
    ("en", "Customer form: personal account {personal}; bank {bank}; review: {action}."),
    ("en", "Business payment: beneficiary {org}, settlement account {business}, bank code {bik}. Purpose: {purpose}."),
    ("en", "Correspondent details for {bank}: account {corr}, BIC {bik}; workflow {action}."),
    ("en", "Card training form: PAN {pan}; expiry {expiry}; security code {cvv}; status {status}."),
    ("en", "Card envelope sample: PIN {pin}; handling instruction {action}; reason {reason}; purpose {purpose}."),
    ("en", "Cross-border instruction: IBAN {iban}, SWIFT {swift}, purpose {purpose}."),
    ("en", "Corporate registry: {org}, company tax ID {tin_org}, registration number {ogrn}; sector {industry}."),
    ("en", "Individual tax form: taxpayer ID {tin_person}, insurance number {snils}; reason {reason}."),
    ("en", "Vehicle record: VIN {vin}, title number {pts}, registration plate {plate}; status {status}."),
    ("en", "Insurance file: policy {policy} covers vehicle {vin}; review {action}."),
    ("en", "Driving licence: series {lic_series}, number {lic_number}; check {action}."),
    ("en", "Identity form: passport series {passport_series}, number {passport_number}, issuer {issuer}, division code {division}."),
    ("en", "Payroll extract: position {job}, salary {salary}; note {reason}; action {action}."),
    ("en", "Electronic payment instrument number {esp}; linked personal account {personal}; purpose {purpose}."),
    ("en", "Invoice total {amount} is not an account number; settlement account {business}. Service: {purpose}."),
    ("en", "Amount {amount}; due in {days} days. No bank account was provided; reason: {reason}."),
    ("mixed", "Платёж / payment: {org}; settlement account {business}; БИК {bik}; purpose {purpose}."),
    ("mixed", "Анкета / customer form: личный счёт {personal}, bank {bank}; проверка {action}."),
    ("mixed", "Vehicle / транспорт: VIN {vin}, госномер {plate}; status {status}."),
    ("mixed", "Страхование / insurance: ОСАГО {policy}, ПТС {pts}; review {action}."),
    ("mixed", "Международный перевод / transfer: IBAN {iban}, SWIFT {swift}; назначение {purpose}."),
    ("mixed", "Company {org}: ИНН юрлица {tin_org}, ОГРН {ogrn}; sector {industry}."),
    ("mixed", "Образец карты / card sample: PAN {pan}, expiry {expiry}, CVV {cvv}; статус {status}."),
    ("mixed", "Сумма / amount {amount} не является счётом / is not an account; reason {reason}."),
]

TYPES = {
    "personal": "СЧЕТ", "bank": "БАНК", "org": "ОРГАНИЗАЦИЯ",
    "business": "РАСЧЕТНЫЙ_СЧЕТ", "bik": "БИК", "corr": "КОРР_СЧЕТ",
    "pan": "КАРТА_PAN", "expiry": "КАРТА_СРОК", "cvv": "КАРТА_CVV",
    "pin": "КАРТА_PIN", "iban": "IBAN", "swift": "SWIFT", "esp": "ЭСП",
    "tin_org": "ИНН_ЮЛ", "ogrn": "ОГРН", "tin_person": "ИНН_ФЛ",
    "snils": "СНИЛС", "job": "ДОЛЖНОСТЬ", "salary": "ЗАРПЛАТА",
    "vin": "VIN", "pts": "ПТС", "plate": "ГОСНОМЕР", "policy": "ОСАГО",
    "lic_series": "ВУ_СЕРИЯ", "lic_number": "ВУ_НОМЕР",
    "passport_series": "ПАСПОРТ_СЕРИЯ", "passport_number": "ПАСПОРТ_НОМЕР",
    "issuer": "ПАСПОРТ_КЕМ_ВЫДАН", "division": "ПАСПОРТ_КОД_ПОДРАЗДЕЛЕНИЯ",
    "industry": "ОТРАСЛЬ", "email": "EMAIL", "url": "URL",
}

WORDS = {
    "reason": ["архивный макет", "учебная сверка", "проверка формы", "тест маршрута", "исправление шаблона", "демонстрация полей", "draft review", "sample reconciliation", "form validation", "archive exercise", "test routing", "layout inspection"],
    "purpose": ["аренда макета", "поставка образцов", "проверка тарифа", "учебный возврат", "расходы проекта", "доставка модели", "model rental", "sample delivery", "training refund", "project costs", "template review", "mock supplies"],
    "section": ["сверка", "архив", "проверка", "учебный контур", "draft", "review", "archive", "training"],
    "status": ["черновик", "отклонён", "учебный", "на проверке", "draft", "rejected", "training", "under review"],
    "action": ["сверить", "архивировать", "не проводить", "проверить форму", "review", "archive", "do not process", "inspect form"],
    "industry": ["производство макетов", "учебное моделирование", "демонстрационные услуги", "prototype fabrication", "training simulations", "model design"],
    "job": ["специалист по макетам", "аналитик учебных данных", "координатор демонстраций", "simulation analyst", "prototype coordinator", "training designer"],
}


def digits(n):
    return "".join(str(RNG.randrange(10)) for _ in range(n))


def value(key):
    if key in WORDS:
        return RNG.choice(WORDS[key])
    if key == "bank":
        return RNG.choice(["Учебный банк «Нереальный»", "Mock Bank Example", "Демо-банк «Макетный»"])
    if key == "org":
        return RNG.choice(["ООО «Вымышленный Макет»", "АО «Учебный Контур»", "Example Simulation Ltd", "Fictional Prototype LLC"])
    if key in ("personal", "business", "corr"):
        return "00000" + digits(15)
    if key == "bik":
        return "000" + digits(6)
    if key == "pan":
        # An all-zero issuer prefix is not an assigned payment-card network.
        return "0000 " + " ".join(digits(4) for _ in range(3))
    if key == "expiry":
        return "00/" + digits(2)
    if key in ("cvv", "pin"):
        return "0" * (3 if key == "cvv" else 4)
    if key == "iban":
        return "ZZ00 " + " ".join(digits(4) for _ in range(4))
    if key == "swift":
        return "ZZZZZZ00XXX"
    if key == "esp":
        return "000-" + digits(10)
    if key in ("tin_org", "tin_person", "ogrn"):
        return "00" + digits({"tin_org": 8, "tin_person": 10, "ogrn": 11}[key])
    if key == "snils":
        return "000-" + digits(3) + "-" + digits(3) + " " + digits(2)
    if key == "salary":
        return RNG.choice(["0 руб./мес.", "0 USD/month", "0 EUR/month"])
    if key == "vin":
        return "00000000000" + digits(6)
    if key == "pts":
        return "00 УУ " + digits(6)
    if key == "plate":
        return "А" + digits(3) + "АА 000"
    if key == "policy":
        return "ХХХ-000" + digits(7)
    if key in ("lic_series", "passport_series"):
        return "00 00"
    if key in ("lic_number", "passport_number"):
        return digits(6)
    if key == "issuer":
        return "УЧЕБНЫМ ОТДЕЛОМ НЕСУЩЕСТВУЮЩЕГО РАЙОНА"
    if key == "division":
        return "000-" + digits(3)
    if key == "email":
        return "mock" + digits(6) + "@example.invalid"
    if key == "url":
        return "https://example.invalid/mock/" + digits(4)
    if key == "amount":
        return str(RNG.randrange(1, 100000)) + RNG.choice([" условных единиц", " test units"])
    if key == "days":
        return str(RNG.randrange(1, 366))
    raise ValueError(key)


def render(template):
    chunks = []
    entities = []
    position = 0
    last = 0
    for match in re.finditer(r"\{([a-z_]+)\}", template):
        literal = template[last:match.start()]
        chunks.append(literal)
        position += len(literal)
        key = match.group(1)
        text = value(key)
        chunks.append(text)
        if key in TYPES:
            entities.append({"start": position, "end": position + len(text), "type": TYPES[key]})
        position += len(text)
        last = match.end()
    chunks.append(template[last:])
    return "".join(chunks), entities


def main():
    schema = json.loads(SCHEMA.read_text(encoding="utf-8"))
    assert set(TYPES.values()) <= set(schema)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    seen = set()
    languages = Counter()
    families = Counter()
    types = Counter()
    negatives = 0
    with OUTPUT.open("w", encoding="utf-8", newline="\n") as output:
        for i in range(COUNT):
            family = i % len(TEMPLATES)
            language, template = TEMPLATES[family]
            for attempt in range(10_000):
                text, entities = render(template)
                normalized = " ".join(text.casefold().split())
                if normalized not in seen:
                    break
            else:
                raise RuntimeError(f"Unique generation exhausted for template {family}")
            seen.add(normalized)
            previous = 0
            for entity in entities:
                start, end = entity["start"], entity["end"]
                assert previous <= start < end <= len(text)
                assert entity["type"] in schema and text[start:end].strip() == text[start:end]
                previous = end
                types[entity["type"]] += 1
            negatives += not entities
            languages[language] += 1
            families[family] += 1
            record = {"id": f"fin:{i}", "family_id": f"fin:{family}", "language": language, "text": text, "entities": entities}
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"documents={COUNT} unique={len(seen)} families={len(families)} negatives={negatives}")
    print("languages=" + json.dumps(dict(sorted(languages.items())), ensure_ascii=False))
    print("entity_types=" + json.dumps(dict(sorted(types.items())), ensure_ascii=False))


if __name__ == "__main__":
    main()
