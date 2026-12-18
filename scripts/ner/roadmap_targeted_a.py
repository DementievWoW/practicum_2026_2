#!/usr/bin/env python3
"""Generate deterministic, fictional role-sensitive NER examples."""
import json
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "experiments/ner/ml_scraber/roadmap/targeted-a.jsonl"

# The leading 000 makes these account numbers and vehicle identifiers fictional;
# they are not intended to pass banking or vehicle-identifier validation.
FAMILIES = [
    ("personal-statement", "Выписка физлица: банковский счёт {p}; учебный пример.", ("p",)),
    ("personal-refund", "Refund to individual's bank account {p}; fictional test record.", ("p",)),
    ("personal-payroll", "Для зачисления зарплаты сотруднику указан личный банковский счёт {p}.", ("p",)),
    ("personal-deposit", "Договор вклада: account number {p}; владелец — физическое лицо.", ("p",)),
    ("personal-later", "Номер {p} записан в карточке. Ниже уточнение: это банковский счёт физлица, не счёт организации.", ("p",)),
    ("personal-support", "Support ticket: {p} is the customer's personal bank account, not a card number.", ("p",)),
    ("personal-transfer", "Получатель перевода — частное лицо; его bank account: {p}.", ("p",)),
    ("personal-table", "Форма возврата | тип владельца: физлицо | номер банковского счёта: {p}.", ("p",)),
    ("business-invoice", "Реквизиты поставщика-юрлица: расчётный счёт {b}; образец для теста.", ("b",)),
    ("business-contract", "Contract payment details: corporate settlement account {b}.", ("b",)),
    ("business-entrepreneur", "ИП указал р/с {b} для оплаты поставки; данные вымышлены.", ("b",)),
    ("business-later", "В поле номера стоит {b}. Примечание в конце: это расчётный счёт организации, а не физлица.", ("b",)),
    ("business-tender", "Заявка на тендер: номер {b}; назначение поля — расчётный банковский счёт участника-юрлица.", ("b",)),
    ("business-ledger", "Vendor onboarding | account {b} | owner type: company | settlement account.", ("b",)),
    ("business-rent", "Арендодатель, юридическое лицо, принимает платежи на расчётный счёт {b}.", ("b",)),
    ("business-export", "Оплата по invoice: {b} — рублёвый расчётный счёт компании-получателя.", ("b",)),
    ("correspondent-clearing", "Банк указывает корреспондентский счёт {c} для межбанковских расчётов.", ("c",)),
    ("correspondent-routing", "Clearing instructions: correspondent bank account {c}; synthetic specimen.", ("c",)),
    ("correspondent-form", "Банковские реквизиты: к/с {c}; не клиентский расчётный счёт.", ("c",)),
    ("correspondent-later", "В строке 2 приведён {c}. Примечание: это корреспондентский счёт банка, не счёт клиента.", ("c",)),
    ("correspondent-directory", "Bank directory entry | account {c} | role: correspondent account of the bank.", ("c",)),
    ("correspondent-transfer", "Для межбанковского перевода применить корсчёт банка {c}.", ("c",)),
    ("vehicle-service", "Заказ-наряд на автомобиль: VIN {v}; идентификатор тестовый.", ("v",)),
    ("vehicle-registration", "Vehicle registration draft | vehicle identification number: {v}.", ("v",)),
    ("vehicle-inspection", "Осмотр машины: номер кузова в поле VIN — {v}; данные стенда.", ("v",)),
    ("vehicle-later", "Код {v} внесён в карточку. Далее поясняется: это идентификационный номер транспортного средства (VIN).", ("v",)),
    ("vehicle-insurance", "Insurance quotation: {v} identifies the insured vehicle; field type is VIN.", ("v",)),
    ("vehicle-recall", "Сервисная кампания: vehicle VIN={v}; проверка выполнена на макете.", ("v",)),
    ("vehicle-parts", "Parts request for the vehicle identified by VIN {v}; no real vehicle is referenced.", ("v",)),
    ("vehicle-handover", "Акт передачи: идентификатор транспортного средства {v}, поле VIN.", ("v",)),
    ("contrast-bank-roles", "Платёж: личный счёт физлица {p}; расчётный счёт юрлица {b}; корсчёт банка {c}.", ("p", "b", "c")),
    ("contrast-delayed-roles", "Первый номер {b}, второй {c}. Первый — р/с компании; второй — корреспондентский счёт банка.", ("b", "c")),
    ("contrast-vehicle-account", "Заявка: счёт физлица {p}; VIN автомобиля {v}. Оба значения вымышлены.", ("p", "v")),
    ("contrast-swapped-roles", "Сначала {c}, затем {p}: это корсчёт банка и личный банковский счёт соответственно.", ("c", "p")),
    ("negative-invoice", "Счёт на оплату № {n} означает номер документа, не номер банковского счёта.", ()),
    ("negative-order", "Order reference {n} is an internal order ID, not a bank account.", ()),
    ("negative-shipment", "Код отправления {n}; это идентификатор посылки, не банковские реквизиты.", ()),
    ("negative-counter", "Счёт матча: {n} — искусственная строка табло, не финансовый счёт.", ()),
    ("negative-product", "Product serial {x} belongs to a fictional appliance, not a vehicle VIN.", ()),
    ("negative-part", "Маркировка детали {x} — артикул запчасти, не идентификатор автомобиля.", ()),
    ("negative-database", "Database row key {x}; despite its length this is not a VIN or vehicle identifier.", ()),
    ("negative-later", "Код {x} приведён выше. В конце уточнение: это номер партии ткани, не VIN.", ()),
    ("negative-account-word", "Account {n} is a game score identifier, not a financial account number.", ()),
    ("negative-vin-word", "Слово VIN в инструкции обозначает входное напряжение; значение {n} — номер измерения.", ()),
]
TYPES = {"p": "СЧЕТ", "b": "РАСЧЕТНЫЙ_СЧЕТ", "c": "КОРР_СЧЕТ", "v": "VIN"}


def build(index, family, template, annotated):
    # Distinct fixed-width synthetic values, with invalid identifying prefixes.
    values = {
        "p": f"0001{index:016d}",
        "b": f"0002{index:016d}",
        "c": f"0003{index:016d}",
        "v": f"000TESTAAA{index:07d}",
        "n": f"0009{index:016d}",
        "x": f"000FAKEBBB{index:07d}",
    }
    text = ""
    entities = []
    import string
    for literal, field, spec, conversion in string.Formatter().parse(template):
        text += literal
        if field is not None:
            value = values[field]
            start = len(text)
            text += value
            if field in annotated:
                entities.append({"start": start, "end": len(text), "type": TYPES[field]})
    return {"id": f"target-a-{index:04d}", "text": text,
            "family_id": f"target-a-{family}", "entities": entities}


def main():
    records = [build(i, *FAMILIES[i % len(FAMILIES)]) for i in range(2500)]
    assert len({r["id"] for r in records}) == 2500
    assert len({r["text"] for r in records}) == 2500
    counts = Counter()
    for record in records:
        for entity in record["entities"]:
            assert 0 <= entity["start"] < entity["end"] <= len(record["text"])
            value = record["text"][entity["start"]:entity["end"]]
            assert value.startswith("000")
            assert len(value) == (17 if entity["type"] == "VIN" else 20)
            counts[entity["type"]] += 1
    assert set(counts) == set(TYPES.values())
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("x", encoding="utf-8", newline="\n") as out:
        for record in records:
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(json.dumps({"records": len(records), "unique_texts": len({r['text'] for r in records}),
                      "families": len({r['family_id'] for r in records}),
                      "empty_entities": sum(not r['entities'] for r in records),
                      "entities_by_type": dict(sorted(counts.items())),
                      "bounds_valid": True}, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
