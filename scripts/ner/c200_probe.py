#!/usr/bin/env python3
"""Build a deterministic, synthetic support-request NER probe, without datasets."""

import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SPLITS = ("cal", "dev", "blind")

# Each row is a real support intent, not an arbitrary paraphrase/family number.
# No intent is reused in another split. The first three requests are Russian.
CONTEXTS = (
    (
        ("new-hire-setup", "Не удаётся завершить анкету нового сотрудника: {field}. Помогите сохранить."),
        ("courier-profile", "Курьерская служба отклонила мой профиль: {field}. Что исправить в форме?"),
        ("rental-application", "В заявке на аренду не проходит проверка: {field}. Помогите отправить заявку."),
        ("membership-enrollment", "My membership enrollment is stuck with {field}. Can support check the form?"),
        ("supplier-registration", "Please unblock my supplier registration; the rejected field is {field}."),
        ("travel-reimbursement", "My travel reimbursement form won't save {field}. Please check the validation."),
    ),
    (
        ("archive-migration", "После переноса архива неверно отображается {field}. Помогите восстановить поле."),
        ("duplicate-record-merge", "При объединении дублей потерялось поле: {field}. Как вернуть его в карточку?"),
        ("signed-form-correction", "Нужна правка подписанной анкеты: {field}. Откройте редактирование, пожалуйста."),
        ("data-export", "My personal data export omits {field}. Please fix the export mapping."),
        ("mobile-sync", "The mobile app won't sync {field}. Can you check this field on the server?"),
        ("backup-restore", "After restoring my backup, I cannot see {field}. Please check the restored record."),
    ),
    (
        ("deletion-audit", "В отчёте об удалении всё ещё видно {field}. Проверьте, почему запись осталась."),
        ("screen-reader", "Экранный диктор пропускает поле: {field}. Помогите сделать анкету доступной."),
        ("print-preview", "При печати заявления обрезается {field}. Исправьте, пожалуйста, шаблон печати."),
        ("language-switch", "Switching the form language hides {field}. Please investigate the translation view."),
        ("offline-draft", "My offline draft drops {field} when I reconnect. Please recover the draft field."),
        ("delegated-access", "My authorized assistant cannot edit {field}. Please check the delegated permissions."),
    ),
)

WORDS = (
    ("Луновей", "Тихозор", "Ветролад", "Снеголист", "Звездолуг", "Ручьесвет"),
    ("Меднозвон", "Ясноплёс", "Искролесь", "Облакодар", "Светоярь", "Кедровей"),
    ("Перлолад", "Заревод", "Шелкореч", "Росолесь", "Североцвет", "Верескозор"),
)
LATIN = (
    ("lunavey", "tihozor", "vetrolad", "snegolist", "zvezdolug", "ruchesvet"),
    ("mednozvon", "yasnoplyos", "iskroles", "oblakodar", "svetoyar", "kedrovey"),
    ("perlolad", "zarevod", "shelkorech", "rosoles", "severotsvet", "vereskozor"),
)
NAMES = (
    ("Арина", "Богдан", "Василиса", "Глеб", "Дарина", "Елисей"),
    ("Жанна", "Захар", "Инга", "Клим", "Лада", "Мирон"),
    ("Нелли", "Остап", "Полина", "Ренат", "Снежана", "Тихон"),
)
PATRONYMICS = (
    ("Аркадьевна", "Борисович", "Валерьевна", "Георгиевич", "Даниловна", "Евсеевич"),
    ("Захаровна", "Ильич", "Кирилловна", "Львович", "Максимовна", "Никитич"),
    ("Олеговна", "Павлович", "Романовна", "Савельевич", "Тимофеевна", "Фёдорович"),
)
COUNTRIES = (
    ("Россия", "Казахстан", "Армения", "Serbia", "Mongolia", "Georgia"),
    ("Беларусь", "Узбекистан", "Кыргызстан", "Portugal", "Finland", "Austria"),
    ("Таджикистан", "Азербайджан", "Турция", "Norway", "Iceland", "Slovenia"),
)
INDUSTRIES = (
    ("производство керамики", "ремонт велосипедов", "издание книг", "textile manufacturing", "furniture restoration", "tea packaging"),
    ("переработка стекла", "разработка игр", "выращивание грибов", "solar panel assembly", "marine equipment repair", "paper recycling"),
    ("производство игрушек", "пошив обуви", "обслуживание лифтов", "acoustic engineering", "seed processing", "ceramic filtration"),
)
JOBS = (
    ("инженер по испытаниям", "диспетчер склада", "редактор каталога", "payroll analyst", "equipment planner", "quality inspector"),
    ("мастер переплётного участка", "лаборант оптики", "технолог покраски", "accessibility tester", "inventory auditor", "training coordinator"),
    ("наладчик станков", "реставратор тканей", "дизайнер упаковки", "release manager", "safety instructor", "procurement specialist"),
)

# Labels establish the role of otherwise ambiguous values (e.g. account type,
# geographic field, salary vs. price, card PIN vs. one-time confirmation code).
FIELDS = {
    "ФАМИЛИЯ": ("фамилия", "surname"),
    "ИМЯ": ("имя", "given name"),
    "ОТЧЕСТВО": ("отчество", "patronymic"),
    "ДАТА_РОЖДЕНИЯ": ("дата рождения", "date of birth"),
    "МЕСТО_РОЖДЕНИЯ": ("место рождения", "place of birth"),
    "ЛОГИН": ("логин", "account login"),
    "ПАРОЛЬ": ("пароль", "password"),
    "ТОКЕН": ("ключ доступа API", "API access token"),
    "ГОРОД": ("город в адресе", "address city"),
    "УЛИЦА": ("улица в адресе", "address street"),
    "ДОМ_КВАРТИРА": ("дом и квартира", "building and apartment"),
    "ИНДЕКС": ("почтовый индекс", "postal code"),
    "СТРАНА": ("страна проживания", "country of residence"),
    "МЕСТОПОЛОЖЕНИЕ": ("регион проживания", "region of residence"),
    "СЧЕТ": ("личный банковский счёт", "personal Russian bank account"),
    "КАРТА_PAN": ("номер банковской карты", "bank card number"),
    "КАРТА_CVV": ("код CVC банковской карты", "card CVV"),
    "КАРТА_PIN": ("PIN банковской карты", "bank card PIN"),
    "КАРТА_СРОК": ("срок действия банковской карты", "card expiry"),
    "БИК": ("БИК банка", "Russian bank BIK"),
    "БАНК": ("название банка", "bank name"),
    "РАСЧЕТНЫЙ_СЧЕТ": ("расчётный счёт организации", "company settlement account"),
    "КОРР_СЧЕТ": ("корреспондентский счёт банка", "bank correspondent account"),
    "IBAN": ("международный счёт IBAN", "IBAN"),
    "SWIFT": ("SWIFT банка", "bank SWIFT code"),
    "ЭСП": ("номер электронного средства платежа", "electronic payment instrument number"),
    "VIN": ("VIN автомобиля", "vehicle VIN"),
    "ПТС": ("серия и номер бумажного ПТС", "paper vehicle passport series and number"),
    "ГОСНОМЕР": ("госномер автомобиля", "Russian vehicle registration plate"),
    "ОСАГО": ("полис ОСАГО", "OSAGO policy"),
    "ВУ_СЕРИЯ": ("серия водительского удостоверения", "driving licence series"),
    "ВУ_НОМЕР": ("номер водительского удостоверения", "driving licence number"),
    "ПАСПОРТ_СЕРИЯ": ("серия паспорта РФ", "Russian passport series"),
    "ПАСПОРТ_НОМЕР": ("номер паспорта РФ", "Russian passport number"),
    "ПАСПОРТ_КЕМ_ВЫДАН": ("кем выдан паспорт РФ", "Russian passport issuing authority"),
    "ПАСПОРТ_КОД_ПОДРАЗДЕЛЕНИЯ": ("код подразделения паспорта РФ", "Russian passport department code"),
    "ОРГАНИЗАЦИЯ": ("название организации", "organization name"),
    "ОТРАСЛЬ": ("отрасль организации", "organization industry"),
    "ИНН_ЮЛ": ("ИНН юридического лица", "legal entity tax ID (INN)"),
    "ИНН_ФЛ": ("ИНН физического лица", "individual tax ID (INN)"),
    "ОГРН": ("ОГРН организации", "company OGRN"),
    "СНИЛС": ("СНИЛС", "SNILS"),
    "ДОЛЖНОСТЬ": ("должность сотрудника", "employee job title"),
    "ЗАРПЛАТА": ("ежемесячная зарплата", "monthly employee salary"),
    "EMAIL": ("электронная почта", "email"),
    "ТЕЛЕФОН": ("контактный телефон", "contact phone"),
    "IP": ("IP устройства", "device IP"),
    "MAC": ("MAC сетевого адаптера", "network adapter MAC"),
    "URL": ("ссылка на страницу профиля", "profile URL"),
    "COOKIE": ("cookie сессии", "session cookie"),
    "ГЕОЛОКАЦИЯ": ("координаты местоположения", "geographic coordinates"),
}


def inn_checksum(digits, weights):
    return str(sum(int(d) * w for d, w in zip(digits, weights)) % 11 % 10)


def luhn_number(prefix):
    for digit in "0123456789":
        candidate = prefix + digit
        total = 0
        for i, char in enumerate(reversed(candidate)):
            value = int(char) * (2 if i % 2 else 1)
            total += value - 9 if value > 9 else value
        if total % 10 == 0:
            return candidate
    raise AssertionError("Luhn construction failed")


def values(split_index, index):
    """Independent value namespaces; identities, institutions and towns invented."""
    s, i = split_index, index
    n = 210 + 300 * s + i
    word, latin = WORDS[s][i], LATIN[s][i]
    ru = i < 3
    tax10 = f"{n}471820"  # Nine digits before the legal-entity check digit.
    tax10 += inn_checksum(tax10, (2, 4, 10, 3, 5, 9, 4, 6, 8))
    tax12 = f"{n}5839201"
    tax12 += inn_checksum(tax12, (7, 2, 4, 10, 3, 5, 9, 4, 6, 8))
    tax12 += inn_checksum(tax12, (3, 7, 2, 4, 10, 3, 5, 9, 4, 6, 8))
    ogrn = f"1{n}34829017"
    ogrn += str(int(ogrn) % 11 % 10)
    snils = f"{n}627493"
    check = sum(int(d) * w for d, w in zip(snils, range(9, 0, -1)))
    check = (check % 101) % 100
    pan = luhn_number(f"400000{n}761842")
    bban = f"{n}06473{i:010d}"
    iban_check = 98 - int(bban + "131400") % 97
    iban = f"DE{iban_check:02d}{bban}"
    return {
        "ФАМИЛИЯ": word + ("ова" if i % 2 == 0 else "ов"),
        "ИМЯ": NAMES[s][i],
        "ОТЧЕСТВО": PATRONYMICS[s][i],
        "ДАТА_РОЖДЕНИЯ": f"{11 + i:02d}.{2 + s:02d}.{1981 + s * 9 + i}",
        "МЕСТО_РОЖДЕНИЯ": f"посёлок {word}бор" if ru else f"{latin.title()} Grove",
        "ЛОГИН": f"{latin}_desk_{n}",
        "ПАРОЛЬ": f"Q!{latin.title()}#{n}z",
        "ТОКЕН": f"sk_synth_{latin}_{n}b7f4c9d2a6e8",
        "ГОРОД": f"г. {word}град" if ru else f"{latin.title()}haven",
        "УЛИЦА": f"ул. {word}ная" if ru else f"{latin.title()} Lane",
        "ДОМ_КВАРТИРА": f"д. {n}, корп. {s + 1}, кв. {31 + i}" if ru else f"building {n}, unit {41 + i}",
        "ИНДЕКС": f"{n}073",
        "СТРАНА": COUNTRIES[s][i],
        "МЕСТОПОЛОЖЕНИЕ": f"{word}ская область" if ru else f"{latin.title()} District",
        "СЧЕТ": f"40817810{n}00000{n}9",
        "КАРТА_PAN": " ".join(pan[j:j + 4] for j in range(0, len(pan), 4)),
        "КАРТА_CVV": str(n),
        "КАРТА_PIN": f"{n}7",
        "КАРТА_СРОК": f"{i + 1:02d}/{28 + s:02d}",
        "БИК": f"04{n}7812",
        "БАНК": f"АО «{word} Банк»" if ru else f"{latin.title()} Synthetic Bank",
        "РАСЧЕТНЫЙ_СЧЕТ": f"40702810{n}00000{n}8",
        "КОРР_СЧЕТ": f"30101810{n}00000{n}7",
        "IBAN": " ".join(iban[j:j + 4] for j in range(0, len(iban), 4)),
        "SWIFT": f"Q{chr(65 + s)}{chr(65 + i)}ZDE{n % 100:02d}XXX",
        "ЭСП": f"{n}-7304628{n}",
        "VIN": f"XZZ{s + 2}{n}AB7C{n}628",
        "ПТС": f"{21 + s} УТ {n}846",
        "ГОСНОМЕР": f"А{n}КМ {21 + s}",
        "ОСАГО": f"ТТТ-{n}4927{n}",
        "ВУ_СЕРИЯ": f"{21 + s} {31 + i}",
        "ВУ_НОМЕР": f"{n}924",
        "ПАСПОРТ_СЕРИЯ": f"{51 + s} {41 + i}",
        "ПАСПОРТ_НОМЕР": f"{n}638",
        "ПАСПОРТ_КЕМ_ВЫДАН": f"ОТДЕЛОМ МВД ПО {word.upper()}СКОМУ РАЙОНУ",
        "ПАСПОРТ_КОД_ПОДРАЗДЕЛЕНИЯ": f"{n}-047",
        "ОРГАНИЗАЦИЯ": f"ООО «{word} Мастерская»" if ru else f"{latin.title()} Workshop LLC",
        "ОТРАСЛЬ": INDUSTRIES[s][i],
        "ИНН_ЮЛ": tax10,
        "ИНН_ФЛ": tax12,
        "ОГРН": ogrn,
        "СНИЛС": f"{snils[:3]}-{snils[3:6]}-{snils[6:]} {check:02d}",
        "ДОЛЖНОСТЬ": JOBS[s][i],
        "ЗАРПЛАТА": f"{n} 450 руб./мес." if ru else f"RUB {n},650 per month",
        "EMAIL": f"{latin}.{n}@support-{SPLITS[s]}.example.invalid",
        # Reserved fictional UK drama numbers, partitioned by split.
        "ТЕЛЕФОН": f"+44 1632 960{110 + s * 200 + i:03d}",
        "IP": f"{('192.0.2', '198.51.100', '203.0.113')[s]}.{31 + i}",
        "MAC": f"02:{32 + s:02x}:{48 + i:02x}:6a:7b:8c",
        "URL": f"https://{latin}.{SPLITS[s]}.example.invalid/profile/{n}",
        "COOKIE": f"sid_{latin}=synth{n}d8e6f4a2b9c7",
        "ГЕОЛОКАЦИЯ": f"{44 + s}.{n}731, {63 + s}.{n}892",
    }


# Lookalikes with explicitly non-entity meanings. No actual network addresses,
# people, companies, payment credentials or other official entities occur here.
NEGATIVE_TOPICS = (
    (
        ("login-otp", "одноразовый код входа {v} не принимается", "the one-time login code {v} is rejected", "{n}417"),
        ("order-reference", "заказ с номером {v} не открывается", "order reference {v} won't open", "{n}835"),
        ("software-build", "сборка приложения {v} зависает", "application build {v} freezes", "v{n}.17.4"),
        ("delivery-day", "плановая дата доставки {v} сбрасывается", "the scheduled delivery date {v} resets", "{day}.04.2031"),
        ("theme-color", "цвет темы {v} не сохраняется", "theme color {v} won't save", "#{n}abc"),
        ("catalog-sku", "артикул товара {v} исчез из каталога", "product SKU {v} disappeared from the catalog", "SKU-{n}-MX"),
        ("invoice-total", "сумма покупки {v} посчитана дважды", "purchase total {v} was counted twice", "{n},80"),
        ("warehouse-count", "остаток {v} штук показан неверно", "stock quantity {v} units is displayed incorrectly", "{n}"),
        ("uptime-display", "счётчик работы {v} часов обнулился", "the uptime counter of {v} hours reset", "{n}"),
        ("manual-pagination", "страница руководства {v} не печатается", "manual page {v} won't print", "{n}"),
    ),
    (
        ("parcel-tracking", "трек посылки {v} не обновляется", "parcel tracking reference {v} won't update", "PKG-{n}-RS"),
        ("router-model", "модель роутера {v} отсутствует в списке", "router model {v} is missing from the list", "RX-{n}-Pro"),
        ("appointment-slot", "время записи {v} недоступно", "appointment time {v} cannot be selected", "14:{minute}"),
        ("discount-rate", "скидка {v} процентов не применяется", "discount rate {v} percent is not applied", "{day}"),
        ("basket-quantity", "в корзине не меняется количество {v} упаковок", "basket quantity {v} packs cannot be changed", "{n}"),
        ("public-promotion", "общедоступный промокод {v} не даёт скидку", "public promotional code {v} gives no discount", "SALE{n}OFF"),
        ("video-resolution", "разрешение видео {v} не поддерживается", "video resolution {v} is unsupported", "{n}0x720"),
        ("chart-point", "точка графика затрат x={v} пропала", "cost chart point x={v} disappeared", "{n}.25"),
        ("food-expiry", "срок годности товара {v} не печатается на этикетке", "product best-before date {v} won't print on the label", "{day}.08.2033"),
        ("book-isbn", "книга с ISBN {v} не находится", "the book with ISBN {v} cannot be found", "978-1-{n}-62849-7"),
    ),
    (
        ("support-ticket", "обращение {v} пропало из очереди", "support ticket {v} disappeared from the queue", "REQ-{n}-Q"),
        ("seat-selection", "место {v} в вагоне нельзя выбрать", "carriage seat {v} cannot be selected", "{day}Б"),
        ("sensor-temperature", "датчик показывает {v} градусов вместо прочерка", "the sensor shows {v} degrees instead of a dash", "{day}.5"),
        ("media-timecode", "видеоплеер застревает на отметке {v}", "the video player gets stuck at timecode {v}", "00:{minute}:17"),
        ("game-score", "игровой счёт {v} не попал в таблицу", "game score {v} is absent from the scoreboard", "{n}"),
        ("display-part", "запчасть дисплея с кодом {v} не добавляется", "display spare part code {v} cannot be added", "PN-{n}-LCD"),
        ("attachment-size", "вложение размером {v} килобайт не загружается", "an attachment of {v} kilobytes won't upload", "{n}"),
        ("course-unit", "учебный модуль {v} не отмечен пройденным", "course unit {v} is not marked complete", "U{n}"),
        ("printer-error", "принтер выдаёт ошибку {v} при подаче бумаги", "the printer reports paper-feed error {v}", "E{n}"),
        ("table-cell", "ячейка таблицы {v} не пересчитывается", "spreadsheet cell {v} won't recalculate", "AB{n}"),
    ),
)
NEGATIVE_REQUESTS = (
    "Помогите разобраться: {issue}.",
    "Проверьте, пожалуйста: {issue}.",
    "Нужна помощь, {issue}.",
    "Подскажите, что исправить: {issue}.",
    "Не могу закончить работу: {issue}. Помогите, пожалуйста.",
    "Please investigate: {issue}.",
    "Could support check why {issue}?",
    "I need help because {issue}.",
    "Please fix this: {issue}.",
    "Can you help? In my test, {issue}.",
)


def build(types):
    documents, expectations = {}, {}
    for s, split in enumerate(SPLITS):
        rows, expected = [], {}
        for i, (intent, context) in enumerate(CONTEXTS[s]):
            pool = values(s, i)
            assert pool.keys() == types.keys(), "Value generators differ from official schema"
            for type_index, label in enumerate(types):
                value = pool[label]
                field_label = FIELDS[label][i >= 3]
                prefix, suffix = context.split("{field}")
                prefix += field_label + ": "
                text = prefix + value + suffix
                row_id = f"c200-{split}-p{type_index:02d}-{i}"
                rows.append({
                    "id": row_id,
                    "family_id": f"support/{intent}",
                    "text": text,
                    "entities": [{"start": len(prefix), "end": len(prefix) + len(value), "type": label}],
                })
                expected[row_id] = value
        for topic_index, (intent, ru, en, pattern) in enumerate(NEGATIVE_TOPICS[s]):
            for i, request in enumerate(NEGATIVE_REQUESTS):
                value = pattern.format(n=240 + s * 300 + i, day=10 + i, minute=20 + i)
                issue = (ru if i < 5 else en).format(v=value)
                rows.append({
                    "id": f"c200-{split}-n{topic_index:02d}-{i}",
                    "family_id": f"support/{intent}",
                    "text": request.format(issue=issue),
                    "entities": [],
                })
        documents[split], expectations[split] = rows, expected
    return documents, expectations


def validate(documents, expectations, types):
    ids, texts = set(), set()
    split_families, split_values = {}, {}
    report = {}
    for split, rows in documents.items():
        counts, languages = Counter(), Counter()
        families, pool = set(), set()
        negatives = 0
        positive_languages = {label: Counter() for label in types}
        for row in rows:
            assert set(row) == {"id", "family_id", "text", "entities"}
            assert row["id"] not in ids, "Duplicate ID"
            ids.add(row["id"])
            normalized = " ".join(row["text"].casefold().split())
            assert normalized not in texts, "Duplicate text"
            texts.add(normalized)
            families.add(row["family_id"])
            assert 0 < len(row["text"]) <= 350, "Not a short request"
            # The first character belongs to the request template, not its value.
            language = "ru" if re.match(r"[А-Яа-яЁё]", row["text"]) else "en_or_mixed"
            languages[language] += 1
            previous_end, spans = 0, set()
            for entity in row["entities"]:
                assert set(entity) == {"start", "end", "type"}
                start, end, label = entity["start"], entity["end"], entity["type"]
                assert type(start) is int and type(end) is int
                assert label in types and 0 <= start < end <= len(row["text"])
                assert start >= previous_end and (start, end) not in spans
                previous_end = end
                spans.add((start, end))
                value = row["text"][start:end]
                assert value == expectations[split][row["id"]], "Span/value mismatch"
                assert row["text"].count(value) == 1, "Ambiguous repeated value"
                assert value.casefold() not in pool, "Reused entity value"
                pool.add(value.casefold())
                counts[label] += 1
                positive_languages[label][language] += 1
            if not row["entities"]:
                negatives += 1
        assert set(counts) == set(types) and min(counts.values()) >= 6
        assert negatives == 100 and len(rows) == 406
        assert all(c["ru"] >= 3 and c["en_or_mixed"] >= 3 for c in positive_languages.values())
        assert json.loads(json.dumps(rows, ensure_ascii=False)) == rows
        split_families[split], split_values[split] = families, pool
        report[split] = {
            "documents": len(rows), "positive_documents": len(rows) - negatives,
            "hard_negative_documents": negatives, "official_types": len(counts),
            "entities": sum(counts.values()), "per_type_min": min(counts.values()),
            "per_type_max": max(counts.values()), "context_families": len(families),
            "unique_values": len(pool), "languages": dict(languages),
        }
    for i, left in enumerate(SPLITS):
        for right in SPLITS[i + 1:]:
            assert split_families[left].isdisjoint(split_families[right]), "Context leakage"
            assert split_values[left].isdisjoint(split_values[right]), "Value leakage"
    return {
        "splits": report, "total_documents": len(ids),
        "total_entities": sum(r["entities"] for r in report.values()),
        "unique_ids_and_texts": True, "valid_unique_nonoverlapping_bounds": True,
        "disjoint_context_families": True, "disjoint_value_pools": True,
        "synthetic_only": True,
    }


def main():
    classes = (ROOT / "extracted/docs/classes.md").read_text(encoding="utf-8")
    schema = json.loads((ROOT / "experiments/ner/dual-v3/schema.json").read_text(encoding="utf-8"))
    types = {label: spec for label, spec in schema.items() if spec.get("official") is True}
    documented = set(re.findall(r"\(`([^`]+)`\)", classes))
    assert len(types) == 51 and set(types) == documented == set(FIELDS)
    documents, expectations = build(types)
    report = validate(documents, expectations, types)
    output = ROOT / "experiments/ner/ml_scraber/c200"
    output.mkdir(parents=True, exist_ok=True)
    for split, rows in documents.items():
        with (output / f"{split}.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
