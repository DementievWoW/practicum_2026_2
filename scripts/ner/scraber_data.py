"""Deterministic, taxonomy-only candidate-reclassification fixtures.

Run from any directory: python scripts/ner/scraber_data.py
Only classes.md is read. No detector, control, or previous corpus is loaded.
Offsets are Python/Unicode code-point offsets with exclusive ends.
"""

import argparse
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "extracted/docs/classes.md"
OUTPUT = ROOT / "experiments/ner/ml_scraber/data"
SEED = "scraber-taxonomy-only-v1"

# Labels and domain contexts are authored from the taxonomy, not recognizers.
# Each row: type, field label, narrative predicate, eight safe synthetic values.
CATALOG = [
    ("ФАМИЛИЯ", "Фамилия", "носит фамилию", "Макеткин|Образцова|Тестов|Черновикова|Пробников|Эскизова|Сценариев|Шаблонова"),
    ("ИМЯ", "Имя", "отзывается на имя", "Арина|Тимофей|Вера|Лев|Нина|Марк|Алла|Платон"),
    ("ОТЧЕСТВО", "Отчество", "указал отчество", "Львович|Марковна|Платонович|Тимофеевна|Ильич|Олеговна|Романович|Петровна"),
    ("ДАТА_РОЖДЕНИЯ", "Дата рождения", "родился в дату", "12.03.1985|29.02.2000|04.11.1992|17.06.1978|23.01.2001|08.09.1988|31.12.1999|15.07.1964"),
    ("МЕСТО_РОЖДЕНИЯ", "Место рождения", "родился в месте", "г. Макетоград|посёлок Эскизный|город Примерск|село Черновое|г. Тестовск|деревня Пробная|посёлок Образцовый|город Сценариев"),
    ("ЛОГИН", "Логин", "входит под именем", "demo_reader_01|sandbox.writer|fixture-user|mock_operator|example_guest|test.viewer|sample_admin|fictional_bot"),
    ("ПАРОЛЬ", "Пароль", "для входа использует учебный пароль", "DEMO_ONLY!Aa01|NOT_A_SECRET#02|FICTIONAL!Bb03|UNUSABLE#Cc04|SAMPLE_ONLY!05|MOCK_SECRET#06|NO_ACCOUNT!07|TRAINING#Dd08"),
    ("ТОКЕН", "Токен доступа", "передаёт в качестве учебного API-токена", "DEMO_ONLY_token_0001|DEMO_ONLY_token_0002|DEMO_ONLY_token_0003|DEMO_ONLY_token_0004|DEMO_ONLY_token_0005|DEMO_ONLY_token_0006|DEMO_ONLY_token_0007|DEMO_ONLY_token_0008"),
    ("ГОРОД", "Город доставки", "в адресе доставки указал город", "Макетоград|Примерск|Тестовск|Эскизный|Черновикск|Пробинск|Образцовск|Сценариев"),
    ("УЛИЦА", "Улица доставки", "в адресе доставки указал улицу", "ул. Макетная|проспект Пробный|пер. Эскизный|бульвар Шаблонный|ул. Черновая|проезд Тестовый|набережная Примерная|площадь Образцовая"),
    ("ДОМ_КВАРТИРА", "Дом и квартира", "в адресе записал дом и квартиру", "д. 1, кв. 8|д. 24, корп. 2, кв. 5|д. 7А, кв. 11|д. 3, стр. 1, пом. 4|д. 12, кв. 40|д. 6Б, кв. 2|д. 9, корп. 3, кв. 18|д. 31, кв. 6"),
    ("ИНДЕКС", "Почтовый индекс", "для почтового адреса указал индекс", "000001|000002|000003|000004|000005|000006|000007|000008"),
    ("СТРАНА", "Гражданство", "в графе гражданства указал", "Россия|Казахстан|Беларусь|Армения|Сербия|Канада|Франция|Германия"),
    ("МЕСТОПОЛОЖЕНИЕ", "Место встречи", "назначил встречу в месте", "Макетная область|Примерский край|Тестовая долина|Эскизный район|Черновой округ|Пробная бухта|Образцовый остров|Сценарный мыс"),
    ("СЧЕТ", "Личный банковский счёт", "для личного банковского счёта записал", "40817810000000000001|40817810000000000002|40817810000000000003|40817810000000000004|40817810000000000005|40817810000000000006|40817810000000000007|40817810000000000008"),
    ("КАРТА_PAN", "Тестовый PAN карты", "для номера тестовой банковской карты указал", "4111 1111 1111 1111|5555 5555 5555 4444|378282246310005|6011 1111 1111 1117|4000 0000 0000 0002|4242 4242 4242 4242|5105 1051 0510 5100|4012 8888 8888 1881"),
    ("КАРТА_CVV", "CVV2 учебной карты", "кодом проверки учебной карты назвал", "000|001|002|003|004|005|006|007"),
    ("КАРТА_PIN", "PIN учебной карты", "для PIN банковской карты выбрал", "0000|0001|0002|0003|0004|0005|0006|0007"),
    ("КАРТА_СРОК", "Срок действия карты", "для окончания действия учебной карты записал", "01/28|02/29|03/30|04/31|05/32|06/33|11/34|12/35"),
    ("БИК", "БИК банка", "для банковского идентификационного кода записал", "000000001|000000002|000000003|000000004|000000005|000000006|000000007|000000008"),
    ("БАНК", "Название банка", "назвал обслуживающий банк", "АО Банк Макетный|Банк Примерный|АО Банк Эскиз|Банк Тестовый|АО Банк Черновик|Банк Пробный|АО Банк Образец|Банк Сценарный"),
    ("РАСЧЕТНЫЙ_СЧЕТ", "Расчётный счёт организации", "для расчётного счёта компании записал", "40702810000000000001|40702810000000000002|40702810000000000003|40702810000000000004|40702810000000000005|40702810000000000006|40702810000000000007|40702810000000000008"),
    ("КОРР_СЧЕТ", "Корреспондентский счёт банка", "для корреспондентского счёта банка записал", "30101810000000000001|30101810000000000002|30101810000000000003|30101810000000000004|30101810000000000005|30101810000000000006|30101810000000000007|30101810000000000008"),
    ("IBAN", "IBAN", "международным номером учебного счёта назвал", "GB82 WEST 1234 5698 7654 32|DE89 3704 0044 0532 0130 00|FR14 2004 1010 0505 0001 3M02 606|ES91 2100 0418 4502 0005 1332|NL91 ABNA 0417 1643 00|CH93 0076 2011 6238 5295 7|BE68 5390 0754 7034|IT60 X054 2811 1010 0000 0123 456"),
    ("SWIFT", "SWIFT/BIC", "международным кодом вымышленного банка назвал", "DEMOZZ00XXX|MOCKZZ01XXX|TESTZZ02XXX|FAKEZZ03XXX|DEMOZZ04|MOCKZZ05|TESTZZ06|FAKEZZ07"),
    ("ЭСП", "Номер ЭСП", "номером электронного средства платежа назвал", "000-0000000001|000-0000000002|000-0000000003|000-0000000004|000-0000000005|000-0000000006|000-0000000007|000-0000000008"),
    ("VIN", "VIN автомобиля", "идентификатором учебного автомобиля назвал", "ZZZ00000000000001|ZZZ00000000000002|ZZZ00000000000003|ZZZ00000000000004|ZZZ00000000000005|ZZZ00000000000006|ZZZ00000000000007|ZZZ00000000000008"),
    ("ПТС", "Номер ПТС", "для паспорта транспортного средства записал", "00 АА 000001|00 АБ 000002|00 АВ 000003|00 АЕ 000004|00 АК 000005|00 АМ 000006|00 АН 000007|00 АО 000008"),
    ("ГОСНОМЕР", "Госномер автомобиля", "регистрационным знаком учебного автомобиля назвал", "А001АА 00|В002ВВ 00|Е003ЕЕ 00|К004КК 00|М005ММ 00|Н006НН 00|О007ОО 00|Р008РР 00"),
    ("ОСАГО", "Номер полиса ОСАГО", "номером учебного полиса ОСАГО назвал", "ААС-0000000001|ААС-0000000002|ААС-0000000003|ААС-0000000004|ААС-0000000005|ААС-0000000006|ААС-0000000007|ААС-0000000008"),
    ("ВУ_СЕРИЯ", "Серия водительского удостоверения", "для серии водительского удостоверения записал", "00 АА|00 АБ|00 АВ|00 АЕ|00 АК|00 АМ|00 АН|00 АО"),
    ("ВУ_НОМЕР", "Номер водительского удостоверения", "номером водительского удостоверения назвал", "000001|000002|000003|000004|000005|000006|000007|000008"),
    ("ПАСПОРТ_СЕРИЯ", "Серия паспорта РФ", "для серии внутреннего паспорта записал", "00 01|00 02|00 03|00 04|00 05|00 06|00 07|00 08"),
    ("ПАСПОРТ_НОМЕР", "Номер паспорта РФ", "для номера внутреннего паспорта записал", "000001|000002|000003|000004|000005|000006|000007|000008"),
    ("ПАСПОРТ_КЕМ_ВЫДАН", "Кем выдан паспорт РФ", "органом выдачи паспорта назвал", "УЧЕБНЫМ ОТДЕЛОМ МВД ПО МАКЕТОГРАДУ|МАКЕТНЫМ ОТДЕЛОМ УФМС|ТЕСТОВЫМ ОТДЕЛОМ МВД|ПРОБНЫМ ОТДЕЛОМ УФМС|ОТДЕЛОМ МВД ПО ПРИМЕРСКУ (МАКЕТ)|ОТДЕЛОМ УФМС ПО ЭСКИЗНОМУ РАЙОНУ (МАКЕТ)|ОБРАЗЦОВЫМ ОТДЕЛОМ МВД (МАКЕТ)|СЦЕНАРНЫМ ОТДЕЛОМ МВД (МАКЕТ)"),
    ("ПАСПОРТ_КОД_ПОДРАЗДЕЛЕНИЯ", "Код подразделения выдачи паспорта", "кодом подразделения выдачи паспорта назвал", "000-001|000-002|000-003|000-004|000-005|000-006|000-007|000-008"),
    ("ОРГАНИЗАЦИЯ", "Название организации", "небанковскую организацию назвал", "ООО «Макетный Контур»|АО «Пробный Эскиз»|ООО «Тестовая Линия»|АНО «Черновой Проект»|ООО «Образцовый Куб»|АО «Сценарный Лист»|ООО «Примерный Вектор»|АНО «Учебный Мост»"),
    ("ОТРАСЛЬ", "Отрасль организации", "сферой деятельности компании назвал", "разработка программного обеспечения|производство мебели|грузовые перевозки|издательское дело|пищевая промышленность|строительство|сельское хозяйство|розничная торговля"),
    ("ИНН_ЮЛ", "ИНН юридического лица", "налоговым номером организации назвал", "0000000001|0000000002|0000000003|0000000004|0000000005|0000000006|0000000007|0000000008"),
    ("ИНН_ФЛ", "ИНН физического лица", "личным налоговым номером назвал", "000000000001|000000000002|000000000003|000000000004|000000000005|000000000006|000000000007|000000000008"),
    ("ОГРН", "ОГРН организации", "регистрационным номером организации назвал", "1000000000001|1000000000002|1000000000003|1000000000004|1000000000005|1000000000006|1000000000007|1000000000008"),
    ("СНИЛС", "СНИЛС", "номером индивидуального лицевого счёта назвал", "000-000-001 00|000-000-002 00|000-000-003 00|000-000-004 00|000-000-005 00|000-000-006 00|000-000-007 00|000-000-008 00"),
    ("ДОЛЖНОСТЬ", "Должность сотрудника", "работает в должности", "инженер по испытаниям|аналитик данных|руководитель смены|редактор|бухгалтер|архивариус|технолог|менеджер проекта"),
    ("ЗАРПЛАТА", "Зарплата сотрудника", "получает заработную плату", "75 000 руб./мес.|82 500 рублей в месяц|120 000 RUB/месяц|64 000 руб. ежемесячно|93 000 рублей/мес.|110 000 RUB в месяц|58 000 руб./месяц|140 000 рублей ежемесячно"),
    ("EMAIL", "Электронная почта", "для электронной переписки использует", "reader@example.com|writer@example.net|demo@example.org|sample@example.com|mock@example.net|fixture@example.org|guest@example.com|operator@example.net"),
    ("ТЕЛЕФОН", "Номер телефона", "для телефонной связи использует", "+1 202-555-0101|+1 202-555-0102|+1 212-555-0103|+1 212-555-0104|+1 310-555-0105|+1 310-555-0106|+1 415-555-0107|+1 415-555-0108"),
    ("IP", "IP-адрес устройства", "сетевым адресом тестового устройства назвал", "192.0.2.1|192.0.2.42|198.51.100.8|203.0.113.17|2001:db8::1|2001:db8::42|198.51.100.99|203.0.113.200"),
    ("MAC", "MAC-адрес интерфейса", "аппаратным адресом учебного интерфейса назвал", "02:00:00:00:00:01|02:00:00:00:00:02|06:00:00:00:00:03|0A:00:00:00:00:04|02:00:00:00:00:05|06:00:00:00:00:06|0A:00:00:00:00:07|0E:00:00:00:00:08"),
    ("URL", "URL страницы", "ссылкой на учебную страницу назвал", "https://example.com/demo|https://example.net/help|https://example.org/mock|https://demo.invalid/page|http://example.com/test|https://example.net/a?mode=demo|https://example.org/fixture|https://sample.invalid/index"),
    ("COOKIE", "Cookie сессии", "для идентификации учебной сессии использует cookie", "demo_session=DEMO_ONLY_01|mock_user=FICTIONAL_02|test_sid=UNUSABLE_03|fixture_session=DEMO_04|demo_session=DEMO_ONLY_05|mock_user=FICTIONAL_06|test_sid=UNUSABLE_07|fixture_session=DEMO_08"),
    ("ГЕОЛОКАЦИЯ", "Координаты точки", "географическими координатами учебной точки назвал", "0.000100, -140.000100|0.000200, -140.000200|-0.000300, -140.000300|0.000400, -140.000400|-0.000500, -140.000500|0.000600, -140.000600|-0.000700, -140.000700|0.000800, -140.000800"),
]

# Entire communicative situations, not random record assignments, are held out.
# Braces delimit only the insertion point; annotation never uses value search.
FRAMES = {
    "fit": [
        ("intake_form", "Учебная анкета. {label}: {value}. Внутренний номер бланка: {decoy}."),
        ("support_dialogue", "Учебный диалог. Посетитель {predicate} {value}. Консультант отметил номер обращения {decoy}."),
        ("migration_log", "Журнал переноса макета: {label}: {value}; порядковый номер операции: {decoy}."),
        ("editorial_note", "Редактор вымышленной истории отметил, что персонаж {predicate} {value}; тираж черновика составил {decoy} экземпляров."),
    ],
    "calibration": [
        ("proofreading_workshop", "Практикум корректоров, учебная карточка: {label}: {value}; число печатных знаков: {decoy}."),
    ],
    "dev": [
        ("museum_audio_rehearsal", "Репетиция аудиогида о вымышленном экспонате: герой {predicate} {value}. Инвентарный номер стенда: {decoy}."),
    ],
}
NEGATIVES = {
    "fit": ["В макете фамилия не заполнена; номер бланка {d}.", "Тираж черновика: {d} экземпляров. Личных сведений здесь нет.", "Версия макета: 12.03.1985; это не дата рождения.", "Код партии: 770-093. Это маркировка деталей, не код органа выдачи."],
    "calibration": ["Корректор проверил {d} печатных знаков; все персональные поля пусты.", "На практикуме обсуждали слово «пароль», но сам пароль не приводили.", "Размер страницы: 1234 на 5678 точек; платёжных реквизитов нет.", "Корректура: «дата рождения: [удалено]». Значение отсутствует."],
    "dev": ["В репетиции аудиогида упомянуто {d} экспонатов, без сведений о людях.", "Номер стенда: 40817810000000000001; это не банковский реквизит.", "Экспозиция объясняет термины «ИНН», «СНИЛС» и «ОГРН» без значений.", "На стенде поле «телефон» закрыто словом [скрыто]."],
}


def encoded(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def generate():
    taxonomy = SOURCE.read_bytes()
    classes = re.findall(r"\(`([^`]+)`\)", taxonomy.decode("utf-8"))
    assert len(classes) == len(set(classes)) == 51
    assert [row[0] for row in CATALOG] == classes, "Catalog must match taxonomy exactly"
    artifacts, summaries, all_ids, all_texts, split_groups = {}, {}, set(), set(), {}
    for split, frames in FRAMES.items():
        rows, expected, groups, counts = [], {}, set(), dict.fromkeys(classes, 0)
        for class_index, (kind, label, predicate, raw_values) in enumerate(CATALOG):
            values = raw_values.split("|")
            assert len(values) == len(set(values)) == 8
            for frame_index, (family, template) in enumerate(frames):
                group = f"{family}/{kind}"
                groups.add(group)
                for variant, value in enumerate(values):
                    active_template = template
                    if split == "calibration" and variant % 2:
                        active_template = "На практикуме корректор прочитал, что вымышленный участник {predicate} {value}. Число печатных знаков: {decoy}."
                    elif split == "dev" and variant % 2:
                        active_template = "Аудиогид зачитывает учебную табличку экспоната: {label}: {value}; инвентарный номер стенда: {decoy}."
                    # Different deterministic pairings of values and nearby decoys.
                    decoy = str(100000 + (class_index * 137 + variant * 31 + frame_index * 17) % 900000)
                    prefix, suffix = active_template.split("{value}")
                    context = {"label": label, "predicate": predicate, "decoy": decoy}
                    prefix, suffix = prefix.format(**context), suffix.format(**context)
                    text = prefix + value + suffix
                    record_id = f"{split}-{class_index:02d}-{frame_index}-{variant}"
                    start = len(prefix)
                    row = {"id": record_id, "text": text, "family_id": group,
                           "entities": [{"start": start, "end": start + len(value), "type": kind}]}
                    expected[record_id] = value
                    rows.append(row)
        for index in range(64 if split == "fit" else 16):
            template = NEGATIVES[split][index % len(NEGATIVES[split])]
            rows.append({"id": f"{split}-negative-{index:03d}",
                         "text": template.format(d=700001 + index) + f" Учебный дубль {index + 1}.",
                         "family_id": f"{split}_negative_{index % len(NEGATIVES[split])}", "entities": []})
        # Stable hash ordering prevents class blocks without RNG/version dependence.
        rows.sort(key=lambda row: digest((SEED + row["id"]).encode()))
        for row in rows:
            assert set(row) == {"id", "text", "family_id", "entities"}
            assert row["id"] not in all_ids and row["text"] not in all_texts
            all_ids.add(row["id"])
            all_texts.add(row["text"])
            last_end = 0
            for entity in row["entities"]:
                assert set(entity) == {"start", "end", "type"}
                start, end = entity["start"], entity["end"]
                assert 0 <= last_end <= start < end <= len(row["text"])
                assert row["text"][start:end] == expected[row["id"]]
                assert entity["type"] in counts
                counts[entity["type"]] += 1
                last_end = end
        target = 32 if split == "fit" else 8
        assert set(counts.values()) == {target}
        groups.update(row["family_id"] for row in rows)
        split_groups[split] = groups
        blob = b"".join(encoded(row) for row in rows)
        # Verify the serialized contract too, before any file is written.
        assert [json.loads(line) for line in blob.splitlines()] == rows
        artifacts[f"{split}.jsonl"] = blob
        summaries[split] = {"rows": len(rows), "positive_rows": sum(counts.values()),
                            "negative_rows": sum(not row["entities"] for row in rows),
                            "entities_by_type": counts, "frame_groups": sorted(groups),
                            "positive_frames_per_class": len(frames), "bytes": len(blob),
                            "sha256": digest(blob)}
    for left, groups in split_groups.items():
        for right, other in split_groups.items():
            assert left == right or groups.isdisjoint(other), "Frame leakage"
    # Also check parent contexts: class suffixes must not hide shared templates.
    parent_groups = [{group.split("/")[0] for group in groups} for groups in split_groups.values()]
    assert all(not a & b for i, a in enumerate(parent_groups) for b in parent_groups[i + 1:])
    manifest = {
        "schema_version": 1, "seed": SEED, "generator": "scripts/ner/scraber_data.py",
        "source": {"path": "extracted/docs/classes.md", "sha256": digest(taxonomy)},
        "class_count": len(classes), "classes": classes, "splits": summaries,
        "offsets": "Unicode code points; zero-based; end exclusive",
        "validation": {"bounds": True, "exact_span_values": True, "class_coverage": True,
                       "disjoint_family_ids": True, "disjoint_parent_contexts": True,
                       "unique_ids_and_texts": True, "serialized_round_trip": True},
        "safety": [
            "All people, organizations, addresses and credential associations are fictional.",
            "Secrets are obvious DEMO/UNUSABLE strings; no credentials are attached to a real service.",
            "Network values use example.com/net/org, .invalid, RFC 5737 and RFC 3849 ranges.",
            "Phones use NANP fictional 555-0100..0199; MACs are locally administered unicast.",
            "PANs and IBANs are published test/example values, never real account associations.",
            "Other document and bank identifiers are format-only fictional values, not issued records; checksums are not promised.",
            "No official reserved allocation is claimed for domestic document identifiers.",
        ],
        "design": {"fit_frames_per_class": 4, "fit_examples_per_frame": 8,
                   "held_out_frames_per_class_per_split": 1, "held_out_examples_per_class": 8,
                   "text_modes": "Every split has explicit key:value fields, free text, nearby non-entity numeric decoys, and gold-free negatives.",
                   "value_overlap_intentional": "Shared safe values isolate context reclassification; this is not a value-disjoint benchmark.",
                   "negative_policy": "No gold for absent/masked values, terminology, or explicitly non-entity numeric decoys.",
                   "limitations": "Synthetic single-entity positives; not a naturalistic quality estimate or a checksum-validity benchmark."},
    }
    artifacts["manifest.json"] = encoded(manifest)
    return artifacts, manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--emit-patch", action="store_true", help="Print an apply_patch patch instead of writing files")
    parser.add_argument("--verify", action="store_true", help="Verify regenerated artifacts in memory without reading old data")
    args = parser.parse_args()
    assert not (args.emit_patch and args.verify)
    artifacts, manifest = generate()
    # A second independent build verifies byte-for-byte deterministic generation.
    assert artifacts == generate()[0], "Non-deterministic generation"
    if args.emit_patch:
        print("*** Begin Patch")
        for name, blob in artifacts.items():
            print(f"*** Add File: experiments/ner/ml_scraber/data/{name}")
            for line in blob.decode("utf-8").splitlines():
                print("+" + line)
        print("*** End Patch")
        return
    if not args.verify:
        OUTPUT.mkdir(parents=True, exist_ok=True)
        for name, blob in artifacts.items():
            (OUTPUT / name).write_bytes(blob)
    print("Verified bounds, 51-class coverage, unique IDs/texts, disjoint context families, deterministic hashes.")
    for split, stats in manifest["splits"].items():
        print(f"{split}: rows={stats['rows']} positives={stats['positive_rows']} negatives={stats['negative_rows']} per_class={set(stats['entities_by_type'].values()).pop()} sha256={stats['sha256']}")
    print(f"manifest.json: sha256={digest(artifacts['manifest.json'])}")


if __name__ == "__main__":
    main()
