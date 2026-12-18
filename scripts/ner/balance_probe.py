#!/usr/bin/env python3
"""Generate a deterministic, invented NER balance probe, without corpus access."""

import hashlib
import json
import re
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SOURCES = ("extracted/docs/classes.md", "experiments/ner/dual-v3/schema.json")
OUTPUT = ROOT / "experiments/ner/ml_scraber/balance"

# Each row is: type, Russian cue, English cue, three Russian-context values,
# three English-context values. All strings below were invented for this probe.
# Numeric identifiers are deliberately non-operational fixtures, not validated
# credentials. Reserved domains, documentation IPs and fictional phones are used.
SPEC = """
ФАМИЛИЯ|фамилия человека|person's surname|Туманцев;Листогоров;Звонарева|Mistvale;Leafbrook;Cloudmere
ИМЯ|личное имя человека|person's given name|Мирослава;Тихон;Лада|Elara;Orin;Nella
ОТЧЕСТВО|отчество человека|person's Russian patronymic|Тихоновна;Миронович;Ладиславовна|Tikhonovna;Mironovich;Ladislavovna
ДАТА_РОЖДЕНИЯ|дата рождения человека|person's date of birth|17.04.1993;06.09.1988;23.02.1996|1991-08-14;1987-11-26;1994-06-03
МЕСТО_РОЖДЕНИЯ|место рождения человека|person's birthplace|посёлок Туманная Заводь;город Листоград;село Звонкие Ключи|Mistvale village;Cloudmere town;Leafbrook settlement
ЛОГИН|логин пользователя|user login|mist_fixture_a;leaf_fixture_b;cloud_fixture_c|test_orin_d;test_elara_e;test_nella_f
ПАРОЛЬ|пароль пользователя|user password|NOT-A-REAL-SECRET!a7;NOT-A-REAL-SECRET!b8;NOT-A-REAL-SECRET!c9|INERT-password!d4;INERT-password!e5;INERT-password!f6
ТОКЕН|токен доступа API пользователя|user API access token|INERT_TEST_TOKEN_aaa;INERT_TEST_TOKEN_bbb;INERT_TEST_TOKEN_ccc|INERT_TEST_TOKEN_ddd;INERT_TEST_TOKEN_eee;INERT_TEST_TOKEN_fff
ГОРОД|город в почтовом адресе|city in the postal address|Туманоград;Листоборск;Звонкоград|Mistvale;Cloudmere;Leafbrook
УЛИЦА|улица в почтовом адресе|street in the postal address|ул. Туманных Фонарей;пер. Листопадный;проспект Звонких Облаков|Mist Lantern Lane;Cloud Loom Road;Leaf Bell Street
ДОМ_КВАРТИРА|дом и квартира в адресе|house and apartment in address|д. 73, кв. 8;д. 92, корп. 4, кв. 6;д. 51, стр. 2, кв. 9|house 64, apartment 7;building 83, flat 12;house 47, unit 5
ИНДЕКС|почтовый индекс адреса|postal code in address|000017;000028;000039|000041;000052;000063
СТРАНА|страна в адресе|country in address|Норвегия;Исландия;Португалия|Norway;Iceland;Portugal
МЕСТОПОЛОЖЕНИЕ|регион пребывания человека|person's current region|Туманная долина;Листовые холмы;Звонкая низина|Mist Valley;Leaf Hills;Cloud Basin
СЧЕТ|личный банковский счёт|personal bank account number|40817000000000000017;40817000000000000028;40817000000000000039|40817000000000000041;40817000000000000052;40817000000000000063
КАРТА_PAN|номер банковской карты|payment card PAN|0000 0000 0000 0017;0000 0000 0000 0028;0000 0000 0000 0039|0000 0000 0000 0041;0000 0000 0000 0052;0000 0000 0000 0063
КАРТА_CVV|код CVV банковской карты|card verification code CVV|017;028;039|041;052;063
КАРТА_PIN|PIN банковской карты|bank card PIN|0017;0028;0039|0041;0052;0063
КАРТА_СРОК|срок действия банковской карты|bank card expiry|04/31;09/32;02/33|08/34;11/35;06/36
БИК|БИК банка|Russian bank BIK|000000017;000000028;000000039|000000041;000000052;000000063
БАНК|название банка|bank name|Банк Туманных Парусов;Банк Листовых Огней;Банк Звонких Мостов|Mist Sail Bank;Leaf Lantern Bank;Cloud Bridge Bank
РАСЧЕТНЫЙ_СЧЕТ|расчётный счёт организации|company settlement account|40702000000000000017;40702000000000000028;40702000000000000039|40702000000000000041;40702000000000000052;40702000000000000063
КОРР_СЧЕТ|корреспондентский счёт банка|bank correspondent account|30101000000000000017;30101000000000000028;30101000000000000039|30101000000000000041;30101000000000000052;30101000000000000063
IBAN|международный банковский счёт IBAN|international bank account IBAN|ZZ00 0000 0000 0017;ZZ00 0000 0000 0028;ZZ00 0000 0000 0039|ZZ00 0000 0000 0041;ZZ00 0000 0000 0052;ZZ00 0000 0000 0063
SWIFT|SWIFT банка|bank SWIFT code|MISTZZ00AAA;LEAFZZ00BBB;CLODZZ00CCC|SAILZZ00DDD;LOOMZZ00EEE;BELLZZ00FFF
ЭСП|номер электронного средства платежа|electronic payment instrument number|000-0000000017;000-0000000028;000-0000000039|000-0000000041;000-0000000052;000-0000000063
VIN|VIN транспортного средства|vehicle identification number VIN|ZZZ00000000000017;ZZZ00000000000028;ZZZ00000000000039|ZZZ00000000000041;ZZZ00000000000052;ZZZ00000000000063
ПТС|серия и номер бумажного ПТС|Russian vehicle passport series and number|00 ТТ 000017;00 ТТ 000028;00 ТТ 000039|00 TT 000041;00 TT 000052;00 TT 000063
ГОСНОМЕР|госномер автомобиля|Russian vehicle registration plate|Т017ТТ 00;Т028ТТ 00;Т039ТТ 00|Т041ТТ 00;Т052ТТ 00;Т063ТТ 00
ОСАГО|номер полиса ОСАГО|Russian compulsory motor insurance policy|ТТТ-0000000017;ТТТ-0000000028;ТТТ-0000000039|ТТТ-0000000041;ТТТ-0000000052;ТТТ-0000000063
ВУ_СЕРИЯ|серия водительского удостоверения|Russian driving licence series|00 17;00 28;00 39|00 41;00 52;00 63
ВУ_НОМЕР|номер водительского удостоверения|Russian driving licence number|000017;000028;000039|000041;000052;000063
ПАСПОРТ_СЕРИЯ|серия внутреннего паспорта РФ|Russian domestic passport series|00 17;00 28;00 39|00 41;00 52;00 63
ПАСПОРТ_НОМЕР|номер внутреннего паспорта РФ|Russian domestic passport number|000017;000028;000039|000041;000052;000063
ПАСПОРТ_КЕМ_ВЫДАН|орган выдачи внутреннего паспорта|domestic passport issuing authority|ОТДЕЛОМ УЧЕБНОГО ОКРУГА ТУМАННЫЙ;ОТДЕЛОМ УЧЕБНОГО ОКРУГА ЛИСТОВЫЙ;ОТДЕЛОМ УЧЕБНОГО ОКРУГА ЗВОНКИЙ|FICTIONAL MIST DISTRICT PASSPORT OFFICE;FICTIONAL LEAF DISTRICT PASSPORT OFFICE;FICTIONAL CLOUD DISTRICT PASSPORT OFFICE
ПАСПОРТ_КОД_ПОДРАЗДЕЛЕНИЯ|код подразделения выдачи паспорта|passport issuing subdivision code|000-017;000-028;000-039|000-041;000-052;000-063
ОРГАНИЗАЦИЯ|название юридического лица|legal entity name|ООО «Туманный Ткацкий Станок»;АО «Листовой Фонарь»;ООО «Звонкий Парус»|Mist Loom Ltd;Leaf Lantern LLC;Cloud Sail Inc
ОТРАСЛЬ|отрасль деятельности компании|company industry|производство учебных макетов;ремонт сценических декораций;изготовление бумажных моделей|educational model manufacturing;stage scenery repair;paper model production
ИНН_ЮЛ|ИНН юридического лица|Russian corporate taxpayer number|0000000017;0000000028;0000000039|0000000041;0000000052;0000000063
ИНН_ФЛ|ИНН физического лица|Russian individual taxpayer number|000000000017;000000000028;000000000039|000000000041;000000000052;000000000063
ОГРН|ОГРН юридического лица|Russian corporate registration number OGRN|0000000000017;0000000000028;0000000000039|0000000000041;0000000000052;0000000000063
СНИЛС|СНИЛС человека|person's Russian pension insurance number|000-000-017 00;000-000-028 00;000-000-039 00|000-000-041 00;000-000-052 00;000-000-063 00
ДОЛЖНОСТЬ|должность сотрудника|employee job title|мастер бумажных моделей;редактор учебных карточек;координатор макетной мастерской|paper model technician;training card editor;model workshop coordinator
ЗАРПЛАТА|зарплата сотрудника|employee salary|73 400 руб./мес.;86 200 руб./мес.;94 600 руб./мес.|4200 USD/month;3700 EUR/month;5100 USD/month
EMAIL|электронная почта пользователя|user email address|mist-fixture@example.invalid;leaf-fixture@example.invalid;cloud-fixture@example.invalid|sail-fixture@example.invalid;loom-fixture@example.invalid;bell-fixture@example.invalid
ТЕЛЕФОН|телефон человека|person's phone number|+1 202 555 0117;+1 202 555 0128;+1 202 555 0139|+1 202 555 0141;+1 202 555 0152;+1 202 555 0163
IP|IP-адрес устройства|device IP address|192.0.2.17;198.51.100.28;203.0.113.39|192.0.2.41;198.51.100.52;2001:db8::63
MAC|MAC-адрес интерфейса|network interface MAC address|02:00:00:00:00:17;02:00:00:00:00:28;02:00:00:00:00:39|02:00:00:00:00:41;02:00:00:00:00:52;02:00:00:00:00:63
URL|URL страницы пользователя|user page URL|https://mist.example.invalid/fixture;https://leaf.example.invalid/demo;https://cloud.example.invalid/mock|https://sail.example.invalid/card;https://loom.example.invalid/profile;https://bell.example.invalid/page
COOKIE|идентифицирующий сессию cookie пользователя|user session identification cookie|session=INERT_mist17;session=INERT_leaf28;session=INERT_cloud39|session=INERT_sail41;session=INERT_loom52;session=INERT_bell63
ГЕОЛОКАЦИЯ|координаты местонахождения человека|person's location coordinates|0.001700, -140.001700;0.002800, -140.002800;0.003900, -140.003900|0.004100, -140.004100;0.005200, -140.005200;0.006300, -140.006300
MIDDLE_NAME|явно указанное дополнительное имя человека, не отчество|person's explicit middle name, not patronymic|Элвин;Роуэн;Мэй|Alwyn;Rowan;Mae
ЗАГРАНПАСПОРТ|серия и номер загранпаспорта РФ|Russian international passport series and number|00 0000017;00 0000028;00 0000039|00 0000041;00 0000052;00 0000063
ИНОСТРАННЫЙ_ПАСПОРТ|номер иностранного паспорта человека|person's foreign passport number|ZZ0000017;ZZ0000028;ZZ0000039|ZZ0000041;ZZ0000052;ZZ0000063
ИНОСТРАННЫЙ_НАЛОГОВЫЙ_ID|личный иностранный налоговый идентификатор|individual foreign tax identification number|ZZ-TAX-000017;ZZ-TAX-000028;ZZ-TAX-000039|ZZ-TAX-000041;ZZ-TAX-000052;ZZ-TAX-000063
ПОЛИС_ОМС|номер полиса ОМС человека|person's Russian compulsory health insurance number|0000000000000017;0000000000000028;0000000000000039|0000000000000041;0000000000000052;0000000000000063
СВИДЕТЕЛЬСТВО_О_РОЖДЕНИИ|серия и номер свидетельства о рождении|birth certificate series and number|I-ТТ 000017;II-ТТ 000028;III-ТТ 000039|IV-ТТ 000041;V-ТТ 000052;VI-ТТ 000063
СТС|серия и номер свидетельства о регистрации ТС|Russian vehicle registration certificate series and number|00 17 000017;00 28 000028;00 39 000039|00 41 000041;00 52 000052;00 63 000063
ID_КЛИЕНТА|идентификатор клиента-физлица|individual customer's identifier|CLIENT-MOCK-017;CLIENT-MOCK-028;CLIENT-MOCK-039|CLIENT-MOCK-041;CLIENT-MOCK-052;CLIENT-MOCK-063
ВОЗРАСТ|возраст человека|person's age|27 лет;36 лет;48 лет|29 years old;43 years old;57 years old
ЗДОРОВЬЕ|диагноз конкретного человека|specific person's diagnosis|сезонный аллергический ринит;лёгкая близорукость;контактный дерматит|seasonal allergic rhinitis;mild myopia;contact dermatitis
РАСОВАЯ_ПРИНАДЛЕЖНОСТЬ|расовая самоидентификация человека|person's explicitly self-declared race|белый;азиат;чернокожий|White;Asian;Black
ЭТНИЧЕСКАЯ_ПРИНАДЛЕЖНОСТЬ|этническая самоидентификация человека|person's explicitly self-declared ethnicity|карел;баск;татарин|Karelian;Basque;Tatar
ПОЛИТИЧЕСКИЕ_ВЗГЛЯДЫ|политические взгляды человека|person's explicitly stated political views|социал-демократические;либеральные;консервативные|social democratic;liberal;conservative
РЕЛИГИОЗНЫЕ_УБЕЖДЕНИЯ|религиозные убеждения человека|person's explicitly stated religious beliefs|буддизм;атеизм;лютеранство|Buddhism;atheism;Lutheranism
ФИЛОСОФСКИЕ_УБЕЖДЕНИЯ|философские убеждения человека|person's explicitly stated philosophical beliefs|стоицизм;прагматизм;экзистенциализм|Stoicism;pragmatism;existentialism
ИНТИМНАЯ_ЖИЗНЬ|добровольно указанная сексуальная ориентация взрослого человека|adult person's voluntarily stated sexual orientation|гетеросексуальная;бисексуальная;асексуальная|heterosexual;bisexual;asexual
БИОМЕТРИЧЕСКИЙ_ОБРАЗЕЦ|значение шаблона отпечатка для установления личности человека|fingerprint template value used to establish a person's identity|INERT-BIOMETRIC-aa17;INERT-BIOMETRIC-bb28;INERT-BIOMETRIC-cc39|INERT-BIOMETRIC-dd41;INERT-BIOMETRIC-ee52;INERT-BIOMETRIC-ff63
КПП_ЮЛ|КПП юридического лица в открытых реквизитах|corporate KPP in public registration details|000000017;000000028;000000039|000000041;000000052;000000063
ОГРНИП|ОГРНИП в открытых реквизитах предпринимателя|sole proprietor's public OGRNIP registration number|000000000000017;000000000000028;000000000000039|000000000000041;000000000000052;000000000000063
"""

TEMPLATES = {
    "calibration": (
        "Учебная анкета вымышленного субъекта: {cue}: {value}. Конец поля.",
        "В синтетическом диалоге спросили «{cue}?», ответ был «{value}».",
        "Макет карточки: [{cue}] = [{value}]; сведения полностью придуманы.",
        "Fictional subject's practice form: {cue}: {value}. End of field.",
        "A synthetic dialogue asked for {cue}; the reply was '{value}'.",
        "Mock card: [{cue}] = [{value}]; all details are invented.",
    ),
    "final": (
        "Для вымышленного участника переписали поле «{cue}» со значением «{value}» в учебный журнал.",
        "В придуманной сцене оператор уточняет: {cue} теперь {value}; проверка завершена.",
        "Синтетическое приложение\n{cue}\t{value}\nЗначение не относится к реальному субъекту.",
        "For an imaginary participant, the {cue} entry reading '{value}' was transcribed into a training ledger.",
        "In a fabricated scene the clerk confirms that {cue} is now {value}; review complete.",
        "Synthetic attachment\n{cue}\t{value}\nThe value does not belong to a real subject.",
    ),
}

# Forty independently authored bilingual negatives per split. These deliberately
# include near misses: other dates, quantities, IDs, topics, and absent fields.
NEGATIVES = {
    "calibration": """
Заказ 000017 ещё собирают.|Order 000017 is still being packed.
Артикул детали 000028 снят с производства.|Part SKU 000028 is discontinued.
Версия движка 2.7.4 готова.|Engine version 2.7.4 is ready.
Сборка программы 41052 прошла тесты.|Software build 41052 passed tests.
Партия бумаги 000039 закончилась.|Paper batch 000039 ran out.
Срок хранения краски: 04/31.|Paint shelf expiry: 04/31.
Дата концерта: 17.04.2031.|Concert date: 2031-04-17.
Длительность записи: 27 минут.|Recording duration: 27 minutes.
Возраст дерева: 36 лет.|The tree is 36 years old.
Цена шкафа: 73400 рублей.|The cabinet costs 73400 rubles.
Бюджет проекта составляет 4200 условных единиц.|Project budget is 4200 arbitrary units.
Размер коробки: 17 на 28 на 39.|Box dimensions are 17 by 28 by 39.
На складе 63 упаковки.|There are 63 packages in storage.
Температура воды 29 градусов.|Water temperature is 29 degrees.
Страница учебника 173 посвящена формулам.|Textbook page 173 covers formulas.
Глава IV объясняет алгоритм.|Chapter IV explains the algorithm.
Ошибка компиляции E0041 повторилась.|Compiler error E0041 recurred.
Контрольная сумма файла: aa17bb28.|File checksum: aa17bb28.
UUID задания не является идентификатором клиента.|A task UUID is not a customer identifier.
Одноразовый код подтверждения SMS: 0052.|One-time SMS confirmation code: 0052.
Код краски: 000-063.|Paint code: 000-063.
Номер билета на спектакль: 000041.|Theatre ticket number: 000041.
Номер полки: 000052.|Shelf number: 000052.
Имя переменной counter не является именем человека.|Variable name counter is not a person's name.
Поле фамилии оставлено пустым.|The surname field was left blank.
Пароль не указан.|No password was supplied.
Токен доступа удалён без отображения.|The access token was removed without display.
Адрес электронной почты отсутствует.|The email address is absent.
Телефон не предоставлен.|No phone number was provided.
Тема статьи: сезонный аллергический ринит.|Article topic: seasonal allergic rhinitis.
Лекция посвящена буддизму, не вере слушателей.|The lecture concerns Buddhism, not listeners' beliefs.
Книга сравнивает стоицизм и прагматизм.|The book compares Stoicism and pragmatism.
Семинар обсуждает либеральные идеи без персональных анкет.|The seminar discusses liberal ideas without personal profiles.
Музей показывает историю этнических орнаментов.|The museum shows the history of ethnic ornaments.
Словарь определяет расовую терминологию.|The dictionary defines racial terminology.
Статья посвящена сексуальной ориентации в целом.|The article discusses sexual orientation in general.
На рисунке показан отпечаток, шаблона идентификации нет.|The drawing shows a fingerprint, with no identification template.
Голос в фильме обработан фильтром.|The voice in the film was filtered.
ДНК обсуждается в учебнике без данных людей.|DNA is discussed in the textbook without people's data.
Лицо куклы нарисовано акварелью.|The doll's face is painted in watercolor.
""",
    "final": """
Отгрузке присвоен номер 000064.|Shipment reference 000064 was assigned.
Каталожный номер болта: 000075.|Bolt catalogue number: 000075.
Релиз библиотеки: 8.6.2.|Library release: 8.6.2.
Номер ревизии платы: 52063.|Circuit board revision: 52063.
Серия ткани: 000086.|Fabric production series: 000086.
Годность герметика истекает 09/32.|Sealant expiry is 09/32.
Открытие выставки запланировано на 06.09.2032.|Exhibition opening is scheduled for 2032-09-06.
Таймер духовки установлен на 43 минуты.|The oven timer is set for 43 minutes.
Мосту 57 лет после постройки.|The bridge is 57 years old.
Стоимость принтера: 86200 рублей.|The printer costs 86200 rubles.
Грант на оборудование равен 3700 условных единиц.|The equipment grant is 3700 arbitrary units.
Длина панели: 48 сантиметров.|Panel length: 48 centimetres.
Остаток плитки: 92 штуки.|Tile stock remaining: 92 pieces.
Давление в трубе: 6 бар.|Pipe pressure: 6 bar.
Упражнение 284 требует доказательства.|Exercise 284 asks for a proof.
Приложение VI содержит графики.|Appendix VI contains graphs.
Предупреждение линтера W0075 можно исправить.|Linter warning W0075 can be fixed.
Хеш сборочного артефакта: dd41ee52.|Build artifact hash: dd41ee52.
Идентификатор процесса не относится к клиенту.|A process identifier does not identify a customer.
Код получения посылки: 0086, это не PIN карты.|Parcel collection code: 0086, not a card PIN.
Код оттенка лака: 000-097.|Varnish shade code: 000-097.
Номер места в зрительном зале: 64.|Auditorium seat number: 64.
Номер ящика с инструментами: 75.|Toolbox number: 75.
Название функции render не обозначает человека.|Function name render does not denote a person.
Дополнительное имя в бланк не внесли.|No middle name was entered on the form.
Данные загранпаспорта скрыты полностью.|International passport details are completely hidden.
Значение cookie не было записано.|The cookie value was not recorded.
URL не передан приложению.|No URL was passed to the application.
Координаты отсутствуют в отчёте.|Coordinates are missing from the report.
Заголовок главы: контактный дерматит.|Chapter heading: contact dermatitis.
Экспозиция объясняет лютеранство без сведений о посетителях.|The exhibit explains Lutheranism without visitor data.
Эссе посвящено экзистенциализму, автор не сообщает убеждения.|The essay concerns existentialism; the author states no beliefs.
Учебный план включает историю консерватизма.|The syllabus includes the history of conservatism.
На плакате сравнивают языковые семьи, не происхождение людей.|The poster compares language families, not people's origins.
Исследование обсуждает расовые категории без участников.|The study discusses racial categories without participants.
Брошюра объясняет асексуальность без личных историй.|The brochure explains asexuality without personal histories.
Отпечаток ботинка на глине не является биометрическим шаблоном.|A boot impression in clay is not a biometric template.
Синтезатор воспроизводит звук без идентификации говорящего.|The synthesizer plays audio without speaker identification.
Схема молекулы ДНК взята из учебной иллюстрации.|The DNA molecule diagram is an educational illustration.
Маска робота напоминает лицо, личности за ней нет.|The robot mask resembles a face, with no person behind it.
""",
}


def encoded(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")


def main():
    # These are the only input files opened. No existing output is read.
    source_bytes = {name: (ROOT / name).read_bytes() for name in SOURCES}
    schema = json.loads(source_bytes[SOURCES[1]])
    official = set(re.findall(r"`([^`]+)`", source_bytes[SOURCES[0]].decode("utf-8")))
    assert official == {label for label, meta in schema.items() if meta["official"]}
    specs = [line.split("|") for line in SPEC.strip().splitlines()]
    assert len(specs) == len(schema) == 70
    assert {row[0] for row in specs} == set(schema)
    assert set(TEMPLATES["calibration"]).isdisjoint(TEMPLATES["final"])

    outputs = {}
    summaries = {}
    all_texts = set()
    for split, templates in TEMPLATES.items():
        rows = []
        for label, ru_cue, en_cue, ru_values, en_values in specs:
            values = ru_values.split(";") + en_values.split(";")
            assert len(values) == len(set(values)) == 6, label
            for index, (template, value) in enumerate(zip(templates, values)):
                language = "ru" if index < 3 else "en"
                cue = ru_cue if language == "ru" else en_cue
                before, after = template.split("{value}")
                prefix = before.format(cue=cue)
                text = prefix + value + after.format(cue=cue)
                start = len(prefix)
                rows.append({
                    "id": f"{split}-{label}-{index + 1}",
                    "split": split,
                    "language": language,
                    "template_id": f"{split}-positive-{index + 1}",
                    "synthetic": True,
                    "text": text,
                    "entities": [{"start": start, "end": start + len(value),
                                  "label": label, "text": value}],
                })
        negatives = NEGATIVES[split].strip().splitlines()
        assert len(negatives) == 40
        for index, pair in enumerate(negatives):
            texts = pair.split("|")
            assert len(texts) == 2
            for language, text in zip(("ru", "en"), texts):
                rows.append({
                    "id": f"{split}-negative-{index + 1}-{language}",
                    "split": split,
                    "language": language,
                    "template_id": f"{split}-negative-{index + 1}-{language}",
                    "synthetic": True,
                    "text": text,
                    "entities": [],
                })
        counts = Counter()
        for row in rows:
            assert row["text"] not in all_texts, row["id"]
            all_texts.add(row["text"])
            for entity in row["entities"]:
                assert 0 <= entity["start"] < entity["end"] <= len(row["text"])
                assert row["text"][entity["start"]:entity["end"]] == entity["text"]
                counts[entity["label"]] += 1
        assert counts == Counter({label: 6 for label in schema})
        assert len({row["id"] for row in rows}) == len(rows) == 500
        outputs[f"{split}.jsonl"] = b"".join(encoded(row) for row in rows)
        summaries[split] = {
            "rows": len(rows), "positive_rows": 420, "negative_rows": 80,
            "types": len(counts), "entities": sum(counts.values()),
            "per_type": dict(sorted(counts.items())),
            "languages": dict(Counter(row["language"] for row in rows)),
        }

    manifest = {
        "generator": "scripts/ner/balance_probe.py",
        "generation": "deterministic handwritten invented fixtures; no model, detector, corpus, network, randomness, or existing output input",
        "sources": [{"path": name, "sha256": hashlib.sha256(data).hexdigest()}
                    for name, data in source_bytes.items()],
        "taxonomy": {"types": 70, "official": len(official), "extensions": 70 - len(official)},
        "format": {"entities": "flat label/start/end/text spans", "offsets": "zero-based half-open Unicode code points"},
        "safety": "No real subject records. Identifiers are intentionally inert and may fail checksums/issuance rules. Credentials and biometrics are nonfunctional. Domains are .invalid, IPs documentation ranges, phones NANP 555-01xx. Sensitive traits are explicit fictional adult self-reports, never inferred.",
        "split_policy": "Disjoint context templates and globally unique texts. The six entity surface forms per type are deliberately shared across splits; this is a context-balance probe, not a held-out-entity benchmark.",
        "templates": TEMPLATES,
        "checks": {"unique_texts": len(all_texts), "duplicate_texts": 0,
                   "invalid_offsets": 0, "missing_types": 0,
                   "shared_context_templates": 0},
        "outputs": {name: {"sha256": hashlib.sha256(data).hexdigest(),
                           "bytes": len(data), **summaries[name.removesuffix(".jsonl")]}
                    for name, data in outputs.items()},
    }
    # Fingerprint the running implementation, not any historical probe.
    manifest["generator_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for name, data in outputs.items():
        (OUTPUT / name).write_bytes(data)
    (OUTPUT / "manifest.json").write_bytes(encoded(manifest))
    print(json.dumps({split: {key: value for key, value in summary.items() if key != "per_type"}
                      for split, summary in summaries.items()}, sort_keys=True))


if __name__ == "__main__":
    main()
