"""Synthetic OCR hard contrasts; no external data or runtime dependencies.

Each family has five authored context pairs and 25 generated literals. OCR
damage is deliberately retained rather than repaired inside entity spans.
All people, places, accounts and credentials belong to fictional fixtures.
"""

import re
from collections import Counter
from collections.abc import Iterator

# (family, positive class, contrast class or None, five paired contexts).
# {v} is the only shared target; other numbers are technical, not entities.
_FAMILIES = (
    ("age_login", "ЛОГИН", None, (
        ("Письмo: графы слиплись userage; для входа user={v}, возраст оставлен пустым.",
         "Письмo: графы слиплись userage; user пуст, возраст заявителя {v} лет."),
        ("Scanned desk note: lоgin {v}; not an age, this is the numeric account name.",
         "Scanned desk note: age {v} years; numeric account name was cropped out."),
        ("OCR анкеты: лoгинвозраст {v} / не указан; первая ячейка нужна для sign-in.",
         "OCR анкеты: лoгинвозраст не указан / {v}; вторая ячейка означает полные годы."),
        ("Dear trainee, в скане 'имя входа' стало 'имявхода': {v}; это user, не годы.",
         "Dear trainee, в скане 'полных лет' стало 'полныхлет': {v}; user не заполнен."),
        ("Таблица без сетки: credential user {v} затем age blank; пароль на другом листе.",
         "Таблица без сетки: credential user blank затем age {v}; это возраст, не credential."),
    )),
    ("age_apartment", "ДОМ_КВАРТИРА", None, (
        ("В конверте OCR съел двоеточие: квартира {v}; строка возраста перечёркнута.",
         "В конверте OCR съел двоеточие: возраст {v} лет; строка квартиры перечёркнута."),
        ("Delivery slip, aрt {v}; the resident's age was not requested. Street strip missing.",
         "Delivery slip, age {v}; the resident's apartment was not recovered. Street strip missing."),
        ("Анкетa жильца: кввозраст {v} / пусто. Число относится к жилому помещению.",
         "Анкетa жильца: кввозраст пусто / {v}. Число относится к полным годам."),
        ("Please resend: OCR 'помещение' распалось; адресная квартира {v}, а не возраст.",
         "Please resend: OCR 'совершеннолетний' распалось; человеку {v} лет, а не номер квартиры."),
        ("Скан письма: доставить в квартиру {v}; ни улица, ни дом в обрезке не видны.",
         "Скан письма: получателю исполнилось {v}; ни улица, ни квартира в обрезке не видны."),
    )),
    ("birth_date_build_date", "ДАТА_РОЖДЕНИЯ", None, (
        ("Слипшийся заголовок датарожд: {v}; это день рождения человека, не выпуск бланка.",
         "Слипшийся заголовок датасборки: {v}; это выпуск бланка, не рождение человека."),
        ("Letter OCR: bоrn {v}; the date belongs to the applicant, not the scanner firmware.",
         "Letter OCR: built {v}; the date belongs to scanner firmware, not the applicant."),
        ("DOBbuild после потери вертикали: {v} / пусто. Дата рождения подтверждена текстом письма.",
         "DOBbuild после потери вертикали: пусто / {v}. Дата компиляции подтверждена журналом."),
        ("В учебной анкете рoдился {v}; date stamp справа стёрт, его не восстанавливать.",
         "В учебной ведомости собран {v}; date stamp относится к прибору, анкеты здесь нет."),
        ("Birth field слит с подписью: {v}; речь о рождении, не о дате отправки.",
         "Batch field слит с подписью: {v}; речь о дате отправки, не о рождении."),
    )),
    ("postal_index_buffer", "ИНДЕКС", None, (
        ("Адресный обрывок: пoчт.индекс {v}; город и улица остались за краем скана.",
         "Технический обрывок: размербуфера {v} байт; почтового адреса в письме нет."),
        ("Envelope OCR, роstal code {v}; destination town was cut off.",
         "Profiler OCR, buffer size {v}; destination town is not a field here."),
        ("Колонки индексбайты слиплись: {v} / пусто; заполнен индекс доставки.",
         "Колонки индексбайты слиплись: пусто / {v}; заполнен объём рабочего буфера."),
        ("Please fix scan: индекс для пересылки {v}, это не число распознанных пикселей.",
         "Please fix scan: число распознанных пикселей {v}, это не индекс для пересылки."),
        ("Письмо сортировщику: шестизначный пoчтовый индекс {v}; адресная полоса порвана.",
         "Письмо разработчику: шестизначный лимит массива {v}; адресная полоса отсутствует."),
    )),
    ("passport_series_dimensions", "ПАСПОРТ_СЕРИЯ", None, (
        ("Паспортная таблица: сeрия {v}; пробел между двумя группами OCR всё-таки сохранил.",
         "Чертёжная таблица: размеры {v} мм; знак умножения OCR превратил в пробел."),
        ("Passport OCR: series {v}; number cell torn away, no dimensions in this row.",
         "Drawing OCR: dimensions {v} mm; multiplication sign torn away, no passport row."),
        ("Серияширина: {v} / пусто; левая графа относится к внутреннему паспорту РФ.",
         "Серияширина: пусто / {v}; правая графа хранит ширину и высоту детали."),
        ("Dear clerk, 'серия паспoрта' слепилась: {v}; не считайте это размером фотографии.",
         "Dear clerk, 'размер фото' слепился: {v}; не считайте это серией паспорта."),
        ("Скан заявления: у внутреннего паспорта серия {v}; номер закрыт непрозрачной полосой.",
         "Скан спецификации: у макета две стороны {v} мм; никаких документов личности."),
    )),
    ("passport_driver_number", "ПАСПОРТ_НОМЕР", "ВУ_НОМЕР", (
        ("Письмo: номер паспорта {v}; серия утрачена, водительский раздел пуст.",
         "Письмo: номер водительского удостоверения {v}; серия утрачена, паспортный раздел пуст."),
        ("OCR extract: passport nо {v}; this is the six-digit number, series cropped.",
         "OCR extract: driving licence nо {v}; this is the six-digit number, series cropped."),
        ("ПаспортВУ: {v} / пусто; разделитель потерян, но подпись указывает паспортный номер.",
         "ПаспортВУ: пусто / {v}; разделитель потерян, но подпись указывает номер прав."),
        ("Please retype номер внутреннего паспoрта {v}; не переносить в driver licence.",
         "Please retype номер водительского удостoверения {v}; не переносить в passport."),
        ("Скан анкеты: документ личности, паспорт РФ, номер {v}; соседняя графа стёрта.",
         "Скан анкеты: право управления, водительское удостоверение, номер {v}; соседняя графа стёрта."),
    )),
    ("bik_build_counter", "БИК", None, (
        ("Реквизиты из письма: БИK {v}; банк назван на отсутствующем листе.",
         "Метрики из письма: buildcounter {v}; это число сборок, не банковский код."),
        ("Payment OCR: Russian bank BIK {v}; account column missing.",
         "Pipeline OCR: completed builds {v}; account column does not exist."),
        ("БИКсчётчик без границы: {v} / пусто; заполнен банковский идентификатор.",
         "БИКсчётчик без границы: пусто / {v}; заполнен счётчик обработанных событий."),
        ("Dear cashier, БИK получающего банка {v}; скан сжал заголовок и значение.",
         "Dear engineer, ticks since boot {v}; скан сжал заголовок и значение."),
        ("Таблица перевода: банковский идентификационный кoд {v}; остальное вырезано.",
         "Таблица нагрузки: накопленное число операций {v}; реквизиты сюда не вносились."),
    )),
    ("personal_account_decimal", "СЧЕТ", None, (
        ("Скан письма: счёт физлица {v}; это личный счёт, не реквизиты предприятия.",
         "Скан письма: decimal accumulator {v}; это результат вычисления, не личный счёт."),
        ("OCR bank form: personal account {v}; holder acts as an individual, not a business.",
         "OCR math form: unsigned integer {v}; this is a computed value, not an account."),
        ("Личныйр/с после потери сетки: {v} / пусто; средства физического лица.",
         "Счётрегистр после потери сетки: пусто / {v}; целое значение арифметического регистра."),
        ("Dear operator, личный банковский счёт {v}; ocr смешал латинскую c с русской с.",
         "Dear operator, сумма элементов массива {v}; ocr смешал латинскую c с русской с."),
        ("Ведомость: получатель как физлицо, номер его счётa {v}; не использовать для бизнеса.",
         "Ведомость: результат умножения {v}; это большое целое, не использовать для личных выплат."),
    )),
    ("correspondent_decimal", "КОРР_СЧЕТ", None, (
        ("Банкoвская строка письма: к/с {v}; расчётный счёт клиента не попал в кадр.",
         "Отладочная строка письма: decimal accumulator {v}; это целое число, не счёт."),
        ("Bank letter OCR: correspondent account {v}; bank name strip lost.",
         "Math letter OCR: integer accumulator {v}; bank fields are absent."),
        ("Коррсчётсумма без сетки: {v} / пусто; это корреспондентский счёт банка.",
         "Коррсчётсумма без сетки: пусто / {v}; это сумма значений тестового массива."),
        ("Please restore кoрр. счёт {v}; это реквизит обслуживающего банка.",
         "Please restore big integer {v}; это результат арифметики обслуживающего процесса."),
        ("Скан платежа: корреспондентский счёт бaнка {v}; название банка обрезано.",
         "Скан расчёта: двадцатизначное значение регистра {v}; платёжных реквизитов нет."),
    )),
    ("cvv_count", "КАРТА_CVV", None, (
        ("OCR заметки: CVC кaрты {v}; PAN не переписывали, только проверочный код.",
         "OCR заметки: count строк {v}; PAN не переписывали, платёжных данных здесь нет."),
        ("Card note: СVV {v}; mixed alphabet in heading, security code intact.",
         "Scan note: rows {v}; mixed alphabet in heading, total row count intact."),
        ("CVVколичество слиплись: {v} / пусто; заполнен код подлинности карты.",
         "CVVколичество слиплись: пусто / {v}; заполнено количество отсканированных страниц."),
        ("Dear tester, трёхзначный код на обороте кaрты {v}; это не размер пачки.",
         "Dear tester, трёхзначное количество листов {v}; это не код на обороте карты."),
        ("Таблица оплаты: код CVC2 {v}; прочие реквизиты закрыты, OCR сохранил цифры.",
         "Таблица печати: copies {v}; прочие настройки закрыты, OCR сохранил цифры."),
    )),
    ("pin_otp", "КАРТА_PIN", None, (
        ("Скан инструкции: постоянный PIN кaрты {v}; не одноразовый код из сообщения.",
         "Скан инструкции: одноразовый код из SMS {v}; не постоянный PIN карты."),
        ("Letter OCR: card РIN {v}, used at the ATM; this is not an SMS challenge.",
         "Letter OCR: SMS ОTP {v}, used once to confirm delivery; this is not a card PIN."),
        ("PINсмс без разделителя: {v} / пусто; заполнен постоянный код банковской карты.",
         "PINсмс без разделителя: пусто / {v}; заполнен одноразовый код подтверждения доставки."),
        ("Dear trainee, PIN банковской карты {v}; ocr потерял рамку секретного поля.",
         "Dear trainee, код подтверждения телефона {v}; ocr потерял рамку поля SMS."),
        ("Картoчка упражнения: код для банкомата {v}, постоянный ПИН этой карты.",
         "Картoчка упражнения: код для подтверждения записи {v}, одноразовый SMS, не пароль."),
    )),
    ("card_expiry_fraction", "КАРТА_СРОК", None, (
        ("Скан кaрты: действительна до {v}; OCR оставил косую черту, день не печатался.",
         "Скан расчёта: дробь {v}; OCR оставил косую черту между числителем и знаменателем."),
        ("Payment note: eхpires {v}, month/year on the card; no day component.",
         "Arithmetic note: ratio {v}, numerator/denominator in the proof; no date component."),
        ("Срокдоля слиплись: {v} / пусто; срок окончания действия банковской карты.",
         "Срокдоля слиплись: пусто / {v}; доля принятых образцов, не календарная дата."),
        ("Dear clerk, valid thru {v} на кaрте; это месяц и год, не номер страницы.",
         "Dear clerk, fraction {v} в формуле; это отношение, не срок действия карты."),
        ("Поле EXP банковской кaрты {v}; соседний заголовок распознан как 'ехр'.",
         "Поле share в таблице испытаний {v}; соседний заголовок распознан без сетки."),
    )),
    ("inn_person_counter", "ИНН_ФЛ", None, (
        ("Налоговая анкета: ИHH физлица {v}; буквы заголовка похожи на латиницу.",
         "Нагрузочная анкета: total events {v}; буквы заголовка слиплись, это счётчик."),
        ("OCR tax letter: individual taxpayer INN {v}; not a company field.",
         "OCR load letter: processed bytes {v}; not a taxpayer field."),
        ("ИННобъём без границы: {v} / пусто; заполнен налоговый номер физического лица.",
         "ИННобъём без границы: пусто / {v}; заполнен объём прочитанных байтов."),
        ("Dear operator, ИНH индивидуального предпринимателя {v}; персональный налоговый номер.",
         "Dear operator, accumulated iterations {v}; технический счётчик цикла, не реквизит."),
        ("Скан заявления: ИНН гражданина {v}; остальные поля личности отрезаны.",
         "Скан отчёта: число тактов {v}; остальные поля производительности отрезаны."),
    )),
    ("snils_inventory", "СНИЛС", None, (
        ("Письмo: СНИЛС {v}; пробелы в номере исчезли, дефисы сохранились.",
         "Письмo: артикул крепежа {v}; это складское обозначение, не страховой номер."),
        ("OCR pension form: individual insurance number {v}; check digits remain attached.",
         "OCR stock form: catalog designation {v}; final digits denote the material grade."),
        ("СНИЛСартикул без сетки: {v} / пусто; номер индивидуального лицевого счёта.",
         "СНИЛСартикул без сетки: пусто / {v}; артикул пластикового переходника."),
        ("Dear clerk, страховой номер заявителя {v}; ocr удалил пробел перед контрольной частью.",
         "Dear clerk, складской артикул шайбы {v}; ocr удалил пробел перед вариантом покрытия."),
        ("Учебная ведомость: СНIЛС {v}; заголовок искажён, смысл страхового поля сохранён.",
         "Учебная ведомость: деталь {v}; заголовок искажён, смысл каталожного поля сохранён."),
    )),
    ("address_city_birthplace", "ГОРОД", "МЕСТО_РОЖДЕНИЯ", (
        ("Адрес доставки: гoрод {v}; улица ушла под сгиб, место рождения не спрашивали.",
         "Место рождения: гoрод {v}; адрес ушёл под сгиб, доставку не оформляли."),
        ("OCR envelope: destination city {v}; this is an address field.",
         "OCR biography: birthplace {v}; this is not a delivery address."),
        ("Городрожд без линии: {v} / пусто; первая графа относится к почтовому адресу.",
         "Городрожд без линии: пусто / {v}; вторая графа относится к месту рождения."),
        ("Dear clerk, city in mailing address {v}; OCR потерял разделитель после заголовка.",
         "Dear clerk, city of birth {v}; OCR потерял разделитель после заголовка."),
        ("Письмо для пересылки: населённый пункт адресата {v}; дата рождения не указана.",
         "Письмо для анкеты: населённый пункт рождения {v}; адрес проживания не указан."),
    )),
    ("street_print_title", "УЛИЦА", None, (
        ("Адрес на кoнверте: {v}; номер дома срезан, это название улицы назначения.",
         "Заглавие на кoнверте рукописи: «{v}»; это название рассказа, не адрес."),
        ("Delivery OCR: street {v}; house column missing, retain the street name.",
         "Publishing OCR: story title '{v}'; house column absent, no delivery address."),
        ("Улицазаглавие слиплись: {v} / пусто; заполнена адресная графа.",
         "Улицазаглавие слиплись: пусто / {v}; заполнено название художественного текста."),
        ("Dear courier, улица назначения {v}; ocr съел сокращение перед названием.",
         "Dear editor, название стихотворения «{v}»; ocr съел кавычки в исходном оттиске."),
        ("Скан адресной книги: ул. {v}; это улица, а не заголовок вложенного текста.",
         "Скан оглавления: рассказ «{v}»; это заголовок, а не улица из адресной книги."),
    )),
    ("ip_version", "IP", None, (
        ("Скан письма админа: IP узла {v}; точки уцелели, двоеточие после поля пропало.",
         "Скан письма сборщика: версия пакета {v}; точки уцелели, это четыре компонента версии."),
        ("Network OCR: hоst address {v}; this field is explicitly IPv4.",
         "Release OCR: package version {v}; this field is explicitly a four-part version."),
        ("IPверсия без вертикали: {v} / пусто; адрес сетевого интерфейса.",
         "IPверсия без вертикали: пусто / {v}; версия прошивки, не сетевой адрес."),
        ("Dear operator, назначенный IP {v}; OCR смешал I с l в заголовке.",
         "Dear operator, release version {v}; OCR смешал I с l в заголовке."),
        ("Таблица подключения: адрес устройства IPv4 {v}; маска не попала в скан.",
         "Таблица выпуска: номер версии библиотеки {v}; адресов устройств здесь нет."),
    )),
    ("mac_byte_sequence", "MAC", None, (
        ("Письмо сетевику: МAC интерфейса {v}; OCR сохранил шесть пар байтов.",
         "Письмо программисту: payload bytes {v}; это шесть байтов сообщения, не адрес."),
        ("Adapter OCR: hardware address {v}; colon separators survived.",
         "Parser OCR: six-byte payload {v}; colon separators survived, no hardware identifier."),
        ("MACданные без границы: {v} / пусто; аппаратный адрес сетевой карты.",
         "MACданные без границы: пусто / {v}; фрагмент бинарного сообщения датчика."),
        ("Dear admin, MАC сетевого интерфейса {v}; русская А попала в английский заголовок.",
         "Dear developer, literal byte vector {v}; русская А попала в соседний заголовок."),
        ("Скан инвентаризации: физический адрес адаптера {v}; имя устройства закрыто.",
         "Скан теста парсера: ожидаемая последовательность байтов {v}; это не адрес адаптера."),
    )),
    ("token_ocr_sample", "ТОКЕН", None, (
        ("Письмo интегратора: API key {v}; это секрет доступа к учебному сервису.",
         "Письмo корректора: OCR sample {v}; это бессмысленная строка для проверки шрифта, не ключ."),
        ("Access note OCR: bearer token {v}; use it to authenticate the fixture client.",
         "Typography note OCR: printed glyph sample {v}; it authenticates nothing."),
        ("Ключобразец слиплись: {v} / пусто; заполнен токен авторизации.",
         "Ключобразец слиплись: пусто / {v}; заполнен образец распознавания символов."),
        ("Dear tester, access tоken {v}; латинская o в заголовке заменена кириллической.",
         "Dear tester, OCR glyph sequence {v}; строка напечатана для проверки смешанного алфавита."),
        ("Таблица интеграции: ключ API {v}; скан склеил подпись с секретным полем.",
         "Таблица типографии: шрифтовая проба {v}; скан склеил подпись с демонстрацией глифов."),
    )),
    ("salary_budget", "ЗАРПЛАТА", None, (
        ("Письмo кадров: оклад сотрудника {v}; OCR потерял рамку, период выплаты сохранён.",
         "Письмo снабжения: бюджет на бумагу {v}; OCR потерял рамку, это не оплата труда."),
        ("HR OCR: employee salary {v}; currency and monthly period belong to compensation.",
         "Procurement OCR: paper budget {v}; currency and monthly period belong to supplies."),
        ("Окладбюджет без разделителя: {v} / пусто; заработная плата сотрудника.",
         "Окладбюджет без разделителя: пусто / {v}; лимит закупки расходных материалов."),
        ("Dear payroll, зарплaта работника {v}; смешение алфавитов только в подписи.",
         "Dear procurement, лимит на картриджи {v}; смешение алфавитов только в подписи."),
        ("Скан трудового письма: ежемесячный оклад {v}; имя сотрудника обрезано.",
         "Скан сметного письма: ежемесячные расходы на печать {v}; персональных выплат нет."),
    )),
)


def _literal(family: str, i: int) -> str:
    """Construct fictional values, including reserved network address space."""
    if family in {"age_login", "age_apartment"}:
        return str(18 + i)
    if family == "birth_date_build_date":
        return f"{i + 1:02d}.02.{1981 + i}"
    if family == "postal_index_buffer":
        return str(190701 + i * 13)
    if family == "passport_series_dimensions":
        return f"{61 + i:02d} {11 + i:02d}"
    if family == "passport_driver_number":
        return str(731201 + i * 137)
    if family == "bik_build_counter":
        return f"04988{i + 301:04d}"
    if family == "personal_account_decimal":
        return f"40817{810000000000001 + i * 103:015d}"
    if family == "correspondent_decimal":
        return f"30101{810000000000701 + i * 107:015d}"
    if family == "cvv_count":
        return str(317 + i * 7)
    if family == "pin_otp":
        return str(6301 + i * 31)
    if family == "card_expiry_fraction":
        return f"{i % 12 + 1:02d}/{31 + i // 12}"
    if family == "inn_person_counter":
        return str(991700000301 + i * 139)
    if family == "snils_inventory":
        base = f"{870100301 + i * 173:09d}"
        checksum = sum(int(digit) * weight
                       for digit, weight in zip(base, range(9, 0, -1))) % 101
        return f"{base[:3]}-{base[3:6]}-{base[6:]}{checksum % 100:02d}"
    if family == "address_city_birthplace":
        roots = ("Туман", "Искр", "Шелест", "Сон", "Облак")
        endings = ("оград", "олесье", "оморье", "ополь", "оречье")
        return roots[i // 5] + endings[i % 5]
    if family == "street_print_title":
        adjectives = ("Сонных", "Бумажных", "Лиловых", "Зеркальных", "Тихих")
        nouns = ("Комет", "Парусов", "Созвездий", "Трамваев", "Фонарей")
        return f"{adjectives[i // 5]} {nouns[i % 5]}"
    if family == "ip_version":
        return f"192.0.2.{31 + i}"
    if family == "mac_byte_sequence":
        return f"02:EA:7B:{i + 32:02X}:C4:{i + 96:02X}"
    if family == "token_ocr_sample":
        return f"demo_КeyСмесь_{i + 71:x}Xq"
    if family == "salary_budget":
        return f"{71 + i} 500 руб./мес."
    raise ValueError(f"Unknown family: {family}")


def pairs() -> Iterator[tuple[str, str, str]]:
    """Yield exactly 500 deterministic (family, positive, contrast) triples."""
    for family, positive_class, contrast_class, contexts in _FAMILIES:
        for i in range(25):
            literal = _literal(family, i)
            positive, contrast = contexts[i % len(contexts)]
            marked = f"[[{positive_class}|{literal}]]"
            alternative = (f"[[{contrast_class}|{literal}]]"
                           if contrast_class else literal)
            yield (family, positive.format(v=marked), contrast.format(v=alternative))


def _check() -> None:
    rows = list(pairs())
    assert rows == list(pairs()), "Non-deterministic output"
    counts = Counter(family for family, _, _ in rows)
    assert len(rows) == 500 and len(counts) == 20
    assert set(counts.values()) == {25}
    annotation = re.compile(r"\[\[([^|\[\]]+)\|([^\[\]]+)\]\]")
    normalized = set()
    visible_normalized = set()
    for family, positive, contrast in rows:
        assert all(isinstance(value, str) for value in (family, positive, contrast))
        matches = list(annotation.finditer(positive))
        assert len(matches) == 1, (family, positive)
        target_class, literal = matches[0].groups()
        assert positive.count(literal) == contrast.count(literal) == 1
        other = list(annotation.finditer(contrast))
        assert len(other) <= 1
        if other:
            assert other[0].group(2) == literal
            assert other[0].group(1) != target_class
        for text in (positive, contrast):
            visible = annotation.sub(lambda match: match.group(2), text)
            assert "[[" not in visible and "]]" not in visible
            canonical = " ".join(text.casefold().split())
            visible_canonical = " ".join(visible.casefold().split())
            assert canonical not in normalized, (family, text)
            assert visible_canonical not in visible_normalized, (family, text)
            normalized.add(canonical)
            visible_normalized.add(visible_canonical)
    assert len(normalized) == len(visible_normalized) == 1000
    print(f"pairs={len(rows)} families={len(counts)} texts={len(normalized)}")
    for family, count in sorted(counts.items()):
        print(f"{family}: {count}")


if __name__ == "__main__":
    _check()
