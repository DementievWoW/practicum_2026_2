"""Contract extracts, declarations, records and formal annexes."""

# Field labels are intentionally topic-specific; each describes the value
# in a distinct way, and can appear independently of the other fields.
FIELDS = {
    "staff": (
        ("last", "фамилия|фамилия работника|фамилия представителя|фамилия физического лица", "surname|family name|employee's surname|last name"),
        ("first", "имя|личное имя|имя работника|имя представителя", "first name|given name|employee's first name|personal name"),
        ("middle", "отчество|отчество работника|отчество представителя|полное отчество", "patronymic|patronymic of the employee|middle name|declared patronymic"),
        ("job", "должность|занимаемая должность|наименование должности|служебная должность", "position|job title|official position|employee's role"),
    ),
    "origin": (
        ("dob", "дата рождения|число, месяц и год рождения|день рождения заявителя|полная дата рождения", "date of birth|birth date|day, month and year of birth|applicant's birth date"),
        ("town", "место рождения|населённый пункт рождения|место, где родился заявитель|город рождения", "place of birth|birthplace|town of birth|birth locality"),
        ("country", "гражданство|государство гражданской принадлежности|страна гражданства|государство, гражданином которого является заявитель", "citizenship|country of citizenship|state of citizenship|nationality"),
    ),
    "reply": (
        ("mail", "электронная почта|адрес для электронных писем|почтовый ящик для уведомлений|электронный адрес заявителя", "email|email address|electronic mail address|email for notices"),
        ("call", "номер телефона|контактный телефон|номер для звонков|телефон для связи", "telephone number|contact phone|number for calls|contact telephone number"),
        ("link", "ссылка на страницу|адрес веб-страницы|URL веб-ресурса|ссылка на сайт", "website address|web page URL|web link|address of the web page"),
    ),
    "login": (
        ("user", "логин|имя учётной записи|имя для входа|идентификатор пользователя для входа", "username|login name|account name|user ID for sign-in"),
        ("pass", "пароль|пароль к учётной записи|секретный пароль для входа|пароль, указанный при входе", "password|account password|sign-in password|password for authentication"),
    ),
    "session": (
        ("ip", "IP-адрес|сетевой адрес отправителя|адрес узла по протоколу IP|IP устройства", "IP address|source IP|device IP address|internet protocol address"),
        ("mac", "MAC-адрес|аппаратный адрес интерфейса|физический адрес сетевого адаптера|MAC сетевой карты", "MAC address|hardware address of the interface|physical network address|network adapter MAC"),
        ("session", "cookie сессии|пара имени и значения cookie|заголовок cookie|значение cookie с именем", "session cookie|cookie name and value|cookie entry|cookie pair"),
        ("key", "токен доступа|ключ для API|секретный ключ авторизации|токен авторизации", "access token|API key|authentication token|authorization key"),
    ),
    "mailing": (
        ("postal", "почтовый индекс|индекс отделения доставки|индекс места назначения|индекс получателя", "postal code|postcode|delivery postcode|recipient's postal code"),
        ("city", "город доставки|населённый пункт|город получателя|город по адресу", "destination city|city or town|recipient's city|delivery locality"),
        ("road", "улица|элемент уличной сети|улица доставки|улица получателя", "street|street address|recipient's street|road at destination"),
        ("house", "дом и помещение|номер дома и квартиры|адрес дома с квартирой|дом, квартира", "house and apartment|building and unit|house and flat number|dwelling address"),
    ),
    "fieldwork": (
        ("area", "местность работ|географический объект|район расположения объекта|наименование местности", "site locality|geographical feature|area of operations|geographic area"),
        ("point", "координаты точки|широта и долгота|пара координат GPS|географические координаты места", "point coordinates|latitude and longitude|GPS coordinate pair|geographic coordinates"),
    ),
    "bank": (
        ("bank", "наименование банка|обслуживающий банк|банк получателя|название кредитной организации", "bank name|servicing bank|beneficiary bank|credit institution name"),
        ("route", "БИК банка|банковский идентификационный код|идентификатор банка для внутренних расчётов|БИК", "Russian bank identifier (БИК)|domestic routing code (БИК)|bank's БИК|Russian bank identification code"),
        ("clearing", "корреспондентский счёт|корсчёт банка|номер корреспондентского счёта|счёт банка для корреспондентских расчётов", "correspondent account|bank correspondent account number|correspondent settlement account|bank's correspondent account"),
        ("swift", "код SWIFT|международный код банка|SWIFT/BIC|код банка в сети SWIFT", "SWIFT code|international bank identifier|SWIFT/BIC|bank's SWIFT identifier"),
    ),
    "refund": (
        ("savings", "счёт физического лица|личный банковский счёт|номер счёта гражданина|личный счёт получателя", "individual bank account|personal account number|private customer's account|individual recipient's account"),
        ("current", "расчётный счёт организации|р/с юридического лица|счёт организации для расчётов|расчётный счёт контрагента", "corporate settlement account|company current account|business settlement account|company's current account"),
        ("foreign", "IBAN|международный номер банковского счёта|счёт в формате IBAN|международный банковский номер IBAN", "IBAN|international bank account number|account in IBAN format|beneficiary IBAN"),
        ("purse", "номер ЭСП|номер электронного средства платежа|идентификатор электронного кошелька|номер платёжного электронного средства", "electronic payment instrument number|e-wallet identifier|electronic wallet number|electronic payment account ID"),
    ),
    "card": (
        ("card", "номер банковской карты|PAN карты|полный номер платёжной карты|номер карты держателя", "card number|card PAN|full payment card number|cardholder's PAN"),
        ("secret", "CVV|код проверки карты|защитный код банковской карты|код CVV2", "CVV|card verification code|card security code|CVV2"),
        ("pin", "PIN карты|ПИН-код банковской карты|личный код карты для банкомата|PIN-код держателя карты", "card PIN|payment card PIN code|ATM PIN|cardholder's personal identification number"),
        ("until", "срок действия карты|месяц и год окончания действия карты|дата окончания действия карты|карта действительна до", "card expiry|card expiry month and year|expiration date of the card|card valid through"),
    ),
    "vehicle": (
        ("vehicle", "VIN|идентификационный номер автомобиля|VIN-код автомобиля|номер VIN транспортного средства", "VIN|vehicle identification number|vehicle VIN code|chassis VIN"),
        ("plate", "государственный регистрационный знак|госномер автомобиля|государственный номер с регионом|регистрационный знак автомобиля", "vehicle registration plate|license plate|state registration mark|registration plate number"),
        ("pts", "номер ПТС|паспорт транспортного средства|реквизиты ПТС|серия и номер паспорта автомобиля", "vehicle passport number|vehicle passport (ПТС)|ПТС document reference|vehicle passport document number"),
        ("motor", "номер полиса ОСАГО|полис обязательного автострахования|реквизиты полиса ОСАГО|полис ОСАГО", "motor liability policy number|OSAGO policy reference|compulsory motor insurance policy|OSAGO policy number"),
    ),
    "driver": (
        ("dcode", "серия водительского удостоверения|серия ВУ|серия документа на право вождения|серийное обозначение ВУ", "driving licence series|driver's licence series|licence series|driving permit series"),
        ("did", "номер водительского удостоверения|номер ВУ|номер документа на право управления автомобилем|номер удостоверения водителя", "driving licence number|driver's licence number|driving permit number|licence document number"),
    ),
    "passport": (
        ("pcode", "серия паспорта|паспортная серия|серия внутреннего паспорта|серия документа гражданина", "passport series|internal passport series|series of the passport|passport document series"),
        ("pid", "номер паспорта|паспортный номер|номер внутреннего паспорта|номер документа гражданина", "passport number|internal passport number|number of the passport|passport document number"),
        ("issued", "кем выдан паспорт|орган выдачи паспорта|выдавший паспорт орган|наименование органа, выдавшего паспорт", "passport issued by|passport issuing authority|authority that issued the passport|passport issuer"),
        ("dept", "код подразделения|код выдавшего подразделения|код подразделения органа выдачи паспорта|паспортный код подразделения", "issuing department code|passport authority unit code|code of issuing subdivision|passport department code"),
    ),
    "vendor": (
        ("firm", "наименование организации|название юридического лица|фирменное наименование|наименование поставщика", "company name|corporate name|legal entity name|supplier's business name"),
        ("branch", "сфера деятельности|отрасль организации|отраслевая принадлежность|область экономической деятельности", "industry|business sector|economic activity|sector of operation"),
        ("corp", "ИНН организации|ИНН юридического лица|налоговый номер компании|идентификационный номер налогоплательщика-организации", "company tax ID|corporate taxpayer identification number|legal entity ИНН|company's Russian tax number"),
        ("reg", "ОГРН организации|основной регистрационный номер юридического лица|государственный регистрационный номер компании|ОГРН", "company state registration number|corporate ОГРН|principal state registration number|company's ОГРН"),
    ),
    "payroll": (
        ("tax", "ИНН физического лица|налоговый номер работника|индивидуальный ИНН сотрудника|идентификационный номер налогоплательщика-гражданина", "individual taxpayer ID|employee tax identification number|personal tax ID|individual's ИНН"),
        ("pension", "СНИЛС|номер индивидуального лицевого счёта|пенсионный страховой номер работника|страховой номер индивидуального лицевого счёта", "SNILS number|individual insurance account number|employee pension insurance number|personal insurance account number"),
        ("wage", "зарплата|размер заработной платы|оплата труда работника|согласованная заработная плата", "salary|agreed wage|employee's pay|contractual salary"),
    ),
}

# Distinct document purposes, in family order.
CONTEXTS = {
    "staff": (
        "Приложение к трудовому договору", "Доверенность на получение имущества",
        "Выписка из приказа о допуске к работе", "Протокол выбора представителя",
        "Заявление о переводе на другую работу", "Акт сверки кадрового реестра",
        "Employment agreement, personnel particulars", "Record of appointment of the representative",
    ),
    "origin": (
        "Заявление о приёме в гражданство", "Лист сведений к разрешению на проживание",
        "Декларация заявителя о своём происхождении", "Протокол проверки анкеты",
        "Ходатайство о выдаче вида на жительство", "Акт сверки биографических сведений",
        "Residence application, applicant particulars", "Record of citizenship and birth particulars",
    ),
    "reply": (
        "Условия направления юридически значимых сообщений", "Приложение к заявлению о получении ответов",
        "Распоряжение об открытии каналов связи", "Протокол согласования способов уведомления",
        "Заявление об изменении способов связи", "Акт проверки контактных сведений",
        "Notice clause of the service agreement", "Communication details declaration",
    ),
    "login": (
        "Закрытое приложение к акту передачи доступа", "Расписка о получении реквизитов входа",
        "Изъятие листа с данными для входа", "Протокол осмотра обнаруженной записки",
        "Заявление о разглашении учётных данных", "Акт исследования хранимых реквизитов входа",
        "Sealed credential transfer schedule", "Incident evidence record of disclosed credentials",
    ),
    "session": (
        "Закрытый лист технических доказательств", "Приложение к заявлению о несанкционированном входе",
        "Протокол осмотра журналов и клиентского устройства", "Протокол фиксации сетевой сессии",
        "Расшифровка материалов технического расследования", "Акт сверки атрибутов исследуемого соединения",
        "Sealed annex to unauthorized access investigation", "Record of session evidence capture",
    ),
    "mailing": (
        "Адрес для вручения письменной корреспонденции", "Приложение к договору почтовой доставки",
        "Распоряжение о направлении заказного письма", "Протокол согласования адреса вручения",
        "Заявление о переадресации отправлений", "Акт сверки реквизитов доставки",
        "Delivery address schedule", "Postal redirection declaration",
    ),
    "fieldwork": (
        "Приложение к договору полевых изысканий", "Сведения к разрешению на обследование местности",
        "Распоряжение о выезде на объект обследования", "Протокол привязки контрольной точки",
        "Ходатайство о размещении геодезического пункта", "Акт проверки положения объекта на местности",
        "Survey contract location schedule", "Record of geographical reference point",
    ),
    "bank": (
        "Приложение к договору расчётного обслуживания", "Лист банковских реквизитов к поручению на перевод",
        "Распоряжение о смене обслуживающего банка", "Протокол согласования банковских реквизитов",
        "Заявление об уточнении реквизитов банка", "Акт контрольной сверки банковских кодов",
        "Banking particulars schedule to payment instruction", "Declaration of beneficiary bank details",
    ),
    "refund": (
        "Приложение о способах возврата средств разным получателям", "Лист альтернативных платёжных реквизитов",
        "Распоряжение о распределении возмещений", "Протокол согласования реестра способов возмещения",
        "Заявление о внесении реквизитов в реестр возвратов", "Акт проверки счетов и электронных средств платежа",
        "Reimbursement schedule for multiple payees", "Record of available reimbursement destinations",
    ),
    "card": (
        "Закрытое приложение к материалам дела о хищении данных карты", "Лист сведений об обнаруженных платёжных данных",
        "Выписка из отчёта об изъятой записи", "Протокол осмотра записки с реквизитами карты",
        "Заявление о компрометации всех реквизитов карты", "Акт исследования платёжных данных под ограниченным доступом",
        "Sealed annex to stolen card data investigation", "Evidence record of a recovered card details note",
    ),
    "vehicle": (
        "Приложение к договору отчуждения автомобиля", "Лист сведений к доверенности на автомобиль",
        "Распоряжение о передаче автомобиля", "Протокол идентификации транспортного средства",
        "Заявление о допуске автомобиля к эксплуатации", "Акт приёмки автомобиля и сопроводительных документов",
        "Vehicle particulars schedule to the transfer agreement", "Record of vehicle identity and papers",
    ),
    "driver": (
        "Приложение к договору управления автомобилем", "Данные к доверенности на управление транспортом",
        "Распоряжение о допуске к управлению", "Протокол проверки права управления",
        "Заявление о замене удостоверения водителя", "Акт осмотра водительских документов",
        "Schedule to the vehicle use agreement", "Driving entitlement verification record",
    ),
    "passport": (
        "Раздел удостоверения личности к договору с гражданином", "Лист паспортных данных к доверенности",
        "Выписка из листа сведений о предъявителе", "Протокол проверки предъявленного паспорта",
        "Заявление об уточнении паспортных данных", "Акт сверки сведений внутреннего паспорта",
        "Identity schedule to the authorization instrument", "Record of internal passport verification",
    ),
    "vendor": (
        "Сведения о контрагенте к договору поставки", "Приложение к заявке на включение в реестр поставщиков",
        "Распоряжение о внесении поставщика в реестр", "Протокол проверки правоспособности поставщика",
        "Заявление о внесении изменений в сведения о компании", "Акт сверки регистрационных сведений организации",
        "Supplier identification schedule to procurement contract", "Legal entity registration particulars declaration",
    ),
    "payroll": (
        "Приложение об оплате труда к трудовому договору", "Лист сведений для начисления заработной платы",
        "Приказ о назначении ежемесячной выплаты", "Протокол согласования индивидуальных условий оплаты",
        "Заявление об исправлении сведений для начисления зарплаты", "Акт сверки реквизитов начислений работника",
        "Employee payroll particulars schedule", "Individual compensation and insurance record",
    ),
}

# The decoys describe real administrative events or objects unrelated to PII.
NEGATIVES = {
    "staff": (
        ("код штатной единицы {n6}", "номер внутреннего приказа {n4}", "код рабочего места {n9}", "дата введения режима сменности {date}", "номер заявки на спецодежду {n10}", "артикул жетона допуска {sku}"),
        ("position allocation code {n6}", "internal circular number {n4}", "workstation inventory code {n9}", "effective date of shift schedule {date}", "protective equipment request {n10}", "access badge stock item {sku}"),
    ),
    "origin": (
        ("номер тиража бланков {n9}", "дата утверждения формы {date}", "код архивного короба {n6}", "индекс редакции анкеты {n4}", "номер партии бумаги {batch}", "приложение с реквизитом формы {n10}"),
        ("form print run number {n9}", "form approval date {date}", "archive box code {n6}", "questionnaire edition number {n4}", "paper batch {batch}", "form reference {n10}"),
    ),
    "reply": (
        ("номер очереди обращений {n11}", "код уведомления {n10}", "дата отправки пакета {date}", "артикул конверта {sku}", "регистрационный номер отправления {n13}", "код внутреннего маршрута доставки {n9}"),
        ("inquiry queue ticket {n11}", "notification dispatch code {n10}", "batch dispatch date {date}", "envelope stock number {sku}", "shipment tracking number {n13}", "internal dispatch route code {n9}"),
    ),
    "login": (
        ("одноразовый код подтверждения запроса {n6}", "номер заявки на разблокировку {n9}", "версия модуля входа {version}", "дата отключения старой формы входа {date}", "временный номер задания на установку {n10}", "артикул аппаратного пропуска {sku}"),
        ("one-time request verification code {n6}", "unlock request number {n9}", "sign-in module release {version}", "old sign-in form retirement date {date}", "installation job number {n10}", "access badge stock code {sku}"),
    ),
    "session": (
        ("номер диагностической трассы {n16}", "версия прошивки адаптера {version}", "номер сеанса лабораторного измерения {n13}", "дата перезапуска сетевого стенда {date}", "партия сетевых кабелей {batch}", "числовой код ошибки интерфейса {n4}"),
        ("diagnostic trace number {n16}", "network adapter firmware version {version}", "laboratory measurement run number {n13}", "network bench restart date {date}", "network cable batch {batch}", "interface error code {n4}"),
    ),
    "mailing": (
        ("трек-номер партии конвертов {n13}", "внутренний код сортировочного пакета {n6}", "размер транспортной коробки {size}", "инвентарный код стеллажа {n9}", "номер накладной на конверты {n10}", "дата отгрузки партии {date}"),
        ("envelope shipment tracking number {n13}", "sorting batch code {n6}", "shipping carton dimension {size}", "storage rack inventory code {n9}", "envelope supply invoice number {n10}", "batch dispatch date {date}"),
    ),
    "fieldwork": (
        ("наряд на полевые работы {n9}", "серия вех из одной партии {batch}", "дата калибровки измерительного прибора {date}", "длина мерной рейки {size}", "артикул геодезического крепления {sku}", "код образца грунта {n6}"),
        ("survey work order {n9}", "survey pole shipment batch {batch}", "instrument calibration date {date}", "measuring staff length {size}", "survey mount stock code {sku}", "soil specimen number {n6}"),
    ),
    "bank": (
        ("номер платёжного поручения {n9}", "код валютной операции по журналу {n6}", "номер записи в журнале сверки {n20}", "дата закрытия операционного дня {date}", "комиссия за операцию {amount}", "номер расчётной ведомости {n10}"),
        ("payment instruction number {n9}", "foreign exchange journal entry code {n6}", "reconciliation log entry number {n20}", "business day closing date {date}", "transaction fee {amount}", "settlement worksheet number {n10}"),
    ),
    "refund": (
        ("номер заявки на возмещение {n16}", "сумма возврата единовременно {amount}", "номер фискального накопителя {n16}", "номер реестра претензий {n20}", "дата отмены заказа {date}", "артикул возвращённого товара {sku}"),
        ("refund request number {n16}", "one-off reimbursement amount {amount}", "fiscal storage serial number {n16}", "claims register number {n20}", "order cancellation date {date}", "returned item stock code {sku}"),
    ),
    "card": (
        ("номер кассового чека {n16}", "код авторизации операции {n6}", "номер партии карт-вкладышей {n3}", "отчётный период продаж {month}", "одноразовый код подтверждения покупки {n4}", "сумма операции {amount}"),
        ("cash register receipt number {n16}", "transaction authorization code {n6}", "card sleeve batch number {n3}", "sales reporting month {month}", "one-time purchase confirmation code {n4}", "transaction amount {amount}"),
    ),
    "vehicle": (
        ("заказ-наряд на замену фильтра {n10}", "номер партии запасных частей {batch}", "артикул тормозной колодки {sku}", "дата техосмотра автомобиля {date}", "номер заявки на ремонт {n16}", "размер сменного патрубка {size}"),
        ("filter replacement work order {n10}", "spare part lot {batch}", "brake pad stock code {sku}", "vehicle inspection date {date}", "repair request number {n16}", "replacement hose dimension {size}"),
    ),
    "driver": (
        ("номер экзаменационного билета {n4}", "код экзаменационного упражнения {n6}", "номер наряда на смену {n9}", "дата начала инструктажа {date}", "артикул учебного пособия {sku}", "номер комплекта учебных материалов {n3}"),
        ("driving examination question sheet number {n4}", "examination exercise code {n6}", "shift work order number {n9}", "driver briefing date {date}", "training manual stock code {sku}", "training pack number {n3}"),
    ),
    "passport": (
        ("номер ведомости расхода бланков {n6}", "номер печатной формы {n4}", "дата пересмотра формы доверенности {date}", "номер архивного сшива {n9}", "партия защитной бумаги {batch}", "код шаблона печатной формы {n10}"),
        ("blank form issue ledger number {n6}", "printed form edition number {n4}", "authorization form revision date {date}", "archive binder number {n9}", "security paper batch {batch}", "printed form template code {n10}"),
    ),
    "vendor": (
        ("номер позиции каталога {n10}", "номер заявки на участие в закупке {n13}", "номер счёта на оплату {n12}", "дата окончания приёма предложений {date}", "номер складской партии {batch}", "инвентарный код товара {n9}"),
        ("catalogue line number {n10}", "procurement bid reference {n13}", "commercial invoice number {n12}", "bid submission deadline {date}", "warehouse batch number {batch}", "stock inventory code {n9}"),
    ),
    "payroll": (
        ("номер ведомости начислений {n12}", "инвентарный код защищённого бланка {n11}", "стоимость банковского обслуживания {amount}", "дата закрытия расчётного периода {date}", "номер заявки на выплату {n20}", "версия расчётной формы {version}"),
        ("payroll worksheet number {n12}", "secure form inventory code {n11}", "bank service fee {amount}", "payroll period closing date {date}", "disbursement request number {n20}", "payroll worksheet version {version}"),
    ),
}

# Each template is a document fragment, with the fields presented in a style
# suited to the genre. Alternate phrasings within each style are chosen
# independently from the field label variation.
RU_FORMS = (
    ("{label} — {value}", "{label}: {value}", "{value} ({label})", "{label} (заполненное поле): {value}"),
    ("В графе «{label}» записано «{value}»", "По реквизиту «{label}» — «{value}»", "В строку «{label}» внесено {value}", "Представлена запись «{value}» ({label})"),
    ("Зафиксировать «{value}» ({label})", "Указать {value} в позиции «{label}»", "Перенести в строку «{label}» значение {value}", "Принять запись «{label}: {value}»"),
    ("Установлено, что {label} — {value}", "Подтверждена запись «{value}» ({label})", "Сведения оглашены: {label} — {value}", "Результат проверки поля «{label}»: {value}"),
    ("Сообщаю сведения: {label} — {value}", "Вношу в поле «{label}» запись «{value}»", "Указываю {value} ({label})", "Подтверждаю запись «{label}: {value}»"),
    ("Сверено поле «{label}»: {value}", "По позиции «{label}» сверена запись «{value}»", "Запись «{label}»: {value}; расхождений нет", "В поле «{label}» подтверждено {value}"),
)
EN_FORMS = (
    ("{label}: {value}", "For {label}, enter {value}", "{value} ({label})", "Schedule entry for {label}: {value}"),
    ("The entry for {label} is {value}", "The record shows {value} for {label}", "Verified entry for {label}: {value}", "Recorded as {value} under {label}"),
)
SEPARATORS = ("; ", ". ", ". ", "\n", ". ", ". ", "; ", ". ")
NEG_FORMS = (
    "В сопроводительной ведомости указан реквизит: {}.",
    "В листе приложений имеется запись: {}.",
    "К исполнению принят документ со следующей отметкой: {}.",
    "В ходе заседания отдельно зафиксирован реквизит: {}.",
    "Прошу приобщить к заявлению документ с отметкой: {}.",
    "При сверке сопроводительных материалов обнаружена позиция: {}.",
    "The supporting schedule specifies the following reference: {}.",
    "The administrative papers include this entry: {}.",
)


def generate():
    for topic, fields in FIELDS.items():
        for family in range(8):
            lang = "ru" if family < 6 else "en"
            heading = CONTEXTS[topic][family]
            lang_index = int(lang == "en")
            forms = RU_FORMS[family] if lang == "ru" else EN_FORMS[family - 6]
            separator = SEPARATORS[family]
            for variant in range(14):
                fragments = []
                for i, (marker, russian, english) in enumerate(fields):
                    options = (russian if lang == "ru" else english).split("|")
                    idx = (variant % 4 if i % 2 == 0 else variant // 4)
                    if i >= 2:
                        idx += i * (variant % 3 + 1)
                    idx = (idx + family) % 4
                    label = options[idx]
                    value = "{" + marker + "}"
                    form = forms[(variant + i + variant // 4) % len(forms)]
                    fragment = form.format(label=label, value=value)
                    fragments.append(fragment)
                # Reorder some entries so that a field can occur at the
                # beginning, in the middle or at the end of the extract.
                offset = (family + variant) % len(fragments)
                fragments = fragments[offset:] + fragments[:offset]
                if (variant // 2 + family) % 2:
                    fragments.reverse()
                fragments = [f[0].upper() + f[1:] if separator != "; " or i == 0 else f
                             for i, f in enumerate(fragments)]
                template = heading + ".\n" + separator.join(fragments) + "."
                yield topic, str(family + 1), lang, template
            for decoy in NEGATIVES[topic][lang_index]:
                template = heading + ". " + NEG_FORMS[family].format(decoy)
                yield topic, str(family + 1), lang, template
