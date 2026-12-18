"""Synthetic structured records and reports for the Sol corpus."""

from itertools import permutations


# Each field has several labels encountered in different record systems.
# The last two lists give domain-specific false matches for Russian and English.
DATA = {
    'staff': (
        'кадровая карточка|анкета работника|реестр персонала|сведения о сотруднике',
        'employee profile|staff roster|personnel intake|directory entry',
        [
            ('last', 'Фамилия|Фамилия сотрудника|Фамильное имя|Фамилия по анкете', 'Surname|Family name|Last name|Employee surname'),
            ('first', 'Имя|Личное имя|Имя работника|Имя по анкете', 'Given name|First name|Employee name|Personal name'),
            ('middle', 'Отчество|Отчество сотрудника|Отчество по анкете|Отчество работника', 'Patronymic|Middle name|Employee patronymic|Father-derived name'),
            ('job', 'Должность|Профессия|Занимаемая должность|Специальность', 'Occupation|Profession|Job title|Position'),
        ],
        'штатная единица {n4}|номер вакансии {n6}|код тарифной сетки {n3}|заявка на обучение {n9}|дата публикации вакансии {date}|оклад по вакансии {amount}',
        'vacancy reference {n6}|grade code {n3}|training request {n9}|assessment batch {batch}|posting date {date}|advertised pay band {amount}',
    ),
    'origin': (
        'биографическая анкета|карточка происхождения|личные сведения|регистрационная анкета',
        'biographical intake|personal background|identity profile|enrolment form',
        [
            ('dob', 'Дата рождения|Родился|День рождения|Дата появления на свет', 'Date of birth|Born on|Birth date|Birthday'),
            ('town', 'Место рождения|Населённый пункт рождения|Где родился|Родной населённый пункт', 'Birthplace|Place of birth|Town of birth|Birth locality'),
            ('country', 'Гражданство|Страна гражданства|Подданство|Государство гражданства', 'Citizenship|Country of citizenship|Nationality|Citizenship country'),
        ],
        'дата открытия архива {date}|музейный инвентарный код {n10}|серия экспоната {batch}|код выставки {n6}|номер коробки фонда {n4}|ревизия каталога {version}',
        'archive opening date {date}|exhibit inventory {n10}|catalog revision {version}|gallery event code {n6}|specimen batch {batch}|shelf box number {n4}',
    ),
    'reply': (
        'контактная анкета|карточка для обратной связи|контакты заявителя|справочник связи',
        'contact card|callback details|communication directory|contact preferences',
        [
            ('mail', 'Электронная почта|Адрес для писем|Контактный email|Почтовый ящик для ответов', 'Email|Reply email|Contact mailbox|Email address'),
            ('call', 'Телефон|Номер для звонка|Контактный номер|Номер телефона', 'Phone|Callback number|Telephone|Contact phone'),
            ('link', 'Ссылка на страницу|Веб-адрес|Адрес сайта|Ссылка на профиль', 'Website|Web address|Profile link|Page URL'),
        ],
        'номер обращения {n11}|номер очереди {n3}|код темы {n6}|дата входящего запроса {date}|версия почтового клиента {version}|серия гарнитуры {batch}',
        'ticket number {n11}|queue position {n3}|message category {n6}|request arrival date {date}|mail client release {version}|headset batch {batch}',
    ),
    'login': (
        'карточка доступа|выдача учётной записи|учётные данные|реестр авторизации',
        'access record|credential handover|account provisioning|sign-in card',
        [
            ('user', 'Логин|Имя пользователя|Учётное имя|Идентификатор входа', 'Username|Login name|User handle|Sign-in name'),
            ('pass', 'Пароль|Пароль для входа|Секретная фраза учётной записи|Пароль авторизации', 'Password|Sign-in password|Account password|Login secret'),
        ],
        'версия модуля входа {version}|серия отладочной платы {batch}|одноразовый код СМС {n6}|номер заявки на доступ {n9}|сборка шлюза {n4}|дата обновления интерфейса {date}',
        'sign-in module release {version}|hardware batch {batch}|one-time SMS challenge {n6}|access ticket {n9}|gateway build number {n4}|interface update date {date}',
    ),
    'session': (
        'журнал веб-сеанса|карточка подключения|диагностика подключения|досье сессии',
        'connection report|web session log|handshake diagnostics|session record',
        [
            ('ip', 'IP-адрес|Сетевой IP|IP клиента|Адрес по протоколу IP', 'IP address|Client IP|Source IP|Network IP'),
            ('mac', 'MAC-адрес|Аппаратный адрес|MAC интерфейса|Физический адрес адаптера', 'MAC address|Hardware address|Interface MAC|Adapter MAC'),
            ('session', 'Cookie сеанса|Сессионная cookie|Куки HTTP|Поле cookie', 'Session cookie|Browser cookie|HTTP cookie|Cookie pair'),
            ('key', 'Токен|Токен доступа|Маркер авторизации|Токен сеанса', 'Token|Access token|Authorization token|Session token'),
        ],
        'число пакетов {n6}|ревизия сетевого драйвера {version}|время обработки в микросекундах {n4}|номер события журнала {n11}|серия платы {batch}|длина кабеля {size}',
        'packet count {n6}|driver release {version}|processing microseconds {n4}|log event number {n11}|board batch {batch}|cable length {size}',
    ),
    'mailing': (
        'почтовые реквизиты|карточка адресата|адрес доставки|адресная анкета',
        'mailing details|delivery address|recipient form|postal destination',
        [
            ('postal', 'Почтовый индекс|Индекс|Индекс отделения|Почтовая зона по индексу', 'Postal code|ZIP code|Postcode|Mail routing code'),
            ('city', 'Город|Населённый пункт|Муниципалитет|Город доставки', 'City|Locality|Delivery town|Municipality'),
            ('road', 'Улица|Название улицы|Улица доставки|Уличная часть адреса', 'Street|Street name|Delivery street|Thoroughfare'),
            ('house', 'Дом и квартира|Номер дома и квартиры|Дом, квартира|Адрес внутри улицы', 'Building and apartment|House and flat|Unit address|Building and unit'),
        ],
        'номер ячейки {n4}|маршрут сортировки {n6}|идентификатор накладной {n12}|размер упаковки {size}|партия конвертов {batch}|дата поступления на склад {date}',
        'locker number {n4}|sorting route {n6}|shipment reference {n12}|box dimension {size}|envelope batch {batch}|warehouse intake date {date}',
    ),
    'fieldwork': (
        'карточка наблюдения|точка полевого обследования|географическая отметка|данные экспедиции',
        'field observation|survey location|geographic annotation|expedition waypoint',
        [
            ('area', 'Географический объект|Название местности|Объект наблюдения на карте|Название географического объекта', 'Geographic feature|Named location|Surveyed feature|Feature name'),
            ('point', 'Координаты GPS|Широта и долгота|Географические координаты|GPS точки', 'GPS coordinates|Latitude and longitude|Geographic coordinates|Waypoint coordinates'),
        ],
        'номер пробы {n6}|размер образца {size}|код планшета карты {n9}|дата обхода {date}|партия пробирок {batch}|версия программы картографии {version}',
        'sample number {n6}|specimen dimension {size}|map sheet index {n9}|survey date {date}|vial batch {batch}|mapping software release {version}',
    ),
    'bank': (
        'карточка обслуживающего банка|банковский справочник|реквизиты кредитной организации|анкета банка',
        'servicing bank details|bank directory|banking institution record|bank profile',
        [
            ('bank', 'Банк|Название банка|Кредитная организация|Обслуживающий банк', 'Bank|Bank name|Credit institution|Servicing bank'),
            ('route', 'БИК|Банковский идентификационный код|Код банка БИК|БИК банка', 'BIK|Russian bank identifier|Bank BIK|Bank identification code'),
            ('clearing', 'Корсчёт|Корреспондентский счёт|К/с|Номер корреспондентского счёта', 'Correspondent account|Bank correspondent account|Clearing account|Correspondent account number'),
            ('swift', 'SWIFT|Код SWIFT|Идентификатор SWIFT|SWIFT банка', 'SWIFT|SWIFT code|Bank SWIFT|SWIFT identifier'),
        ],
        'номер проводки {n20}|код вида операции {n9}|номер тарифного буклета {n11}|кассовая смена {n4}|дата пересмотра тарифа {date}|сумма комиссии {amount}',
        'posting reference {n20}|transaction type code {n9}|tariff leaflet number {n11}|teller shift {n4}|fee revision date {date}|processing fee {amount}',
    ),
    'refund': (
        'реквизиты для возврата|карточка перечисления|анкета получателя платежа|варианты выплаты',
        'refund destination|payout form|payment recipient details|reimbursement options',
        [
            ('savings', 'Личный банковский счёт|Счёт физлица|Лицевой счёт получателя|Номер личного счёта физлица', 'Personal bank account|Individual account|Private account number|Personal savings account'),
            ('current', 'Расчётный счёт организации|Р/с компании|Счёт юрлица|Номер расчётного счёта', 'Corporate current account|Business settlement account|Company account|Corporate account number'),
            ('foreign', 'IBAN|Международный номер банковского счёта|Счёт в формате IBAN|Номер IBAN', 'IBAN|International bank account number|IBAN account|International account identifier'),
            ('purse', 'Номер ЭСП|Номер электронного средства платежа|Идентификатор электронного кошелька|Номер кошелька ЭСП', 'Electronic wallet number|E-wallet identifier|Electronic payment instrument number|Wallet account number'),
        ],
        'номер заявки на возврат {n20}|номер платёжного поручения {n16}|код причины возврата {n4}|артикул возвращённого товара {sku}|дата передачи товара {date}|итог чека {amount}',
        'return request number {n20}|payment order reference {n16}|return reason code {n4}|returned item SKU {sku}|item handover date {date}|receipt total {amount}',
    ),
    'card': (
        'карточка банковской карты|платёжная анкета|сведения о карте|учёт реквизитов карты',
        'payment card record|card details form|card enrollment|card account intake',
        [
            ('card', 'Номер карты|Номер банковской карты|PAN карты|Платёжная карта, номер', 'Card number|Payment card number|PAN|Primary account number'),
            ('secret', 'CVV|Код CVV|Код безопасности карты|Проверочный код карты CVV', 'CVV|Card security code|CVV value|Card verification value'),
            ('pin', 'PIN|ПИН-код|PIN карты|Код PIN для карты', 'PIN|Card PIN|PIN code|Cardholder PIN'),
            ('until', 'Срок действия карты|Действительна до|Месяц и год окончания действия|Окончание срока карты', 'Expiry|Valid until|Card expiration|Expiry month and year'),
        ],
        'номер партии пластика {n16}|код лотка терминала {n3}|номер смены {n4}|месяц отчётности {month}|номер детали считывателя {sku}|одноразовый код подтверждения {n6}',
        'plastic batch reference {n16}|terminal tray code {n3}|teller shift {n4}|reporting month {month}|reader spare part {sku}|one-time confirmation code {n6}',
    ),
    'vehicle': (
        'карточка автомобиля|транспортный реестр|анкета транспортного средства|учёт машины',
        'vehicle profile|motor registry|automobile intake|fleet vehicle record',
        [
            ('vehicle', 'VIN|VIN автомобиля|Идентификационный номер автомобиля|Номер кузова VIN', 'VIN|Vehicle VIN|Vehicle identification number|VIN identifier'),
            ('plate', 'Госномер|Государственный регистрационный знак|Номерной знак с регионом|ГРЗ', 'Registration plate|Licence plate|Vehicle plate with region|Registration mark'),
            ('pts', 'ПТС|Номер ПТС|Паспорт транспортного средства|Реквизиты ПТС', 'Vehicle title number|PTS|Vehicle passport|PTS reference'),
            ('motor', 'Полис ОСАГО|Номер ОСАГО|Реквизиты страхового полиса ОСАГО|Страховка ОСАГО', 'OSAGO policy|Compulsory motor insurance|Motor liability policy number|OSAGO reference'),
        ],
        'артикул колодки {sku}|серия шин {batch}|номер складского заказа {n10}|дата осмотра подъёмника {date}|номер заказа-наряда {n9}|диаметр фильтра {size}',
        'brake pad part {sku}|tyre batch {batch}|warehouse order {n10}|lift inspection date {date}|workshop job reference {n9}|filter diameter {size}',
    ),
    'driver': (
        'карточка водительского удостоверения|документы водителя|анкета допуска к вождению|реестр ВУ',
        'driving licence record|driver documentation|driver permit intake|licence register',
        [
            ('dcode', 'Серия ВУ|Серия водительского удостоверения|Серия прав|Водительское удостоверение, серия', 'Driving licence series|Licence series|Driver permit series|Series of driving licence'),
            ('did', 'Номер ВУ|Номер водительского удостоверения|Номер водительских прав|Водительское удостоверение, номер', 'Driving licence number|Licence number|Driver permit number|Number of driving licence'),
        ],
        'номер экзаменационного билета {n6}|код упражнения {n4}|сборка тренажёра {version}|номер группы обучения {n3}|дата замены дорожной разметки {date}|серия деталей учебного стенда {batch}',
        'theory exam ticket {n6}|exercise code {n4}|simulator release {version}|classroom group {n3}|road marking repaint date {date}|training stand parts batch {batch}',
    ),
    'passport': (
        'паспортная карточка|паспортная анкета|реквизиты паспорта гражданина|паспортное досье',
        'passport intake|citizen passport record|passport details|identity document form',
        [
            ('pcode', 'Серия паспорта|Паспорт, серия|Серия документа|Паспортная серия', 'Passport series|Series of passport|Document series|Passport series code'),
            ('pid', 'Номер паспорта|Паспорт, номер|Номер паспорта гражданина|Паспортный номер', 'Passport number|Number of passport|Citizen passport number|Passport document no.'),
            ('issued', 'Кем выдан паспорт|Орган выдачи|Выдавший паспорт орган|Наименование учреждения выдачи', 'Issuing authority|Passport issued by|Issuing office|Passport authority'),
            ('dept', 'Код подразделения|Код органа выдачи паспорта|Код паспортного подразделения|Код выдавшего подразделения', 'Department code|Issuing department code|Passport office code|Authority subdivision code'),
        ],
        'серия обложек {batch}|номер комплекта бумаги {n6}|номер акта приёмки {n10}|код кабинета {n4}|дата планового осмотра принтера {date}|номер архивной коробки {n9}',
        'cover production batch {batch}|paper kit number {n6}|acceptance report number {n10}|room code {n4}|printer inspection date {date}|archive box reference {n9}',
    ),
    'vendor': (
        'карточка контрагента|реестр поставщиков|анкета организации|профиль юридического лица',
        'vendor profile|supplier register|company intake|legal entity form',
        [
            ('firm', 'Название организации|Наименование юридического лица|Компания|Фирменное наименование', 'Company name|Legal entity name|Firm|Registered business name'),
            ('branch', 'Отрасль|Сфера деятельности|Отрасль экономики|Основное направление бизнеса', 'Industry|Business sector|Economic sector|Line of business'),
            ('corp', 'ИНН организации|ИНН юрлица|Корпоративный ИНН|ИНН компании', 'Company tax ID|Corporate INN|Legal entity taxpayer number|Business tax identification number'),
            ('reg', 'ОГРН|Регистрационный номер ОГРН|ОГРН организации|Основной госрегномер', 'OGRN|Company OGRN|Primary state registration number|Russian company registration number'),
        ],
        'номер заявки поставки {n10}|код товарной группы {n13}|номер партии {batch}|артикул {sku}|дата пересмотра условий договора {date}|лимит заказа {amount}',
        'supply request number {n10}|product category code {n13}|production batch {batch}|stock item code {sku}|contract terms review date {date}|order limit {amount}',
    ),
    'payroll': (
        'карточка расчёта зарплаты|анкета для начисления|платёжная ведомость работника|учёт оплаты труда',
        'payroll profile|employee payment form|payroll enrolment|salary register',
        [
            ('tax', 'ИНН физлица|ИНН работника|Личный ИНН|ИНН сотрудника', 'Individual tax ID|Employee INN|Personal tax number|Individual taxpayer ID'),
            ('pension', 'СНИЛС|СНИЛС работника|Страховой номер индивидуального лицевого счёта|Номер СНИЛС', 'SNILS|Employee SNILS|Pension insurance number|Individual insurance account number'),
            ('wage', 'Зарплата|Оплата труда работника|Размер заработной платы|Заработок сотрудника', 'Salary|Employee compensation|Wage|Employee earnings'),
        ],
        'номер расчётной ведомости {n12}|номер сводного отчёта {n11}|код статьи расходов {n6}|сумма хозяйственных затрат {amount}|отчётный период {month}|дата закрытия кассы {date}',
        'payroll report reference {n12}|summary ledger number {n11}|expense category {n6}|office expenditure {amount}|reporting month {month}|cash desk closure date {date}',
    ),
}


# Each format uses its own set of record operations and a distinct presentation
# of the fields. Operations apply to the particular object named by the topic.
OPERATIONS = (
    (
        'Заполняется при регистрации', 'Вносится дежурным оператором',
        'Предоставлено заявителем', 'Сверено по первичному документу',
        'Восстановлено из бумажного архива', 'Принято при личном обращении',
        'Перенесено из предыдущей анкеты', 'Подготовлено к проверке',
        'Проверено при повторном обращении', 'Уточнено владельцем',
        'Запись после ручной сверки', 'Выписка для внутреннего согласования',
        'Раздел формы для администратора', 'Согласовано при актуализации',
    ),
    (
        'Колонки импорта из архива', 'Список для выгрузки в реестр',
        'Выгрузка на момент закрытия формы', 'Срез после ручного ввода',
        'Таблица сверки с анкетой', 'Столбцы файла переноса',
        'Экспорт новых поступлений', 'Пакет для последующей верификации',
        'Результат объединения записей', 'Выгрузка действующих записей',
        'Строка для восстановления сведений', 'Данные на подтверждение',
        'Представление для печати', 'Таблица исправленных строк',
    ),
    (
        'В карточку добавлены значения', 'Система приняла следующие поля',
        'После чтения формы получены атрибуты', 'При синхронизации установлены свойства',
        'Поля перенесены в основной раздел', 'Служба верификации получила параметры',
        'Из черновика восстановлены поля', 'Запись расширена атрибутами',
        'Исправления применены к свойствам', 'Внутренний каталог вернул данные',
        'Для просмотра разрешены свойства', 'Запрошены исходные атрибуты',
        'Импорт завершён со значениями', 'Для обновления подготовлены поля',
    ),
    (
        'Лист регистрации, заполненная часть', 'Карточка, экземпляр для дела',
        'Актуальный вариант выписки', 'Опись вложения к анкете',
        'Передаточный лист с заполненными строками', 'Приложение к обращению',
        'Лист для подписи при приёме', 'Ведомость, экземпляр архива',
        'Содержание электронной формы', 'Печатный экземпляр заявления',
        'Контрольные строки на момент приёма', 'Приложение к акту сверки',
        'Корешок выданной выписки', 'Вкладной лист после уточнения',
    ),
    (
        'Сведения приняты как указано ниже', 'Решение принято после сверки полей',
        'На запрос о записи вернулись значения', 'В работе осталась последняя редакция',
        'Из формы выделен содержательный блок', 'При разборе вложения получены данные',
        'Операция завершилась обновлением полей', 'По итогам приёма сформирована выписка',
        'В бумажную копию внесены значения', 'Запись разрешена к сохранению',
        'Для контроля выделены параметры', 'Отмечено совпадение исходных сведений',
        'При повторной подаче указаны поля', 'Проверяющий подтвердил содержимое',
    ),
    (
        'Параметры запроса из карточки', 'Объект передан на обработку',
        'Обновление через интерфейс загрузки', 'Значения новой записи',
        'Поля в сообщении регистратора', 'Параметры для восстановления',
        'Ответ модуля чтения', 'Содержимое переданного пакета',
        'Структура входящего сообщения', 'Результат чтения по запросу',
        'Аргументы операции добавления', 'Свойства в ответе на выгрузку',
        'Набор значений для сохранения', 'Поля из сообщения об уточнении',
    ),
    (
        'Submitted intake fields', 'Imported registry columns',
        'Verified details from the original form', 'Current record snapshot',
        'Approved values for the register', 'Form completion result',
        'Fields amended at intake', 'Details retrieved for reconciliation',
        'Archived form reconstruction', 'Values retained after review',
        'Data transferred to the master record', 'Extract prepared for filing',
        'Resolved attributes after synchronization', 'Record returned to the reviewer',
    ),
    (
        'Manual request payload', 'Form service response',
        'Record attributes after migration', 'Source properties at import',
        'Registry update arguments', 'Accepted submission content',
        'Fields read from the attachment', 'Information retained in the archive',
        'Details confirmed by the submitter', 'Current attributes in the index',
        'Parameters queued for verification', 'Record properties returned by the reader',
        'Values accepted during correction', 'Fields prepared for delivery',
    ),
)


def _positive(family, operation, title, labels, values):
    """Render a record with its fields already put in the desired order."""
    if family == 1:  # form displayed to a clerk
        return '\n'.join([title.capitalize(), operation] +
                         [f'{label} [{value}]' for label, value in zip(labels, values)])
    if family == 2:  # semicolon-delimited interchange
        return f'{operation} ({title})\n' + ';'.join(labels) + '\n' + ';'.join(values)
    if family == 3:  # property list in an import status message
        return f'{operation} ({title}): ' + ' | '.join(
            f'{label}={value}' for label, value in zip(labels, values))
    if family == 4:  # paper extract or transmittal sheet
        return f'{operation}\nРаздел «{title}»\n' + '\n'.join(
            f'• {value} — {label.lower()}' for label, value in zip(labels, values))
    if family == 5:  # review log, fields described as quotations
        return f'{operation}. Раздел «{title}»: ' + '. '.join(
            f'«{label}»: «{value}»' for label, value in zip(labels, values)) + '.'
    if family == 6:  # line protocol/tagged export
        return f'{operation}\nТип записи>{title}\n' + '\n'.join(
            f'<поле имя="{label}">{value}</поле>' for label, value in zip(labels, values))
    if family == 7:  # spreadsheet or ledger extract
        return f'{operation} — {title}\n' + ','.join(f'"{label}"' for label in labels) + '\n' + ','.join(
            f'"{value}"' for value in values)
    # A help desk/property inspector displays values first.
    return f'{operation}\nRecord type: {title}\n' + '\n'.join(
        f'[{value}] ({label})' for label, value in zip(labels, values))


def _negative(family, number, item):
    status = (
        ('Приёмка материалов', 'Запись для отдела снабжения', 'Отметка регистратора',
         'Лист проверки оборудования', 'Ведомость работ', 'Текущая карточка операции'),
        ('Колонки технической выгрузки', 'Входная таблица', 'Контрольная выгрузка',
         'Строка для архива', 'Журнал производственных данных', 'Файл ежедневного отчёта'),
        ('В журнале отмечено', 'Система приняла параметр', 'Найден атрибут',
         'Свойство сохранено', 'Импортирован показатель', 'Получен итог'),
        ('Раздел описи', 'Лист внутренних заявок', 'Приложение к накладной',
         'Строка инвентаризации', 'Печатная выписка', 'Корешок отчёта'),
        ('Сведения внесены при приёмке', 'Выгрузка прошла проверку', 'При обходе сделана отметка',
         'Строка внесена в сводку', 'Полученная запись сохранена', 'При закрытии периода указан параметр'),
        ('Параметры операции', 'Ответ службы импорта', 'Значения в техническом пакете',
         'Аргументы обработки', 'Свойство результата', 'Входящее сообщение'),
        ('Inventory row', 'Internal import table', 'Operations digest',
         'Archive export', 'Production log', 'Department spreadsheet'),
        ('Processing attribute', 'Import response', 'Technical message content',
         'Inspected property', 'Transaction parameter', 'Operations record'),
    )[family - 1][number]
    label, value = item.rsplit(' ', 1)
    if family == 1:
        return f'{status}\n{label.capitalize()} [{value}]'
    if family == 2:
        return f'{status}\n{label};Состояние\n{value};Принято'
    if family == 3:
        return f'{status}: {label}={value} | результат=сохранено'
    if family == 4:
        return f'{status}\n• {value} — {label}\n• Исполнение отмечено'
    if family == 5:
        return f'{status}. В поле «{label}» стоит «{value}».'
    if family == 6:
        return f'{status}\n<поле имя="{label}">{value}</поле>'
    if family == 7:
        return f'{status}\n"{label}","Disposition"\n"{value}","Recorded"'
    return f'{status}\n[{value}] ({label})\nStatus: completed'


def generate():
    for topic, (ru_titles, en_titles, fields, ru_noise, en_noise) in DATA.items():
        for family in range(1, 9):
            english = family >= 7
            lang = 'en' if english else 'ru'
            titles = (en_titles if english else ru_titles).split('|')
            orderings = list(permutations(fields))
            for i, operation in enumerate(OPERATIONS[family - 1]):
                order = orderings[(i + 3 * family) % len(orderings)]
                title = titles[(i + family) % len(titles)]
                labels = [
                    field[2 if english else 1].split('|')[(i + family + j) % 4]
                    for j, field in enumerate(order)
                ]
                values = ['{' + field[0] + '}' for field in order]
                yield topic, str(family), lang, _positive(family, operation, title, labels, values)
            noise = (en_noise if english else ru_noise).split('|')
            for i, item in enumerate(noise):
                yield topic, str(family), lang, _negative(family, i, item)
