"""Conversations and call transcripts for Sol."""

# Each field has several independent ways to elicit it. The separator between
# a question and its response is controlled by the conversation format.
FIELDS = {
    'staff': (
        ('last', 'Как ваша фамилия?|С какой фамилией вас записать?|Фамилия как в трудовой?|Что поставить в графу фамилии?', 'Your surname?|Which family name should I use?|What surname appears on your records?|Last name for the badge?'),
        ('first', 'А имя какое?|Как к вам обращаться?|Имя полностью скажите.|Назовите своё имя.', 'Given name, please.|What may I call you?|And your first name?|Which name comes before the surname?'),
        ('middle', 'Отчество есть?|Как звучит отчество?|Уточните своё отчество.|Что записать после имени?', 'What is your patronymic?|And the patronymic?|Middle name on the record?|Please confirm your middle name.'),
        ('job', 'Кем работаете?|Что у вас за должность?|Как записать вашу позицию?|Кем вас приняли в штат?', 'What is your job title?|What do you do for work?|Which position are you filling?|What title goes on the staff list?'),
    ),
    'origin': (
        ('dob', 'Когда вы родились?|Назовите дату своего рождения.|День рождения с годом какой?|Число, месяц и год рождения?', 'When were you born?|Full date of birth?|What is your birthday including the year?|Give me the date you were born.'),
        ('town', 'Где вы родились?|Место рождения из анкеты?|Какой населённый пункт указан при рождении?|Что стоит в графе места рождения?', 'Where were you born?|Birthplace on the record?|What is your town of birth?|Which place appears on your birth record?'),
        ('country', 'Гражданство какое?|Гражданином какой страны являетесь?|Какую страну писать в поле гражданства?|Чьё у вас гражданство?', 'What citizenship do you hold?|Which country are you a citizen of?|Nationality for the form?|What country issued your citizenship?'),
    ),
    'reply': (
        ('mail', 'Куда отослать письмо?|Продиктуйте электронную почту.|Какой почтовый ящик указывать?|На какой e-mail отвечать?', 'Where shall I email the reply?|Email address please?|Which mailbox should we use?|What email can I reach you at?'),
        ('call', 'На какой телефон перезвонить?|Номер для связи?|Куда звонить, если не получится?|Какой телефон использовать?', 'What number should I call?|Phone for the callback?|Which telephone can I reach you on?|Where can I call if it fails?'),
        ('link', 'А ссылка на вашу страницу?|Где информация в интернете?|Какой адрес сайта открыть?|Пришлите ссылку для просмотра.', 'Where is your page online?|Which web address should I open?|Send the page link please.|What URL has the details?'),
    ),
    'login': (
        ('user', 'Под каким логином входили?|Как зовётся учётка для входа?|Что вводите в поле пользователя?|Продиктуйте имя пользователя.', 'Which username do you sign in with?|What is the login name?|Name on the sign-in screen?|Which account username are you using?'),
        ('pass', 'Какой пароль Вы задали?|Что вводите в поле пароля?|Пароль от этой учётки?|Какой пароль сохранил браузер?', 'What password did you set?|What goes into the password box?|Password for that account?|Which password was saved?'),
    ),
    'session': (
        ('ip', 'Какой IP виден в сети?|Откуда по IP пришёл запрос?|Продиктуйте сетевой IP.|Какой IP у соединения?', 'What IP is visible on the network?|Source IP on the request?|Give me the IP address.|Which IP is the connection using?'),
        ('mac', 'А какой MAC у адаптера?|Физический адрес интерфейса?|Какой аппаратный MAC указан?|Сможете прочитать MAC сетевой карты?', 'What is the adapter MAC?|Hardware address on the interface?|Which MAC does the device report?|Read the network card MAC address.'),
        ('session', 'Строка cookie целиком какая?|Что в заголовке Cookie для сессии?|Пришлите пару имя и значение cookie.|Какую cookie браузер посылает?', 'What is the complete cookie pair?|Read the session Cookie header.|Paste the cookie name and value.|Which cookie does the browser send?'),
        ('key', 'А токен доступа какой?|Какой ключ авторизации приложили?|Что передаётся как токен?|Назовите API-ключ.', 'What is the access token?|Which authorization key was attached?|What value is sent as the token?|Give me the API key.'),
    ),
    'mailing': (
        ('postal', 'Какой индекс на конверте?|Индекс почтовой доставки?|Подскажите почтовый индекс.|Что писать в поле индекса?', 'Postal code on the envelope?|What is the delivery postcode?|ZIP or postal code please?|Which postal code goes on the form?'),
        ('city', 'В какой город доставка?|Как записать населённый пункт?|Что указывать как город?|Город по этому адресу какой?', 'Which city gets the parcel?|Town or city on the label?|What belongs in the city field?|What is the address city?'),
        ('road', 'Улица какая?|Как называется улица доставки?|Назовите улицу по адресу.|По какой улице ехать?', 'What is the street?|Which street is the delivery on?|Street name for the address?|Which road should they take?'),
        ('house', 'Дом и квартира какие?|Номер дома с квартирой?|Уточните дом и помещение.|Что писать после улицы?', 'House and apartment please.|What are the building and unit?|Which house and flat?|What follows the street?'),
    ),
    'fieldwork': (
        ('area', 'Как называется место выезда?|Название местности какое?|Где была группа, название объекта?|Какой это географический объект?', 'What is the site called?|Name of the geographical area?|Where was the field team, by name?|Which geographic landmark is this?'),
        ('point', 'Какие GPS-координаты сняли?|Широта и долгота этой точки?|Где на карте, числом по GPS?|Пришлите пару координат.', 'What GPS coordinates did you record?|Latitude and longitude of the spot?|What are the map coordinates?|Send the GPS coordinate pair.'),
    ),
    'bank': (
        ('bank', 'Как называется банк?|Какой банк указан у получателя?|Кредитная организация какая?|Банк для перевода назовите.', 'What is the bank called?|Which bank is listed for the beneficiary?|Name of the banking institution?|Which bank is handling the payment?'),
        ('route', 'Какой у банка БИК?|Банковский идентификационный код?|БИК из справочника сможете прочитать?|Что стоит в графе БИК?', 'What is the domestic bank BIC?|Russian bank identification code?|Can you read the domestic BIC?|Which local bank code is shown?'),
        ('clearing', 'Корсчёт банка продиктуете?|Какой корреспондентский счёт?|Что банк указал как корсчёт?|Номер корреспондентского счёта?', 'What is its correspondent account?|Can you read the bank correspondent account?|Which correspondent account is listed?|Correspondent account number please.'),
        ('swift', 'А международный SWIFT какой?|Код SWIFT для входящего платежа?|Что указанo в поле SWIFT?|Назовите SWIFT банку-отправителю.', 'What is the international SWIFT identifier?|SWIFT code for receiving the funds?|What is in the SWIFT field?|Read the SWIFT code to the sender.'),
    ),
    'refund': (
        ('savings', 'На какой личный банковский счёт вернуть?|Номер вашего счёта физлица?|Что стоит в реквизитах личного счёта?|Продиктуйте счёт частного клиента.', 'What is your personal bank account number?|Which individual account gets the refund?|Read the personal account details.|What personal account should we use?'),
        ('current', 'Какой расчётный счёт фирмы?|Счёт организации для перевода?|Номер расчётного счёта предприятия?|Куда платить по счёту юрлица?', 'What is the company settlement account?|Business current account for payment?|Which corporate bank account number?|Where do we pay the company?'),
        ('foreign', 'Международный IBAN какой?|Укажите IBAN зарубежного счёта.|Какой IBAN в реквизитах?|Что на бланке в графе IBAN?', 'What is the international IBAN?|Give the overseas account IBAN.|Which IBAN is listed?|What is written in the IBAN field?'),
        ('purse', 'Номер ЭСП какой?|Куда на электронное средство платежа вернуть?|Какой номер у электронного кошелька?|Прочитайте номер ЭСП.', 'What is the electronic payment instrument number?|Which e-wallet number gets the refund?|Read out the electronic payment account.|What number identifies the payment instrument?'),
    ),
    'card': (
        ('card', 'Номер карты какой?|Какой PAN карты?|Продиктуете номер банковской карты?|Что написано длинным номером на карточке?', 'What is the card number?|Card PAN please?|Read the payment card number.|Which long number appears on the card?'),
        ('secret', 'Какой CVV карты?|Код проверки на обороте карты?|А CVC для этой карты?|Что стоит в поле CVV?', 'What is the card CVV?|Verification code on the back of the card?|And the card CVC?|What is in the CVV field?'),
        ('pin', 'Какой PIN от этой карты?|Пин-код банковской карты?|Что обычно набираете в банкомате как PIN?|Прочитайте PIN самой карты.', 'What is the card PIN?|PIN code for the bank card?|What PIN do you enter at the ATM?|Read the PIN for the card itself.'),
        ('until', 'До какого месяца и года карта действует?|Какой срок действия на карте?|Дата окончания действия карты?|Что написано рядом с valid thru?', 'What month and year does the card expire?|What is the card expiry?|Expiration date on the card?|What appears next to valid thru?'),
    ),
    'vehicle': (
        ('vehicle', 'Какой VIN у машины?|Номер кузова по VIN?|Прочитайте идентификатор VIN.|VIN в документах какой?', 'What is the vehicle VIN?|VIN chassis identifier?|Read the VIN from the plate.|Which VIN is in the paperwork?'),
        ('plate', 'Госномер с регионом какой?|Что на регистрационном знаке?|Номер автомобиля вместе с регионом?|Продиктуйте госномер машины.', 'License plate including region?|What is on the registration plate?|Registration number including region?|Read the car plate.'),
        ('pts', 'Серия и номер ПТС?|Какой номер паспорта транспортного средства?|Что указано как номер ПТС?|Прочитайте номер ПТС.', 'What is the vehicle title document number?|Read the vehicle passport number.|PTS document number?|Which vehicle title number is listed?'),
        ('motor', 'Номер полиса ОСАГО какой?|Что в графе номера страховки ОСАГО?|Продиктуйте номер ОСАГО.|Какой номер обязательной автостраховки?', 'What is the compulsory motor insurance policy number?|OSAGO policy number?|Read the mandatory auto insurance identifier.|Which OSAGO number is listed?'),
    ),
    'driver': (
        ('dcode', 'Какая серия водительских прав?|Серия ВУ какая?|Прочитайте начало серии удостоверения водителя.|Что в поле серии водительского удостоверения?', 'What is the driving licence series?|Read the licence series.|Series printed on the driving permit?|Which series is on your driving licence?'),
        ('did', 'Какой номер водительского удостоверения?|А номер прав?|Номер ВУ отдельно скажите.|Прочитайте номер документа водителя.', 'What is the driver licence number?|And the licence number?|Read the permit number separately.|Which number is on the driving credential?'),
    ),
    'passport': (
        ('pcode', 'Какая серия внутреннего паспорта?|Серию паспорта прочитайте.|Что написано в поле серии паспорта?|Какая паспортная серия?', 'What is the internal passport series?|Read the passport series.|Series in the passport field?|Which passport series is listed?'),
        ('pid', 'Какой номер паспорта?|Прочитайте номер без серии.|Паспортный номер какой?|Что стоит в графе номера паспорта?', 'What is the passport number?|Read the number separately from the series.|Passport number please.|What is in the passport number field?'),
        ('issued', 'Кем выдан паспорт?|Что написано в строке кем выдан?|Какой орган выдал паспорт?|Продиктуйте запись выдавшего органа.', 'Who issued the passport?|Read the issuing authority.|Which agency issued the passport?|What does the issuer field say?'),
        ('dept', 'Код подразделения в паспорте какой?|Назовите код органа выдачи паспорта.|Код подразделения на странице выдачи?|Что записано в поле кода подразделения?', 'Which department code is on the passport?|Passport issuing office code?|Read the code of the issuing department.|What is listed under department code?'),
    ),
    'vendor': (
        ('firm', 'Как называется организация?|Полное название фирмы?|Как вас записать в качестве юрлица?|Как указано название компании?', 'What is the organization called?|Full company name?|What legal entity should I record?|What name is listed for the company?'),
        ('branch', 'Какая отрасль у фирмы?|В какой сфере работает компания?|Что писать как отрасль?|Какое направление бизнеса основное?', 'What industry is the company in?|Which business sector?|What industry goes on the form?|What is its main field of business?'),
        ('corp', 'Какой ИНН у юридического лица?|ИНН организации?|Прочитайте налоговый номер фирмы.|ИНН именно компании какой?', 'What is the corporate tax ID?|Company taxpayer number?|Read the legal entity tax number.|Which taxpayer ID belongs to the firm?'),
        ('reg', 'ОГРН организации какой?|Номер госрегистрации юрлица?|Продиктуйте ОГРН фирмы.|Что у компании в графе ОГРН?', 'What is the company OGRN?|State registration number of the company?|Read the company registration number.|What is listed as the OGRN?'),
    ),
    'payroll': (
        ('tax', 'Ваш ИНН как физлица какой?|Номер налогоплательщика сотрудника?|Продиктуйте личный ИНН.|ИНН из личной карточки какой?', 'What is your individual tax ID?|Employee taxpayer number?|Read your personal tax number.|Which individual tax ID is on file?'),
        ('pension', 'СНИЛС сотрудника какой?|Ваш номер индивидуального лицевого счёта?|Прочитайте СНИЛС.|Номер страхового пенсионного счёта?', 'What is the employee SNILS?|Your personal pension insurance number?|Read the SNILS identifier.|Which pension insurance number is on file?'),
        ('wage', 'Какой у вас оклад, за какой период?|Сколько составляет ваша зарплата?|Как в договоре указана оплата труда?|Какую зарплату начисляют по договору?', 'What is your salary including pay period?|How much are you paid in wages?|What pay is stated in the employment agreement?|What is your regular salary?'),
    ),
}

NEGATIVE = {
    'staff': (
        'Почему на пропуске {n6}?|Это инвентарный номер турникета.',
        'Кто получит коробку {batch}?|Поставьте на свободную полку.',
        'Что заменяет строка {sku}?|Артикул запасной панели.',
        'Зачем здесь {n3}?|Это число открытых вакансий.',
        'Когда сверяем старый каталог?|Встреча назначена на {date}.',
        'Что значит {version}?|Версия программы учёта смен.',
        'Why is {n6} on the badge reader?|It is the inventory code.',
        'Where does lot {batch} go?|Put it in the spare parts bin.',
        'What is {sku} on the sheet?|The replacement panel SKU.',
        'What does {n3} refer to?|The count of open positions.',
        'When is the orientation session?|It is scheduled for {date}.',
        'What does {version} mean here?|It is the roster software release.',
    ),
    'origin': (
        'Когда создали фотокопию?|Скан от {date}.',
        'Под датой {month} что понимается?|Месяц запуска линии.',
        'Где на этикетке партия?|Строка {batch}.',
        'Поправить код {n6}?|Да, это номер заявки на исправление.',
        'Откуда {n4} на карточке?|Внутренний номер бланка.',
        'Что за {n9} на упаковке?|Каталожный идентификатор.',
        'When was the copy scanned?|On {date}.',
        'What does {month} stand for?|The month the line opened.',
        'Where is the batch on the label?|Look for {batch}.',
        'Should I correct {n6}?|Yes, it is the amendment request number.',
        'What is {n4} on the tag?|An internal stationery number.',
        'What is {n9} on the carton?|The catalog identifier.',
    ),
    'reply': (
        'Что пришло в уведомлении?|Код подтверждения доставки {n6}.',
        'Куда внести {n11}?|В журнал заказов, это номер отправления.',
        'Что набрать для поиска посылки?|Номер заказа {n10}.',
        'Почему сообщение содержит {n3}?|Столько пропущенных вызовов в очереди.',
        'Что в теме уведомления?|Сервисное обращение {batch}.',
        'Как проверить новых клиентов приложения?|Посмотреть журнал версии {version}.',
        'What did the delivery message say?|Delivery confirmation code {n6}.',
        'Where does {n11} belong?|In the dispatch ledger, it is the shipment ID.',
        'What shall I type to track the parcel?|Order number {n10}.',
        'What is {n3} in the notification?|The pending call count.',
        'What was the notification subject?|Service request {batch}.',
        'Which release logs should we check?|The logs for version {version}.',
    ),
    'login': (
        'Система снова просит цифры?|Это одноразовый код СМС {n6}.',
        'Что за последовательность {batch}?|Метка партии упаковки.',
        'Почему {n4} в сообщении?|Это код открытия ячейки хранения.',
        'Что введено в строке поиска?|Артикул {sku}.',
        'Что показывает терминал?|Версию прошивки {version}.',
        'Чему равна сумма в поле ввода?|Цена услуги {amount}.',
        'Does the system ask for digits again?|One-time SMS code {n6}.',
        'What is the sequence {batch}?|The packaging lot marker.',
        'Why is {n4} in the message?|The locker opening code.',
        'What did you type into the search box?|The product SKU {sku}.',
        'What is the terminal showing?|Firmware release {version}.',
        'What does the amount box contain?|Service price {amount}.',
    ),
    'session': (
        'Почему число {n9} в журнале?|Сумма пакетов за смену.',
        'На корпусе {batch}, это что?|Производственная партия.',
        'Что шлюз пишет в отчёте?|Номер инцидента {n12}.',
        'В какой прошивке случилось?|В релизе {version}.',
        'Когда начался сеанс проверки?|Диагностика от {date}.',
        'Прочитайте код ошибки.|Код ошибки связи {n3}.',
        'Why is {n9} in the log?|The packet count for the shift.',
        'What does {batch} on the case mean?|Manufacturing lot.',
        'What does the gateway report show?|Incident number {n12}.',
        'Which firmware showed the issue?|Release {version}.',
        'When did the diagnostic run start?|On {date}.',
        'Read the error report.|Communication fault code {n3}.',
    ),
    'mailing': (
        'На наклейке {n6}, куда внести?|Номер сортировочного лотка.',
        'Какой размер коробки?|По длинной стороне {size}.',
        'Для какого заказа этикетка?|Заказ {n10}.',
        'Какая партия пакетов нужна?|Возьмите {batch}.',
        'Какого числа курьер забрал мешок?|По журналу {date}.',
        'Что стоит в конце штрихкода?|Номер товарной позиции {n13}.',
        'Where does {n6} on the sticker go?|Sorting tray number.',
        'How big is the box?|The long edge is {size}.',
        'Which order is this label for?|Order {n10}.',
        'Which lot of bags do we need?|Use {batch}.',
        'When did the courier take the sack?|The dispatch log says {date}.',
        'What is that at the end of the barcode?|Product item number {n13}.',
    ),
    'fieldwork': (
        'Что написано поверх карты?|Номер версии {version}.',
        'Какой габарит мерной рейки?|Длина {size}.',
        'Что за цифры на образце?|Номер пробирки {n6}.',
        'Какой идентификатор маршрута в плане?|Номер задания {n10}.',
        'Когда калибровали компас?|Калибровка от {date}.',
        'Как отсортировать грунт?|По номеру партии {batch}.',
        'What is written over the map?|Version {version}.',
        'How long is the measuring rod?|Its length is {size}.',
        'What are the digits on the sample?|Tube number {n6}.',
        'Which assignment is in the route plan?|Job number {n10}.',
        'When was the compass calibrated?|On {date}.',
        'How should I sort the soil samples?|By lot number {batch}.',
    ),
    'bank': (
        'Что означает длинное число {n20}?|Это номер операции в журнале.',
        'Откуда код {n9}?|Классификатор расходных материалов.',
        'А идентификатор {n10}?|Номер заказа поставки.',
        'Какова цена обслуживания?|В договоре {amount}.',
        'Когда подписали акт?|Отметка от {date}.',
        'Какой номер на пачке чековой бумаги?|Производственная партия {batch}.',
        'What is the long number {n20}?|Transaction journal identifier.',
        'Where did code {n9} come from?|Supply category number.',
        'What about identifier {n10}?|Purchase order reference.',
        'How much is the maintenance?|The agreement says {amount}.',
        'When was acceptance signed?|The record says {date}.',
        'What is on the receipt paper pack?|Manufacturing lot {batch}.',
    ),
    'refund': (
        'Что за номер {n20} напечатан?|Номер претензии к поставке.',
        'Сколько снимаем с товарной позиции?|Цена возврата {amount}.',
        'Что приложить к фото коробки?|Артикул изделия {sku}.',
        'Можно отследить по {n16}?|Да, это номер посылки.',
        'Когда вернуть тару?|Срок приёмки {date}.',
        'Почему указан {n13}?|Это код серии наклеек.',
        'What is number {n20} on the printout?|The delivery claim identifier.',
        'How much do we deduct for that item?|Refund amount {amount}.',
        'What accompanies the carton photo?|Product SKU {sku}.',
        'Can we track it using {n16}?|Yes, that is the parcel reference.',
        'When must we return the crate?|Acceptance date {date}.',
        'Why is {n13} printed here?|Sticker production sequence.',
    ),
    'card': (
        'Какие цифры прислали для подтверждения?|Одноразовый код {n4}.',
        'Что за число {n3} на обороте упаковки?|Номер страницы инструкции.',
        'С какого месяца действует акция?|Начало {month}.',
        'Длинная строка на чеке какая?|Номер покупки {n16}.',
        'Сколько стоит доставка?|При оформлении было {amount}.',
        'Что на пломбе контейнера?|Номер партии {batch}.',
        'Which digits were sent for confirmation?|One-time code {n4}.',
        'What is {n3} on the back of the box?|Instruction page number.',
        'When does the promotion start?|Beginning {month}.',
        'What is the long line on the receipt?|Purchase reference {n16}.',
        'How much does shipping cost?|Checkout showed {amount}.',
        'What is on the container seal?|Batch number {batch}.',
    ),
    'vehicle': (
        'Прочитайте номер на коробке фильтра.|Артикул {sku}.',
        'Когда меняли колодки?|Обслуживание от {date}.',
        'Какая партия шин приехала?|На бирке {batch}.',
        'Что за цифры {n16} в наряде?|Заводской серийный номер насоса.',
        'Сколько стоит комплект стекла?|По накладной {amount}.',
        'Какой зазор в креплении?|Норма {size}.',
        'Read the number on the filter box.|SKU {sku}.',
        'When were the pads replaced?|Service on {date}.',
        'Which tire lot arrived?|The tag says {batch}.',
        'What is {n16} on the work order?|The pump manufacturing serial.',
        'How much is the glass kit?|Invoice shows {amount}.',
        'What is the clearance at the mount?|Standard gap {size}.',
    ),
    'driver': (
        'Какой номер талона в очередь?|На дисплее {n4}.',
        'Что за число на обложке журнала?|Номер тиража {n6}.',
        'Когда будет занятие по парковке?|По графику {date}.',
        'Что значит {version} в инструкции?|Редакция учебной программы.',
        'Эту накладную по чему искать?|По номеру заказа {n9}.',
        'Какой идентификатор у комплекта конусов?|Артикул {sku}.',
        'What is the queue ticket number?|The display shows {n4}.',
        'What is the number on the ledger cover?|Print run number {n6}.',
        'When is the parking lesson?|Scheduled for {date}.',
        'What is {version} in the instructions?|Training program revision.',
        'How do I look up the delivery slip?|Purchase order {n9}.',
        'What identifies the set of cones?|Product SKU {sku}.',
    ),
    'passport': (
        'На бланке внизу {n4}, что значит?|Номер редакции макета.',
        'Какой номер талона у аппарата?|В очереди {n6}.',
        'Когда сборник напечатан?|На обложке дата {date}.',
        'Какая партия защитных чехлов?|Маркировка {batch}.',
        'Для какого заказа конверты?|Заказ на канцтовары {n10}.',
        'Что указать при покупке обложек?|Артикул {sku}.',
        'What does {n4} at the bottom of the sheet mean?|Layout revision number.',
        'Which ticket did the machine issue?|Queue ticket {n6}.',
        'When was the booklet printed?|Cover date {date}.',
        'Which batch of protective sleeves?|Lot marker {batch}.',
        'Which order are the envelopes for?|Stationery order {n10}.',
        'What should I quote when buying covers?|SKU {sku}.',
    ),
    'vendor': (
        'Какой номер на коробке с крепежом?|Номер товара {n13}.',
        'О чём запись {n10} в журнале?|Заказ расходников.',
        'По какой цене отдали партию?|Стоимость {amount}.',
        'Что печатает принтер на этикетке?|Код упаковки {batch}.',
        'Когда приняли оборудование?|Акт от {date}.',
        'Какую версию инструкции читать?|Редакцию {version}.',
        'What number is on the fastener box?|Product number {n13}.',
        'What is entry {n10} in the ledger?|A consumables order.',
        'How much did that lot sell for?|Price {amount}.',
        'What does the label printer show?|Packaging lot {batch}.',
        'When did the machinery arrive?|Acceptance record {date}.',
        'Which manual should we read?|Revision {version}.',
    ),
    'payroll': (
        'Какую цену поставили в каталоге?|За комплект {amount}.',
        'Что за строка {n12} в накладной?|Номер отгрузки партии.',
        'Для чего код {n11} на складе?|Это код товарной позиции.',
        'Когда сформировали квартальный отчёт?|На титуле {date}.',
        'Какой номер у партии бумаги?|На коробке указано {batch}.',
        'Какой релиз отчётной программы?|Версия {version}.',
        'What price did we put in the catalog?|Per set {amount}.',
        'What is line {n12} on the invoice?|The shipment reference.',
        'What is code {n11} in the stockroom?|Product item identifier.',
        'When was the quarterly report prepared?|The cover says {date}.',
        'Which batch is the paper from?|The box says {batch}.',
        'Which reporting software release?|Version {version}.',
    ),
}


def render(family, pairs, index):
    """Render the ordered exchanges in distinct conversational formats."""
    if family == 1:
        return '\n'.join(f'— {q}\n— {a}' for q, a in pairs)
    if family == 2:
        return '\n'.join(f'[Запись звонка] {q}\nАбонент: {a}' if i == 0 else
                         f'Оператор: {q}\nАбонент: {a}' for i, (q, a) in enumerate(pairs))
    if family == 3:
        return '\n'.join(f'Сообщение: {a}\nУточняю, это в ответ на «{q}»' if i == 0 else
                         f'Ещё прислали {a} («{q}»)' for i, (q, a) in enumerate(pairs))
    if family == 4:
        return '\n'.join(f'Уточнили: «{q}»\nСобеседник ответил «{a}»' if i == 0 else
                         f'Следом — «{q}» — «{a}»' for i, (q, a) in enumerate(pairs))
    if family == 5:
        return '\n'.join(f'Мне написали: {q}\nОтвечаю сообщением — {a}' if i == 0 else
                         f'Входящее: {q}\nМой ответ: {a}' for i, (q, a) in enumerate(pairs))
    if family == 6:
        return '\n'.join(f'Вопрос по громкой связи: {q}\nПередаю: {a}' if i == 0 else
                         f'{q}\nГолос на линии: {a}' for i, (q, a) in enumerate(pairs))
    if family == 7:
        return '\n'.join(f'Caller: {q}\nReply: {a}' if i == 0 else f'{q}\n{a}' for i, (q, a) in enumerate(pairs))
    return '\n'.join(f'Q. {q}\nA. {a}' for q, a in pairs) + (
        '\nQ. Did I get everything?\nA. Yes.' if index % 2 else '\nQ. Anything else?\nA. That is all.')


def generate():
    for topic, fields in FIELDS.items():
        for family in range(1, 9):
            lang = 'ru' if family <= 6 else 'en'
            for variant in range(14):
                # Field order and query wording vary independently; neither
                # depends on generated values.
                count = len(fields)
                shift = (variant + family) % count
                order = list(range(count))
                if (variant // count + family) % 2:
                    order.reverse()
                order = order[shift:] + order[:shift]
                pairs = []
                for i in order:
                    tag, ru, en = fields[i]
                    questions = (ru if lang == 'ru' else en).split('|')
                    q = questions[(variant // (4 ** i) + family + i) % len(questions)]
                    pairs.append((q, '{' + tag + '}'))
                yield topic, str(family), lang, render(family, pairs, variant)
            for variant in range(6):
                offset = 0 if lang == 'ru' else 6
                q, a = NEGATIVE[topic][offset + variant].split('|')
                yield topic, str(family), lang, render(family, [(q, a)], variant)
