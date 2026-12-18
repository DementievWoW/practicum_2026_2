"""Independent correspondence templates, including short replies and requests."""

# Phrases before each blank are deliberately interchangeable within a language.
# Each blank has several semantic cues for use in different forms of correspondence.
RU = {
    'staff': {
        'last': 'фамилия {last}|в графу фамилии внесите {last}|по фамилии я {last}|для сортировки по фамилии — {last}|фамилия в документах — {last}',
        'first': 'моё имя {first}|зовут меня {first}|имя для обращения — {first}|в записи имени должно быть {first}|вместо инициалов имя {first}',
        'middle': 'отчество {middle}|по отчеству {middle}|полностью отчество пишется {middle}|средняя часть ФИО — {middle}|отчество для полного обращения {middle}',
        'job': 'по должности я {job}|работаю в должности «{job}»|позиция в штате — {job}|моя специальность по договору — {job}|название занимаемой должности: {job}',
    },
    'origin': {
        'dob': 'родился я {dob}|день моего рождения — {dob}|дата рождения по записи {dob}|при заполнении анкеты дата рождения {dob}|в свидетельстве моя дата рождения {dob}',
        'town': 'место, где я родился, — {town}|мой родной город — {town}|место рождения по документу: {town}|укажите как место рождения {town}|населённый пункт рождения — {town}',
        'country': 'гражданство у меня — {country}|страна моего гражданства {country}|в сведениях о гражданстве — {country}|как гражданство запишите {country}|государство, гражданином которого являюсь, — {country}',
    },
    'reply': {
        'mail': 'писать мне на {mail}|моя почта для писем — {mail}|ответ по электронной почте жду на {mail}|адрес для отправки письма {mail}|для обратной связи оставляю e-mail {mail}',
        'call': 'позвонить мне можно по номеру {call}|мой телефон для разговора — {call}|для звонков оставляю {call}|наберите мой номер {call}|перезвоните на {call}',
        'link': 'материалы доступны по ссылке {link}|вот адрес страницы {link}|перейдите на {link}|наша страница в сети — {link}|веб-сайт для ознакомления {link}',
    },
    'login': {
        'user': 'войти под именем {user}|учётное имя для авторизации — {user}|логин от моего кабинета {user}|пользователь в окне входа {user}|имя аккаунта, которым пользуюсь, — {user}',
        'pass': 'пароль к нему {pass}|секретная строка для входа — {pass}|пароль от моей учётной записи {pass}|для поля пароля использую {pass}|на запрос пароля набираю {pass}',
    },
    'session': {
        'ip': 'сетевой адрес компьютера {ip}|в сети у моего устройства IP {ip}|адрес узла по протоколу IP — {ip}|подключение идёт с адреса {ip}|IP источника запросов — {ip}',
        'mac': 'аппаратный адрес сетевой карты {mac}|MAC моего адаптера — {mac}|адрес сетевого интерфейса на канальном уровне {mac}|на сетевом адаптере указан {mac}|идентификатор интерфейса MAC {mac}',
        'session': 'пара cookie для сеанса {session}|в cookie запроса передаю {session}|идентификация сессии по cookie {session}|браузер хранит сессионную cookie {session}|в заголовке Cookie стоит {session}',
        'key': 'ключ авторизации {key}|для доступа к API мой токен — {key}|токен доступа передаю как {key}|ключ, которым авторизую запросы, {key}|действующий ключ доступа — {key}',
    },
    'mailing': {
        'postal': 'индекс для почты {postal}|на конверт мой почтовый индекс {postal}|по индексу отправления — {postal}|в поле индекса адреса впишите {postal}|цифры почтового индекса {postal}',
        'city': 'город доставки — {city}|в адресе получателя город {city}|куда везти по городу: {city}|населённый пункт на конверте {city}|в строке города у меня {city}',
        'road': 'улица доставки {road}|направить письмо на улицу по адресу {road}|улицу в адресе указываю как {road}|строка улицы — {road}|название улицы для курьера {road}',
        'house': 'дом и квартира — {house}|дальше в адресе {house}|номер дома с квартирой {house}|ждать курьера буду по адресу с номером {house}|на конверте после улицы впишите {house}',
    },
    'fieldwork': {
        'area': 'район выезда обозначен как {area}|место работ в журнале — {area}|полевой участок называется {area}|географический район обследования {area}|едем на участок с названием «{area}»',
        'point': 'точка встречи имеет координаты {point}|по GPS встречаемся в точке {point}|ориентируйтесь по широте и долготе {point}|место, где ждать группу, задано координатами {point}|положение точки на карте — {point}',
    },
    'bank': {
        'bank': 'обслуживающий банк — {bank}|название банка для платежа {bank}|счёт обслуживает {bank}|банк получателя указан как {bank}|банковская организация, через которую перевожу, — {bank}',
        'route': 'БИК этого банка {route}|российский банковский код — {route}|в поле БИК впишите {route}|для идентификации банка указываю БИК {route}|по справочнику банков БИК {route}',
        'clearing': 'корреспондентский счёт {clearing}|номер коррсчёта банка — {clearing}|для межбанковских расчётов его к/с {clearing}|сверьте корреспондентский счёт {clearing}|счёт банка для корреспонденции — {clearing}',
        'swift': 'международный код SWIFT {swift}|код банка в системе SWIFT — {swift}|для перевода из-за рубежа SWIFT {swift}|межбанковский идентификатор SWIFT {swift}|по международному справочнику код SWIFT/BIC {swift}',
    },
    'refund': {
        'savings': 'мой личный счёт в банке {savings}|возврат мне на счёт физлица {savings}|счёт для личных средств — {savings}|реквизит моего банковского счёта {savings}|по счёту частного клиента указано {savings}',
        'current': 'расчётный счёт нашей организации {current}|для расчётов фирмы р/с {current}|юрлицу переводите на расчётный {current}|в реквизитах организации номер расчётного счёта {current}|для возврата предприятию — расчётный счёт {current}',
        'foreign': 'международный номер счёта IBAN {foreign}|по реквизитам за рубежом мой IBAN {foreign}|для международного зачисления используйте IBAN {foreign}|полный номер банковского счёта в формате IBAN {foreign}|в поле IBAN {foreign}',
        'purse': 'номер электронного средства платежа {purse}|ЭСП с номером {purse}|для электронного платежа номер ЭСП {purse}|мой электронный кошелёк имеет номер ЭСП {purse}|в реквизитах электронного платёжного средства {purse}',
    },
    'card': {
        'card': 'номер моей карты {card}|на лицевой стороне карты напечатано {card}|длинный номер банковской карты — {card}|для поля номера карты PAN {card}|платёжная карта с номером {card}',
        'secret': 'код с оборота карты {secret}|проверочный код карты CVV {secret}|в поле CVC карты вводить {secret}|секретный код для проверки онлайн-платежа {secret}|три знака с обратной стороны карты — {secret}',
        'pin': 'ПИН моей карты {pin}|для банкомата код карты {pin}|при снятии наличных ввожу PIN {pin}|персональный код банковской карты — {pin}|ПИН-код, которым подтверждаю операции в терминале, {pin}',
        'until': 'карта годна до {until}|на карте срок действия {until}|действительна по месяц и год {until}|срок окончания действия карты — {until}|на лицевой стороне месяц и год окончания {until}',
    },
    'vehicle': {
        'vehicle': 'VIN моей машины {vehicle}|идентификационный номер автомобиля — {vehicle}|код кузова по VIN {vehicle}|транспортное средство имеет VIN {vehicle}|с кузова перепишите VIN {vehicle}',
        'plate': 'регистрационный знак моей машины {plate}|госномер автомобиля — {plate}|номер на регистрационных табличках {plate}|транспорт зарегистрирован под номером {plate}|для поиска машины на стоянке госномер {plate}',
        'pts': 'паспорт транспортного средства № {pts}|в реквизитах ПТС указан номер {pts}|свой ПТС записал как {pts}|номер паспорта машины — {pts}|для регистрационных бумаг номер ПТС {pts}',
        'motor': 'номер полиса ОСАГО {motor}|застрахован по ОСАГО с номером {motor}|на полисе обязательного автострахования указано {motor}|реквизит страхового полиса ОСАГО — {motor}|по обязательной страховке автомобиля номер ОСАГО {motor}',
    },
    'driver': {
        'dcode': 'серия моих водительских прав {dcode}|в удостоверении водителя серия {dcode}|серия ВУ перед номером — {dcode}|из серии водительского удостоверения перепишите {dcode}|мои права выпущены с серией {dcode}',
        'did': 'номер водительского удостоверения {did}|мои права имеют номер {did}|номер документа водителя — {did}|в удостоверении водителя после серии стоит {did}|в реквизитах ВУ номер {did}',
    },
    'passport': {
        'pcode': 'серия моего паспорта {pcode}|четыре цифры серии паспорта — {pcode}|в начале паспортных реквизитов серия {pcode}|из графы серии паспорта переписал {pcode}|в паспорте серия {pcode}',
        'pid': 'номер паспорта {pid}|следом за серией номер {pid}|паспортный номер — {pid}|в графе номера паспорта {pid}|мой паспорт пронумерован как {pid}',
        'issued': 'паспорт получен в органе (запись в документе) {issued}|в паспорте написано, кем выдан: {issued}|строка о выдаче паспорта: {issued}|реквизит органа выдачи — {issued}|паспорт выдан {issued}',
        'dept': 'код подразделения, выдавшего паспорт, {dept}|в паспорте код подразделения {dept}|шифр подразделения в реквизитах паспорта — {dept}|из графы кода подразделения переписал {dept}|код подразделения органа выдачи паспорта {dept}',
    },
    'vendor': {
        'firm': 'наименование нашей организации {firm}|в договоре имя юрлица — {firm}|договаривайтесь с организацией под названием {firm}|официальное название фирмы {firm}|компания поставщика — {firm}',
        'branch': 'отрасль нашей компании {branch}|направление хозяйственной деятельности — {branch}|работаем в отрасли «{branch}»|сфера экономической деятельности фирмы: {branch}|по отрасли организация относится к «{branch}»',
        'corp': 'ИНН юридического лица {corp}|налоговый номер нашей компании — {corp}|у организации ИНН {corp}|для учёта фирмы её ИНН {corp}|в налоговых реквизитах юрлица {corp}',
        'reg': 'ОГРН нашей организации {reg}|основной регистрационный номер фирмы — {reg}|при регистрации юридическому лицу присвоен ОГРН {reg}|сверьте ОГРН в выписке {reg}|в реестре компания числится под ОГРН {reg}',
    },
    'payroll': {
        'tax': 'мой личный ИНН {tax}|номер налогоплательщика-физлица — {tax}|для удержания налога укажите мой ИНН {tax}|мой индивидуальный налоговый номер {tax}|в реквизитах работника ИНН {tax}',
        'pension': 'СНИЛС работника {pension}|номер моего страхового лицевого счёта — {pension}|для пенсионных отчислений мой СНИЛС {pension}|в страховом свидетельстве номер {pension}|номер индивидуального лицевого счёта {pension}',
        'wage': 'зарплата по договору {wage}|мой оклад составляет {wage}|за работу мне начисляют {wage}|в трудовом договоре оплата труда — {wage}|условленная заработная плата {wage}',
    },
}

EN = {
    'staff': {
        'last': 'my surname is {last}|file me under the family name {last}|the last name on file is {last}|the surname I use on forms is {last}',
        'first': 'my first name is {first}|please call me {first}|I go by the given name {first}|the given name to print is {first}',
        'middle': 'my patronymic is {middle}|the patronymic to include is {middle}|the middle name on my record is {middle}|please spell my patronymic {middle}',
        'job': 'my position is {job}|I hold the post of {job}|my title at work is {job}|please list my job title as {job}',
    },
    'origin': {
        'dob': 'I was born on {dob}|my birth date is {dob}|my date of birth on record is {dob}|for the birthday field enter {dob}',
        'town': 'my birthplace is {town}|the town where I was born is {town}|the place of birth on my record is {town}|please record my place of birth as {town}',
        'country': 'my country of citizenship is {country}|I hold citizenship of {country}|for country of nationality enter {country}|the citizenship field should read {country}',
    },
    'reply': {
        'mail': 'write to my email {mail}|I receive mail at {mail}|please email me at {mail}|the inbox I monitor is {mail}',
        'call': 'you can reach me by phone at {call}|call my number {call}|my telephone number is {call}|for a callback use {call}',
        'link': 'the material is at {link}|see our webpage at {link}|follow the link {link}|the website to consult is {link}',
    },
    'login': {
        'user': 'I sign in as {user}|my username is {user}|the account login is {user}|use the account name {user}',
        'pass': 'my account password is {pass}|I enter {pass} at the password prompt|the sign-in password should be {pass}|the secret I type for the password is {pass}',
    },
    'session': {
        'ip': 'my computer uses IP {ip}|the outgoing IP address is {ip}|the host has IP address {ip}|the network address to inspect is {ip}',
        'mac': 'the adapter MAC is {mac}|my hardware network address is {mac}|the link-layer address is {mac}|the interface reports MAC address {mac}',
        'session': 'my session cookie is {session}|the browser sends this cookie: {session}|the Cookie header carries {session}|the cookie pair stored for the session is {session}',
        'key': 'the access token is {key}|my API key is {key}|I send {key} as the authorization token|the credentials include access key {key}',
    },
    'mailing': {
        'postal': 'the postal code is {postal}|include ZIP or postal code {postal}|the envelope must carry postal code {postal}|the code for sorting my mail is {postal}',
        'city': 'the delivery city is {city}|the city line of my address reads {city}|for the town on the envelope enter {city}|send it to the city listed as {city}',
        'road': 'my street is {road}|the street line is {road}|for the street name enter {road}|use the street address {road}',
        'house': 'the house and flat are {house}|the building and apartment line reads {house}|finish the address with {house}|the dwelling numbers are recorded as {house}',
    },
    'fieldwork': {
        'area': 'our survey area is {area}|the field site is called {area}|our work is in the area named {area}|the geographical area for the visit is {area}',
        'point': 'meet at GPS coordinates {point}|the location on the map is {point}|the latitude and longitude of the checkpoint are {point}|use the coordinate pair {point} to find me',
    },
    'bank': {
        'bank': 'the servicing bank is {bank}|the payment goes through {bank}|the bank name for the transfer is {bank}|the institution to use is {bank}',
        'route': 'the Russian bank routing code is {route}|the BIK on record is {route}|enter bank identification code БИК {route}|use domestic bank code {route}',
        'clearing': 'the correspondent account is {clearing}|for clearing the bank uses correspondent account {clearing}|the bank correspondence account number is {clearing}|please check correspondent account {clearing}',
        'swift': 'the SWIFT code is {swift}|for overseas wires use SWIFT {swift}|the international bank identifier is SWIFT {swift}|the code in the SWIFT directory is {swift}',
    },
    'refund': {
        'savings': 'my personal bank account is {savings}|send personal refunds to my account {savings}|my individual account number is {savings}|for repayment to me use bank account {savings}',
        'current': 'our company current account is {current}|for corporate settlement use current account {current}|the business settlement account number is {current}|the firm holds settlement account {current}',
        'foreign': 'the IBAN is {foreign}|use international account number {foreign} in the IBAN field|for an overseas refund my IBAN is {foreign}|the full bank account in IBAN format is {foreign}',
        'purse': 'the electronic payment instrument number is {purse}|my digital wallet has ЭСП number {purse}|for electronic settlement use payment instrument ID {purse}|the ЭСП number in my payment details is {purse}',
    },
    'card': {
        'card': 'my payment card number is {card}|the long number on my card is {card}|enter the card PAN {card}|the bank card bears number {card}',
        'secret': 'the code on the back of the card is {secret}|my card security code is {secret}|the payment card CVC reads {secret}|online payments ask for card CVV {secret}',
        'pin': 'my bank card PIN is {pin}|the ATM code for my card is {pin}|at the cash machine I type PIN {pin}|the personal identification code of my card is {pin}',
        'until': 'the card expires {until}|the expiry shown on my card is {until}|the payment card is valid through {until}|enter {until} in the card expiration field',
    },
    'vehicle': {
        'vehicle': 'my vehicle has VIN {vehicle}|the vehicle identification number is {vehicle}|the chassis VIN is {vehicle}|look up the car using VIN {vehicle}',
        'plate': 'my registration plate reads {plate}|my car has registration number {plate}|the number on the licence plates is {plate}|look for the vehicle with plate {plate}',
        'pts': 'my vehicle title ПТС has number {pts}|the vehicle passport number is {pts}|the ПТС number is {pts}|check the registration papers for title number {pts}',
        'motor': 'my compulsory motor insurance policy ОСАГО is {motor}|the ОСАГО policy number is {motor}|the motor liability policy number is {motor}|for compulsory motor coverage use policy number {motor}',
    },
    'driver': {
        'dcode': 'my driving licence series is {dcode}|the licence has series code {dcode}|the series on my driver permit reads {dcode}|for the driving licence series enter {dcode}',
        'did': 'my driving licence number is {did}|the driver permit bears number {did}|in the licence number box enter {did}|the number after the licence series is {did}',
    },
    'passport': {
        'pcode': 'the series of my passport is {pcode}|the passport series field reads {pcode}|the first part of the passport identifier is series {pcode}|enter passport series {pcode}',
        'pid': 'my passport number is {pid}|the passport bears number {pid}|the number following the passport series is {pid}|in the passport number box write {pid}',
        'issued': 'the issuing authority is printed as {issued}|my passport was issued by the authority listed as {issued}|the wording in the issuer field is {issued}|the passport issuer line reads {issued}',
        'dept': 'the issuing division code is {dept}|the passport office code reads {dept}|my passport lists department code {dept}|for the passport issuing subdivision enter {dept}',
    },
    'vendor': {
        'firm': 'our company is registered as {firm}|the legal name of the supplier is {firm}|the organisation on the contract is {firm}|for the company name enter {firm}',
        'branch': 'our industry is {branch}|the business operates in the sector named {branch}|our sector of economic activity is {branch}|the industry classification reads {branch}',
        'corp': 'our corporate taxpayer number is {corp}|the legal entity has tax ID {corp}|for the corporate ИНН enter {corp}|the company tax registration identifier is {corp}',
        'reg': 'our company registration number ОГРН is {reg}|the firm is listed under ОГРН {reg}|the primary state registration number is {reg}|the legal entity registration field reads {reg}',
    },
    'payroll': {
        'tax': 'my personal tax ID is {tax}|for my individual taxpayer number enter {tax}|my own ИНН number is {tax}|the employee tax ID on my record is {tax}',
        'pension': 'my pension insurance number СНИЛС is {pension}|my individual insurance account number is {pension}|for my social insurance record use СНИЛС {pension}|the pension account identifier is {pension}',
        'wage': 'my salary is {wage}|my contracted pay is {wage}|the amount of wages I receive is {wage}|my agreed remuneration is {wage}',
    },
}

# Each line is a separate correspondence subject with deliberately ambiguous
# quantities, dates, identifiers or product references.
NEG_RU = {
    'staff': 'Занесите в ведомость шифр табельного бланка {n6}|Верните папку с номером дела {n10}|У нашей группы шифр проекта {sku}|Заказ на временные пропуска имеет номер {n9}|Сбор по вопросу обучения намечен на {date}|Для кадрового архива закажите коробки серии {batch}',
    'origin': 'Справка изготовлена {date}, передайте её мне|Сборник датирован {month}, нужен именно он|Экземпляр из тиража с шифром {n6} оставьте у меня|Событие, о котором писали, произошло {date}|В каталоге номер архивной записи {n10}|На старой папке обложка выпуска {month}',
    'reply': 'Для ответа сошлитесь на номер запроса {n10}|Мой заказ на печать проходит под {n11}|Проверочный код из сообщения {n4} уже истёк|Распечатки нужны из партии {batch}|Отметьте номер обращения в журнале {n12}|Обратитесь к сборке приложения {version}',
    'login': 'Для разблокировки подтверждения пришёл одноразовый код СМС {n6}|Версию программы {version} уже поставил|Отправьте мне издательский артикул {sku}|Код короткой проверки робота {n4} не проходит|Установщик с номером сборки {n9} запускается|Для задания в каталоге выбран номер {n10}',
    'session': 'Следите за номером задачи в журнале {n12}|На блоке питания серийная партия {batch}|Обновление драйвера с версии {version} не помогло|На корпусе наклейка с артикулом {sku}|При повторе ошибки запишите код сбоя {n6}|Снимите мерки корпуса, длина {size}',
    'mailing': 'Число листов в тираже {n6}, доставка позже|Ищите ярлык посылки под номером отправления {n13}|В коробке деталь длиной {size}|Курьер приедет {date}|Стоимость упаковки {amount}|Для полки возьмите изделия с артикулом {sku}',
    'fieldwork': 'Отмеченная в журнале высота колышка {size}|Маршрутная заявка зарегистрирована под номером {n9}|На плане нужен номер листа {n4}|Пробный выезд назначен на {date}|Блок датчиков относится к партии {batch}|Обмеренный образец имеет длину {size}',
    'bank': 'Ссылка на номер внутреннего согласования {n9}|На накладной номер отправки {n20}|В платёжном поручении сумма {amount}|Акт сверки подготовлен {date}|Подшивка книг числится под инвентарным номером {n11}|Кассовый аппарат из партии {batch}',
    'refund': 'На возврат оформлен заказ номер {n20}|По чеку вернут сумму {amount}|В журнал возвратов запишите номер заявки {n16}|На коробке возврата штрихкод {n13}|Для перерасчёта возьмите дату {date}|Претензия по запчасти с артикулом {sku}',
    'card': 'Верификация покупки по одноразовому коду СМС {n4}|На скидочном купоне номер {n16}|Товар годен до {month}|Под краской на скретч-билете код лотереи {n3}|Код результата операции {n6}, передайте техникам|Цена комплекта {amount}',
    'vehicle': 'Запасная часть под артикулом {sku}|Бирка с заводской партией шины {batch}|Регистрация на сервис назначена {date}|На ремонт выдан заказ-наряд номер {n10}|Длина сменного болта {size}|Номер талона электронной очереди {n6}',
    'driver': 'Для допуска на занятие номер заявки {n6}|Курс оплачен на сумму {amount}|В журнал внесён номер учебного модуля {n4}|Время следующего экзамена согласуем на {date}|Для ремонта инструмента возьмите комплект {sku}|Номер бланка ведомости {n9}',
    'passport': 'Серия партии бумаги обозначена {batch}|Запись о выдаче справки внесли {date}|На обложке архива инвентарный код {n6}|В корешке талона проставлен номер {n4}|В очереди заявка числится под {n10}|Для заверения копий купите упаковку {sku}',
    'vendor': 'На товарной партии указан код {batch}|Номер накладной в поставке {n13}|В заявке на покупку артикул {sku}|Внести в книгу сумму за комплект {amount}|Обновили версию складской программы до {version}|Внутренний номер запроса на снабжение {n10}',
    'payroll': 'Нужна сверка за период {month}|В кассовой квитанции номер {n12}|Расходы на канцелярию составили {amount}|Для табеля используйте номер печатного бланка {n11}|Запрос на выплату компенсации сформировали {date}|Для этой пачки бланков код партии {batch}',
}

NEG_EN = {
    'staff': 'the roster form has stock number {n6}|bring the folder marked case file {n10}|our project reference is {sku}|the temporary badge order is numbered {n9}|the training starts on {date}|order archive boxes from batch {batch}',
    'origin': 'the certificate was printed on {date}|the collection was published in {month}|save the copy with inventory code {n6}|the incident took place on {date}|the archive record is indexed {n10}|the old cover belongs to issue {month}',
    'reply': 'quote request reference {n10} in the reply|my print order is numbered {n11}|the one-time text message code {n4} expired|the printouts belong to batch {batch}|record enquiry ticket number {n12}|use the application build {version}',
    'login': 'the single-use SMS verification code is {n6}|I installed software version {version}|send me the publisher stock code {sku}|the short robot check code {n4} failed|the installer build number {n9} works|the task catalogue reference is {n10}',
    'session': 'watch for issue tracker ticket {n12}|the power supply comes from batch {batch}|reinstalling driver version {version} failed|the case label shows part number {sku}|write down error code {n6}|the enclosure measures {size}',
    'mailing': 'the print run has {n6} sheets|look for consignment tracking number {n13}|the part inside the box measures {size}|the courier is booked for {date}|packaging will cost {amount}|take shelf products with SKU {sku}',
    'fieldwork': 'the stake height is {size}|the survey application is numbered {n9}|we need the map sheet number {n4}|the trial visit is planned for {date}|the sensor belongs to batch {batch}|the measured sample is {size} long',
    'bank': 'refer to approval request code {n9}|the goods dispatch number is {n20}|the payment order amount is {amount}|the reconciliation was drafted on {date}|the book collection has inventory number {n11}|the cash register comes from batch {batch}',
    'refund': 'the return order number is {n20}|the receipt shows refund amount {amount}|record return request ticket {n16}|the carton barcode is {n13}|for the adjustment use the transaction date {date}|the claim concerns a part with SKU {sku}',
    'card': 'purchase verification uses one-time SMS code {n4}|the discount coupon number is {n16}|the product expires in {month}|the scratch ticket lottery code is {n3}|the operation status code is {n6}|the kit price is {amount}',
    'vehicle': 'the spare part has SKU {sku}|the tyre has production batch code {batch}|the service appointment is on {date}|the repair job order number is {n10}|the replacement bolt is {size} long|the service queue ticket number is {n6}',
    'driver': 'the class application number is {n6}|the course costs {amount}|the teaching module code is {n4}|schedule our next exam for {date}|buy tool repair kit {sku}|the printed assessment form number is {n9}',
    'passport': 'the paper production batch is {batch}|they recorded the certificate issue on {date}|the archive cover has stock code {n6}|the counterfoil ticket number is {n4}|the queued application is numbered {n10}|buy copying supplies with SKU {sku}',
    'vendor': 'the merchandise lot code is {batch}|the shipment invoice reference is {n13}|the purchase request specifies SKU {sku}|record the set price of {amount}|we upgraded warehouse software to version {version}|the supply request ticket is {n10}',
    'payroll': 'reconcile the expenses for {month}|the till receipt number is {n12}|stationery cost {amount}|use blank stock form number {n11}|the reimbursement request was made on {date}|the packet of forms has batch code {batch}',
}


# A family is a distinct discourse setting and punctuation pattern. The prefix
# pair is local to the family, and field phrases and positions vary independently.
_RU_FRAMES = (
    ('Добрый день! ', 'Привет! ', 'Пишу по поводу записи. ', 'Прошу уточнить. '),
    ('Отвечаю на ваше письмо:\n', 'По вашему запросу:\n', 'Сверил сведения.\n', 'Получил запрос, вот ответ:\n'),
    ('Давайте поправим запись: ', 'Прошу внести уточнение: ', 'К предыдущему сообщению: ', 'Подготовил исправления: '),
    ('Коллеги, прошу учесть. ', 'Перешлите секретарю: ', 'Передайте ответственному. ', 'Сведения для коллег: '),
    ('Записываю себе на случай сверки. ', 'Сохраню здесь для себя. ', 'Чтобы не забыть, помечаю. ', 'Краткая заметка на потом. '),
    ('Спасибо за помощь. ', 'Буду благодарен за проверку. ', 'Пожалуйста, подтвердите получение. ', 'Жду вашего ответа. '),
)
_EN_FRAMES = (
    ('Hi! ', 'Good morning. ', 'Writing with the details. ', 'Here is my update. '),
    ('Re your earlier message:\n', 'Please forward this note.\n', 'A quick note for the record:\n', 'As requested:\n'),
)
_RU_END = (
    ('', ' Будьте на связи.', ' Жду ответа.', ' Спасибо.'),
    ('', '\nПолучение подтвердите.', '\nЕсли потребуется, уточню.', '\nИного пока не требуется.'),
    ('', ' Обновите, пожалуйста.', ' Проверьте внимательно.', ' Напишите после исправления.'),
    ('', ' Просьба учесть при работе.', ' Дайте знать, как приняли.', ' Если будут вопросы, я на связи.'),
    ('', '\nНе забыть сверить.', '\nСохранить у себя.', '\nВернуться к этому позже.'),
    ('', ' Благодарю.', ' Если что, отпишитесь.', ' На этом пока всё.'),
)
_EN_END = (
    ('', ' Let me know.', ' Thanks.', ' I can confirm later.'),
    ('', '\nPlease acknowledge.', '\nKeep for reference.', '\nCheck before forwarding.'),
)


def _upper(text):
    return text[0].upper() + text[1:]


def _render(parts, f, is_ru):
    if is_ru:
        if f == 0:
            return '. '.join(map(_upper, parts)) + '.'
        if f == 1:
            return '\n'.join('— ' + _upper(p) for p in parts)
        if f == 2:
            return 'Уточняю, что ' + parts[0] + '. ' + 'Далее: ' + '; '.join(parts[1:]) + '.'
        if f == 3:
            return '. '.join(_upper(p) for p in parts[:1]) + '. Остальные сведения: ' + '; '.join(parts[1:]) + '.'
        if f == 4:
            return '\n'.join('Запомнить: ' + p for p in parts)
        return 'Верно ли записано: ' + '; '.join(parts) + '?'
    if f == 0:
        return '. '.join(map(_upper, parts)) + '.'
    return '\n'.join('• ' + _upper(p) for p in parts)


def generate():
    import random

    rng = random.Random(2481)
    for topic in RU:
        for family in range(1, 9):
            is_ru = family <= 6
            f = family - (1 if is_ru else 7)
            phrases = (RU if is_ru else EN)[topic]
            frames = (_RU_FRAMES if is_ru else _EN_FRAMES)[f]
            endings = (_RU_END if is_ru else _EN_END)[f]
            seen = set()
            for i in range(14):
                while True:
                    parts = []
                    keys = list(phrases)
                    rng.shuffle(keys)
                    for key in keys:
                        variants = phrases[key].split('|')
                        # Each setting favors a different subset of the wording.
                        preferences = ((0, 1, 2), (0, 2, 4), (1, 3, 4),
                                       (0, 1, 3), (2, 3, 4), (1, 2, 4))
                        english_preferences = ((0, 1, 3), (1, 2, 3))
                        allowed = (preferences if is_ru else english_preferences)[f]
                        parts.append(variants[rng.choice(allowed)])
                    body = _render(parts, f, is_ru)
                    if body not in seen:
                        seen.add(body)
                        break
                template = frames[i % len(frames)] + body
                ending = endings[(i // len(frames)) % len(endings)]
                if len(template + ending) <= 300:
                    template += ending
                yield topic, str(family), 'ru' if is_ru else 'en', template
            negatives = (NEG_RU if is_ru else NEG_EN)[topic].split('|')
            for i, subject in enumerate(negatives):
                template = frames[(i + f) % len(frames)] + _upper(subject) + '.' + endings[(i + f) % len(endings)]
                yield topic, str(family), 'ru' if is_ru else 'en', template
