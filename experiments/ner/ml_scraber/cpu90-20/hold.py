import collections
import hashlib
import json
import random
import re
from pathlib import Path

R = random.Random(203718592663)
OUT = Path(__file__).with_name('hold.jsonl')
classes = {}
rows = []

def pool(*values):
    return lambda i: values[i % len(values)]

def digits(n):
    return lambda i: ''.join(str(R.randrange(10)) for _ in range(n))

def cvv(i):
    return f'{R.randrange(1000):03d}'

def pin(i):
    return f'{R.randrange(10000):04d}'

def expiry(i):
    return f'{R.randrange(1,13):02d}/{R.randrange(27,39):02d}'

def expiry_long(i):
    return f'{R.randrange(1,13):02d}/20{R.randrange(27,39):02d}'

def iban(i):
    return 'ZZ00 ' + ' '.join(digits(4)(i) for _ in range(4)) + ' 00'

def vals(cls, provider):
    classes.setdefault(cls, provider)
    return cls, provider

c = vals('КАРТА_CVV', cvv)
p = vals('КАРТА_PIN', pin)
e = vals('КАРТА_СРОК', expiry)
el = vals('КАРТА_СРОК', expiry_long)
city = vals('ГОРОД', pool('г. Озёрный Бор','г. Тихоречье','пос. Вязовые Ключи','д. Синяя Падь','пгт. Луновесь'))
street = vals('УЛИЦА', pool('пер. Мшистый','ул. Трёх Ласточек','б-р Кедрового Снега','пр-д Кленового Дыма','пр-т Медный Ветер'))
house = vals('ДОМ_КВАРТИРА', pool('д. 8А, кв. 93','д. 117, корп. 4','д. 8, стр. 2, кв. 11','д. 33/2, пом. 4','д. 51, кв. 5'))
region = vals('МЕСТОПОЛОЖЕНИЕ', pool('Верхнелунская область','Мохолесский край','Пади́нский округ','Лавандовый мыс','Сумеречный хребет'))
birth = vals('МЕСТО_РОЖДЕНИЯ',pool('г. Солнцеполье','пос. Зоревый Луг','д. Ржавый Клён','Верхнегранский округ','г. Звездоречье'))
birth_en = vals('МЕСТО_РОЖДЕНИЯ',pool('Brindlewick','Old Quill Bay','Marshglint','North Vellock','Fablecroft'))
loc = vals('МЕСТОПОЛОЖЕНИЕ',pool('Wrenwhistle Ridge','Cindermoss Point','Ashquill Island','Glittermere Fjord','Copperfin Pass'))
g = vals('ГЕОЛОКАЦИЯ',lambda i:f'{R.uniform(-84,84):.6f}, {R.uniform(-170,170):.6f}')
g2 = vals('ГЕОЛОКАЦИЯ',lambda i:f'{R.randrange(1,89)}°{R.randrange(0,59):02d}′N {R.randrange(1,179)}°{R.randrange(0,59):02d}′W')
account = vals('СЧЕТ', lambda i:'40817'+digits(15)(i))
checking = vals('РАСЧЕТНЫЙ_СЧЕТ', lambda i:'40702'+digits(15)(i))
cor = vals('КОРР_СЧЕТ', lambda i:'30101'+digits(15)(i))
pan = vals('КАРТА_PAN',lambda i:'0000 '+' '.join(digits(4)(i) for _ in range(3)))
zipc = vals('ИНДЕКС',lambda i:'000'+digits(3)(i))
mac = vals('MAC',lambda i:'02:'+':'.join(f'{R.randrange(256):02x}' for _ in range(5)))
ip = vals('IP',lambda i:f'192.0.2.{R.randrange(1,255)}')
vin = vals('VIN',lambda i:'ZZZAA00AA00'+digits(6)(i))
date = vals('ДАТА_РОЖДЕНИЯ',lambda i:f'{R.randrange(1,29):02d}.{R.randrange(1,13):02d}.{R.randrange(1950,2007)}')
email = vals('EMAIL',lambda i:f'fiction-{digits(5)(i)}@example.invalid')
url = vals('URL',lambda i:f'https://example.invalid/sandbox/{digits(6)(i)}')
login = vals('ЛОГИН',lambda i:'owl_mock_'+digits(5)(i))
pwd = vals('ПАРОЛЬ',lambda i:f'Mock!{digits(5)(i)}?')
iban_v = vals('IBAN',iban)
enstreet = vals('УЛИЦА',pool('Falconshadow Lane','Siltglass Avenue','Moonsedge Road','Lanternquill Street','Drywillow Court'))
encity = vals('ГОРОД',pool('Hollowspark','Mothweld','Fablehaven','Velvetwick','Quartzbrook'))
enhouse = vals('ДОМ_КВАРТИРА',pool('No. 38, Flat 7','No. 129A, Flat 2','No. 14, Unit B','No. 88, Suite 12','No. 63, Apt. 4'))

def family(label, templates, *fields):
    # Templates are explicit indexed slots, so repeated numeric literals remain unlabeled.
    assert len(templates) == 5
    for i, template in enumerate(templates):
        text = ''
        entities = []
        cursor = 0
        for match in re.finditer(r'\{(\d+)\}', template):
            text += template[cursor:match.start()]
            kind, provider = fields[int(match.group(1))]
            value = provider(i)
            start = len(text)
            text += value
            if kind:
                entities.append({'start': start, 'end':len(text), 'type': kind})
            cursor = match.end()
        text += template[cursor:]
        assert '{' not in text and '}' not in text
        rows.append({'id':f'hold20-{len(rows)+1:04d}','family':label,'text':text,'entities':entities})

family('chat-01',[
'Переверни пластик. Какие три цифры видишь после полосы для подписи? — {0}.',
'— А на обороте самой карты что стоит? — {0}, ровно три цифры.',
'Три цифры на задней стороне банковской карты: {0}.',
'Нашёл! С обратной стороны пластиковой карты мелким шрифтом {0}.',
'Последовательность из трёх цифр, напечатанная рядом с подписью на карточке — {0}.'],c)
family('dialog-02',[
'A: What does the little security box on the back of your bank card show? B: {0}.',
'Agent: Three-digit verification number on the reverse of the card? Customer: {0}.',
'Jay asked for the three tiny security digits printed behind the card; the sample reply says {0}.',
'The payment form asks for the number beside the signature panel. I entered {0}.',
'Notes from the card mockup: security digits printed next to signature strip = {0}.'],c)
family('note-03',[
'{0} — это CVC моей демонстрационной карточки; сумма 385.',
'Cvv2→{0}; корзина сохранилась.',
'У тестового банковского пластика код безопасности ({0}) виден на макете.',
'Номер заказа 227. CVV2 карты — {0}.',
'Код подлинности платежной карты: «{0}».'],c)
family('payment-04',[
'The CVC value is {0}; checkout total is 9.40.',
'Sample payment: card verification value [{0}].',
'Packing note has nothing to do with the card security code, which is {0}.',
'For the demo bank card, CVN = {0}.',
'Security digits for the debit card (CVV): {0}.'],c)
family('atm-05',[
'У банкомата спрашивают четыре цифры, которыми открывается доступ к карте. У меня {0}.',
'Чтобы снять наличные, пробный ПИН от карты был {0}.',
'Набрал {0} на клавиатуре банкомата: это PIN кредитки.',
'Записал четыре цифры для банковской карты: пин {0}.',
'Для ввода на терминале код банковской карты — {0}.'],p)
family('atm-06',[
'Sample ATM walkthrough: debit card PIN {0}.',
'The card unlocks at the cash machine using {0} as its PIN.',
'Enter {0} when the ATM requests the four-digit card PIN.',
'Cardholder verification at cashpoint: personal identification number {0}.',
'My mock card uses PIN ({0}), but online banking uses a different password.'],p)
family('envelope-07',[
'С конвертом тестовой карты прислали секретный PIN {0}; конверт выбросили.',
'У карточки без конверта заводской ПИН-код {0}.',
'PIN для оплаты в магазине на этой карте: #{0}.',
'В памятке к новому банковскому пластику четыре цифры {0} обозначены как персональный идентификационный номер.',
'Записано на бумажке: код для снятия наличных по карте {0}.'],p)
family('expiry-08',[
'До какого месяца годна банковская карточка? — {0}.',
'В окошке «действительна до» стоит {0}; карту потом заменю.',
'На лицевой стороне карты есть VALID THRU {0}.',
'В приложении дата истечения срока карты — {0}.',
'Месяц и год окончания действия кредитки отмечены как {0}.'],e)
family('expiry-09',[
'card.validThrough: {0}; auth pending',
'The month/year printed beneath the card number is {0}.',
'The front of the debit card says expires {0}.',
'Card expiry date on the prototype — {0}.',
'Your sample payment card is good until {0}.'],el)
family('form-10',[
'Анкета карты: срок {0}, СVC {1}, ПИН {2}.',
'Демо-пластик: пин {2}; три цифры сзади {1}; годна до {0}.',
'Код для банкомата {2}; за картой {1} (CVV); expires {0}.',
'Платёжная карта (прототип): действительна до {0}. Код проверки: {1}. PIN: {2}.',
'Для макета карточки: security code {1}, срок {0}, код для ATM {2}.'],e,c,p)
family('form-11',[
'Test debit card details\nPAN: {0}\nEXP: {1}\nCVC: {2}',
'The mock card number is {0} with a security code of {2} and expiry {1}.',
'Card payment demo records: {0} (card number), valid thru {1}; CVV {2}.',
'POS lab: {0} is the card account number; verification digits {2}; expiration {1}.',
'Printed on replica card front: {0}, {1}. Printed on back as CVV: {2}.'],pan,e,c)
family('address-12',[
'Куда подъезжать курьеру: {0}, {1}, {2}.',
'В заявлении указан адрес проживания — {0}; {1}; {2}.',
'Посылку отправлять по адресу\n{0}\n{1}\n{2}.',
'Заказ самовывоза ошибочно поставили на {0}, {1}, {2}.',
'Графа «Место жительства»: {0} / {1} / {2}.'],city,street,house)
family('address-13',[
'Почтовый адрес: {0}, {1}, {2}, {3}, {4}.',
'В бланке рассылки: индекс {0}; область {1}; населенный пункт {2}; {3}; {4}.',
'На конверте в качестве адреса: {0} {1}, {2}, {3}, {4}.',
'Получатель переехал. Новый адрес — {1}, {2}, {3}, {4}, индекс {0}.',
'Для вывески у курьера оформите так: {0}\n{1}\n{2}\n{3}\n{4}.'],zipc,region,city,street,house)
family('address-14',[
'Delivery address: {2}, {1}, {0}.',
'Please drop the booklet at {2}, {1}, {0}.',
'Billing location as entered: {2}; {1}; {0}.',
'Return envelope address\n{2}\n{1}\n{0}.',
'New mailing address has been logged as {2}, {1}, {0}.'],encity,enstreet,enhouse)
family('geography-15',[
'Метеопост на карте расположен в точке {0}.',
'Добрались наконец в {0}, завтра осмотрим местность.',
'Панорама района {0} на обороте буклета.',
'Следующая точка маршрута — {0}.',
'Для северной части обследовали участок {0}.'],region)
family('geography-16',[
'The hikers made it to {0} before lunch.',
'Observations at {0} were suspended due to fog.',
'Send the boat toward {0} after dawn.',
'The brochure shows a map of {0}.',
'Weather event reported near {0}.'],loc)
family('coords-17',[
'Координаты контрольной точки GPS: {0}.',
'На карту добавили геометку ({0}).',
'В навигатор введи широту и долготу {0}.',
'Мои текущие координаты на земле: {0}.',
'Географическая точка в журнале сохранена как {0}.'],g)
family('coords-18',[
'GPS fix at {0}; elevation 830 m.',
'Mark the latitude and longitude coordinates {0} on your paper chart.',
'Navigational waypoint = {0}.',
'Survey pin placed at geographic coordinates ({0}).',
'The drone launch coordinates read {0}.'],g2)
family('birth-19',[
'Где родились: {0}.',
'— Укажите место рождения, пожалуйста. — {0}.',
'В свидетельстве о рождении в соответствующей графе — {0}.',
'Родом из {0}; дальнейшую биографию уточняла комиссия.',
'Местом моего рождения значится {0}.'],birth)
family('birth-20',[
'Place of birth: {0}.',
'Where were you born? — {0}.',
'Birthplace field on naturalization form: {0}.',
'The original certificate lists the place of birth as {0}.',
'They were born in {0}, according to the test biography.'],birth_en)
family('identity-21',[
'В анкете дата рождения {0}; место рождения {1}.',
'Родившаяся {0} в {1}, участница отметилась в журнале.',
'Где и когда родились: {1}, {0}.',
'Дата рождения гражданина — {0}\nМесто рождения — {1}.',
'В биографическом разделе указаны {0} (дата рождения) и {1} (место рождения).'],date,birth)
family('bank-22',[
'Возврат отправить на мой банковский счёт {0}.',
'Физлицо указало в документе номер счёта {0}.',
'Реквизиты для выплаты участнику: личный банковский счёт {0}.',
'Средства зачислили на вклад, счёт {0}.',
'Мой личный счёт в банке — {0}.'],account)
family('bank-23',[
'Расчётный счёт поставщика {0}; корсчёт банка {1}.',
'Для договора: р/с {0}, к/с {1}.',
'Выписка по юридическому лицу: расчётный {0}. Корреспондентский счёт обслуживающего банка {1}.',
'Сначала заполняем поле «корр. счёт» {1}, затем р/с контрагента {0}.',
'Платёжные реквизиты ИП — расчётный счёт {0}; корреспондентский {1}.'],checking,cor)
family('bank-24',[
'The account number of the individual beneficiary is {0}.',
'Refund instructions: personal bank account no. {0}.',
'Send the money to my bank account, number {0}.',
'The example beneficiary holds bank account {0}.',
'This mock withdrawal is from personal bank account {0}.'],account)
family('bank-25',[
'Международный перевод оформлен по IBAN {0}.',
'Please put the receiver’s IBAN as {0}.',
'В форме поле IBAN договора заполнено: {0}.',
'International account identifier: IBAN = {0}.',
'Предоставленный IBAN для теста реквизитов ({0}).'],iban_v)
family('network-26',[
'Запись DHCP: MAC {0}, адрес IP {1}.',
'NIC hardware address: {0}. Static IP: {1}.',
'Роутер видит узел {1} с MAC-адресом {0}.',
'Сетевая карта [{0}] получает IP {1}.',
'Discovered device: ethernet MAC {0}; IPv4={1}.'],mac,ip)
family('network-27',[
'Проверил сайт {0}, на тестовом DNS резолвится.',
'Устройство выставляет служебный URL {0}.',
'Open this fictional status URL: {0}.',
'The issue tracker link in the log is {0}.',
'Ссылка для проверки приложения записана как {0}.'],url)
family('registration-28',[
'У машины в акте указан VIN {0}.',
'Номер кузова (VIN) на тестовой табличке {0}.',
'Vehicle identification number: {0}.',
'The demo vehicle record is keyed by VIN [{0}].',
'При оформлении автомобиля переписали идентификационный номер машины {0}.'],vin)
family('credential-29',[
'Настроить вход: логин {0}, пароль {1}.',
'Account login name {0}; password {1}.',
'Форма доступа: имя пользователя — {0}; секретный пароль — {1}.',
'Для аутентификации используйте username {0} and password {1}.',
'Тестовые учётные данные: логин={0}, пароль={1}.'],login,pwd)
family('mail-30',[
'Прислать выписку на почту {0}.',
'Email for the fictional profile: {0}.',
'Пользователь входит с email {0}.',
'The mailbox listed on the invoice is {0}.',
'Для обратной связи указан электронный адрес {0}.'],email)
N3=(None,digits(3))
N4=(None,digits(4))
N6=(None,digits(6))
N20=(None,digits(20))
NE=(None,expiry)
NL=(None,expiry_long)
NA=(None,lambda i:'40817'+digits(15)(i))
NM=(None,lambda i:f'{R.randrange(100,999)}.{R.randrange(100,999)}')
NV=(None,lambda i:f'{R.randrange(1,9)}.{R.randrange(0,20)}.{R.randrange(100,900)}')
NS=(None,lambda i:'ZZZAA00AA00'+digits(6)(i))
family('otp-31',[
'Из SMS одноразовый код для оплаты заказа {0}; не записывай его.',
'The bank texted a one-time verification code {0} for this transaction.',
'Курьер просит назвать код подтверждения выдачи {0}.',
'Вход подтверждается временным кодом из пуша: {0}.',
'OTP for checkout (expires in ten seconds): {0}.'],N4)
family('log-32',[
'Статус HTTP {0}; метод POST завершился.',
'The printer reports diagnostic code {0}.',
'Строка {0} в таблице расчёта уже пересчитана.',
'В каталоге запасных частей позиция {0}.',
'Заявка на ремонт зарегистрирована под номером {0}.'],N3)
family('access-33',[
'PIN для отключения детской блокировки телевизора: {0}.',
'The luggage combination wheel was set to {0}.',
'Код двери гаража {0} выбит на сменном модуле.',
'Защёлка шкафа использует четырёхзначный механический код {0}.',
'The elevator maintenance keypad shows diagnostic PIN {0}.'],N4)
family('inventory-34',[
'Инвентарный номер холодильника {0}, модель снята с производства.',
'Serial number for a pump module: {0}.',
'Код партии бумажных рулонов {0}.',
'Equipment asset serial {0} replaced during maintenance.',
'Колесный токарный станок: инвентарный идентификатор {0}.'],NS)
family('software-35',[
'Версия прошивки платы {0}; перезагрузка штатная.',
'Installed package version {0}; no update required.',
'В меню диагностики app version {0}.',
'Build revision {0}, test suite passed.',
'Номер релиза инструмента {0}; архив распакован.'],NV)
family('expiry-36',[
'Срок годности йогурта указан на упаковке как {0}.',
'Warranty for the lamp is valid thru {0}.',
'Срок хранения сухой смеси до {0}.',
'The library access pass expires in {0}.',
'Окончание курса по расписанию {0}.'],NE)
family('date-37',[
'Тестовую сборку запланировали на {0}.',
'Expected shipment month/year: {0}.',
'Период инвентаризации обозначили {0}.',
'The comic issue’s publication month is {0}.',
'Отчёт за период {0} опубликован.'],NL)
family('math-38',[
'Вычислительная сетка: узел ({0}, {1}) в пикселях.',
'In the plot, x={0}, y={1}; axes are in millimeters.',
'В таблице координаты в текстуре ({0}, {1}) по горизонтали и вертикали.',
'Calibration point ({0}, {1}) is expressed in volts.',
'Вектор признаков содержит два элемента {0}, {1}.'],NM,NM)
family('invoice-39',[
'Номер внутренней накладной {0}; склад разгрузил партию.',
'Order identifier: {0}; ship after inspection.',
'Уникальный номер протокола {0}, подписи собраны.',
'Tracking reference for our test parcel: {0}.',
'Бухгалтер выгрузил строку счёта-фактуры с номером {0}.'],NA)
family('meter-40',[
'Номер прибора учёта показаний {0}; поверка выполнена.',
'The washing machine’s appliance ID is {0}.',
'К заводскому номеру резца {0} приложили схему.',
'Test battery serial number {0}; returned to lab.',
'Печь с маркировкой {0} отправили на ремонт.'],N20)
family('misc-41',[
'Номер страницы {0} в бумажном журнале содержит график.',
'Count of damaged screws: {0}.',
'Номер детали на рисунке — {0}.',
'The recipe requires {0} grams of flour.',
'За последнюю смену успели изготовить {0} пружин.'],N3)
family('form-42',[
'В бумажной анкете номер заявления {0}; подписи нет.',
'Application number {0}; form issue pending.',
'Идентификатор записи центра тестирования {0}.',
'The sample ticket ID is {0}.',
'В журнале контролёра номер пропуска {0}, отметка о выходе имеется.'],N6)
family('banking-43',[
'Оператор сказал сумму комиссии {0} руб., попросил подождать.',
'The sample balance was {0} dollars before the mock refund.',
'Платёж принят на сумму {0} рублей.',
'Transaction status {0}, operation complete.',
'Возврат по чеку {0}, статус выполнен.'],N3)
family('nearcard-44',[
'На карте местности квадрат {0} выделен серым цветом.',
'Grid number on the park map: {0}.',
'На карточке книги номер каталога {0}.',
'The museum membership card shows exhibit group {0}.',
'Три цифры кодировки карточки товара {0} напечатаны у штрихкода.'],N3)
family('dates-45',[
'The ending scene starts at timestamp {0} in our edit sheet.',
'В расписании значится учебная неделя {0}.',
'Тетрадь с номером {0} передана проверяющему.',
'The score sheet lists round ID {0}.',
'Код упражнения {0}, контрольная закончена.'],N4)
family('geo-46',[
'На стенде пометка «северная сторона», сектор {0}.',
'At the northern gate, look for a crate marked {0}.',
'Схематический план помещения: ячейка {0}, стеллаж у стены.',
'The stage layout uses position marker {0}.',
'Сменный модуль лежит у входа; номер полки {0}.'],N3)
family('serial-47',[
'Маркировка микросхемы {0} совпадает с паспортом детали.',
'Firmware release {0} was rolled back at noon.',
'На устройстве указан выпуск ПО {0}.',
'Software build {0} was signed by the pipeline.',
'Для графического редактора поставили версию {0}.'],NV)
family('password-48',[
'Водителю передали SMS для получения заказа: {0}.',
'Temporary SMS passcode for bank login {0}, valid once.',
'Сервис прислал код подтверждения {0} для одноразового входа.',
'Verification number from the text message {0}; expires immediately.',
'Получение банковского перевода подтвердили одноразовым кодом {0} из SMS.'],N6)

assert 200 <= len(rows) <= 320
assert 35 <= len(set(r['family'] for r in rows)) <= 55
assert len(set(r['text'] for r in rows)) == len(rows)
assert len(set(r['id'] for r in rows)) == len(rows)
assert 0.25 <= sum(not r['entities'] for r in rows)/len(rows) <= 0.40
for r in rows:
    last = -1
    for ent in r['entities']:
        s,e = ent['start'],ent['end']
        assert last <= s < e <= len(r['text'])
        assert ent['type'] in classes
        assert r['text'][s:e] == r['text'][s:e].strip()
        last = e
# Shuffle order after building stable IDs, to keep variants from adjacent rows.
R.shuffle(rows)
OUT.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')
loaded = [json.loads(line) for line in OUT.read_text(encoding='utf-8').splitlines()]
assert loaded == rows
counts = collections.Counter(ent['type'] for r in loaded for ent in r['entities'])
print(json.dumps({'rows':len(loaded),'families':len(set(r['family'] for r in loaded)),'mentions':sum(counts.values()),'classes':len(counts),'empty':sum(not r['entities'] for r in loaded),'sha256':hashlib.sha256(OUT.read_bytes()).hexdigest(),'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'status':'verified'},ensure_ascii=False))
