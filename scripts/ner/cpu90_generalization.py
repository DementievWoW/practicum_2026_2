"""Sealed synthetic generalization control following the class guide."""
import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path
from string import Formatter


ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "experiments/ner/ml_scraber/cpu90-11/generalization-manifest.json"
SIZE = 20

_NAMES = ("Авдей", "Лариса", "Эдуард", "Майя", "Елисей", "Надежда",
          "Григорий", "Юлиана", "Дарий", "Леокадия", "Марк", "Сусанна",
          "Остап", "Василиса", "Мстислав", "Екатерина", "Альберт",
          "Раяна", "Игнат", "Эльвира")
_FAMILIES = ("Сапфирохлябов", "Журавльцепова", "Кремнеплов", "Вербосоловьёва",
             "Листостворов", "Дюномельникова", "Певчегранов", "Меднопрудова",
             "Зимогончаров", "Мотыльковская", "Лентошёлков", "Черёмуховязова",
             "Ткачегорский", "Полеверескова", "Куполоречев", "Малахитова",
             "Рельсоцветов", "Переливозорская", "Липолесов", "Ручьевертова")
_PATRONYMS = ("Авраамович", "Захаровна", "Рустамович", "Артёмовна",
              "Радикович", "Вадимовна", "Аркадьевич", "Андреяновна",
              "Миронович", "Емельяновна", "Юрьевич", "Вячеславовна",
              "Никонович", "Валентиновна", "Давыдович", "Яковлевна",
              "Гордеевич", "Яновна", "Гаврилович", "Акимовна")
_TOWNS = ("Старокувшинск", "Ярцеворот", "Агатоброд", "Тишезвонск",
          "Летоград", "Вихреполь", "Соловьёв Перекат", "Плетеклин",
          "Дюновск", "Кленоверш", "Птицеград", "Раскатый Мыс",
          "Гранитов Лог", "Меднодол", "Косоцвет", "Горноструй",
          "Тростников Мост", "Зореключ", "Серебролуг", "Тихая Коса")
_REGIONS = ("Область Камышовых Холмов", "Западное предгорье", "Сосновый край",
            "Район Песчаных Грив", "Белокаменная область", "Стекольный край",
            "Северный водораздел", "Гранатовый округ", "Ковыльная область",
            "Благовестный край", "Слюдяной район", "Розовая гряда",
            "Область Нижних Вод", "Шелковичная долина", "Горный перешеек",
            "Чистая низина", "Ольховый округ", "Лавандовая область",
            "Сумрачный край", "Птичий округ")
_STREETS = ("Звёздных Часов", "Полосатых Вымпелов", "Утреннего Ветра",
            "Лодочной Пристани", "Тополя", "Туманной Рощи", "Мастеров Флейты",
            "Резных Ставней", "Грушевого Сада", "Сорок Маяков", "Меловых Плит",
            "Медных Ключей", "Синих Облаков", "Тростниковых Волн",
            "Виноградной Лозы", "Соломенных Крыш", "Ранних Ласточек",
            "Янтарных Ступеней", "Рубиновых Искр", "Больших Парусов")
_COUNTRIES = ("Венгрия", "Египет", "Гватемала", "Словакия", "Вьетнам",
              "Гана", "Мальта", "Таиланд", "Болгария", "Перу", "Бутан",
              "Бангладеш", "Мальдивы", "Албания", "Тунис", "Монголия",
              "Сенегал", "Люксембург", "Эквадор", "Уругвай")
_LABELS = ("Оловянный Тюльпан", "Глиняная Луна", "Речной Полдень",
           "Осенняя Мозаика", "Сухая Сирень", "Перо Каштана",
           "Жасминовый Свет", "Солнечный Горн", "Стальная Грань",
           "Тростниковый Орнамент", "Дикий Пион", "Колокольный Ветер",
           "Керамический Свет", "Тёмный Фонарь", "Малахитовая Чаша",
           "Роса Маяка", "Калиновая Речь", "Золотая Флейта",
           "Вертикальная Волна", "Северная Подкова")
_INDUSTRIES = ("производство сельхозтехники", "архитектурное проектирование",
               "кабельная промышленность", "спортивные услуги", "литейное дело",
               "лесопереработка", "здравоохранение", "научные исследования",
               "производство упаковки", "пластмассы", "инженерное образование",
               "железнодорожные перевозки", "добыча строительного камня",
               "консалтинг", "мировая логистика", "плодоводство",
               "механическая обработка", "теплоснабжение", "агрохимия",
               "декоративно-прикладное искусство")
_JOBS = ("гравёр", "библиограф", "инспектор по охране труда", "электрослесарь",
         "зоотехник", "печатник", "оператор фотолаборатории", "метролог",
         "инженер по автоматике", "техник по водоподготовке", "архивный редактор",
         "дендролог", "аналитик снабжения", "эколог", "реставратор станков",
         "специалист по сметам", "менеджер экспозиции", "конструктор",
         "технический иллюстратор", "исследователь материалов")
_WORDS = ("heather", "sliver", "spur", "walnut", "gossamer", "silverleaf",
          "dulcimer", "flagstone", "pansy", "agate", "crane", "ginger",
          "gimbal", "poppy", "balsa", "copal", "oriole", "lapis",
          "petunia", "kindling")


def _inn(num):
    def digit(value, weights):
        return str(sum(int(d) * n for d, n in zip(value, weights)) % 11 % 10)
    if len(num) == 9:
        return num + digit(num, (2, 4, 10, 3, 5, 9, 4, 6, 8))
    num += digit(num, (7, 2, 4, 10, 3, 5, 9, 4, 6, 8))
    return num + digit(num, (3, 7, 2, 4, 10, 3, 5, 9, 4, 6, 8))


def _account(stem, serial, bic, correspondent=False):
    first = ("0" + bic[4:6]) if correspondent else bic[-3:]
    weights = (7, 1, 3) * 8
    for digit in "0123456789":
        number = stem + digit + f"{serial:011}"
        if sum(int(a) * b for a, b in zip(first + number, weights)) % 10 == 0:
            return number
    raise AssertionError("Account checksum")


def _pan(i):
    payload = f"9978{i:02}{712986130+i*19637:09}"
    double = lambda n: n*2 if n < 5 else n*2-9
    check = -sum(double(int(d)) if j%2 == 0 else int(d)
                 for j, d in enumerate(payload)) % 10
    number = payload + str(check)
    separator = (" ", "", "-")[i%3]
    return separator.join(number[j:j+4] for j in range(0, 16, 4))


def _iban(i):
    data = f"00000000{4038179207+i*81391:010}"
    shifted = data + "131400"  # DE00
    number = "DE" + f"{98-int(shifted)%97:02}" + data
    return (" ".join(number[j:j+4] for j in range(0,len(number),4))
            if i%2 else number)


def _values(i):
    word = _WORDS[i]
    secret = hashlib.sha256(f"generalization-05b-synthetic-{i}".encode()).hexdigest()
    letters = "АВЕКМНОРСТУХ"
    letter1, letter2 = letters[(2*i+1)%12], letters[(i+4)%12]
    born = date(1966+i*2, 1+(i*5)%12, 1+(i*17)%27)
    months = ("января", "февраля", "марта", "апреля", "мая", "июня", "июля",
              "августа", "сентября", "октября", "ноября", "декабря")
    bir = (born.strftime("%Y-%m-%d"), born.strftime("%d.%m.%Y"),
           f"{born.day} {months[born.month-1]} {born.year} г.")[i%3]
    bic = f"04938{3184+i*43:04}"
    snils = f"{673284913-i*13107119:09}"
    snils_check = sum(int(a)*b for a,b in zip(snils,range(9,0,-1)))%101%100
    orgn = f"126970{731042+i*7619:06}"
    mac = f"0A:{47+i:02X}:{(19+i*11)%256:02X}:A4:{91+i:02X}:E3"
    if i%3==1:
        mac=mac.lower()
    elif i%3==2:
        mac=mac.replace(":","-")
    return {
        "ФАМИЛИЯ": _FAMILIES[i], "ИМЯ": _NAMES[i], "ОТЧЕСТВО": _PATRONYMS[i],
        "EMAIL": f"{word}.{871+i*3}@dispatch.example.invalid",
        "ТЕЛЕФОН": (f"+1 (617) 555-{100+i:04}" if i%2 else f"+44 1632 960{611+i:03}"),
        "ДАТА_РОЖДЕНИЯ": bir,
        "МЕСТО_РОЖДЕНИЯ": f"село {_TOWNS[(i+10)%SIZE]}",
        "СТРАНА": _COUNTRIES[i], "ГОРОД": f"г. {_TOWNS[i]}",
        "УЛИЦА": f"{('пер.','ул.','переулок','просп.')[i%4]} {_STREETS[i]}",
        "ДОМ_КВАРТИРА": f"д. {i*9+11}, кв. {i*4+33}",
        "ИНДЕКС": f"{1701+i*383:06}", "МЕСТОПОЛОЖЕНИЕ": _REGIONS[i],
        "ГЕОЛОКАЦИЯ": f"{-17.891372+i*.15131:.6f}, {-124.302187+i*1.3149:.6f}",
        "ЛОГИН": f"{word}-sample_{83+i*7}",
        "ПАРОЛЬ": f"{word.upper()}!{713+i*19}.zz",
        "ТОКЕН": f"fixture_{secret[:28]}",
        "IP": f"192.0.2.{79+5*i}" if i%2 else f"2001:db8:18::{26+i:x}",
        "MAC": mac,
        "URL": f"https://{word}.example.invalid/profile/{723+i*11}",
        "COOKIE": f"demo_session={secret[-17:]}",
        "БАНК": f"АО «Банк {_LABELS[(i+5)%SIZE]}»", "БИК": bic,
        "КОРР_СЧЕТ": _account("30101810", 841732619+i*6719, bic, True),
        "SWIFT": f"ZD{chr(65+i)}KDE0{chr(65+(3*i)%26)}XXX",
        "СЧЕТ": _account("40817810", 419361725+i*28673, bic),
        "РАСЧЕТНЫЙ_СЧЕТ": _account("40702810", 821316409+i*17513, bic),
        "IBAN": _iban(i), "ЭСП": f"200-{5736148291+i*37319}",
        "КАРТА_PAN": _pan(i), "КАРТА_CVV": f"{118+i*27:03}",
        "КАРТА_PIN": str(7381-i*193), "КАРТА_СРОК": f"{1+(i*7)%12:02}/{32+i//3}",
        "VIN": f"ZWWPLAY7C{i%9+1}S{513608+i*3119:06}",
        "ПТС": (f"{38+i:02} {letter1}{letter2} {319547+i*4717}"
                if i%3 else f"{157302178364012+i*163139:015}"),
        "ГОСНОМЕР": f"{letter1}{371+i*19:03}{letter2}В {19+i}",
        "ОСАГО": f"{letter1}{letter2}М-{6149327816+i*7139}",
        "ВУ_СЕРИЯ": f"{19+i:02} {letter2}{letter1}",
        "ВУ_НОМЕР": f"{624871+i*7413:06}",
        "ПАСПОРТ_СЕРИЯ": f"{26+i:02} {11+i*3:02}",
        "ПАСПОРТ_НОМЕР": f"{713629+i*6713:06}",
        "ПАСПОРТ_КЕМ_ВЫДАН": f"Отделением МВД по округу {_TOWNS[(i+2)%SIZE]}",
        "ПАСПОРТ_КОД_ПОДРАЗДЕЛЕНИЯ": f"{521+i:03}-{231+i*23:03}",
        "ИНН_ФЛ": _inn(f"97{31674182+i*384163:08}"),
        "СНИЛС": f"{snils[:3]}-{snils[3:6]}-{snils[6:]} {snils_check:02}",
        "ОРГАНИЗАЦИЯ": f"{('ООО','АО')[i%2]} «{_LABELS[i]}»",
        "ОТРАСЛЬ": _INDUSTRIES[i],
        "ИНН_ЮЛ": _inn(f"97{5841936+i*67193:07}"),
        "ОГРН": orgn+str(int(orgn)%11%10),
        "ДОЛЖНОСТЬ": _JOBS[i],
        "ЗАРПЛАТА": (f"{83+i*6} 700 руб. в месяц" if i%2 else f"{31501+i*1391} GBP/year"),
    }


# Six context variants per theme. The same entity classes are expressed in
# different order and amid different task text; none of those variants uses
# a generic enumeration shared by unrelated themes.
_GROUPS = (
    ("reply", (
        ("business-mail", "Согласование чертежа ведёт {ИМЯ} {ОТЧЕСТВО} {ФАМИЛИЯ}.\n"
         "Если копия плохо читается, позвоните {ТЕЛЕФОН}.\n"
         "Корректуру отправьте на {EMAIL}."),
        ("application", "Contact for application — {ТЕЛЕФОН}.\n"
         "Surname: {ФАМИЛИЯ}\nGiven name: {ИМЯ}\nPatronymic: {ОТЧЕСТВО}\n"
         "E-mail: {EMAIL}"),
        ("conversation", "— Кто будет принимать заказ?\n— {ИМЯ} {ОТЧЕСТВО} {ФАМИЛИЯ}.\n"
         "— Номер и адрес почты для связи?\n— {ТЕЛЕФОН}; {EMAIL}."),
        ("signature", "Жду замечания к пробному экземпляру.\n"
         "С уважением,\n{ФАМИЛИЯ} {ИМЯ} {ОТЧЕСТВО}\n"
         "{EMAIL}\nТел. {ТЕЛЕФОН}"),
        ("note", "Смена: контакт ответственного {ТЕЛЕФОН},\n"
         "почта {EMAIL}.\nФИО ответственного {ИМЯ} {ОТЧЕСТВО} {ФАМИЛИЯ}."),
        ("letter", "From: {EMAIL}\n"
         "Use this number for callbacks: {ТЕЛЕФОН}.\n"
         "Signed: {ФАМИЛИЯ} {ИМЯ} {ОТЧЕСТВО}."),
    )),
    ("birth", (
        ("interview", "— Где и когда вы родились?\n"
         "— {МЕСТО_РОЖДЕНИЯ}, {ДАТА_РОЖДЕНИЯ}.\n"
         "— Гражданство?\n— {СТРАНА}."),
        ("prose", "В анкете дата рождения — {ДАТА_РОЖДЕНИЯ},\n"
         "место рождения — {МЕСТО_РОЖДЕНИЯ}. В графе гражданства\n"
         "записана страна {СТРАНА}."),
        ("card", "Legal status  | Citizen of {СТРАНА}\n"
         "Date of birth | {ДАТА_РОЖДЕНИЯ}\n"
         "Birth place   | {МЕСТО_РОЖДЕНИЯ}"),
        ("letter", "Проверьте, пожалуйста, родной населённый пункт\n"
         "{МЕСТО_РОЖДЕНИЯ} и дату рождения {ДАТА_РОЖДЕНИЯ}.\n"
         "Поле «Гражданство» — {СТРАНА}."),
        ("transcript", "I was born in {МЕСТО_РОЖДЕНИЯ}\n"
         "on {ДАТА_РОЖДЕНИЯ}; official nationality: {СТРАНА}."),
        ("record", 'citizenship="{СТРАНА}"\n'
         'date_of_birth="{ДАТА_РОЖДЕНИЯ}" birthplace="{МЕСТО_РОЖДЕНИЯ}"'),
    )),
    ("dispatch", (
        ("memo", "На карте место передачи отмечено: {ГЕОЛОКАЦИЯ}.\n"
         "Почтовый адрес: {ИНДЕКС}, {МЕСТОПОЛОЖЕНИЕ};\n"
         "{ГОРОД}, {УЛИЦА}, {ДОМ_КВАРТИРА}."),
        ("label", "DELIVERY AREA\nRegion {МЕСТОПОЛОЖЕНИЕ}\n"
         "Town {ГОРОД}\nStreet {УЛИЦА}\n"
         "Building and unit {ДОМ_КВАРТИРА}\nPostcode {ИНДЕКС}\n"
         "Drop point coordinates {ГЕОЛОКАЦИЯ}"),
        ("conversation", "— Я записал точку {ГЕОЛОКАЦИЯ}. Куда везти коробку?\n"
         "— {ГОРОД}, {УЛИЦА}, {ДОМ_КВАРТИРА}.\n"
         "— Индекс и регион?\n— {ИНДЕКС}; {МЕСТОПОЛОЖЕНИЕ}."),
        ("prose", "Забрали карту со схемой подъезда из {МЕСТОПОЛОЖЕНИЕ}.\n"
         "Адрес получения: {ГОРОД}, {УЛИЦА},\n"
         "{ДОМ_КВАРТИРА}. Индекс {ИНДЕКС}.\n"
         "Координаты разгрузки {ГЕОЛОКАЦИЯ}."),
        ("table", "Адрес для связи\nРегион — {МЕСТОПОЛОЖЕНИЕ}\n"
         "Город — {ГОРОД}\nУлица — {УЛИЦА}\n"
         "Дом и квартира — {ДОМ_КВАРТИРА}\n"
         "Индекс — {ИНДЕКС}\nГеографические координаты — {ГЕОЛОКАЦИЯ}"),
        ("support", "Map pin for the temporary delivery: {ГЕОЛОКАЦИЯ}.\n"
         "The postal label shows {ИНДЕКС} and {МЕСТОПОЛОЖЕНИЕ};\n"
         "{ГОРОД}\n{УЛИЦА}\n{ДОМ_КВАРТИРА}."),
    )),
    ("credential", (
        ("terminal", 'request principal="{ЛОГИН}" password="{ПАРОЛЬ}"\n'
         'custom_header API token="{ТОКЕН}"'),
        ("prose", "Сервис использует логин {ЛОГИН} и пароль\n"
         "{ПАРОЛЬ}. Ключ запроса API — {ТОКЕН}."),
        ("dialogue", "— May I confirm the login?\n— {ЛОГИН}.\n"
         "— And the one-time setup password?\n— {ПАРОЛЬ}.\n"
         "— Access token?\n— {ТОКЕН}."),
        ("field-card", "Test login: {ЛОГИН}\n"
         "Password for training: {ПАРОЛЬ}\n"
         "Access token: {ТОКЕН}"),
        ("note", "Пароль подтверждён: {ПАРОЛЬ}.\n"
         "Учётная запись (логин) {ЛОГИН}.\n"
         "Токен для следующего запроса {ТОКЕН}."),
        ("mail", "Use the administrator's sample access token\n{ТОКЕН}.\n"
         "Username: {ЛОГИН}. Temporary password: {ПАРОЛЬ}."),
    )),
    ("resource", (
        ("log", 'client addr={IP}, physical_mac={MAC}\n'
         'target="{URL}"\nCookie: {COOKIE}'),
        ("prose", "На тестовом узле IP {IP}, аппаратный адрес {MAC}.\n"
         "К нему обращаются по URL {URL}\nс cookie {COOKIE}."),
        ("form", "Node details\nLocation URL {URL}\nClient IP {IP}\n"
         "Ethernet MAC {MAC}\nSession cookie {COOKIE}"),
        ("dialogue", "— What IP did the device receive?\n— {IP}.\n"
         "— MAC and URL?\n— {MAC}; {URL}.\n"
         "— Session cookie?\n— {COOKIE}."),
        ("trouble-ticket", "Сайт недоступен: {URL}.\n"
         "Текущий IP {IP}, MAC интерфейса {MAC}.\n"
         "Cookie из тестовой сессии: {COOKIE}."),
        ("memo", "В журнале cookie «{COOKIE}».\n"
         "Адрес веб-ресурса {URL}.\n"
         "Источник IP: {IP}; MAC устройства: {MAC}."),
    )),
    ("intermediary", (
        ("accounts", "Банку требуется подтверждение SWIFT {SWIFT}\n"
         "и БИК {БИК}. Кредитная организация {БАНК}.\n"
         "Корреспондентский счёт {КОРР_СЧЕТ}."),
        ("dialogue", "— В банке-посреднике как называется фирма?\n— {БАНК}.\n"
         "— SWIFT, БИК и К/с?\n— SWIFT {SWIFT}, БИК {БИК};\n"
         "Корр. счёт {КОРР_СЧЕТ}."),
        ("receipt", "Name of intermediary bank\n{БАНК}\n"
         "Bank code (БИК): {БИК}\nSWIFT: {SWIFT}\n"
         "Correspondent bank account: {КОРР_СЧЕТ}"),
        ("serialized", 'bank="{БАНК}"\n'
         'swift="{SWIFT}" bic="{БИК}"\n'
         'correspondent_account="{КОРР_СЧЕТ}"'),
        ("prose", "Посредником назначен {БАНК}.\n"
         "Код BIC/SWIFT записан как {SWIFT}, а БИК — {БИК}.\n"
         "Корреспондентский счёт банка {КОРР_СЧЕТ}."),
        ("letter", "Please route the mock transfer through {БАНК}.\n"
         "SWIFT identifier {SWIFT}; Russian БИК {БИК}.\n"
         "Correspondent account {КОРР_СЧЕТ}."),
    )),
    ("payment-destination", (
        ("instruction", "За получателем-физлицом числится счёт {СЧЕТ}.\n"
         "Расчётный счёт компании {РАСЧЕТНЫЙ_СЧЕТ};\n"
         "номер ЭСП {ЭСП}. Международный IBAN {IBAN}."),
        ("form", "Номер ЭСП       {ЭСП}\n"
         "IBAN            {IBAN}\n"
         "Счёт физлица    {СЧЕТ}\n"
         "Расчётный счёт  {РАСЧЕТНЫЙ_СЧЕТ}"),
        ("mail", "Re: missing beneficiary information.\n"
         "Personal bank account {СЧЕТ}\n"
         "Corporate settlement account {РАСЧЕТНЫЙ_СЧЕТ}\n"
         "IBAN {IBAN}; номер ЭСП {ЭСП}"),
        ("dialogue", "— В какие поля поставить номера?\n"
         "— В поле IBAN {IBAN}; номер ЭСП {ЭСП}.\n"
         "Счёт физлица {СЧЕТ},\nрасчётный счёт организации {РАСЧЕТНЫЙ_СЧЕТ}."),
        ("prose", "Личный банковский счёт {СЧЕТ} сверили с выпиской.\n"
         "Расчётный счёт записали как {РАСЧЕТНЫЙ_СЧЕТ}.\n"
         "Для внешнего перевода дали IBAN {IBAN}.\n"
         "Внизу листа указан номер ЭСП {ЭСП}."),
        ("data-note", 'beneficiary_account={СЧЕТ}\n'
         'settlement_account={РАСЧЕТНЫЙ_СЧЕТ}\n'
         'iban="{IBAN}" esp="{ЭСП}"'),
    )),
    ("card-terminal", (
        ("form", "ПРОБНАЯ ТРАНЗАКЦИЯ\n"
         "Карта PAN {КАРТА_PAN}\nValid thru {КАРТА_СРОК}\n"
         "CVV2 {КАРТА_CVV}\nPIN карты {КАРТА_PIN}"),
        ("dialogue", "— Current card number?\n— {КАРТА_PAN}.\n"
         "— Card PIN and expiration date?\n— {КАРТА_PIN}; {КАРТА_СРОК}.\n"
         "— The CVV is {КАРТА_CVV}."),
        ("log", 'mock card_pin="{КАРТА_PIN}"\n'
         'PAN="{КАРТА_PAN}"\n'
         'expiration="{КАРТА_СРОК}" cvv2="{КАРТА_CVV}"'),
        ("prose", "Для тренировочной карты ввели номер {КАРТА_PAN}.\n"
         "Срок её действия {КАРТА_СРОК};\nCVV {КАРТА_CVV}, "
         "PIN карты {КАРТА_PIN}."),
        ("note", "Графа CVC2 заполнена значением {КАРТА_CVV}.\n"
         "PIN карты {КАРТА_PIN}. Номер банковской карты {КАРТА_PAN}.\n"
         "Окончание срока {КАРТА_СРОК}."),
        ("receipt", "Validity {КАРТА_СРОК}\nCard number: {КАРТА_PAN}\n"
         "Card validation code: {КАРТА_CVV}\nCard PIN: {КАРТА_PIN}"),
    )),
    ("inspection", (
        ("form", "Автомобиль: VIN {VIN}\n"
         "Государственный регистрационный знак {ГОСНОМЕР}\n"
         "ПТС {ПТС}\nПолис ОСАГО {ОСАГО}"),
        ("prose", "На стоянке фургон с госномером {ГОСНОМЕР}.\n"
         "VIN кузова — {VIN}.\n"
         "Сверили ПТС {ПТС} и ОСАГО {ОСАГО}."),
        ("letter", "В приложение внесите ПТС {ПТС}.\n"
         "Номер ОСАГО {ОСАГО}; VIN автомобиля {VIN},\n"
         "госномер {ГОСНОМЕР}."),
        ("verification", 'vehicle reg_plate="{ГОСНОМЕР}" chassis_vin="{VIN}"\n'
         'pts="{ПТС}" osago="{ОСАГО}"'),
        ("dialogue", "— Что напечатано на полисе ОСАГО?\n— {ОСАГО}.\n"
         "— А ПТС, VIN и номер машины?\n— ПТС {ПТС}.\n"
         "VIN {VIN}; госномер {ГОСНОМЕР}."),
        ("receipt", "Vehicle reference\n"
         "Registration: {ГОСНОМЕР}\nVIN: {VIN}\n"
         "Vehicle document (ПТС): {ПТС}\nOSAGO policy: {ОСАГО}"),
    )),
    ("archive", (
        ("form", "Переписанные серии и номера\n"
         "Паспорт РФ {ПАСПОРТ_СЕРИЯ} № {ПАСПОРТ_НОМЕР}\n"
         "Водительское удостоверение {ВУ_СЕРИЯ} № {ВУ_НОМЕР}"),
        ("dialogue", "— Серия водительского удостоверения?\n— {ВУ_СЕРИЯ}.\n"
         "— Номер ВУ?\n— {ВУ_НОМЕР}.\n"
         "— Паспорт РФ, серия и номер?\n— {ПАСПОРТ_СЕРИЯ}, {ПАСПОРТ_НОМЕР}."),
        ("prose", "Серия российского паспорта {ПАСПОРТ_СЕРИЯ}, номер {ПАСПОРТ_НОМЕР}.\n"
         "Водительское удостоверение серии {ВУ_СЕРИЯ}, номер {ВУ_НОМЕР}."),
        ("serialization", 'passport_series="{ПАСПОРТ_СЕРИЯ}" passport_number="{ПАСПОРТ_НОМЕР}"\n'
         'license_series="{ВУ_СЕРИЯ}" license_number="{ВУ_НОМЕР}"'),
        ("letter", "Нам нужно сверить ВУ серии {ВУ_СЕРИЯ}, номер {ВУ_НОМЕР}.\n"
         "Паспорт РФ серии {ПАСПОРТ_СЕРИЯ} № {ПАСПОРТ_НОМЕР}."),
        ("record", "Licence series   {ВУ_СЕРИЯ}\nLicence number   {ВУ_НОМЕР}\n"
         "RF passport series   {ПАСПОРТ_СЕРИЯ}\n"
         "RF passport number   {ПАСПОРТ_НОМЕР}"),
    )),
    ("issuer", (
        ("notes", "Кем выдан паспорт: {ПАСПОРТ_КЕМ_ВЫДАН}.\n"
         "Код подразделения {ПАСПОРТ_КОД_ПОДРАЗДЕЛЕНИЯ}.\n"
         "СНИЛС {СНИЛС}, ИНН физлица {ИНН_ФЛ}."),
        ("form", "Справка о гражданине\nИНН физ. лица {ИНН_ФЛ}\n"
         "СНИЛС {СНИЛС}\n"
         "Орган, выдавший паспорт: {ПАСПОРТ_КЕМ_ВЫДАН}\n"
         "Код подразделения: {ПАСПОРТ_КОД_ПОДРАЗДЕЛЕНИЯ}"),
        ("dialogue", "— Подскажите ИНН физлица и СНИЛС.\n— {ИНН_ФЛ} и {СНИЛС}.\n"
         "— Каким органом выдан паспорт?\n— {ПАСПОРТ_КЕМ_ВЫДАН}.\n"
         "Код подразделения {ПАСПОРТ_КОД_ПОДРАЗДЕЛЕНИЯ}."),
        ("prose", "В заявлении личный ИНН {ИНН_ФЛ} и страховой номер\n"
         "СНИЛС {СНИЛС}. Паспорт выдан {ПАСПОРТ_КЕМ_ВЫДАН}.\n"
         "В коде подразделения стоит {ПАСПОРТ_КОД_ПОДРАЗДЕЛЕНИЯ}."),
        ("letter", "Passport issuing authority: {ПАСПОРТ_КЕМ_ВЫДАН}\n"
         "Subdivision code {ПАСПОРТ_КОД_ПОДРАЗДЕЛЕНИЯ}.\n"
         "Personal tax ID (ИНН) {ИНН_ФЛ}; СНИЛС {СНИЛС}."),
        ("log", 'issuer="{ПАСПОРТ_КЕМ_ВЫДАН}"\n'
         'subdivision_code="{ПАСПОРТ_КОД_ПОДРАЗДЕЛЕНИЯ}"\n'
         'personal_tax_id="{ИНН_ФЛ}" snils="{СНИЛС}"'),
    )),
    ("assignment", (
        ("prose", "Сотрудника приняли в {ОРГАНИЗАЦИЯ}:\n"
         "должность — {ДОЛЖНОСТЬ}, зарплата {ЗАРПЛАТА}.\n"
         "Отрасль — {ОТРАСЛЬ}.\n"
         "ИНН юрлица {ИНН_ЮЛ}, ОГРН {ОГРН}."),
        ("application", "Employer: {ОРГАНИЗАЦИЯ}\nSector: {ОТРАСЛЬ}\n"
         "Position: {ДОЛЖНОСТЬ}\nSalary: {ЗАРПЛАТА}\n"
         "Legal tax ID (ИНН) {ИНН_ЮЛ}\nRegistration no. (ОГРН) {ОГРН}"),
        ("dialogue", "— В какой фирме и на какой должности?\n"
         "— {ОРГАНИЗАЦИЯ}. Должность {ДОЛЖНОСТЬ}.\n"
         "— Зарплата?\n— {ЗАРПЛАТА}.\n"
         "— Отрасль, ИНН юрлица и ОГРН?\n"
         "— {ОТРАСЛЬ}; ИНН {ИНН_ЮЛ}, ОГРН {ОГРН}."),
        ("memo", "Запишите в штатном листе должность «{ДОЛЖНОСТЬ}»\n"
         "и зарплату {ЗАРПЛАТА}. Работодатель — {ОРГАНИЗАЦИЯ}.\n"
         "Отрасль компании {ОТРАСЛЬ}.\n"
         "ИНН организации {ИНН_ЮЛ} / ОГРН {ОГРН}."),
        ("letter", "Оферта от {ОРГАНИЗАЦИЯ}, ИНН юрлица {ИНН_ЮЛ}.\n"
         "ОГРН {ОГРН}, отрасль {ОТРАСЛЬ}.\n"
         "Должность в оферте — {ДОЛЖНОСТЬ}.\n"
         "Согласованная зарплата — {ЗАРПЛАТА}."),
        ("record", 'company="{ОРГАНИЗАЦИЯ}" sector="{ОТРАСЛЬ}"\n'
         'company_inn={ИНН_ЮЛ} ogrn={ОГРН}\n'
         'employee_position="{ДОЛЖНОСТЬ}" salary="{ЗАРПЛАТА}"'),
    )),
)


_NEGATIVES = {
    "reply": ("Корректуру получают все участники. Контакты удалены.\n"
              "Отмечена страница {small}, срок ответа {number} минут.",
              "The return address and signature have been removed.\n"
              "Edition {small}; estimated print count {number}."),
    "birth": ("В архив внесена дата осмотра {small}.07.2036.\n"
              "Поля о рождении и гражданстве не заполнены.",
              "The form has no date of birth or nationality.\n"
              "The meeting lasts {number} seconds; room {small}."),
    "dispatch": ("Коробка без адресной наклейки. Масса груза {number} г.\n"
                 "Метки x={small}, y={number} обозначают пиксели.",
                 "Destination was removed. Item number {number}, row {small}.\n"
                 "Coordinates in this log are only raster pixel indices."),
    "credential": ("Учётная запись не задана. Поля пароля и токена пусты.\n"
                   "Время ожидания: {number} мс.",
                   "The login form contains empty password and token fields.\n"
                   "Test case {number} produced {small} retries."),
    "resource": ("URL скрыт; сетевые адреса не опубликованы.\n"
                 "Запишите только код результата {number} и порт {small}.",
                 "Request metadata omitted: URL, cookie, physical addresses.\n"
                 "Internal log sequence {number}, attempt {small}."),
    "intermediary": ("Банк-посредник пока не выбран.\n"
                     "Комиссия по тестовому тарифу {number} руб.",
                     "The beneficiary did not provide bank identifiers.\n"
                     "Page {small} shows a fee of GBP {number}."),
    "payment-destination": ("Номер внутренней заявки {number}, позиций {small}.\n"
                            "Личные и расчётные счета не указаны.",
                            "IBAN not supplied. Payment instructions incomplete.\n"
                            "The mail counter recorded {number} items."),
    "card-terminal": ("Одноразовый SMS-код подтверждения {number}.\n"
                      "Тип карты и платёжные данные скрыты.",
                      "No card number or security fields retained.\n"
                      "Order ref {number} consists of {small} items."),
    "inspection": ("В отсеке {small} отмечен пробег: {number} км.\n"
                   "Номер кузова и регистрационные данные отсутствуют.",
                   "Vehicle log row {number}. Policy and VIN fields blank.\n"
                   "Inventory holds {small} spare brackets."),
    "archive": ("Номер пачки листов {number}, строк на листе {small}.\n"
                "Копии удостоверения и паспорта из пачки удалены.",
                "Archive lot {number}, box {small}. All identity reference\n"
                "fields remain blank."),
    "issuer": ("Код раздела инструкции {number}; это число, не реквизит.\n"
               "Графы об органе выдачи и ИНН пусты.",
               "Person details removed from sample {number}.\n"
               "Insurance and tax identifier fields are empty."),
    "assignment": ("На детали заказано материалов на {number} рублей.\n"
                   "Указаны {small} упаковок, никаких сведений о зарплате.",
                   "Purchase total is {number} GBP for {small} items.\n"
                   "No worker or company fields were provided."),
}


def _document(identifier, family, template, values):
    parts, annotations = [], []
    offset = 0
    for literal, kind, _, _ in Formatter().parse(template):
        parts.append(literal)
        offset += len(literal)
        if kind is not None:
            value = values[kind]
            parts.append(value)
            annotations.append({"start": offset, "end": offset+len(value), "type": kind})
            offset += len(value)
    return {"id": identifier, "family": family, "text": "".join(parts),
            "entities": annotations}


def generate():
    for index in range(SIZE):
        values = _values(index)
        for group_number, (group, variants) in enumerate(_GROUPS):
            form, template = variants[(index+group_number*5) % len(variants)]
            yield _document(f"generalization-{group}-{index:02}", f"{group}/{form}",
                            template, values)
    for group_number, (group, templates) in enumerate(_NEGATIVES.items()):
        for index in range(6):
            number = 3024 + group_number*89 + index*19
            text = templates[index%len(templates)].format(number=number, small=11+index)
            yield {"id": f"generalization-{group}-negative-{index:02}",
                   "family": f"{group}/negative", "text": text, "entities": []}


def selfcheck():
    official = set(re.findall(r"^\|.*?\(`([^`]+)`\)",
                              (ROOT/"extracted/docs/classes.md").read_text(), re.M))
    rows = list(generate())
    unique_by_class, counts = defaultdict(set), Counter()
    families, negatives_by_family = Counter(), Counter()
    max_line = 0
    for row in rows:
        families[row["family"]] += 1
        if not row["entities"]:
            negatives_by_family[row["family"].split("/")[0]] += 1
        width = max(map(len,row["text"].splitlines()))
        max_line = max(width, max_line)
        assert width <= 74, (row["id"], width)
        last = 0
        for item in row["entities"]:
            start, end, kind = item["start"], item["end"], item["type"]
            assert last <= start < end <= len(row["text"])
            assert kind in official
            value = row["text"][start:end]
            assert value.strip() == value and "\n" not in value
            unique_by_class[kind].add(value)
            counts[kind] += 1
            last = end
    assert len(rows) == len({row["text"] for row in rows}) == len({row["id"] for row in rows})
    assert official == set(counts) and len(official) == 51
    assert all(len(values) >= 20 for values in unique_by_class.values())
    assert len(families) > 60
    negatives = sum(negatives_by_family.values())
    assert .20 <= negatives/len(rows) <= .25
    assert set(negatives_by_family) == {family for family, _ in _GROUPS}
    payload = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows)
    return {"source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "generated_jsonl_sha256": hashlib.sha256(payload.encode()).hexdigest(),
            "documents": len(rows), "negative_documents": negatives,
            "negative_fraction": negatives/len(rows), "max_line_codepoints": max_line,
            "entities": sum(counts.values()), "official_classes": len(official),
            "class_counts": dict(sorted(counts.items())),
            "unique_values_by_class": {k: len(v) for k,v in sorted(unique_by_class.items())},
            "families": dict(sorted(families.items())),
            "negatives_by_family": dict(sorted(negatives_by_family.items())),
            "detector_run": False,
            "annotation": "single programmatically constructed annotation from official classes"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-manifest", action="store_true")
    args = parser.parse_args()
    report = selfcheck()
    payload = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.write_manifest:
        MANIFEST.parent.mkdir(parents=True, exist_ok=True)
        MANIFEST.write_text(payload, encoding="utf-8")
    print(payload, end="")
