"""Sealed synthetic transfer set. No detector, no learned artifacts."""
import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path
from string import Formatter


ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "experiments/ner/ml_scraber/cpu90-09/transfer-manifest.json"
SIZE = 20

_NAMES = ("Венедикт", "Снежана", "Давыд", "Зинаида", "Клим", "Рузанна",
          "Мирон", "Анфиса", "Эрик", "Каролина", "Лука", "Фаина", "Глеб",
          "Серафима", "Всеволод", "Элина", "Тихон", "Нонна", "Яков", "Любава")
_SURNAMES = ("Ореховерстов", "Ручьевьякова", "Кораблевязов", "Прутоусова",
             "Тенеколесов", "Галеченская", "Вербокосков", "Землечасова",
             "Ракушечник", "Долгомеловая", "Розовязов", "Ключеродова",
             "Северокамский", "Сумеречнова", "Гончаревоз", "Узоролесьева",
             "Водомстов", "Мостокрыжова", "Каминоградов", "Болотосвечина")
_PATRONYMS = ("Анатольевич", "Ярославовна", "Святославович", "Олеговна",
              "Евгеньевич", "Маратовна", "Ростиславович", "Станиславовна",
              "Германович", "Валерьевна", "Степанович", "Геннадьевна",
              "Михайлович", "Александровна", "Фёдорович", "Никитична",
              "Васильевич", "Григорьевна", "Борисович", "Лукинична")
_SETTLEMENTS = ("Пихтоключ", "Вешний Склон", "Роголистовск", "Янтарозаводск",
                "Эхоречье", "Седая Грива", "Крутовод", "Корабелка",
                "Мерцающий Яр", "Шелковорот", "Алоцвет", "Тальножор",
                "Пескоствор", "Камнезапад", "Маяковерть", "Радужное Поле",
                "Вишнекрай", "Сухоледье", "Колокольная Падь", "Солнечный Лог")
_COUNTRY = ("US", "Италия", "Непал", "Индонезия", "DE", "Таджикистан",
            "Хорватия", "AT", "Ирландия", "Латвия", "Нидерланды",
            "Новая Зеландия", "Турция", "Малайзия", "Швейцария", "Словения",
            "Южная Корея", "Аргентина", "Бельгия", "Кипр")
_REGION = ("Буковый округ", "Волшебная долина", "Лунный район",
           "Прибрежный округ", "Малиновый край", "Крестовская область",
           "Складчатый край", "Восточный кряж", "Маковое плато",
           "Полдневая область", "Голубая низина", "Берёзовый округ",
           "Длинная долина", "Ракушечный край", "Заволжский округ",
           "Гнездовская область", "Рубиновая низина", "Вересковый округ",
           "Зимний район", "Фарфоровый край")
_STREETS = ("Трёх Арф", "Звона Родников", "Старой Мозаики", "Седого Дуба",
            "Тихой Флейты", "Синих Лилий", "Клёпок", "Горных Ласточек",
            "Лунных Часов", "Узорных Парусов", "Ржавых Якорей",
            "Осенней Соли", "Гиацинтов", "Сахарного Песка", "Южных Скрипок",
            "Тёплой Глины", "Пирамидальных Тополей", "Лесных Троп",
            "Искристых Луж", "Снежных Бус")
_TRADE = ("Январская Музыка", "Тень Керамики", "Мшистый Ромб", "Струны Весны",
          "Речная Подкова", "Янтарный Стержень", "Песчаный Колокол",
          "Мраморная Роса", "Дальний Бук", "Книжная Волна",
          "Тростниковый Створ", "Зеркальный Порт", "Коралловый Век",
          "Вересковый Парус", "Кленовая Шкатулка", "Латунная Речь",
          "Хрустальная Фуга", "Деревянная Нота", "Ивовый Верстак",
          "Каменная Фиалка")
_INDUSTRY = ("молочная промышленность", "авиационная промышленность",
             "розничная торговля", "текстильное производство",
             "морские перевозки", "микроэлектроника", "страхование",
             "коммунальные услуги", "рыболовство", "ветеринария",
             "фотография", "общественное питание", "горное дело",
             "производство оптики", "изготовление мебели", "ботаника",
             "промышленная автоматизация", "пчеловодство",
             "туризм", "электротехника")
_JOBS = ("археолог", "геофизик", "светотехник", "технолог хлебопечения",
         "оператор связи", "картограф", "реставратор тканей", "киномеханик",
         "аспирант", "эксперт по качеству", "логопед", "статистик",
         "монтажник вентиляции", "лесопатолог", "налоговый консультант",
         "инженер радиосвязи", "хореограф", "программист встраиваемых систем",
         "специалист по климату", "технический редактор")
_MARKERS = ("umber", "catkin", "bezel", "pollen", "deburr", "shoal", "sedge",
            "ortho", "ribbon", "buckle", "hollow", "canvas", "bramble",
            "spline", "meadow", "azure", "stamen", "scroll", "ridge", "fibre")


def _inn_check(number, weights):
    return sum(int(a) * b for a, b in zip(number, weights)) % 11 % 10


def _inn(number):
    if len(number) == 9:
        return number + str(_inn_check(number, (2, 4, 10, 3, 5, 9, 4, 6, 8)))
    number += str(_inn_check(number, (7, 2, 4, 10, 3, 5, 9, 4, 6, 8)))
    return number + str(_inn_check(number, (3, 7, 2, 4, 10, 3, 5, 9, 4, 6, 8)))


def _account(stem, serial, bic, correspondent=False):
    first = ("0" + bic[4:6]) if correspondent else bic[-3:]
    weights = (7, 1, 3) * 8
    for digit in "0123456789":
        candidate = stem + digit + f"{serial:011}"
        if sum(int(a) * b for a, b in zip(first + candidate, weights)) % 10 == 0:
            return candidate
    raise AssertionError("Account checksum")


def _pan(i):
    value = f"9987{i:02}{387094621+i*63109:09}"
    double = lambda digit: 2 * digit - 9 if digit >= 5 else 2 * digit
    check = -sum(double(int(d)) if j % 2 == 0 else int(d)
                 for j, d in enumerate(value)) % 10
    value += str(check)
    join = ("", " ", "-")[i % 3]
    return join.join(value[j:j+4] for j in range(0, 16, 4))


def _iban(i):
    prefix, payload = "NL", f"ZZYY{850074301+i*121043:010}"
    shifted = payload + prefix + "00"
    converted = "".join(str(ord(c)-55) if c.isalpha() else c for c in shifted)
    result = prefix + f"{98-int(converted)%97:02}" + payload
    if i % 2 == 0:
        result = " ".join(result[j:j+4] for j in range(0, len(result), 4))
    return result


def _values(i):
    marker = _MARKERS[i]
    suffix = 671 + 13*i
    long = 201673 + 10727*i
    synthetic = hashlib.sha256(f"transfer-set-v05-{i}".encode()).hexdigest()
    letters = "АВЕКМНОРСТУХ"
    letter1, letter2 = letters[(i+7)%12], letters[(i*7+6)%12]
    born = date(1965+i*2, (i*3)%11+1, 1+(i*11)%27)
    bir = born.strftime(("%d/%m/%Y", "%Y-%m-%d", "%d.%m.%Y")[i%3])
    bic = f"04972{2069+73*i:04}"
    inn_org = _inn(f"98{4712361+i*49123:07}")
    inn_person = _inn(f"98{53712401+i*529711:08}")
    ogrn = f"125980{412389+i*13729:06}"
    snils = f"{718923641-i*16173219:09}"
    snils_check = sum(int(a)*b for a,b in zip(snils,range(9,0,-1)))%101%100
    phone = (f"+1 (415) 555-{100+i:04}" if i%2 else f"+44 1632 960{450+i:03}")
    return {
        "ИМЯ": _NAMES[i], "ФАМИЛИЯ": _SURNAMES[i], "ОТЧЕСТВО": _PATRONYMS[i],
        "EMAIL": f"{marker}{suffix}@mail.example.invalid", "ТЕЛЕФОН": phone,
        "ДАТА_РОЖДЕНИЯ": bir,
        "МЕСТО_РОЖДЕНИЯ": f"дер. {_SETTLEMENTS[(i+7)%SIZE]}",
        "ПАСПОРТ_КЕМ_ВЫДАН": f"УМВД по городу {_SETTLEMENTS[i]}",
        "ПАСПОРТ_КОД_ПОДРАЗДЕЛЕНИЯ": f"{741+i:03}-{187+27*i:03}",
        "ЛОГИН": f"{marker}.{suffix}_mock",
        "ПАРОЛЬ": f"!{marker.capitalize()}{suffix}::QT",
        "ТОКЕН": f"fake_access_{synthetic[:25]}",
        "COOKIE": f"test_uid={synthetic[-14:]}",
        "ГОРОД": f"г. {_SETTLEMENTS[i]}",
        "УЛИЦА": f"{('проспект', 'ул.', 'пер.', 'бульвар')[i%4]} {_STREETS[i]}",
        "ДОМ_КВАРТИРА": f"д. {7+i*2}, корп. {1+i%4}, кв. {51+11*i}",
        "ИНДЕКС": f"{2037+i*241:06}", "СТРАНА": _COUNTRY[i],
        "МЕСТОПОЛОЖЕНИЕ": _REGION[i],
        "БИК": bic, "БАНК": f"АО «Банк {_TRADE[(i+3)%SIZE]}»",
        "КОРР_СЧЕТ": _account("30101810", 197223601+i*8161, bic, True),
        "SWIFT": f"ZY{chr(65+i)}KGB0{chr(65+(2*i)%26)}XXX",
        "СЧЕТ": _account("40817810", 815280391+i*27819, bic),
        "РАСЧЕТНЫЙ_СЧЕТ": _account("40702810", 174207319+i*81419, bic),
        "IBAN": _iban(i), "ЭСП": f"200-{4286817093+i*42739}",
        "КАРТА_PAN": _pan(i), "КАРТА_CVV": f"{203+i*29:03}",
        "КАРТА_PIN": f"{1541+i*307:04}",
        "КАРТА_СРОК": f"{(i*5)%12+1:02}/{31+i//3}",
        "VIN": f"ZYYMOCK8B{i%9+1}S{142637+i*6713:06}".replace("O","0"),
        "ПТС": (f"{41+i:02} {letter1}{letter2} {long}"
                if i%2 else f"{154391870362017+i*132673:015}"),
        "ГОСНОМЕР": f"{letter1}{198+23*i:03}{letter2}М {111+i}",
        "ОСАГО": f"{letter1}{letter2}Т {8637194691+i*10627}",
        "ВУ_СЕРИЯ": f"{77-i:02} {letter1}{letter2}",
        "ВУ_НОМЕР": f"{long+213179:06}",
        "ПАСПОРТ_СЕРИЯ": f"{31+i:02} {17+2*i:02}",
        "ПАСПОРТ_НОМЕР": f"{long+318911:06}",
        "СНИЛС": f"{snils[:3]}-{snils[3:6]}-{snils[6:]} {snils_check:02}",
        "ОРГАНИЗАЦИЯ": f"{('АО','ООО')[i%2]} «{_TRADE[i]}»",
        "ОТРАСЛЬ": _INDUSTRY[i], "ИНН_ЮЛ": inn_org,
        "ОГРН": ogrn + str(int(ogrn)%11%10),
        "ИНН_ФЛ": inn_person, "ДОЛЖНОСТЬ": _JOBS[i],
        "ЗАРПЛАТА": f"{61+i*7} 850 ₽ ежемесячно",
        "IP": f"2001:db8:31::{i+91:x}" if i%2 else f"203.0.113.{27+5*i}",
        "MAC": f"06:{51+i:02X}:{(19*i+17)%256:02X}:E1:B4:{201-i:02X}",
        "URL": f"https://{marker}.example.invalid/info/{suffix}",
        "ГЕОЛОКАЦИЯ": f"{23.961847+i*.134928:.6f}, {-142.671984+i*1.213:.6f}",
    }


# Different data combinations: identity is split between signature and
# registration; authentication and the receipt include different fields.
# Formats have independent captions and ordering, not a universal template.
_GROUPS = (
    ("signature", (
        ("inbox", "Please reply to this contact if the copy is unreadable.\n"
         "{ИМЯ} {ОТЧЕСТВО} {ФАМИЛИЯ}\n{EMAIL}\n{ТЕЛЕФОН}"),
        ("memo", "На возвратном листе подпись: {ФАМИЛИЯ} {ИМЯ} {ОТЧЕСТВО}.\n"
         "Её контакты — {ТЕЛЕФОН},\nпочта {EMAIL}."),
        ("dialogue", "— Продиктуйте полностью имя, отчество и фамилию.\n"
         "— {ИМЯ} {ОТЧЕСТВО} {ФАМИЛИЯ}.\n"
         "— Есть два канала связи?\n— {ТЕЛЕФОН}, {EMAIL}."),
        ("card", "Обратная сторона визитки\n"
         "{ФАМИЛИЯ}\n{ИМЯ} {ОТЧЕСТВО}\nМоб.: {ТЕЛЕФОН}\nЭл. почта {EMAIL}"),
        ("transcript", "Письмо от {EMAIL}; звонок с {ТЕЛЕФОН}.\n"
         "Последняя подпись — {ИМЯ} {ОТЧЕСТВО} {ФАМИЛИЯ}."),
    )),
    ("registration", (
        ("form", "Сведения о рождении: {ДАТА_РОЖДЕНИЯ}\n"
         "Место: {МЕСТО_РОЖДЕНИЯ}\n"
         "Орган, выдавший паспорт: {ПАСПОРТ_КЕМ_ВЫДАН}\n"
         "Код подразделения {ПАСПОРТ_КОД_ПОДРАЗДЕЛЕНИЯ}"),
        ("prose", "Дата рождения заявителя — {ДАТА_РОЖДЕНИЯ}; родной населённый\n"
         "пункт {МЕСТО_РОЖДЕНИЯ}. Паспорт был выдан\n"
         "{ПАСПОРТ_КЕМ_ВЫДАН}, код подразделения {ПАСПОРТ_КОД_ПОДРАЗДЕЛЕНИЯ}."),
        ("dialogue", "— Born where?\n— {МЕСТО_РОЖДЕНИЯ}.\n"
         "— Your date of birth?\n— {ДАТА_РОЖДЕНИЯ}.\n"
         "— Passport authority and subdivision code?\n"
         "— {ПАСПОРТ_КЕМ_ВЫДАН}, {ПАСПОРТ_КОД_ПОДРАЗДЕЛЕНИЯ}."),
        ("serialized", 'birth_date="{ДАТА_РОЖДЕНИЯ}"\n'
         'birth_place="{МЕСТО_РОЖДЕНИЯ}"\n'
         'passport_issuer="{ПАСПОРТ_КЕМ_ВЫДАН}"\n'
         'passport_subdivision="{ПАСПОРТ_КОД_ПОДРАЗДЕЛЕНИЯ}"'),
        ("letter", "Уточните дату и место рождения: {ДАТА_РОЖДЕНИЯ},\n"
         "{МЕСТО_РОЖДЕНИЯ}. В паспорте указано:\n"
         "кем выдан — {ПАСПОРТ_КЕМ_ВЫДАН};\n"
         "код подразделения — {ПАСПОРТ_КОД_ПОДРАЗДЕЛЕНИЯ}."),
    )),
    ("session", (
        ("log", 'session Cookie: {COOKIE}\n'
         'credentials login={ЛОГИН}; password={ПАРОЛЬ}\n'
         'Authorization: Bearer {ТОКЕН}'),
        ("letter", "Credentials for this disposable session\n"
         "Sign in as {ЛОГИН} with password {ПАРОЛЬ}.\n"
         "Use API token {ТОКЕН}.\nCookie for continuity: {COOKIE}."),
        ("dialogue", "— Что в строке с именем пользователя?\n— {ЛОГИН}.\n"
         "— Пароль, токен и cookie?\n— Пароль {ПАРОЛЬ}.\nТокен {ТОКЕН}.\n"
         "Cookie {COOKIE}."),
        ("prose", "Для сеанса сохранена cookie {COOKIE}.\n"
         "Пользователь входит с логином {ЛОГИН}\nи паролем {ПАРОЛЬ}.\n"
         "Токен сервиса в этой версии: {ТОКЕН}."),
        ("form", "Auth fields / Test session\n"
         "cookie | {COOKIE}\nUSER | {ЛОГИН}\n"
         "PWD | {ПАРОЛЬ}\nACCESS TOKEN | {ТОКЕН}"),
    )),
    ("delivery", (
        ("prose", "Курьер оставит коробку по адресу {ГОРОД},\n"
         "{УЛИЦА}, {ДОМ_КВАРТИРА}.\n"
         "Область доставки: {МЕСТОПОЛОЖЕНИЕ}; страна {СТРАНА}, индекс {ИНДЕКС}."),
        ("label", "RETURN ADDRESS\n{УЛИЦА}\n{ДОМ_КВАРТИРА}\n"
         "City: {ГОРОД}\nProvince: {МЕСТОПОЛОЖЕНИЕ}\n"
         "{СТРАНА}, postal code {ИНДЕКС}"),
        ("dialogue", "— Ещё раз уточню страну и регион.\n"
         "— {СТРАНА}, {МЕСТОПОЛОЖЕНИЕ}.\n"
         "— Город?\n— {ГОРОД}.\n"
         "— Адрес?\n— {УЛИЦА}, {ДОМ_КВАРТИРА}.\n"
         "Индекс {ИНДЕКС}."),
        ("form", "Индекс отправителя              {ИНДЕКС}\n"
         "Город                           {ГОРОД}\n"
         "Улица                           {УЛИЦА}\n"
         "Дом и помещение                 {ДОМ_КВАРТИРА}\n"
         "Страна                          {СТРАНА}\n"
         "Регион                          {МЕСТОПОЛОЖЕНИЕ}"),
        ("letter", "Почтовый ярлык нового адреса — {ИНДЕКС}.\n"
         "Страна {СТРАНА}, регион {МЕСТОПОЛОЖЕНИЕ}.\n"
         "Остальной адрес: {ГОРОД},\n{УЛИЦА}, {ДОМ_КВАРТИРА}."),
    )),
    ("bank", (
        ("form", "Реквизиты кредитной организации\n"
         "SWIFT: {SWIFT}\nБИК: {БИК}\nКорреспондентский счёт {КОРР_СЧЕТ}\n"
         "Наименование {БАНК}"),
        ("prose", "Банк, который указал посредник, — {БАНК},\n"
         "его БИК {БИК}, SWIFT {SWIFT}.\n"
         "Корреспондентский счёт: {КОРР_СЧЕТ}."),
        ("letter", "For reconciliation only:\n"
         "Bank name {БАНК}\nSWIFT/BIC {SWIFT}; Russian bank code (БИК) {БИК}\n"
         "Correspondent account {КОРР_СЧЕТ}"),
        ("dialogue", "— К/с банка?\n— {КОРР_СЧЕТ}.\n"
         "— БИК и SWIFT?\n— {БИК} и {SWIFT}.\n"
         "— Имя банка?\n— {БАНК}."),
        ("log", 'bank_name="{БАНК}" swift={SWIFT}\n'
         'bik={БИК} correspondent_account={КОРР_СЧЕТ}'),
    )),
    ("payee", (
        ("memo", "Получатель возврата — физлицо, его счёт {СЧЕТ}.\n"
         "У поставщика расчётный счёт {РАСЧЕТНЫЙ_СЧЕТ}.\n"
         "Номер ЭСП {ЭСП}, международный IBAN {IBAN}."),
        ("receipt", "Payment details\n"
         "IBAN  {IBAN}\nЭСП   {ЭСП}\n"
         "Personal account  {СЧЕТ}\nBusiness settlement account  {РАСЧЕТНЫЙ_СЧЕТ}"),
        ("dialogue", "— Для перечисления какие реквизиты?\n"
         "— Счёт физлица {СЧЕТ}.\nРасчётный счёт фирмы {РАСЧЕТНЫЙ_СЧЕТ}.\n"
         "— А для международного перевода?\n— IBAN {IBAN}; номер ЭСП {ЭСП}."),
        ("form", "Заполняется платёжным оператором\n"
         "Электронное средство платежа — {ЭСП}\n"
         "IBAN — {IBAN}\n"
         "Расчетный счет организации — {РАСЧЕТНЫЙ_СЧЕТ}\n"
         "Банковский счет гражданина — {СЧЕТ}"),
        ("letter", "Обновление платёжного поручения:\n"
         "личный счёт {СЧЕТ}, расчётный счёт {РАСЧЕТНЫЙ_СЧЕТ}.\n"
         "IBAN: {IBAN}\nНомер ЭСП (указан в выписке): {ЭСП}."),
    )),
    ("payment-card", (
        ("terminal", "CARD SIMULATOR — fields review\n"
         "Expiry {КАРТА_СРОК} · CVC2 {КАРТА_CVV}\n"
         "Test card PAN {КАРТА_PAN}\n"
         "Card PIN {КАРТА_PIN}"),
        ("memo", "На распечатке срок действия карты {КАРТА_СРОК}.\n"
         "Номер карты {КАРТА_PAN},\nпроверочный код CVV2 {КАРТА_CVV}; PIN карты {КАРТА_PIN}."),
        ("dialogue", "— На обороте какой CVC2?\n— {КАРТА_CVV}.\n"
         "— А полный номер карты и срок?\n— {КАРТА_PAN}; {КАРТА_СРОК}.\n"
         "— Укажите PIN карты.\n— {КАРТА_PIN}."),
        ("form", "CVV карты             {КАРТА_CVV}\n"
         "Срок действия карты   {КАРТА_СРОК}\n"
         "PIN карты             {КАРТА_PIN}\n"
         "Номер карты           {КАРТА_PAN}"),
        ("log", 'card simulation pin="{КАРТА_PIN}" cvv2="{КАРТА_CVV}"\n'
         'expires="{КАРТА_СРОК}" card_number="{КАРТА_PAN}"'),
    )),
    ("garage", (
        ("dialogue", "— Какой VIN на кузове?\n— {VIN}.\n"
         "— Госномер?\n— {ГОСНОМЕР}.\n"
         "— Страховка и паспорт машины?\n— ОСАГО {ОСАГО}; ПТС {ПТС}."),
        ("letter", "Идентифицируйте автомобиль с госномером {ГОСНОМЕР}.\n"
         "Проверка по VIN {VIN}.\n"
         "Полис ОСАГО {ОСАГО}, паспорт ТС {ПТС}."),
        ("form", "Inspection checklist\n"
         "Registration: {ГОСНОМЕР}\nVIN: {VIN}\n"
         "ПТС | {ПТС}\nОСАГО | {ОСАГО}"),
        ("prose", "В ЭПТС/ПТС внесён номер {ПТС}.\n"
         "Сверили VIN {VIN} и знак госрегистрации {ГОСНОМЕР};\n"
         "номер полиса ОСАГО записали как {ОСАГО}."),
        ("log", 'pts="{ПТС}" vin="{VIN}"\n'
         'plate="{ГОСНОМЕР}" insurance_OSAGO="{ОСАГО}"'),
    )),
    ("document-ids", (
        ("letter", "Для отдела архива подготовьте документ РФ: серия паспорта\n"
         "{ПАСПОРТ_СЕРИЯ}, номер {ПАСПОРТ_НОМЕР}.\n"
         "СНИЛС {СНИЛС}. ВУ — серия {ВУ_СЕРИЯ}, номер {ВУ_НОМЕР}."),
        ("form", "Номера бланков\nСНИЛС / {СНИЛС}\n"
         "Серия и номер ВУ / {ВУ_СЕРИЯ} {ВУ_НОМЕР}\n"
         "Серия и номер паспорта РФ / {ПАСПОРТ_СЕРИЯ} № {ПАСПОРТ_НОМЕР}"),
        ("dialogue", "— В графу водительского удостоверения?\n"
         "— Серия {ВУ_СЕРИЯ}, номер {ВУ_НОМЕР}.\n"
         "— А паспорт РФ?\n— {ПАСПОРТ_СЕРИЯ} № {ПАСПОРТ_НОМЕР}.\n"
         "— И СНИЛС?\n— {СНИЛС}."),
        ("serialized", 'СНИЛС="{СНИЛС}"\n'
         'passport_rf_series="{ПАСПОРТ_СЕРИЯ}" number="{ПАСПОРТ_НОМЕР}"\n'
         'driver_license_series="{ВУ_СЕРИЯ}" number="{ВУ_НОМЕР}"'),
        ("prose", "СНИЛС был напечатан как {СНИЛС}.\n"
         "Серия паспорта {ПАСПОРТ_СЕРИЯ}, номер паспорта {ПАСПОРТ_НОМЕР}.\n"
         "В нижнем углу бланка: ВУ серии {ВУ_СЕРИЯ} № {ВУ_НОМЕР}."),
    )),
    ("organization", (
        ("form", "Блок реестра юридических лиц\n"
         "ОГРН | {ОГРН}\n"
         "ИНН юрлица | {ИНН_ЮЛ}\n"
         "Отрасль | {ОТРАСЛЬ}\nНаименование | {ОРГАНИЗАЦИЯ}"),
        ("letter", "Для оценки контрагента возьмите {ОРГАНИЗАЦИЯ}.\n"
         "Вид отрасли: {ОТРАСЛЬ}.\n"
         "ИНН организации {ИНН_ЮЛ}; ОГРН {ОГРН}."),
        ("dialogue", "— ИНН юридического лица и ОГРН?\n— {ИНН_ЮЛ} и {ОГРН}.\n"
         "— Название?\n— {ОРГАНИЗАЦИЯ}.\n— Сфера деятельности?\n— {ОТРАСЛЬ}."),
        ("prose", "Отрасль, указанная в справке: {ОТРАСЛЬ}.\n"
         "Контрагент — {ОРГАНИЗАЦИЯ}, ОГРН {ОГРН}.\n"
         "В поле ИНН юрлица внесли {ИНН_ЮЛ}."),
        ("log", 'organization="{ОРГАНИЗАЦИЯ}"\n'
         'sector="{ОТРАСЛЬ}"\nОГРН={ОГРН} company_tax_id={ИНН_ЮЛ}'),
    )),
    ("employment", (
        ("letter", "Предлагаем оформить сотрудника как «{ДОЛЖНОСТЬ}».\n"
         "Месячная зарплата: {ЗАРПЛАТА}.\nИНН физлица для договора {ИНН_ФЛ}."),
        ("form", "HR review\nPersonal tax ID (ИНН) {ИНН_ФЛ}\n"
         "Job title {ДОЛЖНОСТЬ}\nSalary {ЗАРПЛАТА}"),
        ("prose", "В кадровом листе указана должность {ДОЛЖНОСТЬ}.\n"
         "Зарплата по договору {ЗАРПЛАТА};\n"
         "личный ИНН работника {ИНН_ФЛ}."),
        ("dialogue", "— Кем оформлен сотрудник?\n— {ДОЛЖНОСТЬ}.\n"
         "— Его зарплата и личный ИНН?\n"
         "— {ЗАРПЛАТА}. ИНН физлица {ИНН_ФЛ}."),
        ("memo", "Оклад работника: {ЗАРПЛАТА}.\n"
         "Должность в штатном расписании — {ДОЛЖНОСТЬ}.\n"
         "ИНН физического лица — {ИНН_ФЛ}."),
    )),
    ("telemetry", (
        ("log", 'position={ГЕОЛОКАЦИЯ}\nendpoint={URL}\n'
         'from_ip={IP}; mac={MAC}'),
        ("letter", "Unit status: coordinates {ГЕОЛОКАЦИЯ}.\n"
         "Its MAC is {MAC}; IP address {IP}.\nPortal {URL}."),
        ("prose", "Точка на карте — {ГЕОЛОКАЦИЯ}.\n"
         "Устройство имеет MAC {MAC} и IP {IP}.\n"
         "Доступно по URL {URL}."),
        ("dialogue", "— Какие координаты узла?\n— {ГЕОЛОКАЦИЯ}.\n"
         "— MAC и IP?\n— {MAC}; {IP}.\n"
         "— Адрес страницы?\n— {URL}."),
        ("form", "Telemetrie\n"
         "GPS {ГЕОЛОКАЦИЯ}\nIP {IP}\nMAC {MAC}\nURL {URL}"),
    )),
)


_NEGATIVES = {
    "signature": ("Подпись пока не поставлена. Согласуйте последнюю страницу.\n"
                  "Контакты автора скрыты; внутренний номер копии {n}.",
                  "Sender and contact details are withheld.\n"
                  "Draft revision {n} has no signed names."),
    "registration": ("Дата подачи заявки {day}.04.2037. "
                     "Сведения о рождении не заполнили.\nОрган выдачи отсутствует.",
                     "Form section {n}: birth place and date intentionally blank.\n"
                     "The local registry office is not mentioned."),
    "session": ("Логин и пароль не сохранены. Версия макета {n}.\n"
                "Вход выполняется после подтверждения условий.",
                'credential fields user="" pwd="" token="" cookie=""\n'
                'response status code: {n}'),
    "delivery": ("На коробке указаны только вес {n} граммов и ширина {day} см.\n"
                 "Почтовых реквизитов нет.",
                 "Shipping label removed. Keep package {n} on the floor.\n"
                 "Dimensions refer to the packaging, not its destination."),
    "bank": ("Сумма комиссии {n} руб. Банк не выбран.\n"
             "Номер расчётного поручения в черновике не указан.",
             "Bank name unavailable, BIC and correspondent account omitted.\n"
             "Ledger attachment version {n}."),
    "payee": ("У заявки порядковый номер {n}, сумма заказа {day} евро.\n"
              "Платёжные реквизиты заполним позже.",
              "The client left the transfer fields empty.\n"
              "Quantity {n}, package volume {day}."),
    "payment-card": ("Код из SMS: {n}. Вставьте его на странице подтверждения.\n"
                     "Номер банковской карты не указан.",
                     "Card sample has all fields blank.\n"
                     "Card stock inventory: {n}, sheets: {day}."),
    "garage": ("Автомобиль без документов оставили у стола № {day}.\n"
               "Номер заявочной карточки {n}; реквизиты машины отсутствуют.",
               "Garage inventory: {day} tools, order {n}.\n"
               "Registration and VIN were not recorded."),
    "document-ids": ("Номер внутренней папки {n}; серия посадочного талона {day}.\n"
                     "Паспортных сведений в этом документе нет.",
                     "The passport details have been redacted.\n"
                     "The index of the scanned form is {n}."),
    "organization": ("Название организации в счёте пока не заполнено.\n"
                     "Проверено {n} строк каталога.",
                     "Company identifiers withheld. The form has {day} rows.\n"
                     "Internal reference without tax details: {n}."),
    "employment": ("Смета ремонта {n} рублей на неделю.\n"
                   "Должности и выплаты работникам не указаны.",
                   "A purchase costs GBP {n}; quantity {day}.\n"
                   "No employee records were included."),
    "telemetry": ("Точка на схеме x={n}, y={day}; это пиксели.\n"
                  "Сетевые реквизиты скрыты.",
                  "Pixel position {n}, {day}; local tile offset.\n"
                  "The request URL and hardware address are unavailable."),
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
            annotations.append({"type": kind, "start": offset, "end": offset+len(value)})
            offset += len(value)
    return {"id": identifier, "family": family, "text": "".join(parts),
            "entities": annotations}


def generate():
    for index in range(SIZE):
        values = _values(index)
        for group_number, (group, variants) in enumerate(_GROUPS):
            form, template = variants[(index*3+group_number) % len(variants)]
            yield _document(f"transfer-{group}-{index:02}", f"{group}/{form}",
                            template, values)
    for group_number, (family, templates) in enumerate(_NEGATIVES.items()):
        for index in range(6):
            n = 4013 + group_number*109 + index*17
            text = templates[index % len(templates)].format(n=n, day=1+index)
            yield {"id": f"transfer-{family}-negative-{index:02}",
                   "family": f"{family}/negative", "text": text, "entities": []}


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
        assert width <= 76, (row["id"], width)
        last = 0
        for entity in row["entities"]:
            start, end, kind = entity["start"], entity["end"], entity["type"]
            assert last <= start < end <= len(row["text"])
            assert kind in official
            value = row["text"][start:end]
            assert value.strip() == value and "\n" not in value
            unique_by_class[kind].add(value)
            counts[kind] += 1
            last = end
    assert 280 <= len(rows) <= 360
    assert len(rows) == len({row["text"] for row in rows}) == len({row["id"] for row in rows})
    assert official == set(counts) and len(official) == 51
    assert all(len(values) >= 20 for values in unique_by_class.values())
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
