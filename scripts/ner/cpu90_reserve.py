"""Fresh deterministic reserve for the official 51-class PII task.

All identifiers are synthetic fixtures. Text and annotations are generated
together, and the model is deliberately absent from this module.
"""
import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path
from string import Formatter


ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "experiments/ner/ml_scraber/cpu90-08/reserve-manifest.json"
SIZE = 20

_GIVEN = ("Евдоким", "Валентина", "Эмиль", "Лидия", "Назар", "Марта",
          "Родион", "Аделина", "Леон", "Инга", "Феликс", "Тамара",
          "Иларион", "Рената", "Арсений", "Влада", "Аркадий", "Милена",
          "Савва", "Анисия")
_SURNAME = ("Мохорамский", "Птицепольская", "Льнодольцев", "Ивочасова",
            "Луноключев", "Медноветова", "Волноградов", "Парусникова",
            "Часовражин", "Ярцеволина", "Вьюгодольский", "Тальникова",
            "Мелоберегов", "Зорекольцева", "Полевосков", "Крапивогранова",
            "Кленопрудов", "Снежеветрова", "Песколомов", "Дымокрылова")
_PATRONYMIC = ("Денисович", "Мефодьевна", "Ильич", "Егоровна", "Алексеевич",
               "Тимуровна", "Георгиевич", "Викторовна", "Львович", "Антоновна",
               "Романович", "Платоновна", "Данилович", "Леонидовна",
               "Сергеевич", "Спартаковна", "Николаевич", "Петровна",
               "Матвеевич", "Владимировна")
_TOWNS = ("Кедромост", "Сумеречный Клин", "Переливск", "Ясенечасск",
          "Тростниково", "Плетёный Мыс", "Световязь", "Тумановерж",
          "Лазурные Ступени", "Крутомель", "Ластокрай", "Льдиногорск",
          "Меловая Заводь", "Пероход", "Крапиволужск", "Серебролесье",
          "Лунолесье", "Белоколесск", "Ветровая Плёсса", "Вербоклин")
_COLORS = ("Мятных", "Лазурных", "Золотистых", "Синих", "Медовых",
           "Пепельных", "Белых", "Серебряных", "Травяных", "Лиловых",
           "Малиновых", "Розовых", "Яшмовых", "Чернильных", "Сизых",
           "Рябиновых", "Охристых", "Янтарных", "Глиняных", "Стеклянных")
_SUBJECTS = ("Фонарей", "Лодок", "Гнёзд", "Чаек", "Колёс", "Мельниц",
             "Листьев", "Парусов", "Ворот", "Рам", "Трамваев", "Сосен",
             "Мостов", "Каштaнов", "Билетов", "Ступеней", "Окон",
             "Ключей", "Облаков", "Конвертов")
_COUNTRIES = ("Канада", "Япония", "Чехия", "Греция", "Бразилия", "Киргизия",
              "Португалия", "Норвегия", "Грузия", "Швеция", "Эстония",
              "Австралия", "Армения", "Мексика", "Исландия", "Сербия",
              "Финляндия", "Польша", "Индия", "Дания")
_REGIONS = ("Североладский край", "Край Болотных Ветров", "Туманная область",
            "Кленовская область", "Горный округ", "Береговой край",
            "Речной округ", "Солнечная область", "Серолесский край",
            "Ступенчатый округ", "Певучий округ", "Парусная область",
            "Остров Октябрьский", "Пихтовый округ", "Ткачёвский край",
            "Медный округ", "Лазурная область", "Каменистый край",
            "Мшистый округ", "Снежная область")
_INDUSTRIES = ("сельское хозяйство", "судостроение", "киноиндустрия",
               "водоснабжение", "телекоммуникации", "фармацевтика",
               "лесоводство", "оптовая торговля", "машиностроение",
               "музыкальное производство", "геодезия", "реставрация",
               "разработка игр", "металлургия", "книгоиздание",
               "дорожное строительство", "химическая промышленность",
               "возобновляемая энергетика", "новостные СМИ", "образование")
_JOBS = ("архитектор", "редактор научного журнала", "керамист",
         "оператор фрезерного станка", "инженер по испытаниям",
         "системный аналитик", "сурдопереводчик", "технический писатель",
         "корректор", "микробиолог", "наладчик оборудования", "аудитор",
         "специалист по закупкам", "переплётчик", "электромонтёр",
         "графический дизайнер", "переводчик", "специалист по логистике",
         "линейный продюсер", "архивариус")
_WORDS = ("crocus", "loom", "spruce", "glider", "teasel", "quartz",
          "warp", "hazel", "mortar", "cairn", "shale", "garnet", "rivet",
          "cinder", "taper", "vireo", "stencil", "willow", "sable", "petrel")


def _checksum(number, weights):
    return sum(int(digit) * weight for digit, weight in zip(number, weights)) % 11 % 10


def _inn(number):
    if len(number) == 9:
        return number + str(_checksum(number, (2, 4, 10, 3, 5, 9, 4, 6, 8)))
    number += str(_checksum(number, (7, 2, 4, 10, 3, 5, 9, 4, 6, 8)))
    return number + str(_checksum(number, (3, 7, 2, 4, 10, 3, 5, 9, 4, 6, 8)))


def _account(prefix, tail, bank_code, correspondent=False):
    account = prefix + "0" + f"{tail:011}"
    check_prefix = "0" + bank_code[4:6] if correspondent else bank_code[-3:]
    weights = (7, 1, 3) * 8
    for digit in "0123456789":
        candidate = account[:8] + digit + account[9:]
        if sum(int(n) * w for n, w in zip(check_prefix + candidate, weights)) % 10 == 0:
            return candidate
    raise AssertionError("Account checksum")


def _iban(i):
    payload = f"00000000{7061824 + 17629 * i:010}"
    shifted = payload + "131400"  # DE00
    number = "DE" + f"{98 - int(shifted) % 97:02}" + payload
    if i % 2:
        return " ".join(number[j:j + 4] for j in range(0, len(number), 4))
    return number


def _pan(i):
    # Synthetic test issuer outside the production card-network prefixes.
    number = f"999999{6182973 + 14023 * i:09}"
    total = sum((2 * n - 9 if n >= 5 else 2 * n) if j % 2 == 0 else n
                for j, n in enumerate(map(int, number)))
    number += str(-total % 10)
    separator = (" ", "-", "")[i % 3]
    return separator.join(number[j:j + 4] for j in range(0, 16, 4))


def _values(i):
    word = _WORDS[i]
    code = 19603 + 7307 * i
    short = 411 + 23 * i
    n = 130628 + 3101 * i
    town = _TOWNS[i]
    color, subject = _COLORS[i], _SUBJECTS[(i * 3) % SIZE]
    description = f"{color} {subject}"
    bank_code = f"04990{7131 + 29 * i:04}"
    snils = f"{829640317 - 17318279 * i:09}"
    snils_check = sum(int(d) * w for d, w in zip(snils, range(9, 0, -1))) % 101 % 100
    orgn = f"126990{618524 + 1087 * i:06}"
    country = _COUNTRIES[i]
    born = date(1971 + i * 2, (i * 7) % 12 + 1, (i * 3) % 27 + 1)
    born_str = (born.strftime("%d.%m.%Y"), born.isoformat(),
                born.strftime("%d/%m/%Y"), born.strftime("%Y/%m/%d"))[i % 4]
    case_letters = "АВЕКМНОРСТУХ"
    letter1, letter2 = case_letters[i % 12], case_letters[(i * 5 + 2) % 12]
    token = hashlib.sha256(f"reserve-auth-{i}".encode()).hexdigest()[:26]
    mac = f"02:{i + 71:02X}:{(i * 17 + 63) % 256:02X}:A1:AD:{i+59:02X}"
    if i % 3 == 2:
        mac = mac.lower().replace(":", "-")
    return {
        "ФАМИЛИЯ": _SURNAME[i], "ИМЯ": _GIVEN[i], "ОТЧЕСТВО": _PATRONYMIC[i],
        "ДАТА_РОЖДЕНИЯ": born_str, "МЕСТО_РОЖДЕНИЯ": f"пос. {town}",
        "ЛОГИН": f"{word}_trial{short}", "ПАРОЛЬ": f"{word.title()}!{code}#KS",
        "ТОКЕН": f"testkey_{token}",
        "ГОРОД": f"г. {_TOWNS[(i + 9) % SIZE]}",
        "УЛИЦА": f"{('ул.', 'пер.', 'б-р', 'пр-д')[i % 4]} {description}",
        "ДОМ_КВАРТИРА": f"д. {i * 7 + 4}, кв. {i * 11 + 12}",
        "ИНДЕКС": f"{712 + i * 31:06}", "СТРАНА": country,
        "МЕСТОПОЛОЖЕНИЕ": _REGIONS[i],
        "СЧЕТ": _account("40817810", 924618327 + 86179 * i, bank_code),
        "КАРТА_PAN": _pan(i), "КАРТА_CVV": f"{91 + 31 * i:03}",
        "КАРТА_PIN": f"{3017 + 273 * i:04}",
        "КАРТА_СРОК": f"{i % 12 + 1:02}/{29 + i // 4}",
        "БИК": bank_code, "БАНК": f"АО «Банк {description}»",
        "РАСЧЕТНЫЙ_СЧЕТ": _account("40702810", 317092486 + 3320873 * i, bank_code),
        "КОРР_СЧЕТ": _account("30101810", 80000000 + i * 12931, bank_code, True),
        "IBAN": _iban(i), "SWIFT": f"ZZ{chr(65+i)}KDE0{chr(65+(3*i)%26)}XXX",
        "ЭСП": f"200-{3518650791 + 52763 * i:010}",
        "VIN": f"ZZZTEST2A{i % 9 + 1}R{319478 + 2731 * i:06}",
        "ПТС": (f"{54+i:02} {letter1}{letter2} {n}"
                if i % 3 else f"{120860172914367 + i * 210331:015}"),
        "ГОСНОМЕР": f"{letter1}{short:03}{letter2}К {51 + i}",
        "ОСАГО": f"{letter1}{letter2}С-{7162853971 + 32117 * i}",
        "ВУ_СЕРИЯ": f"{12 + i:02} {letter2}{letter1}",
        "ВУ_НОМЕР": f"{n + 248167:06}",
        "ПАСПОРТ_СЕРИЯ": f"{66 - i:02} {12 + 3*i:02}",
        "ПАСПОРТ_НОМЕР": f"{n+536172:06}",
        "ПАСПОРТ_КЕМ_ВЫДАН": f"Отделом МВД по району {description}",
        "ПАСПОРТ_КОД_ПОДРАЗДЕЛЕНИЯ": f"{650+i:03}-{124+33*i:03}",
        "ОРГАНИЗАЦИЯ": f"ООО «Мастерская {description}»",
        "ОТРАСЛЬ": _INDUSTRIES[i],
        "ИНН_ЮЛ": _inn(f"99{1475318 + 26809 * i:07}"),
        "ИНН_ФЛ": _inn(f"99{48319031 + 596201 * i:08}"),
        "ОГРН": orgn + str(int(orgn) % 11 % 10),
        "СНИЛС": f"{snils[:3]}-{snils[3:6]}-{snils[6:]} {snils_check:02}",
        "ДОЛЖНОСТЬ": _JOBS[i], "ЗАРПЛАТА": f"{79+i*9} 400 руб./мес.",
        "EMAIL": f"{word}.{short}@office.example.invalid",
        "ТЕЛЕФОН": (f"+1 (202) 555-{100+i:04}" if i % 2
                    else f"+44 1632 960{200 + i:03}"),
        "IP": (f"2001:db8:20::{i + 31:x}" if i % 2
               else f"198.51.100.{i * 3 + 19}"),
        "MAC": mac,
        "URL": f"https://{word}.example.invalid/help/{short}",
        "COOKIE": f"trial_sid={token[:14]}",
        "ГЕОЛОКАЦИЯ": f"{-57.813279+i*0.15417:.6f}, {-137.903781+i*1.217:.6f}",
    }


# Every group has several formats and contexts; entity values never enter a
# caption or another entity. Newlines are explicit and leave values intact.
_GROUPS = (
    ("identity", (
        ("prose", "Анкету передали секретарю: {ИМЯ} {ОТЧЕСТВО} {ФАМИЛИЯ}.\n"
         "Родился(лась) {ДАТА_РОЖДЕНИЯ}, место рождения — {МЕСТО_РОЖДЕНИЯ}."),
        ("letter", "Уточните данные для нового билета.\n"
         "Фамилия {ФАМИЛИЯ}, имя {ИМЯ}, отчество {ОТЧЕСТВО}.\n"
         "Родился(лась) {ДАТА_РОЖДЕНИЯ} в {МЕСТО_РОЖДЕНИЯ}."),
        ("dialogue", "— Как записаны ваши имя, отчество и фамилия?\n"
         "— {ИМЯ} {ОТЧЕСТВО} {ФАМИЛИЯ}.\n— Место и дата рождения?\n"
         "— {МЕСТО_РОЖДЕНИЯ}, {ДАТА_РОЖДЕНИЯ}."),
        ("form", "REGISTRATION / PERSONAL DETAILS\n"
         "Last name | {ФАМИЛИЯ}\nFirst name | {ИМЯ}\n"
         "Patronymic | {ОТЧЕСТВО}\nDate of birth | {ДАТА_РОЖДЕНИЯ}\n"
         "Place of birth | {МЕСТО_РОЖДЕНИЯ}"),
        ("notes", "Список уточнений для карточки.\n"
         "ФИО — {ФАМИЛИЯ} {ИМЯ} {ОТЧЕСТВО}.\n"
         "Дата рождения ({ДАТА_РОЖДЕНИЯ}), родной населённый пункт\n"
         "{МЕСТО_РОЖДЕНИЯ}."),
    )),
    ("access", (
        ("mail", "Добрый день! Войдите в песочницу как {ЛОГИН}.\n"
         "Пароль для проверки: {ПАРОЛЬ}.\n"
         "Секретный API-ключ: {ТОКЕН}."),
        ("log", 'auth user="{ЛОГИН}" password="{ПАРОЛЬ}"\n'
         'request Authorization: Bearer {ТОКЕН}'),
        ("dialogue", "— What username should I type?\n— {ЛОГИН}.\n"
         "— And the password?\n— {ПАРОЛЬ}.\n"
         "— Please use access token {ТОКЕН}."),
        ("form", "Training service\nLogin = {ЛОГИН}\n"
         "Password = {ПАРОЛЬ}\nAPI Key = {ТОКЕН}"),
        ("prose", "Для входа потребуется логин {ЛОГИН} и пароль\n"
         "{ПАРОЛЬ}; в запросах токен {ТОКЕН}."),
    )),
    ("address", (
        ("mail", "Конверт подпишите так:\n{ИНДЕКС}, {СТРАНА}, {МЕСТОПОЛОЖЕНИЕ}\n"
         "{ГОРОД}, {УЛИЦА}, {ДОМ_КВАРТИРА}."),
        ("form", "Shipping address\nCountry — {СТРАНА}\nRegion — {МЕСТОПОЛОЖЕНИЕ}\n"
         "Town — {ГОРОД}\nStreet — {УЛИЦА}\n"
         "Building and unit — {ДОМ_КВАРТИРА}\nPostal code — {ИНДЕКС}"),
        ("dialogue", "— Куда отправлять?\n— {СТРАНА}, {МЕСТОПОЛОЖЕНИЕ}, {ГОРОД}.\n"
         "— А улица, номер дома и индекс?\n— {УЛИЦА}; {ДОМ_КВАРТИРА}.\n"
         "Почтовый индекс {ИНДЕКС}."),
        ("prose", "Посылку ждут по адресу: {ГОРОД}, {УЛИЦА},\n"
         "{ДОМ_КВАРТИРА}. Регион — {МЕСТОПОЛОЖЕНИЕ}.\n"
         "Страна назначения {СТРАНА}; укажите индекс {ИНДЕКС}."),
        ("label", "Адрес | {СТРАНА} / {МЕСТОПОЛОЖЕНИЕ}\n"
         "{ГОРОД}\n{УЛИЦА}\n{ДОМ_КВАРТИРА}\nИндекс: {ИНДЕКС}"),
    )),
    ("domestic-transfer", (
        ("form", "Реквизиты\nБанк-получатель: {БАНК}\nБИК: {БИК}\n"
         "Р/с предприятия: {РАСЧЕТНЫЙ_СЧЕТ}\nК/с банка: {КОРР_СЧЕТ}\n"
         "Счёт клиента: {СЧЕТ}"),
        ("letter", "Перевод сделайте через {БАНК}, БИК {БИК}.\n"
         "Расчётный счёт фирмы {РАСЧЕТНЫЙ_СЧЕТ},\n"
         "корреспондентский счёт {КОРР_СЧЕТ};\n"
         "личный счёт получателя {СЧЕТ}."),
        ("dialogue", "— Какой банк и БИК указаны?\n— {БАНК}; БИК {БИК}.\n"
         "— Корр. счёт?\n— {КОРР_СЧЕТ}.\n"
         "— Личный номер счёта и расчётный счёт?\n"
         "— {СЧЕТ} и {РАСЧЕТНЫЙ_СЧЕТ}."),
        ("log", 'payment check bank="{БАНК}" bic="{БИК}"\n'
         'personal_account="{СЧЕТ}"\n'
         'settlement_account="{РАСЧЕТНЫЙ_СЧЕТ}"\n'
         'correspondent_account="{КОРР_СЧЕТ}"'),
        ("prose", "Оператор сверил БИК {БИК} и название банка\n{БАНК}.\n"
         "На возврат указан личный счёт {СЧЕТ},\n"
         "а в договоре расчётный счёт {РАСЧЕТНЫЙ_СЧЕТ}.\n"
         "Корреспондентский счёт остался {КОРР_СЧЕТ}."),
    )),
    ("card", (
        ("form", "Тестовая карта\nPAN: {КАРТА_PAN}\n"
         "Действительна до: {КАРТА_СРОК}\nCVV2: {КАРТА_CVV}\n"
         "PIN карты: {КАРТА_PIN}"),
        ("dialogue", "— Which card number is on the form?\n— {КАРТА_PAN}.\n"
         "— Expiry and CVV?\n— {КАРТА_СРОК}, {КАРТА_CVV}.\n"
         "— The card PIN is {КАРТА_PIN}."),
        ("letter", "Для эмулятора запишите PAN {КАРТА_PAN}\n"
         "и срок действия карты {КАРТА_СРОК}.\n"
         "Код CVC2 {КАРТА_CVV}, PIN карты {КАРТА_PIN}."),
        ("log", 'card PAN="{КАРТА_PAN}" expiry="{КАРТА_СРОК}"\n'
         'cvv="{КАРТА_CVV}" card_pin="{КАРТА_PIN}"'),
        ("prose", "Номер банковской карты {КАРТА_PAN}, действует\n"
         "до {КАРТА_СРОК}. CVV карты {КАРТА_CVV}.\n"
         "В макете пин-код карты записан так: {КАРТА_PIN}."),
    )),
    ("international-transfer", (
        ("mail", "Please check IBAN {IBAN}\n"
         "and bank SWIFT {SWIFT}.\n"
         "Номер электронного средства платежа {ЭСП}."),
        ("form", "Международный перевод\nIBAN  | {IBAN}\n"
         "SWIFT | {SWIFT}\nЭСП   | {ЭСП}"),
        ("dialogue", "— Сверьте IBAN.\n— {IBAN}.\n"
         "— Код SWIFT?\n— {SWIFT}.\n"
         "— Номер ЭСП?\n— {ЭСП}."),
        ("prose", "У банка получателя SWIFT {SWIFT}.\n"
         "Средства поступят на IBAN {IBAN}.\n"
         "В выписке указан номер ЭСП {ЭСП}."),
        ("notes", "Контрольные реквизиты: IBAN «{IBAN}»,\n"
         "SWIFT/BIC «{SWIFT}».\nЭлектронное средство платежа № {ЭСП}."),
    )),
    ("vehicle", (
        ("form", "УЧЁТНАЯ КАРТОЧКА\nVIN: {VIN}\nПТС: {ПТС}\n"
         "Государственный номер: {ГОСНОМЕР}\nОСАГО: {ОСАГО}"),
        ("letter", "Пришлите копию ПТС {ПТС} и полиса ОСАГО {ОСАГО}.\n"
         "Машина с госномером {ГОСНОМЕР} и VIN {VIN}."),
        ("log", 'vehicle vin="{VIN}" registration="{ГОСНОМЕР}"\n'
         'ПТС="{ПТС}" ОСАГО="{ОСАГО}"'),
        ("dialogue", "— Какой номер на кузове (VIN)?\n— {VIN}.\n"
         "— ПТС и госномер?\n— {ПТС}. Номер авто {ГОСНОМЕР}.\n"
         "— Полис ОСАГО?\n— {ОСАГО}."),
        ("prose", "Фургон с госномером {ГОСНОМЕР} прибыл на осмотр.\n"
         "В карточке записан VIN {VIN};\n"
         "ПТС {ПТС}, номер полиса ОСАГО {ОСАГО}."),
    )),
    ("documents", (
        ("form", "Российский паспорт\nСерия {ПАСПОРТ_СЕРИЯ} № {ПАСПОРТ_НОМЕР}\n"
         "Кем выдан: {ПАСПОРТ_КЕМ_ВЫДАН}\n"
         "Код подразделения: {ПАСПОРТ_КОД_ПОДРАЗДЕЛЕНИЯ}\n"
         "ВУ: серия {ВУ_СЕРИЯ}, номер {ВУ_НОМЕР}\n"
         "СНИЛС: {СНИЛС}"),
        ("letter", "Паспорт серии {ПАСПОРТ_СЕРИЯ} № {ПАСПОРТ_НОМЕР} выдан\n"
         "{ПАСПОРТ_КЕМ_ВЫДАН}.\n"
         "Код подразделения {ПАСПОРТ_КОД_ПОДРАЗДЕЛЕНИЯ}.\n"
         "Водительское удостоверение {ВУ_СЕРИЯ} {ВУ_НОМЕР}.\n"
         "Номер СНИЛС {СНИЛС}."),
        ("dialogue", "— Серия и номер паспорта?\n— {ПАСПОРТ_СЕРИЯ}, {ПАСПОРТ_НОМЕР}.\n"
         "— Кем выдан?\n— {ПАСПОРТ_КЕМ_ВЫДАН}.\n"
         "— Код подразделения?\n— {ПАСПОРТ_КОД_ПОДРАЗДЕЛЕНИЯ}.\n"
         "— А серия ВУ и номер ВУ?\n— {ВУ_СЕРИЯ} и {ВУ_НОМЕР}.\n"
         "— Нужен также СНИЛС: {СНИЛС}."),
        ("log", 'passport_series="{ПАСПОРТ_СЕРИЯ}" passport_number="{ПАСПОРТ_НОМЕР}"\n'
         'passport_issuer="{ПАСПОРТ_КЕМ_ВЫДАН}"\n'
         'passport_dept_code="{ПАСПОРТ_КОД_ПОДРАЗДЕЛЕНИЯ}"\n'
         'driver_license_series="{ВУ_СЕРИЯ}" driver_license_number="{ВУ_НОМЕР}"\n'
         'СНИЛС="{СНИЛС}"'),
        ("notes", "Документы заявителя: ВУ серии {ВУ_СЕРИЯ}, номер {ВУ_НОМЕР}.\n"
         "Паспорт: {ПАСПОРТ_СЕРИЯ} № {ПАСПОРТ_НОМЕР}.\n"
         "Выдан {ПАСПОРТ_КЕМ_ВЫДАН};\n"
         "код подразделения {ПАСПОРТ_КОД_ПОДРАЗДЕЛЕНИЯ}.\n"
         "СНИЛС — {СНИЛС}."),
    )),
    ("company", (
        ("form", "КАРТОЧКА ПОСТАВЩИКА\nКомпания: {ОРГАНИЗАЦИЯ}\n"
         "Отрасль: {ОТРАСЛЬ}\nИНН юрлица: {ИНН_ЮЛ}\nОГРН: {ОГРН}\n"
         "ИНН физлица (представителя): {ИНН_ФЛ}"),
        ("prose", "Контрагентом выступила {ОРГАНИЗАЦИЯ}.\n"
         "Профиль деятельности — {ОТРАСЛЬ}.\n"
         "ИНН компании {ИНН_ЮЛ}, ОГРН {ОГРН}.\n"
         "ИНН физлица, подписавшего акт, {ИНН_ФЛ}."),
        ("letter", "Договор подписываем с {ОРГАНИЗАЦИЯ}\n"
         "(ИНН юрлица {ИНН_ЮЛ}, ОГРН {ОГРН}).\n"
         "Отрасль — {ОТРАСЛЬ}.\nИНН представителя (физлица) {ИНН_ФЛ}."),
        ("dialogue", "— Как называется фирма?\n— {ОРГАНИЗАЦИЯ}.\n"
         "— В какой отрасли работает?\n— {ОТРАСЛЬ}.\n"
         "— ОГРН {ОГРН}, ИНН организации {ИНН_ЮЛ}?\n"
         "— Да, а личный ИНН представителя {ИНН_ФЛ}."),
        ("notes", "К договору приложить: {ОРГАНИЗАЦИЯ},\n"
         "отрасль «{ОТРАСЛЬ}».\n"
         "ОГРН {ОГРН}; ИНН юрлица {ИНН_ЮЛ};\n"
         "ИНН физического лица {ИНН_ФЛ}."),
    )),
    ("job-contact", (
        ("mail", "Предлагаем должность: {ДОЛЖНОСТЬ}.\n"
         "Зарплата — {ЗАРПЛАТА}.\n"
         "Пишите {EMAIL}; звоните {ТЕЛЕФОН}."),
        ("form", "Employee record / карточка сотрудника\nPosition: {ДОЛЖНОСТЬ}\n"
         "Salary: {ЗАРПЛАТА}\nEmail: {EMAIL}\n"
         "Phone: {ТЕЛЕФОН}"),
        ("prose", "В штате её должность обозначена как «{ДОЛЖНОСТЬ}».\n"
         "Заработная плата составляет {ЗАРПЛАТА}.\n"
         "Контакты — {ТЕЛЕФОН},\nпочта {EMAIL}."),
        ("dialogue", "— Which position and salary did they offer?\n"
         "— {ДОЛЖНОСТЬ}; {ЗАРПЛАТА}.\n"
         "— How do I reach them?\n— {EMAIL}\n"
         "or {ТЕЛЕФОН}."),
        ("notes", "Контакты для ответа — {EMAIL},\n"
         "{ТЕЛЕФОН}. Должность {ДОЛЖНОСТЬ}.\nЗарплата {ЗАРПЛАТА}."),
    )),
    ("network", (
        ("log", 'src_ip="{IP}" mac="{MAC}"\n'
         'url="{URL}"\nCookie="{COOKIE}"\ncoordinates="{ГЕОЛОКАЦИЯ}"'),
        ("form", "NETWORK PROFILE\nIP | {IP}\nMAC | {MAC}\n"
         "URL | {URL}\nSession cookie | {COOKIE}\n"
         "GPS coordinates | {ГЕОЛОКАЦИЯ}"),
        ("mail", "Устройство вышло на связь с адреса IP {IP}.\n"
         "MAC сетевой карты {MAC}.\n"
         "Статус по ссылке {URL}.\nCookie: {COOKIE}.\n"
         "Местоположение устройства {ГЕОЛОКАЦИЯ}."),
        ("prose", "Полевой терминал запустили в точке {ГЕОЛОКАЦИЯ}.\n"
         "Его IP {IP}, сетевой MAC {MAC}.\n"
         "Перейдите по ссылке {URL}\nс cookie {COOKIE}."),
        ("dialogue", "— На каком IP-адресе работает устройство?\n— {IP}.\n"
         "— MAC?\n— {MAC}.\n— URL и cookie?\n— {URL}\n"
         "и {COOKIE}.\n— GPS?\n— {ГЕОЛОКАЦИЯ}."),
    )),
)


_NEGATIVES = (
    "Проверка предметов на складе: коробок {a}, деталей {b}.\n"
    "Дальше пересчитаем только крепёж.",
    'Client template username="" password="" cookie=""\n'
    'HTTP retries: {a}; internal timeout: {b} ms.',
    "— Пришло сообщение с кодом подтверждения {a}.\n"
    "— Его не записываем в нашу памятку.",
    "Папка № {b} хранит отчёты по технике безопасности.\n"
    "Паспорта изделий пока нет, номер в журнале не заполнен.",
    "Print at {b} dots per inch, tile width {a}.\n"
    "This note describes raster output and pixel positions only.",
    "Не указывайте ни номер телефона, ни адрес.\n"
    "Оставьте эти колонки пустыми. Всего строк: {a}.",
    "Масса партии {a} кг. Цена за весь заказ {b} рублей.\n"
    "Заказ оплачивается после проверки.",
    "Draft table.\nPassport number — unavailable.\n"
    "Driver licence: pending. Section number: {a}.",
    "План совещаний на {a} день эксперимента.\n"
    "Будет {b} вопросов, сведения о сотрудниках не собираем.",
    "The access log recorded error {a} at line {b}.\n"
    "No network address or credentials were retained.",
    "Шкаф закрыли ключом № {a}. В соседнем ящике {b} пружин.\n"
    "Открывать только на испытательном стенде.",
    "— Запросите индекс журнала.\n— Индекс для сортировки запасов {a}.\n"
    "Он нужен для внутреннего фильтра, никаких адресов.",
)


def _document(identifier, family, template, values):
    parts, annotations = [], []
    offset = 0
    for literal, kind, _, _ in Formatter().parse(template):
        parts.append(literal)
        offset += len(literal)
        if kind is not None:
            value = values[kind]
            parts.append(value)
            annotations.append({"start": offset, "end": offset + len(value), "type": kind})
            offset += len(value)
    return {"id": identifier, "family": family, "text": "".join(parts),
            "entities": annotations}


def generate():
    for index in range(SIZE):
        values = _values(index)
        for group_number, (group, variants) in enumerate(_GROUPS):
            form, template = variants[(index + group_number * 2) % len(variants)]
            yield _document(f"reserve-{group}-{index:02}", f"{group}/{form}", template, values)
    for index in range(60):
        template = _NEGATIVES[index % len(_NEGATIVES)]
        text = template.format(a=1341 + index * 29, b=27109 + index * 137)
        yield {"id": f"reserve-negative-{index:02}", "family": "negative",
               "text": text, "entities": []}


def selfcheck():
    official = set(re.findall(r"^\|.*?\(`([^`]+)`\)",
                              (ROOT / "extracted/docs/classes.md").read_text(), re.M))
    rows = list(generate())
    unique_by_class, counts = defaultdict(set), Counter()
    families = Counter()
    max_line = 0
    unique_docs = set()
    for row in rows:
        families[row["family"]] += 1
        assert row["text"] not in unique_docs
        unique_docs.add(row["text"])
        width = max(map(len, row["text"].splitlines()))
        max_line = max(max_line, width)
        assert width <= 76, (row["id"], width)
        last = 0
        for entity in row["entities"]:
            a, b = entity["start"], entity["end"]
            kind = entity["type"]
            assert last <= a < b <= len(row["text"])
            assert kind in official
            value = row["text"][a:b]
            assert value.strip() == value and "\n" not in value
            unique_by_class[kind].add(value)
            counts[kind] += 1
            last = b
    assert len(rows) == len({row["id"] for row in rows})
    assert official == set(counts) and len(official) == 51
    assert all(len(values) >= 20 for values in unique_by_class.values())
    negatives = sum(not row["entities"] for row in rows)
    assert negatives / len(rows) >= 0.2
    data = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows)
    return {
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "generated_jsonl_sha256": hashlib.sha256(data.encode()).hexdigest(),
        "documents": len(rows), "negative_documents": negatives,
        "negative_fraction": negatives / len(rows), "max_line_codepoints": max_line,
        "entities": sum(counts.values()), "official_classes": len(official),
        "class_counts": dict(sorted(counts.items())),
        "unique_values_by_class": {k: len(v) for k, v in sorted(unique_by_class.items())},
        "families": dict(sorted(families.items())), "detector_run": False,
        "annotation": "single programmatically constructed annotation from official classes",
    }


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
