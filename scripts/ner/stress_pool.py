"""Value pools for the generalization stress test.

Each generator returns a fresh value of one class, usually in a randomly chosen
format variant, so that the rules are tested on values they were not tuned on.
Name pools deliberately hold names outside the built-in first-name list.
"""
import random
import string

from pii_checks import IBAN_LENGTHS, _inn_digit
from pii_names import FIRST_NAMES

LATIN = string.ascii_lowercase
CYR = "абвгдеёжзийклмнопрстуфхцчшщъыьэюя"


# ---------------------------------------------------------------- identifiers
def inn(rng, length):
    if length == 10:
        base = "".join(rng.choice(string.digits) for _ in range(9))
        return base + str(_inn_digit(base, (2, 4, 10, 3, 5, 9, 4, 6, 8)))
    base = "".join(rng.choice(string.digits) for _ in range(10))
    first = _inn_digit(base, (7, 2, 4, 10, 3, 5, 9, 4, 6, 8))
    second = _inn_digit(base + str(first), (3, 7, 2, 4, 10, 3, 5, 9, 4, 6, 8))
    return base + str(first) + str(second)


def ogrn(rng):
    base = rng.choice("125") + "".join(rng.choice(string.digits) for _ in range(11))
    return base + str(int(base) % 11 % 10)


def snils(rng):
    base = [rng.randrange(10) for _ in range(9)]
    total = sum(digit * (9 - index) for index, digit in enumerate(base))
    if total > 101:
        total %= 101
    control = total % 101
    if control in (100, 101):
        control = 0
    number = "".join(map(str, base)) + f"{control:02d}"
    return rng.choice([f"{number[:3]}-{number[3:6]}-{number[6:9]} {number[9:]}",
                       f"{number[:3]}-{number[3:6]}-{number[6:9]}-{number[9:]}",
                       f"{number[:3]} {number[3:6]} {number[6:9]} {number[9:]}", number])


def luhn_number(rng, prefix, length):
    body = prefix + "".join(rng.choice(string.digits) for _ in range(length - len(prefix) - 1))
    total = 0
    for index, char in enumerate(reversed(body)):
        digit = int(char) * (2 if index % 2 == 0 else 1)
        total += digit - 9 if digit > 9 else digit
    return body + str((10 - total % 10) % 10)


def card(rng):
    prefix = rng.choice(["2200", "2201", "2202", "2203", "2204", "4", "51", "52", "53", "54", "55",
                         "2221", "2720", "62"])
    length = rng.choice([16, 16, 16, 15, 19, 13]) if prefix[0] in "426" else 16
    number = luhn_number(rng, prefix, length)
    style = rng.randrange(4)
    if style == 0:
        return number
    if style == 1:
        return " ".join(number[i:i + 4] for i in range(0, len(number), 4))
    if style == 2:
        return "-".join(number[i:i + 4] for i in range(0, len(number), 4))
    return " ".join(number[i:i + 6] for i in range(0, len(number), 6))


def iban(rng):
    country = rng.choice(sorted(IBAN_LENGTHS))
    length = IBAN_LENGTHS[country]
    body = "".join(rng.choice(string.digits + string.ascii_uppercase) for _ in range(length - 4))
    numeric = "".join(str(ord(char) - 55) if char.isalpha() else char for char in body + country + "00")
    check = 98 - int(numeric) % 97
    value = country + f"{check:02d}" + body
    return " ".join(value[i:i + 4] for i in range(0, len(value), 4)) if rng.random() < 0.4 else value


def account(rng, prefix):
    number = prefix + "".join(rng.choice(string.digits) for _ in range(20 - len(prefix)))
    style = rng.randrange(3)
    if style == 0:
        return number
    groups = (number[:5], number[5:8], number[8:9], number[9:13], number[13:])
    return rng.choice([" ", "."]).join(groups)


def bik(rng):
    return "04" + "".join(rng.choice(string.digits) for _ in range(7))


def swift(rng):
    letters = string.ascii_uppercase
    return ("".join(rng.choice(letters) for _ in range(4)) + rng.choice(sorted(IBAN_LENGTHS))
            + "".join(rng.choice(letters + string.digits) for _ in range(rng.choice([2, 5]))))


def esp(rng):
    return f"{rng.randrange(100, 1000)}-{rng.randrange(10 ** 10):010d}"


# ---------------------------------------------------------------- contacts
def phone(rng):
    code = rng.choice(["900", "901", "916", "925", "926", "950", "960", "981", "988", "999", "915", "903"])
    body = f"{rng.randrange(100, 1000)}{rng.randrange(10000):04d}"
    p1, p2, p3 = code, body[:3], body[3:]
    variants = [
        f"+7 ({p1}) {p2}-{p3[:2]}-{p3[2:]}", f"8 ({p1}) {p2}-{p3[:2]}-{p3[2:]}",
        f"+7{p1}{p2}{p3}", f"8{p1}{p2}{p3}", f"8 {p1} {p2} {p3[:2]} {p3[2:]}",
        f"8-{p1}-{p2}-{p3[:2]}-{p3[2:]}", f"+7 {p1} {p2}-{p3[:2]}-{p3[2:]}",
        f"8 ({p1}) {p2} {p3[:2]} {p3[2:]}", f"+7({p1}){p2}{p3}",
        f"+375 (29) {p2}-{p3[:2]}-{p3[2:]}", f"+996 ({p1[:3]}) {p2[:2]}-{p3[:2]}-{p3[2:]}",
    ]
    return rng.choice(variants)


def email(rng):
    local = "".join(rng.choice(LATIN + string.digits + "._-") for _ in range(rng.randrange(4, 12))).strip("._-")
    domain = rng.choice(["mail.ru", "yandex.ru", "gmail.com", "bk.ru", "inbox.lv", "corp.example.org",
                         "fake.avtoprom.su", "company-name.ru", "x-pkb.ru", "mail.kz", "test.local"])
    return f"{local}@{domain}"


def url(rng):
    host = rng.choice(["example-shop.ru", "docs-public.gdcloud.org", "greendata.store", "lk.example.com",
                       "billing.company.ru", "api.service.dev", "xn--80ak6aa92e.com", "site.org"])
    path = rng.choice(["", "/", "/docs/import.html", "/api/v1/objects/44418", "/platform/ru/index.html",
                       "/a/b/c/d", "/files/report.pdf"])
    tail = rng.choice(["", "?id=92398", "#format?utm_source=chat&utm_medium=support", "?utm_source=mail",
                       "?token=abc123&x=1"])
    scheme = rng.choice(["https://", "http://", "", ""])
    port = rng.choice(["", "", "", ":8443", ":8080"])
    return f"{scheme}{host}{port}{path}{tail}"


def ipv4(rng):
    return ".".join(str(rng.choice([rng.randrange(1, 224), rng.randrange(1, 256), 10, 192, 172])) for _ in range(4))


def ipv6(rng):
    groups = [f"{rng.randrange(65536):x}" for _ in range(8)]
    return rng.choice([":".join(groups), ":".join(groups[:4]) + "::" + groups[4], ":".join(g.zfill(4) for g in groups)])


def mac(rng):
    parts = [f"{rng.randrange(256):02x}" for _ in range(6)]
    sep = rng.choice([":", "-"])
    value = sep.join(parts)
    return value.upper() if rng.random() < 0.5 else value


def token(rng):
    alnum = string.ascii_letters + string.digits
    return rng.choice([
        lambda: "glpat-" + "".join(rng.choice(alnum + "_-") for _ in range(20)),
        lambda: "xoxb-" + "-".join("".join(rng.choice(string.digits) for _ in range(n)) for n in (12, 12, 24)),
        lambda: rng.choice(["sk_live_", "sk_test_", "rk_prod_"]) + "".join(rng.choice(alnum) for _ in range(32)),
        lambda: rng.choice(["ghp_", "gho_", "ghs_"]) + "".join(rng.choice(alnum) for _ in range(36)),
        lambda: rng.choice(["AKIA", "ASIA"]) + "".join(rng.choice(string.ascii_uppercase + string.digits) for _ in range(16)),
        lambda: "ya29." + "".join(rng.choice(alnum + "_-") for _ in range(40)),
        lambda: "AIza" + "".join(rng.choice(alnum + "_-") for _ in range(35)),
        lambda: "eyJ" + "".join(rng.choice(alnum + "_-") for _ in range(30)) + "." +
                "".join(rng.choice(alnum + "_-") for _ in range(40)) + "." +
                "".join(rng.choice(alnum + "_-") for _ in range(43)),
    ])()


def cookie_value(rng, original):
    if original.isdigit():
        return str(rng.randrange(10 ** 6, 10 ** 9))
    return "".join(rng.choice(string.ascii_letters + string.digits) for _ in range(rng.randrange(26, 42)))


def login(rng):
    surname = "".join(rng.choice(LATIN) for _ in range(rng.randrange(5, 10)))
    return rng.choice([surname, f"{surname}{rng.randrange(10, 100)}", f"{surname[0]}.{''.join(rng.choice(LATIN) for _ in range(6))}",
                       f"{surname}.{''.join(rng.choice(LATIN) for _ in range(4))}", f"{surname}_{rng.randrange(1000, 9999)}",
                       f"u{rng.randrange(10000, 99999)}", f"{surname}-{''.join(rng.choice(LATIN) for _ in range(5))}"])


def password(rng):
    return rng.choice([
        "".join(rng.choice(string.ascii_letters + string.digits) for _ in range(rng.randrange(8, 14))),
        "".join(rng.choice(string.printable[:94]) for _ in range(rng.randrange(8, 16))),
        f"{rng.choice(['sunny', 'baikal', 'zima', 'lemon', 'kot', 'more'])}.{rng.choice(['zima', 'leto', 'vesna', 'osень', 'dom'])}{rng.randrange(10, 100)}",
        f"{rng.randrange(10, 100)}-{rng.randrange(100, 1000)}-{rng.randrange(100, 1000)}",
        f"{''.join(rng.choice(CYR) for _ in range(5))}-{rng.randrange(1990, 2025)}",
        "P@ssw0rd!", "qwerty12345",
    ])


# ---------------------------------------------------------------- documents
def date(rng):
    year, month, day = rng.randrange(1940, 2008), rng.randrange(1, 13), rng.randrange(1, 29)
    return rng.choice([f"{year}-{month:02d}-{day:02d}", f"{day:02d}.{month:02d}.{year}", f"{day:02d}/{month:02d}/{year}",
                       f"{day}.{month}.{year}"])


def expiry(rng):
    month, year = rng.randrange(1, 13), rng.randrange(26, 35)
    return rng.choice([f"{month:02d}/{year}", f"{month:02d}.{year}", f"{month:02d}/{2000 + year}", f"{month:02d}.{2000 + year}"])


def digits(rng, count):
    return "".join(rng.choice(string.digits) for _ in range(count))


def vin(rng):
    alphabet = "ABCDEFGHJKLMNPRSTUVWXYZ0123456789"
    value = "".join(rng.choice(alphabet) for _ in range(17))
    return value.lower() if rng.random() < 0.3 else value


def plate(rng):
    letters = "АВЕКМНОРСТУХ"
    region = rng.choice(["01", "02", "10", "15", "16", "21", "39", "50", "61", "66", "77", "78", "97", "102", "116", "123", "198", "777"])
    value = f"{rng.choice(letters)}{digits(rng, 3)}{rng.choice(letters)}{rng.choice(letters)}{region}"
    return value if rng.random() < 0.6 else f"{value[:6]}-{value[6:]}"


def pts(rng, original):
    if original.isdigit():
        return digits(rng, 15)
    return f"{digits(rng, 2)} {rng.choice('АВЕКМНОРСТУХ')}{rng.choice('АВЕКМНОРСТУХ')} {digits(rng, 6)}"


def osago(rng):
    series = "".join(rng.choice("АВЕКМНОРСТУХ") for _ in range(3))
    return rng.choice([f"{series} № {digits(rng, 10)}", f"{series} {digits(rng, 10)}", f"{series}-{digits(rng, 10)}"])


def geo(rng):
    lat, lon = rng.uniform(40, 65), rng.uniform(20, 140)
    style = rng.randrange(3)
    if style == 0:
        return f"{lat:.6f}, {lon:.6f}"
    if style == 1:
        return f"N{lat:.5f} E{lon:.5f}"
    return (f"{int(lat)}°{int(lat % 1 * 60):02d}′{lat % 1 * 3600 % 60:04.1f}″N "
            f"{int(lon)}°{int(lon % 1 * 60):02d}′{lon % 1 * 3600 % 60:04.1f}″E")


def salary(rng):
    amount = rng.randrange(30, 900) * 1000
    return rng.choice([f"{amount // 1000} {amount % 1000:03d} рублей в месяц", f"{amount // 1000} {amount % 1000:03d},00 руб.",
                       f"{amount // 1000} {amount % 1000:03d} руб./мес.", f"{amount} руб", f"{amount} ₽ в мес.",
                       f"{amount // 1000} {amount % 1000:03d} ₽", f"{rng.randrange(1500, 9000)} $", f"{rng.randrange(2, 9)},5 млн руб."])


# ---------------------------------------------------------------- names
MALE_FIRST = """
Акакий Кузьма Фома Митрофан Поликарп Амфилохий Вонифатий Евлампий Никодим Самуил Феодосий Христофор
Эммануил Иероним Капитон Лаврентий Макарий Нафанаил Онуфрий Пафнутий Симеон Трифон Фаддей Филарет
Филимон Авдей Агафон Аполлос Арефий Архип Афиноген Бонифатий Вавила Варлаам Венедикт Галактион Гедеон
Гордей Дементий Евстратий Елизар Ермолай Захарий Зиновий Иларион Ипатий Исаакий Каллиник Ксенофонт
Леонтий Мельхиседек Мокий Нефёд Никон Остромир Пимен Протасий Разумник Ратмир Савва Севастьян
Сильвестр Спиридон Стефан Тимофей Флорентий Харалампий Ювеналий Януарий Абросим Аникита Варфоломей
Евтихий Иоаким Касьян Лавр Мамонт Наркисс Парамон Прокопий Серапион Тихон Феоктист Ферапонт
""".split()
FEMALE_FIRST = """
Агафья Агриппина Акилина Артемида Евпраксия Зиновия Илария Иоанна Мавра Макрина Манефа Матрона Минодора
Неонила Николь Олимпиада Параскева Пелагия Платонида Соломонида Татиана Устинья Феврония Феодора
Феодосия Хиония Агапия Агния Анисья Антонина Валентина Вера Дария Доминика Евсевия Екатерина Елена
Ирина Каллиста Кирилла Лавра Леонилла Мариамна Мелетина Надежда Нина Октябрина Павла Римма Серафима
Таисия Феофания Юстина Яна
""".split()
SURNAMES_OV = """
Шелехов Тихомиров Безруков Расторгуев Чернышёв Белобородов Карасёв Журавлёв Медоваров Снегирёв Ломовцев
Третьяков Копейкин Плешаков Шапошников Добронравов Златоустов Колесников Долгополов Скоробогатов
Тонконогов Четвериков Шестипалов Восьмибратов Нефёдов Рябов Седов Котов Мостовой Полозов
""".split()
SURNAMES_IN = "Кузьмин Пушкин Голицын Разин Свечин Калинин Махалов Пряхин Шубин Зубихин Трубицын Строганов Куделин".split()
SURNAMES_ADJ = """
Рождественский Оболенский Трубецкой Волконский Белосельский Озерский Залесский Подольский Ромодановский
Хованский Козловский Бельский Городецкий Зарецкий Островский Крымский Тамбовский Вятский Пермский Уральский
Сибирский Кологривов Вяземский Трубецкой
""".split()
SURNAMES_OTHER = """
Ткач Бондаренко Ковальчук Синельников Абдуллаев Гогиберидзе Шевчук Кравчук Мельник Коваль Стельмах Гончар
Ткаченко Шевченко Коваленко Савченко Марченко Кушнир Мазур Пастух Гайдай Рыбак Козак Бойко Лысенко Шаповал
Глазун Бондарь Ковальский Мамедов Оглы Кызы Джафаров Шахбазян Арутюнян Мкртычян
""".split()

CASES = ("nom", "gen", "dat", "acc", "ins", "prep")
RARE_MALE = [name for name in MALE_FIRST if name.lower() not in FIRST_NAMES] or MALE_FIRST
RARE_FEMALE = [name for name in FEMALE_FIRST if name.lower() not in FIRST_NAMES] or FEMALE_FIRST
_M_END = ("а", "у", "а", "ом", "е")
_F_END = ("ой", "ой", "у", "ой", "ой")


def _male(word, case):
    if case == 0:
        return word
    if word.endswith(("ов", "ев", "ёв", "ин", "ын")):
        return word + _M_END[case - 1]
    for ending in ("ский", "цкий", "ской", "цкой"):
        if word.endswith(ending):
            return word[:-2] + ("ого", "ому", "ого", "им", "ом")[case - 1]
    if word.endswith(("ий", "ой")):
        return word[:-2] + ("ого", "ому", "ого", "им", "ом")[case - 1]
    if word.endswith("й"):
        return word[:-1] + ("я", "ю", "я", "ем", "е")[case - 1]
    if word.endswith("ь"):
        return word[:-1] + ("я", "ю", "я", "ем", "е")[case - 1]
    if word.endswith("а"):
        stem = word[:-1]
        return stem + (("ы" if stem[-1] not in "жшчщгкх" else "и"), "е", "у", "ой", "е")[case - 1]
    if word.endswith("я"):
        stem = word[:-1]
        return stem + (("и", "и", "ю", "ей", "и") if stem[-1] == "и" else ("и", "е", "ю", "ей", "е"))[case - 1]
    if word.endswith(("о", "и", "у", "ю", "е", "э")):
        return word
    return word + _M_END[case - 1]


def _female(word, case):
    if case == 0:
        return word
    if word.endswith(("ова", "ева", "ёва", "ина", "ына")):
        return word[:-1] + _F_END[case - 1]
    for ending in ("ская", "цкая"):
        if word.endswith(ending):
            return word[:-2] + _F_END[case - 1]
    if word.endswith("я"):
        return word[:-1] + (("и", "и", "ю", "ей", "и") if word[-2] == "и" else ("и", "е", "ю", "ей", "е"))[case - 1]
    if word.endswith("а"):
        return word[:-1] + _F_END[case - 1]
    return word


def _first(word, case):
    """Noun declension for masculine first names; -ий names decline like nouns, not adjectives."""
    if case == 0:
        return word
    if word.endswith("ий"):
        return word[:-1] + ("я", "ю", "я", "ем", "и")[case - 1]
    if word.endswith(("й", "ь")):
        return word[:-1] + ("я", "ю", "я", "ем", "е")[case - 1]
    if word.endswith("а"):
        stem = word[:-1]
        return stem + (("ы" if stem[-1] not in "жшчщгкх" else "и"), "е", "у", "ой", "е")[case - 1]
    if word.endswith("я"):
        stem = word[:-1]
        return stem + (("и", "и", "ю", "ей", "и") if stem[-1] == "и" else ("и", "е", "ю", "ей", "е"))[case - 1]
    return word + _M_END[case - 1]


def _patronymic(father, female, case):
    if father.endswith("ий"):
        stem, suffix = father[:-2] + "ь", "евич"
    elif father.endswith(("й", "ь")):
        stem, suffix = father[:-1], "евич"
    elif father.endswith(("а", "я")):
        stem, suffix = father[:-1] + "и", "ч"
    else:
        stem, suffix = father, "ович"
    male, fem = stem + suffix, stem + (suffix[:-2] + "на" if suffix != "ч" else "чна")
    if female:
        return fem if case == 0 else fem[:-1] + ("ы", "е", "у", "ой", "е")[case - 1]
    return male if case == 0 else male + ("а", "у", "а", "ем", "е")[case - 1]


def name_triple(rng, pool="rare"):
    """(surname, first, patronymic) in one random case, plus the female flag."""
    female = rng.random() < 0.5
    case = rng.randrange(6)
    if pool == "rare":
        first = rng.choice(RARE_FEMALE if female else RARE_MALE)
        surname = rng.choice(SURNAMES_OV + SURNAMES_IN + SURNAMES_ADJ + SURNAMES_OTHER)
    else:
        first = rng.choice(("Анна", "Мария", "Ольга", "Елена") if female else ("Иван", "Пётр", "Сергей", "Андрей"))
        surname = rng.choice(("Смирнов", "Кузнецов", "Попов", "Соколов", "Морозов", "Волков"))
    if female:
        if surname.endswith(("ов", "ев", "ёв", "ин", "ын")):
            surname += "а"
        elif surname.endswith(("ский", "цкий")):
            surname = surname[:-2] + "ская"
        return _female(surname, case), _female(first, case), _patronymic(first, female, case), True
    return _male(surname, case), _first(first, case), _patronymic(first, female, case), False


# ---------------------------------------------------------------- text values
CITY_POOL = "Кызыл Сызрань Борисоглебск Заречный Зеленогорск Миасс Невинномысск Новотроицк Орск Салават Северск Стерлитамак Тобольск Ухта Ханты-Мансийск Шадринск Щёлково Электросталь Юрга Абакан Ачинск Бийск Елец Железногорск Златоуст Каменск-Уральский Клин Колпино Лесной Лиски Лысьва Междуреченск Новомосковск Норильск Одинцово Прокопьевск Раменское Рубцовск Сарапул Соликамск Сосновый Бор Туймазы Усолье-Сибирское Чайковский Шуя".split()
STREET_POOL = [
    "улица Профсоюзная", "ул. Зелёная", "ул. Космонавтов", "пр-т Ленина", "пр. Мира", "пер. Садовый",
    "б-р Победы", "ш. Энтузиастов", "наб. реки Фонтанки", "пл. Революции", "мкр. Северный", "ул. Академика Королёва",
    "улица 1905 года", "ул. 8 Марта", "улица им. Гагарина", "ул. 50 лет Октября", "пр-т 60-летия Октября",
    "ул. Строителей", "ул. Молодёжная", "ул. Центральная", "ул. Советская", "ул. Школьная", "ул. Садовая",
    "ул. Лесная", "ул. Набережная", "пер. Тихий", "бульвар Мира", "шоссе Космонавтов", "ул. Дружбы",
]
HOUSE_POOL = [
    "д. 170, кв. 395", "д. 32, оф. 310", "д. 31, кв 336", "дом 12", "д. 5/2", "д. 14А", "вл. 7",
    "д. 1, стр. 2, кв. 45", "д. 3, подъезд 2, кв. 15", "д. 9, корп. 1, кв. 8", "д. 27, кв. 104",
    "д. 6, пом. 3", "д. 18, этаж 4, кв. 21", "д. 40", "д. 2Б, кв. 7",
]
REGION_POOL = [
    "Пермский край", "Московская область", "Краснодарский край", "Республика Татарстан", "Свердловская область",
    "Ханты-Мансийский автономный округ", "Ямало-Ненецкий автономный округ", "Новосибирская область",
    "Красноярский край", "Ростовская область", "Республика Башкортостан", "Алтайский край", "Самарская область",
    "Челябинская область", "Ленинградская область", "Калужская область", "Воронежская область",
]
COUNTRY_POOL = ["Россия", "РФ", "Беларусь", "Казахстан", "Кыргызстан", "Узбекистан", "Армения", "Грузия", "Германия", "Турция", "Китай", "США"]
BIRTHPLACE_POOL = [
    "г. Курск, Россия", "Тверь", "г. ГОРЬКИЙ", "с. Ивановка, Ивановский р-н, Ивановская обл.", "г. Омск",
    "дер. Петрово", "пос. Лесной", "г. Сызрань", "станица Тбилисская", "г. Екатеринбург, Россия",
]
ORG_POOL = [
    "ЗАО «АвтоПром»", "НКО «ЭнергоСнаб-Юг»", "АНО «Lotos Group»", "ООО «Ромашка»", "ПАО «Газпром нефть»",
    "ООО «ТехноСтройИнвест»", "АО «Росинжиниринг»", "ООО «Строй-Комплекс»", "ИП Иванов Иван Иванович",
    'ООО «Торговый Дом "Каскад"»', 'АО «Научно-производственное объединение "Стрела"»', 'ООО "Вектор"',
    "ГБУЗ «Городская поликлиника № 12»", "ФГУП «Почта России»", "ООО «Айти-Решения»",
]
BANK_POOL = [
    "АО «Урал Финанс Банк»", "ПАО Банк «Северный»", "Банк «Нева» (ПАО)", "ПАО «Сбербанк»", "АО «ТБанк»",
    "КБ «Ренессанс Кредит» (ООО)", "АО «Альфа-Банк»", "ПАО «ВТБ»", "АО «Райффайзен Банк»", "НКО «ЮMoney»",
]
JOB_POOL = [
    "оператор call-центра", "Генеральный директор", "менеджер по продажам", "главный бухгалтер",
    "ведущий инженер-программист", "CEO", "тимлид", "руководитель отдела маркетинга", "врач-терапевт",
    "старший кассир", "директор по логистике", "системный администратор", "водитель-экспедитор",
    "специалист по охране труда", "младший воспитатель", "заместитель главного инженера", "юрисконсульт",
    "начальник смены", "продавец-кассир", "hr-менеджер", "QA-инженер", "product manager",
]
INDUSTRY_POOL = ["металлургия", "сельское хозяйство", "банковская сфера", "IT", "розничная торговля", "строительство",
                 "логистика и перевозки", "фармацевтика", "энергетика", "пищевая промышленность", "образование"]
ISSUER_POOL = [
    "УМВД РОССИИ ПО Г. НОВОСИБИРСКУ", "Отделением УФМС России по Краснодарскому краю в Советскому районе",
    "ГУ МВД России по г. Москве", "ОВД Пресненского района города Москвы", "Отделом УФМС России по г. Санкт-Петербургу",
    "МВД по Республике Татарстан", "УМВД России по Омской области",
]


# ---------------------------------------------------------------- unseen labels
# label in the public example -> labels that the rules were not written against
SYNONYMS = {
    "email": ["Электронная почта", "E-mail", "Почтовый ящик", "email_address", "mail", "Адрес электронной почты"],
    "почта для документов": ["Куда отправить", "Почта получателя"],
    "кому": ["Получатель", "Адресат"],
    "iban": ["Номер IBAN", "IBAN счёта", "Международный номер счёта"],
    "ip": ["IP-адрес", "Айпи", "ip_address", "remote_addr", "X-Real-IP"],
    "x-forwarded-for": ["X-Client-IP", "Forwarded", "Исходный IP"],
    "last_login_ip": ["ip_last_login", "last_ip"],
    "db_host": ["DATABASE_HOST", "db_hostname", "Хост БД"],
    "swift": ["SWIFT-код", "БИК SWIFT", "Свифт", "swift_code"],
    "сайт": ["Ссылка", "Веб-сайт", "Адрес сайта", "url", "Web-адрес"],
    "referer": ["Referrer", "Источник перехода"],
    "public_url": ["APP_URL", "BASE_URL", "Публичная ссылка"],
    "vin": ["VIN-номер", "Идентификатор ТС", "vin_number", "Номер кузова"],
    "банк": ["Наименование банка", "Банк получателя", "Кредитная организация", "Банковская организация"],
    "бик": ["БИК банка", "Банковский идентификационный код", "bic"],
    "номер ву": ["Номер водительского удостоверения", "ВУ №"],
    "серия ву": ["Серия водительского удостоверения", "ВУ серия"],
    "водительское удостоверение": ["Водительские права", "ВУ"],
    "coords": ["Координаты", "Геопозиция", "lat, lon", "geo"],
    "location": ["Геолокация", "Местонахождение", "Координаты"],
    "госномер": ["Гос. номер", "Регистрационный знак", "Г/н", "Государственный номер"],
    "дата рождения": ["Дата рожд.", "ДР", "date_of_birth", "dob", "Год рождения"],
    "birth_date": ["birthdate", "date_of_birth", "dob"],
    "должность": ["Должность сотрудника", "job_title", "Роль", "Занимаемая должность"],
    "position": ["job_title", "title", "role", "Должность"],
    "оклад": ["Заработная плата", "Доход", "Ставка", "Оплата труда"],
    "salary": ["wage", "income", "Зарплата", "Оклад"],
    "инн": ["ИНН организации", "ИНН работодателя", "tax_id", "ИНН контрагента"],
    "employerinn": ["employer_inn", "company_inn", "inn"],
    "cvv": ["CVC", "Код безопасности", "CVV2", "Код на обороте"],
    "номер карты": ["Номер банковской карты", "PAN", "card_number", "Карта", "Номер платёжной карты"],
    "карта для зарплаты": ["Зарплатная карта", "Карта"],
    "pin": ["ПИН-код", "pin_code", "Пин"],
    "срок действия": ["Срок действия карты", "valid_thru", "Годен до", "Действительна до"],
    "корр. счёт": ["Корреспондентский счёт", "к/с", "Корр счет"],
    "login": ["Логин пользователя", "Учётная запись", "username", "user_login"],
    "user": ["username", "user_login", "Учётная запись"],
    "db_user": ["DATABASE_USER", "db_username", "Пользователь БД"],
    "место рождения": ["Место рожд.", "birthplace", "Где родился"],
    "огрн": ["ОГРН организации", "ogrn", "ОГРН ЮЛ"],
    "полное наименование": ["Наименование организации", "Юридическое лицо", "Название компании"],
    "employer": ["Работодатель", "Компания", "Организация-работодатель"],
    "место работы": ["Работодатель", "Компания"],
    "организация": ["Компания", "Предприятие", "Юридическое лицо"],
    "полис осаго": ["ОСАГО", "Страховой полис", "Номер полиса"],
    "отрасль": ["Сфера деятельности", "Вид деятельности", "Отрасль экономики", "industry"],
    "password": ["Пароль пользователя", "passwd", "pwd", "Секретный код", "Код доступа"],
    "db_password": ["DATABASE_PASSWORD", "db_pass", "Пароль БД"],
    "кем выдан": ["Кем выдан паспорт", "Выдан", "Паспорт выдан"],
    "код подразделения": ["Код подразд.", "Код подразделения УФМС", "К/П"],
    "паспорт": ["Паспорт гражданина", "Серия и номер паспорта", "Паспорт РФ"],
    "птс": ["ЭПТС", "Паспорт ТС", "Паспорт транспортного средства"],
    "расчётный счёт": ["Расчетный счет", "р/с", "Р/счёт", "Расчётный счёт в банке"],
    "снилс": ["Страховой номер", "СНИЛС сотрудника", "snils"],
    "snils": ["snils_number", "СНИЛС"],
    "счёт": ["Номер счёта", "Банковский счёт", "Счёт получателя", "Лицевой счёт"],
    "лицевой счёт": ["Лицевой счет", "Номер лицевого счёта"],
    "телефон": ["Контактный телефон", "Мобильный телефон", "Тел", "Номер телефона", "phone"],
    "тел.": ["Телефон", "Контактный номер", "Тел"],
    "моб.": ["Мобильный", "Мобильный телефон", "Сотовый"],
    "phone": ["telephone", "mobile", "Телефон"],
    "телефон для связи за рубежом": ["Зарубежный телефон", "Телефон за границей"],
    "номер эсп": ["ЭСП", "Электронный кошелёк", "Номер кошелька"],
    "фио": ["Фамилия имя отчество", "fullName", "Сотрудник", "Клиент", "Заявитель"],
    "держатель": ["Владелец карты", "Держатель карты", "Клиент"],
    "контактное лицо": ["Контакт", "Ответственное лицо"],
    "собственник": ["Владелец", "Собственник ТС"],
    "пользователь": ["Сотрудник", "Учётная запись пользователя"],
    "управляющий": ["Руководитель", "Управляющий делами"],
    "генеральный директор": ["Директор", "Ген. директор", "Руководитель"],
    "first_name": ["Имя", "given_name", "name_first"],
    "last_name": ["Фамилия", "surname", "family_name"],
    "middle_name": ["Отчество", "patronymic", "second_name"],
    "юридический адрес": ["Адрес регистрации", "Фактический адрес", "Место жительства", "Юр. адрес", "Почтовый адрес"],
    "юр. адрес": ["Юридический адрес", "Адрес организации"],
    "адрес": ["Адрес регистрации", "Фактический адрес", "Место жительства", "Почтовый адрес"],
    "адрес регистрации": ["Адрес прописки", "Место регистрации"],
    "сменился юридический адрес": ["Новый юридический адрес", "Изменился адрес"],
    "cookie": ["Cookies", "Set-Cookie", "Cookie header"],
    "token": ["access_token", "api_key", "Ключ API", "auth_token"],
}
