"""Deterministic fictitious slot values. Only the standard library and local code."""
import datetime as dt
import hashlib
import random

from cpu90_cross import account, grouped, iban, luhn, tin

SPLITS = ("train", "dev", "test")
NB = "\u00a0"


def seed(*parts):
    return int.from_bytes(hashlib.sha256("|".join(map(str, parts)).encode()).digest()[:8], "big")


def choose(rng, split, source):
    items = source.split("|") if "|" in source else source.split()
    return rng.choice(items[SPLITS.index(split)::3])


GIVEN = "Павел Юрий Илья Филипп Борис Антон Валерий Алексей Леонид Денис Виктор Ярослав Кирилл Олег Роман Фёдор Семён Игорь Георгий Тимур Михаил Артур Глеб Николай Максим Виталий Иван Пётр Константин Даниил Арсений Егор Григорий Александр Давид Богдан Степан Платон Дмитрий Тарас Вадим Никита"
GIVEN_EN = "Pavel Yuri Ilya Filipp Boris Anton Valery Alexey Leonid Denis Viktor Yaroslav Kirill Oleg Roman Fyodor Semyon Igor Georgy Timur Mikhail Artur Gleb Nikolai Maxim Vitaly Ivan Pyotr Konstantin Daniil Arseny Egor Grigory Alexander David Bogdan Stepan Platon Dmitry Taras Vadim Nikita"
MIDDLE = "Артёмович Викторович Богданович Ильич Леонидович Сергеевич Фёдорович Тарасович Андреевич Петрович Юрьевич Иванович Георгиевич Игоревич Денисович Александрович Григорьевич Ярославович Романович Олегович Владимирович Михайлович Антонович Павлович Алексеевич Ринатович Константинович Николаевич Борисович Львович"
MIDDLE_EN = "Artemovich Viktorovich Bogdanovich Ilyich Leonidovich Sergeyevich Fyodorovich Tarasovich Andreyevich Petrovich Yuryevich Ivanovich Georgiyevich Igorevich Denisovich Aleksandrovich Grigoryevich Yaroslavovich Romanovich Olegovich Vladimirovich Mikhailovich Antonovich Pavlovich Alekseyevich Rinatovich Konstantinovich Nikolayevich Borisovich Lvovich"
STEMS = "Кедро Камне Речно Ветро Ине Ситце Медно Серебро Листо Сине Стекло Злато Лесо Облако Озеро Снежо Тихо Берёзо Траво Степно Светло Парусо Диво Бело Рудо Липо Утро Тепло Мостово Ивово Сухо Сосно Чисто Перво Громо Старо"
LATIN = "Alder Amber Arden Birch Bright Cedar Cold Copper Dawn Creek Crest Dale Deep East Fern Fleet Frost Garnet Glen Grey Hazel Hill Lake Maple Mill Mist Moon Moss North Oak Pearl Pine Reed River Rose Sand Silver Slate Spring Star Stone Summer Thorn Vale West Winter Wood"
COUNTRIES = "Канада Бельгия Дания Испания Малайзия Чили Португалия Непал Кипр Египет Перу Швеция Япония Сингапур Греция Исландия Армения Литва Финляндия Сербия Венгрия Италия Монголия Вьетнам Индия Бразилия Австрия Польша Грузия Эстония Латвия Турция Казахстан Кыргызстан Уругвай Китай"
COUNTRIES_EN = "Canada Belgium Denmark Spain Malaysia Chile Portugal Nepal Cyprus Egypt Peru Sweden Japan Singapore Greece Iceland Armenia Lithuania Finland Serbia Hungary Italy Mongolia Vietnam India Brazil Austria Poland Georgia Estonia Latvia Turkey Kazakhstan Kyrgyzstan Uruguay China"
JOBS = "наладчик линии|ведущий инженер по качеству|кладовщик|младший исследователь|лаборант|менеджер по закупкам|дежурный механик|технолог производства|художник по свету|выпускающий редактор|системный аналитик|мастер участка|оператор склада|дизайнер упаковки|методист|заместитель директора по развитию|электромонтёр|архивист|инженер-геодезист|переводчик|заведующий мастерской|мастер по стеклу|инструктор по плаванию|техник по ремонту|старший диспетчер|начальник смены|администратор зала|бухгалтер по расчёту зарплаты|руководитель отдела продаж|специалист по снабжению"
JOBS_EN = "line fitter|senior quality engineer|storekeeper|junior researcher|laboratory assistant|procurement manager|shift mechanic|production engineer|lighting designer|production editor|systems analyst|site supervisor|warehouse operator|packaging designer|training coordinator|deputy development director|electrician|archivist|survey engineer|interpreter|workshop manager|glassworker|swimming instructor|repair technician|senior dispatcher|shift leader|front desk administrator|payroll accountant|head of sales|supply officer"
SECTORS = "переработка стекла|производство оптики|грузовые перевозки|обслуживание лифтов|производство обуви|проектирование зданий|ремонт техники|розничная торговля|производство бумаги|торговля мебелью|выпуск медицинских приборов|разработка программного обеспечения|швейное производство|издательская деятельность|добыча гранита|водоснабжение|образование|пищевая промышленность|производство упаковки|складская логистика|производство кабеля|транспортное машиностроение|ремонт часов|перевод и локализация|общественное питание|лесное хозяйство|обработка металлов|производство красок|инженерные изыскания|строительство мостов"
SECTORS_EN = "glass recycling|optical manufacturing|freight transport|lift maintenance|footwear manufacturing|building design|equipment repair|retail|paper production|furniture sales|medical devices|software development|garment manufacturing|publishing|granite mining|water supply|education|food processing|packaging|warehouse logistics|cable production|transport engineering|watch repair|translation and localization|catering|forestry|metalworking|paint production|engineering surveys|bridge construction"
ROAD = "Парусная Медовая Кожевенная Книжная Трамвайная Уютная Малахитовая Станционная Бумажная Вязовая Северная Гончарная Ореховая Чертёжная Заречная Выставочная Набережная Яблоневая Дубовая Ковровая Горная Гранитная Мастеровая Лесная Рябиновая Террасная Сосновая Керамическая Заводская Хвойная Железнодорожная Глиняная Ткацкая Южная Садовая Цветочная"
MARK = "Камертон Грань Канва Сечение Патефон Верфь Оттиск Иволга Октава Пастель Радар Гравюра Сплав Картон Эфир Орбита Гелиос Луч Волна Шпулька Виток Сетка Лира Фонарь Причал Рельеф Камея Склон Вираж Листок Зерно Призма Ритм Сапфир Связь Мозаика"
PLATE = "АВЕКМНОРСТУХ"


def slots(split, language, identity):
    # Independent stream per example. Partition even low-cardinality inventories by split.
    s = SPLITS.index(split)
    rng = random.Random(seed("sol24-20261218", split, identity))
    en = language == "en"
    def take(source):
        return choose(rng, split, source)
    def digits(n):
        return f"{rng.randrange(10**n):0{n}d}"
    def number(n):
        return str(rng.randint(10**(n-1), 10**n-1))
    def hexes(n):
        return f"{rng.getrandbits(n*4):0{n}x}"
    def letters(n):
        return "".join(rng.choices("ABCDEFGHIJKLMNOPQRSTUVWXYZ", k=n))
    def place():
        if en:
            return take(LATIN) + rng.choice("ford lake port dale ton view field wood bury bridge vale haven ridge wick".split())
        return take(STEMS) + rng.choice("борск град лесье речье дол горск озёрск горье вольск ярово мельск поль ключевск".split())

    stem = take(LATIN).lower() + "-" + hexes(5)
    first, middle = take(GIVEN_EN if en else GIVEN), take(MIDDLE_EN if en else MIDDLE)
    last = (take(LATIN) + rng.choice("well land son den wood ton ley ford man burn field stone".split())
            if en else take(STEMS) + rng.choice("горцев боров лужин грядов ветров листов лебедев жаров зёрнов глазов водский мельников нивин зорин лётин горин".split()))
    day = dt.date(1954, 1, 1) + dt.timedelta(days=rng.randrange(0, 6440)*3 + s)
    birth = day.strftime(rng.choice(["%Y-%m-%d", "%d.%m.%Y", "%d/%m/%Y", "%d-%m-%Y"]))
    if not en and rng.randrange(4) == 0:
        month = "января февраля марта апреля мая июня июля августа сентября октября ноября декабря".split()[day.month-1]
        birth = f"{day.day} {month} {day.year} года"
    cell = rng.choice(["+1 202 555 01", "+1 (415) 555-01", "+1-212-555-01"]) + digits(2)
    if rng.randrange(2):
        cell = rng.choice(["+44 1632 960 ", "+44 (1632) 960", "+44-1632-960-"]) + digits(3)
    site = stem + rng.choice([".test", ".example", ".invalid"])
    mac = rng.choice([":", "-"]).join(["02"]+[hexes(2) for _ in range(5)])
    ip = rng.choice(["192.0.2.", "198.51.100.", "203.0.113."][s:s+1]) + str(rng.randint(1, 254))
    if rng.randrange(2):
        ip = f"2001:db8:{s+1}{hexes(3)}:{hexes(4)}::{hexes(3)}"
    street = take(ROAD)
    if en:
        road = take(LATIN) + rng.choice([" Road", " Ave.", " Lane", " Street", " Boulevard"])
        house = f"building {number(2)}, apt. {number(3)}"
        area = take(LATIN) + rng.choice([" Creek", " Ridge", " Peninsula", " Bay", " Peak", " Island"])
    else:
        road = rng.choice(["ул. "+street, "улица "+street, street+" улица", street+" ул."])
        house = rng.choice([f"д. {number(2)}, кв. {number(3)}", f"дом {number(2)}А, кв. {number(2)}",
                            f"д. {number(2)}, корп. {rng.randint(1, 8)}, кв. {number(3)}",
                            f"дом {number(2)}/{rng.randint(1, 7)}, квартира {number(2)}"])
        area = rng.choice(["бухта ", "мыс ", "озеро ", "урочище ", "перевал ", "остров "]) + place()
    lat, lon = rng.uniform(15, 65), rng.uniform(27, 149)
    point = rng.choice([f"{lat:.6f}, {lon:.6f}", f"{lat:.5f} N {lon:.5f} E", f"{lat:.5f}, -{lon:.5f}"])
    bik = "049"+str(70+s)+digits(4)
    brand = take(MARK) + "-" + rng.choice(MARK.split())
    bank = rng.choice(["АО Банк", "КБ", "ПАО Банк", "АКБ"]) + f" «{brand}»"
    bank_id = rng.choice([iban("DE","0000"+digits(14)), iban("ES","0000000000"+digits(10)),
                          iban("BE","000"+digits(9)), iban("NL","XQZZ"+digits(10))])
    swift = "X"+letters(3)+rng.choice(["DE", "ES", "NL", "BE"])+letters(2)+rng.choice(["", "XXX"])
    # Out-of-production prefix and valid check digit. Credentials are inert strings.
    pan = luhn("99997" + digits(rng.choice([9, 10, 10, 10, 12, 13])))
    until_year = 27 + s + 3*rng.randrange(4)
    until = f"{rng.randint(1,12):02}" + rng.choice(["/", "/", "."]) + rng.choice(["20", ""]) + str(until_year)
    plate = (rng.choice(PLATE)+number(3)+"".join(rng.choices(PLATE, k=2))
             + rng.choice([" ", "", " "])+str(rng.randint(11, 99)))
    licence = f"{number(2)} " + rng.choice([rng.choice(["ВМ", "МК", "КН", "АО", "СВ"]), digits(2)])
    sn = str(rng.randint(100000000, 999999999))
    cc = sum(int(ch)*k for ch,k in zip(sn,range(9,0,-1)))%101%100
    reg = "1" + str(rng.randint(10,25)) + "99" + digits(7)
    amt = str(rng.randrange(35,250)*1000 + rng.randrange(0,10)*100)
    salary = (f"{rng.randint(2000,8500)} EUR per month" if en else
              amt[:-3]+rng.choice([" ", "", NB])+amt[-3:]+rng.choice([" ₽ в месяц", " руб./мес.", " рублей ежемесячно"]))
    out = dict(last=last, first=first, middle=middle, job=take(JOBS_EN if en else JOBS),
               dob=birth, town=place(), country=take(COUNTRIES_EN if en else COUNTRIES),
               mail=rng.choice(["desk.", "box_", "qa+", "info."])+hexes(4)+"@"+site,
               call=cell, link=rng.choice(["https://","http://"])+site+"/pages/"+hexes(6),
               user=rng.choice(["ops.", "member_", "uid-"])+stem, ip=ip,
               mac=mac.upper() if rng.randrange(2) else mac, session=rng.choice(["sid=", "user_id=", "auth.sid="])+hexes(20),
               key=rng.choice(["demo_", "sandbox.", "dummy-"])+hexes(32),
               city=place() if en else rng.choice(["г. ", "город "])+place(), road=road, house=house,
               postal=str(10+3*rng.randrange(25)+s)+digits(4), area=area, point=point,
               bank=bank, route=bik, swift=swift, clearing=account("30101", bik, int(digits(8)+bik[-3:])),
               savings=account("40817", bik, int(digits(11))), current=account("40702", bik, int(digits(11))),
               foreign=grouped(bank_id, rng.choice([" ", "", NB])), purse=rng.choice(["200-", "410-"])+digits(10),
               card=grouped(pan, rng.choice(["", " ", "-", NB])),
               secret=f"{3*rng.randrange(333)+s:03}", pin=f"{3*rng.randrange(3333)+s:04}", until=until,
               vehicle="ZXT"+letters(1).replace("I","L").replace("O","A").replace("Q","Z")+"T"+digits(12),
               plate=plate, pts=rng.choice(["164"+digits(12), number(2)+" КР "+digits(6), number(2)+" ВМ "+digits(6)]),
               motor=rng.choice(["ХХХ", "ТТТ", "МММ", "ААС"])+rng.choice([" ", "-", " № "])+digits(10),
               dcode=licence, did=digits(6), pcode=number(2)+" "+digits(2), pid=digits(6),
               issued=rng.choice(["ОТДЕЛОМ МВД ПО РАЙОНУ ", "Отделением по вопросам миграции по г. "])
               +take(STEMS)+rng.choice(["реченск", "лесовск", "поль", "горск"]),
               dept=number(3)+"-"+digits(3), firm=rng.choice(["АО", "ООО", "ПАО"])+f" «{brand}»",
               branch=take(SECTORS_EN if en else SECTORS), corp=tin("999"+str(s)+digits(5)),
               reg=reg+str(int(reg)%11%10), tax=tin("999"+str(s)+digits(6)),
               pension=f"{sn[:3]}-{sn[3:6]}-{sn[6:]} {cc:02}", wage=salary,
               date=dt.date(2022+rng.randrange(5),rng.randint(1,12),rng.randint(1,28)).strftime("%d.%m.%Y"),
               month=f"{rng.randint(1,12):02}/{rng.randint(27,36)}", version=f"v{rng.randint(1,9)}.{digits(2)}.{digits(2)}",
               sku="PR-"+letters(3)+"-"+digits(5), batch=letters(2)+digits(6)+"-X",
               size=number(2)+" × "+number(3)+(" mm" if en else " мм"),
               amount=number(3)+"."+digits(2)+(" EUR" if en else " руб."))
    out["pass"] = "F!"+hexes(5)+rng.choice(["%", "+", "_"]) + letters(3)+digits(3)
    for n in (3,4,6,9,10,11,12,13,16,20):
        out["n"+str(n)] = number(n)
    return out
