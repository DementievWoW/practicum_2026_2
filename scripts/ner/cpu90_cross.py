"""Independent, synthetic Cross control. No detector dependencies."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re
import string


_CODES = "f ФАМИЛИЯ i ИМЯ o ОТЧЕСТВО d ДАТА_РОЖДЕНИЯ b МЕСТО_РОЖДЕНИЯ l ЛОГИН p ПАРОЛЬ t ТОКЕН c ГОРОД s УЛИЦА h ДОМ_КВАРТИРА z ИНДЕКС k СТРАНА g МЕСТОПОЛОЖЕНИЕ a СЧЕТ n КАРТА_PAN v КАРТА_CVV y КАРТА_PIN m КАРТА_СРОК q БИК w БАНК u РАСЧЕТНЫЙ_СЧЕТ r КОРР_СЧЕТ j IBAN x SWIFT e ЭСП V VIN P ПТС A ГОСНОМЕР O ОСАГО L ВУ_СЕРИЯ N ВУ_НОМЕР S ПАСПОРТ_СЕРИЯ B ПАСПОРТ_НОМЕР I ПАСПОРТ_КЕМ_ВЫДАН D ПАСПОРТ_КОД_ПОДРАЗДЕЛЕНИЯ C ОРГАНИЗАЦИЯ R ОТРАСЛЬ J ИНН_ЮЛ F ИНН_ФЛ G ОГРН H СНИЛС T ДОЛЖНОСТЬ Y ЗАРПЛАТА E EMAIL Z ТЕЛЕФОН U IP M MAC W URL K COOKIE Q ГЕОЛОКАЦИЯ".split()
LABEL = dict(zip(_CODES[::2], _CODES[1::2]))
NB = "\u00a0"
SEED = 811063


def split(s):
    vals = s.split("|")
    if len(vals) != 20:
        raise ValueError(f"{len(vals)} values, expected twenty")
    return vals


PEOPLE = split(
    "Горнолесов Роман Тимофеевич|Штриховской Веры Антоновны|Куполярину Антону Петровичу|Косопадовой Еленой Георгиевной|Yaroslav Vsevolodovich Bronzikov|"
    "Яснотканова Марина Давидовна|Переплёткина Матвея Юрьевича|Зимнеловой Ладе Михайловне|Резноцветовым Дмитрием Максимовичем|Elena Fyodorovna Tintova|"
    "Холмоградов Олег Максимович|Кристалёвой Ксении Леонидовны|Ветрокрылову Виктору Сергеевичу|Лёноградовой Людмилой Павловной|Daniil Petrovich Relinov|"
    "Белошумова Аглая Романовна|Берестолова Павла Андреевича|Щепновой Ирине Константиновне|Меднокрасовым Тимофеем Платоновичем|Vera Alexeevna Levanskaya")
JOBS = split(
    "ведущий технолог смены|редактора каталога|младшему научному сотруднику|инспектором приёмки|release coordinator|"
    "мастер по стеклу|помощника директора|руководителю испытаний|инженером-сметчиком|accounts payable specialist|"
    "начальник цеха сборки|художника по свету|руководителю проекта|настройщиком оборудования|production supervisor|"
    "координатор закупок|проектировщика витрин|куратору коллекции|начальником участка|shift planner")
COUNTRIES = "Фиджи Бенин Танзания Мозамбик Samoa Ливия Мавритания Нигер Шри-Ланка Chile Панама Бурунди Мадагаскар Бруней Ecuador Суринам Оман Лихтенштейн Парагвай Iceland".split()
SECTORS = split(
    "логистические услуги|производство подшипников|издание журналов|грузовые перевозки|sound engineering|"
    "промышленный дизайн|клининговые услуги|оптовая торговля тканями|кабельное производство|appliance repair|"
    "производство рельсов|добыча гранита|изготовление оптики|консультирование в сфере образования|event planning|"
    "ковровое производство|лабораторная диагностика|обслуживание лифтов|производство кухонной утвари|paper manufacturing")
STEMS = "amber bittern canopy dune echo froth gull hazel ink juniper keel lumen meadow nimbus olive pepper quill ribbon slate torch".split()
BRANDS = "Клевер Смычок Кремень Компас Мрамор Вираж Галс Вектор Сигнал Парус Порог Пиксель Трафарет Вереск Базальт Каскад Зефир Топаз Янтарь Пинцет".split()
BIRTH = "Верескополь Кедросад Литогорск Брусничники Чашеозёрск Ситцеполь Багряницы Мостолесье Ельногорск Балочный Звоногорье Сетеград Мастерово Долиноречье Светлолюдск Садоворечье Канатово Полосново Ясноборск Фонтановка".split()
TOWNS = "Листоград Пихтово Чертёжный Сосняковец Штриховск Винтоград Тенеключ Капельник Тополёво Тихозёрск Дзерново Щавельный Рябинояр Покроволесск Гравийный Ручьеград Лесокрай Теплоград Дубоверх Красково".split()
STREETS = split("ул. Мастеров|переулок Печатников|пр-т Инженеров|наб. Половодья|Ремесленная улица|Плотницкий переулок|ул. Льняная|б-р Картографов|ш. Узорное|Резная улица|пер. Кузнечный|проспект Станкостроителей|пл. Весенняя|Горный проезд|наб. Верхнего Пруда|ул. Лабораторная|аллея Победителей|ул. Сороковой Школы|Светлый переулок|бульвар Синей Реки")
PLACES = split("мыс Сияния|озеро Хвойное|гора Янтарная|пролив Камышовый|Ashwood Quay|урочище Скалистое|залив Ракушек|скала Квадратная|перевал Осенний|Ridgewood Point|гора Светляков|озеро Болотное|мыс Парусников|бухта Гранатовая|Gannet Island|пик Лучистый|остров Речной|залив Листопада|река Лоскутная|Cliffstone Bay")
V = "АВЕКМНОРСТУХ"
CV = "058 082 096 149 175 236 941 359 412 480 513 562 633 690 731 782 818 877 935 977".split()


def tin(n):
    def cc(num, factors):
        return str(sum(int(d)*k for d, k in zip(num, factors)) % 11 % 10)
    weights = [2, 4, 10, 3, 5, 9, 4, 6, 8]
    if len(n) == 10:
        n += cc(n, [7] + weights)
        return n + cc(n, [3, 7] + weights)
    return n + cc(n, weights)


def account(prefix, bik, tail):
    digits = prefix + "8100" + f"{tail:011}"
    combined = ("0" + bik[4:6] if prefix == "30101" else bik[-3:]) + digits
    check = sum(int(d)*f for d, f in zip(combined, [7, 1, 3]*8)) * 3 % 10
    return digits[:8] + str(check) + digits[9:]


def iban(country, bban):
    reorder = bban + country + '00'
    val = int(''.join(str(ord(x)-55) if x.isalpha() else x for x in reorder))
    return f"{country}{98-val%97:02}{bban}"


def luhn(body):
    vals = (int(s) * (2 if i%2 == 0 else 1) for i, s in enumerate(body[::-1]))
    return body + str(-sum(y-9 if y > 9 else y for y in vals) % 10)


def grouped(s, sep):
    return sep.join(s[i:i+4] for i in range(0,len(s),4))


def fields(i):
    rng = random.Random(SEED+i)
    j, variant = divmod(i, 5)
    day,month,yr = 2+i*11%26,1+i*5%12,1963+i*7%39
    months = "января февраля марта апреля мая июня июля августа сентября октября ноября декабря".split()
    dates = [f"{day:02}.{month:02}.{yr}", f"{day} {months[month-1]} {yr} года",
             f"{yr}-{month:02}-{day:02}", f"{day:02}/{month:02}/{yr}", f"{day:02}-{month:02}-{yr}"]
    person = PEOPLE[i].split()
    surname, given, middle = person if variant != 4 else [person[2], *person[:2]]
    stem = STEMS[i]
    ref = f"{i+27}"
    mail = [f"qa.{stem}+box{ref}@relay.test", f"{stem}_demo@loft.invalid",
            f"ask-{stem}@unit.example.test", f"{stem}{ref}@letters.invalid"][j]
    tel = [f"+1-202-555-01{i+52:02}", f"+44 20 7946 09{ref}", f"+1 (212) 555-01{ref}",
           f"+1{NB}415{NB}555{NB}01{ref}"][j]
    link = [f"https://kb.{stem}.test/ru/{ref}?draft=yes", f"https://{stem}.invalid:8443/v2/account/{ref}",
            f"http://desk.test/key/{stem}/", f"https://cdn.example.test/{stem}_lab#part-{ref}"][j]
    dig = hashlib.sha256(f"Cross fixture {i}".encode()).hexdigest()
    cookie = ["lab.sid", "user_ref", "test-session", "accountId"][j] + "=" + dig[:18]
    login = [f"{stem}.ops{ref}", f"usr_{ref}-{stem}", f"{stem}-dev", f"lab.{stem}.r{ref}"][j]
    secret = [f"T!{ref}.{stem}_R", f"{stem.upper()}%{ref}_demo", f"Q@{ref}-{stem}#7", f"d4/{stem}+!{ref}"][j]
    token = ["demo_", "sandbox.", "dummy-", "TEST_"][j] + dig[20:49]
    ip = [f"192.0.2.{211+i}", f"2001:db8:40:{i}::3", f"203.0.113.{196+i}", f"198.51.100.{204+i}"][j]
    mac = (":" if i%3 else "-").join(["12"] + [dig[k:k+2] for k in range(0,10,2)])
    if i%2:
        mac = mac.upper()
    home = [f"д.{NB}{i+20}, кв.{NB}{i+123}", f"дом {i+4}Б, корпус 2, офис {i+5}",
            f"д. {i+3}/{i+2}, стр. 1", f"дом {i+33}, помещение {i+2}"][j]
    gps = f"{27.221 + rng.random()*15:.5f}, {64.93 + rng.random()*15:.5f}"
    bik = "04931" + f"{1378+13*i:04}"
    personal = account("40817", bik, 91309010000 + 5717*i)
    company = account("40702", bik, 96305000000 + 893*i)
    corr = account("30101", bik, 76000000000 + int(bik[-3:]))
    bank = [f"КБ «Макет-{BRANDS[i]}»", f"АО «Банк Проба {BRANDS[i]}»",
            f"Банк «Стенд {BRANDS[i]}»", f"ПАО «Тестбанк {BRANDS[i]}»"][j]
    swift = "XQ"+string.ascii_uppercase[i]+"ZRU3"+string.ascii_uppercase[21-i] + ("XXX" if i%2 else "")
    account_id = [iban("ES", "0000000000"+f"{9953500001+7*i:010}"),
                  iban("DE", f"{981750003501+i:018}"), iban("BE", f"{38599+21*i:012}"),
                  iban("NL", "XXAA"+f"{371713+i:010}")][j]
    iban_id = grouped(account_id, [" ", NB, "", " "][j])
    pan = luhn("99942" + ''.join(str(rng.randrange(10)) for _ in range([10,13,9,10][j])))
    pan = grouped(pan, [NB, "-", "", " "][j])
    expiry = f"{1+i%12:02}/{2029+i//12}"
    serial = f"{4+i:02}" + (NB if i%2 else " ") + f"{16+i%9}"
    lic = f"{11+i:02} " + ("МХ" if i%2 else "СЕ")
    plate = V[i%12]+f"{438+i*11:03}"+V[(i+3)%12]+V[(i+7)%12]+(" " if i%2 else "")+str(150+i)
    vin = "ZXZXTEST" + "ACEHKMPR"[i%8] + "XA" + f"{702400+931*i:06}"
    pts = str(158336810077004 + 119*i) if i%4==0 else f"{44+i:02} НР {570397+i*2812:06}"
    org = ["ООО", "АО", "ЗАО", "ПАО"][j] + f" «{BRANDS[i]}-Модель {i+2}»"
    ogrn = "12395" + f"{8113705+1579*i:07}"
    ogrn += str(int(ogrn)%11%10)
    sn = str(687102361+173717*i)
    cc = sum(i*int(z) for i,z in zip(range(9,0,-1),sn))%101%100
    snils = f"{sn[:3]}-{sn[3:6]}-{sn[6:]} {cc:02}"
    salary = [f"{118+3*i}{NB}300{NB}₽ за месяц", f"{46+i} 800 руб. в месяц",
              f"{26+i}00 EUR/month", f"{36+i} 900 рублей ежемесячно"][j]
    return dict(f=surname,i=given,o=middle,T=JOBS[i], d=dates[variant],
                b=["посёлок ", "г. ", "г. ", "село "][j]+BIRTH[i], k=COUNTRIES[i],
                E=mail,Z=tel,W=link,l=login,p=secret,K=cookie,t=token,U=ip,M=mac,
                c=("г. " if i%2 else "город ")+TOWNS[i],s=STREETS[i],h=home,z=f"{927310+i*41:06}",
                g=PLACES[i],Q=gps,w=bank,q=bik,r=corr,x=swift,
                a=personal,u=company,e=f"200-{8319839900+773*i}",j=iban_id,
                n=pan,v=CV[i],m=expiry,y=str(8730+7*i),V=vin,A=plate,P=pts,
                O=["ЕЕЕ","ТТТ","ААС","ХХХ"][j]+["-"," ",NB,"-"][j]+str(2963168335+i*11391),
                L=lic,N=str(112735+i*7317),S=serial,B=str(607492+i*3019),
                I=f"ОТДЕЛОМ МВД ПО РАЙОНУ {BIRTH[(i+11)%20].upper()}",
                D=f"{82+i%16:02}{i%9}-{34+i*29:03}",C=org,R=SECTORS[i],J=tin("953"+str(174830+1709*i)),
                G=ogrn,F=tin("956"+str(4817256+347*i)),H=snils,Y=salary)

# Each brief uses explicit placeholders. Numeric distractors belong to the
# object under discussion rather than the person or organisation.
BRIEFS = {
"staff": [
    "Ввести в состав комиссии.\n{f} {i} {o} — {T}. Право голоса с первого дня.",
    "Прилагаю ходатайство {T} {f} {i} {o}.\nПрошу рассмотреть на ближайшем заседании.",
    "Выдать пропуск {T} {f} {i} {o} на время испытаний.",
    "Условия окончательно согласованы с {T} {f} {i} {o}.",
    "Attending on behalf of the unit was {i} {o} {f}, our {T}."],
"origin": [
    "В автобиографии написано «Рождение — {d}, {b}».\nГражданство на момент подачи заявления — {k}.",
    "Сведения восстановлены по старой анкете.\nРодом откуда? {b}. Когда родились? {d}. Страна гражданства? {k}.",
    "Новая запись в картотеке\nРождение [{d}] / населённый пункт рождения [{b}] / гражданство [{k}]",
    "Выписка из записи о рождении\nРождение зарегистрировано позднее. Дата рождения {d}.\nМесто рождения — {b}. Гражданство заявителя — {k}.",
    "A citizen of {k} since 2019, the applicant was born in {b} on {d}."],
"reply": [
    "Если при загрузке {W} возникнут вопросы,\nпозвоните по номеру {Z} или напишите на {E}.",
    "Откуда пришло письмо? С адреса <{E}>.\nВ подписи оставлены {Z} и ссылка {W}.",
    "Два способа изменить заявку на сайте {W}\n• звонок на {Z}\n• письмо на {E}",
    "Связь по поводу возврата\n  обратный звонок\t{Z}\n  почтовый ящик\t{E}\n  обращение через сайт\t{W}",
    "See {W} for updates. Please CC {E} on the thread.\nThe office takes calls on {Z} before lunch."],
"login": [
    "Под учётным именем «{l}» вы войдёте только один раз.\nПароль для первого входа — «{p}».",
    "В окне входа введите {l}, затем вставьте в поле пароля {p}.\nУчебная сессия действует до вечера.",
    "credentials.csv\nusername,password,active\n\"{l}\",\"{p}\",true",
    "Сброс выполнен вручную. Пользователю с логином {l} выдали новый пароль {p}.",
    "For the practice run, sign in with {l} as your username.\nThe case-sensitive password is {p}."],
"session": [
    "Запрос получен от {U}. MAC сетевой платы {M}.\nCookie: {K}\nAuthorization: Bearer {t}",
    "Выгрузка с испытательного терминала\nадрес интерфейса (MAC) [{M}]   сетевой адрес (IP) [{U}]\nключ API [{t}]   cookie [{K}]",
    "connect src_ip={U} client_mac={M}\nset-cookie: {K}; Path=/; HttpOnly\nx-api-key: {t}",
    "Разбор подключения\nПо IP {U} установили аппаратный адрес {M}.\nВ заголовках сохранились токен {t} и cookie {K}.",
    "Route from IP {U}, adapter MAC {M}\nSession cookie {K} was attached to a request\nusing API key {t}."],
"mailing": [
    "Сведения для заказного отправления\n{z}, {c}, {s}, {h}.\nВручить только под подпись.",
    "На посылке следует написать\n{c}\n{s}, {h}\nИндекс получателя {z}.",
    "Для уведомлений выбран адрес {c}, {s}, {h}.\nШестизначный индекс на конверте — {z}.",
    "Оборот конверта\nКуда — {z} / {c} / {s} / {h}\nФорма вручения — обычная.",
    "The parcel goes to {h}, {s}, {c} (postal code {z})."],
"fieldwork": [
    "Место замера — {g}. Во время выгрузки GPS показал {Q}.\nПогрешность порядка семи метров.",
    "Маршрут завершён. Наш ориентир на карте — {g}, по GPS это {Q}.",
    "Путевой журнал\n13:47 | местность {g} | широта и долгота {Q} | видимость хорошая",
    "Выдержка из дневника\nНа карте отмечена точка {Q}. Местное название — {g}.",
    "We called in from {g}. The receiver logged this GPS fix ({Q}) at noon."],
"bank": [
    "Финансовый отдел подтвердил выбор банка — {w}.\nПлатёж направить по БИК {q}, к/с {r}. Для сообщений SWIFT использовать {x}.",
    "В новом бланке по-прежнему стоят БИК {q} и корреспондентский счёт {r}.\nЭто реквизиты банка {w}. Его SWIFT-код — {x}.",
    "Запись справочника банков\n{w}\nБИК / SWIFT: {q} / {x}\nСчёт для межбанковских расчётов (корреспондентский) — {r}.",
    "Памятка для плательщика\nКредитная организация\t{w}\nБанковский идентификационный код\t{q}\nКорсчёт\t{r}\nSWIFT BIC\t{x}",
    "The routing sheet lists {w} (SWIFT {x}, domestic BIK {q}).\nUse {r} as the bank's correspondent account."],
"refund": [
    "Оплата ушла на р/с подрядчика {u}.\nДля возврата указан счёт гражданина {a}.\nИностранный счёт в формате IBAN — {j}.\nНомер электронного средства платежа {e}.",
    "Замените личный банковский счёт на {a}. У фирмы расчётный {u}.\nIBAN для международного перевода {j}, ЭСП № {e}.",
    "К заявлению о возмещении\nсчёт физлица | {a}\nр/с исполнителя | {u}\nномер ЭСП | {e}\nIBAN | {j}",
    "По внутренним платежам сверяем счёт физического лица {a} и расчётный счёт ИП {u}.\nВнешние реквизиты — IBAN {j}. Для сверки нужен номер ЭСП {e}.",
    "Refund options on file\nPersonal bank account {a}, merchant settlement account {u}\nIBAN {j}, electronic payment number (ЭСП) {e}."],
"card": [
    "Реквизиты учебной карты сведены в одну строку.\nPAN {n} | действует до {m} | код с оборота CVV {v} | PIN {y}",
    "До какого месяца действительна карта {n}? До {m}.\nЗащитный код CVC равен {v}, а пин-код этой карты — {y}.",
    "Редактор пробного макета карты\ncard_number,expiry,CVV2,PIN\n\"{n}\",\"{m}\",\"{v}\",\"{y}\"",
    "У карты с номером {n} срок истекает {m}.\nДля теста указан PIN карты {y}. На обороте в поле CVC2 стоит {v}.",
    "Demo debit card ending date {m}. The embossed number reads {n}.\nTest card PIN {y}, security code (CVV) {v}."],
"vehicle": [
    "В стояночную ведомость внесена машина {A}.\nСверены VIN {V}, паспорт транспортного средства {P} и ОСАГО {O}.",
    "Страховой полис ОСАГО {O} выдан на автомобиль с VIN {V}.\nГосрегзнак на снимке {A}. Из ПТС переписали реквизиты {P}.",
    "Акт приёма транспортного средства\nрег. знак / идентификатор VIN\n{A} / {V}\nПТС: {P}   ОСАГО: {O}",
    "Замечания к осмотру авто\nПТС № {P}. На кузове выбит VIN {V}. Регистрационный знак {A}.\nКопия ОСАГО {O} читается полностью.",
    "Vehicle with plate {A} was checked against VIN {V}.\nTitle (ПТС) {P} and OSAGO cover {O} are on file."],
"driver": [
    "Для аренды предъявлено водительское удостоверение {L} № {N}.\nКатегория разрешает поездку.",
    "Переписали данные из водительских прав.\nСначала серию {L}, затем номер {N}.",
    "Из скана ВУ извлечены два поля\nсерия;номер\n{L};{N}",
    "Разрешение на управление\nВодительское удостоверение серии {L} за номером {N} действует до конца года.",
    "The driving licence is on the second scan (series {L}, number {N})."],
"passport": [
    "Удостоверяющий документ — внутренний паспорт {S} № {B}.\nОрган выдачи: {I}. Код подразделения {D}.",
    "Паспортные данные для доверенности\nВ графе выдачи стоит «{I}», код {D}.\nСерия паспорта {S}, номер {B}.",
    "Карточка удостоверения личности\nпаспорт / серия | номер | код подразделения\n{S} | {B} | {D}\nКем выдан — {I}",
    "По заявлению приобщена копия паспорта серии {S}, № {B}.\nПаспорт выдан {I} (код подразделения {D}).",
    "Domestic passport no. {B}, series {S}\nIssued by {I}. The subdivision code is {D}."],
"vendor": [
    "Сторона по договору — {C} (ОГРН {G}, ИНН {J}).\nОсновное направление деятельности — {R}.",
    "При сверке по ИНН компании {J} нашли {C}.\nВ выписке зафиксированы ОГРН {G} и отрасль «{R}».",
    "Реестр поставщиков\nназвание;отрасль;ИНН ЮЛ;ОГРН\n{C};{R};{J};{G}",
    "Поставщик {C} работает в отрасли «{R}».\nДля акта сверки запрошены его ИНН ({J}) и ОГРН ({G}).",
    "The agreement names {C} as supplier (industry: {R}).\nCompany tax number {J}, registration OGRN {G}."],
"payroll": [
    "Сотруднику с ИНН {F} согласован оклад {Y}.\nДля начисления взносов страховой номер СНИЛС {H}.",
    "В лицевой карточке зарплата указана как «{Y}».\nДля отчётности: личный ИНН {F}, страховой номер СНИЛС {H}.",
    "Свод начислений\nИНН работника   СНИЛС   Заработная плата\n{F}   {H}   {Y}",
    "Приложение к трудовому договору\nСНИЛС сотрудника {H}. Его ИНН {F}.\nРазмер заработной платы составляет {Y}.",
    "The pay offer was {Y}.\nIndividual tax number {F}, pension insurance number (SNILS) {H}."],
}

# Five related non-personal contexts per topic. Each has two versions.
CONTROLS = {
"staff": [
    "Включить в состав комплекта. Ведомость № {six}, позиция {short}.",
    "Ходатайство об изменении тиража. Шифр документа {ten}.",
    "Выдать пропуск для перемещения станка по заявке № {long}.",
    "Опись журналов согласована с отделом, том {short}, лист {tiny}.",
    "Committee agenda for {date}. Reference {twelve}."],
"origin": [
    "В карточке партии указана дата изготовления {date}.",
    "Восстановленная дата открытия выставки — {date}. Количество стендов {tiny}.",
    "Запись в картотеке\nДата поступления [{date}] / номер папки [{six}]",
    "Выписка из журнала ремонта. Дата ввода в эксплуатацию {date}.",
    "The first edition appeared on {date}. The catalogue number is {ten}."],
"reply": [
    "Для загрузки обратитесь к инструкции № {eleven}. Раздел {tiny}.",
    "В подписи к рисунку указан номер модели {ten}.",
    "По заказу {twelve} поступили две заявки на изменение тиража.",
    "Время ожидания обратного звонка — {short} секунд. В очереди {tiny} обращений.",
    "Delivery note {eleven}. Two boxes of printed labels received."],
"login": [
    "Окно входа работает в сборке {build}. Время ответа {tiny} мс.",
    "Номер заявки на восстановление доступа {six} принят в обработку.",
    "Диагностика экрана входа\nattempts,status,elapsed_ms\n3,503,{short}",
    "Сброс счётчика выполнен вручную, зафиксировано {ten} событий.",
    "Practice session duration {tiny} minutes, session capacity {short} seats."],
"session": [
    "Запрос получен в сборке {build}. Результат проверки прошивки — успешный.",
    "Выгрузка с испытательного терминала\nСерийный номер платы [{long}]   ревизия [{build}]",
    "firmware_build={build} total_packets={ten} retries={tiny}",
    "Идентификатор записи журнала {long}, диагностический код {six}.",
    "Client version {build}, server release 2.4, response size {six} bytes."],
"mailing": [
    "Сведения для заказного отправления\nНомер заказа {six}, масса {tiny} граммов.",
    "На посылке следует написать только артикул {six}.",
    "Для уведомлений выбран бланк {six}. Индекс выпуска журнала {short}.",
    "Оборот конверта\nНомер партии бумаги {long}, класс плотности 3.",
    "Postal tray serial number {twelve}, parcel weight {tiny} grams."],
"fieldwork": [
    "Координаты точки замера на чертеже в миллиметрах — {xy}.",
    "Маршрут на схеме начинается в пикселе ({xy}).",
    "Путевой журнал\n13:47 | размер изображения {tiny} МБ | видимость хорошая",
    "Параметры карты\nСмещение слоя на экране в пикселях {xy}.",
    "The receiver logged a graphics event at screen pixel ({xy})."],
"bank": [
    "Финансовый отдел подтвердил номер исходящего письма {nine}.",
    "В новом бланке по-прежнему стоит серийный номер принтера {twenty}.",
    "Запись справочника бланков\nИндекс редакции {nine}, код тиража {long}.",
    "Памятка для плательщика\nАртикул товара {twenty}, гарантийный срок {tiny} месяцев.",
    "Routing sheet template version {build}, revision {nine}."],
"refund": [
    "Оплата проведена по платёжному поручению № {twenty}. Сумма {tiny} руб.",
    "Замените номер возвратной накладной на {long}.",
    "К заявлению о возмещении\nквитанция | {twelve}\nпорядковый номер операции | {twenty}",
    "По внутренним платежам сверяем номер договора {long} и номер счёта на оплату {six}.",
    "The refund request was filed against shipment number {twenty}."],
"card": [
    "Для подтверждения оплаты введите код из SMS {short}.",
    "На обороте учебной карточки напечатан код урока {tiny}.",
    "Редактор пробного макета\nsheet_serial,print_count\n{long},{tiny}",
    "Срок хранения изделия истекает {month}. Заводской номер {long}.",
    "Receipt no. {long}. Apply coupon {short} at checkout."],
"vehicle": [
    "В стояночную ведомость внесена заявка {six}, место {short}.",
    "В инструкции по ремонту указан серийный номер токарного станка {alpha}.",
    "Акт приёма оборудования\nрег. номер протокола {ten} / дата {date}",
    "Замечания к осмотру авто\nПоказание одометра {six} км. Папка проверки № {short}.",
    "Workshop tool serial {alpha}. Scheduled inspection date {date}."],
"driver": [
    "Для аренды предъявлен купон {six}. Срок действия до {date}.",
    "В форму внесены реквизиты заказа.\nНомер заказа {six}, номер позиции {tiny}.",
    "Из скана билета извлечены два поля\nрейс;место\n{six};{tiny}",
    "Разрешение на вывоз оборудования зарегистрировано за номером {six}.",
    "Driving theory practice booklet, print reference {six}."],
"passport": [
    "Паспорт изделия {short} № {six}. Дата поверки {date}.",
    "Документы на оборудование\nКод полки {dash}, инвентарный номер {six}.",
    "Карточка прибора\nпаспорт изделия / серия | номер\n{short} | {six}",
    "Копия инструкции к станку № {six} подшита в том {tiny}.",
    "Machine manual no. {six}, series {short}. Factory code {dash}."],
"vendor": [
    "По договору поставки № {ten} получено {tiny} упаковок.",
    "При сверке по складскому штрихкоду {thirteen} обнаружен брак.",
    "Реестр поставок\nномер накладной;код изделия\n{ten};{thirteen}",
    "Для акта сверки запрошены номер поставки ({ten}) и код упаковки ({thirteen}).",
    "The agreement lists item identifier {thirteen} and batch code {ten}."],
"payroll": [
    "За обслуживание станка согласована плата {short} рублей в месяц.",
    "В карточке изделия цена указана как «{short} EUR». Инвентарный номер {eleven}.",
    "Свод начислений за аренду\nНомер договора   Сумма в рублях\n{twelve}   {short}",
    "Приложение к договору\nСтоимость аренды составляет {short} руб. за месяц.",
    "Rent was GBP {short} per month. Equipment serial number {twelve}."],
}

NOTES = (
    (("Отметка поставлена.", "Отметка не поставлена."),
     ("Срок согласован.", "Срок пока не согласован."),
     ("Копия приложена.", "Копия не приложена."),
     ("Правки приняты.", "Правки ещё не приняты."),
     ("Дубликат требуется.", "Дубликат не требуется.")),
    (("Copy attached.", "Copy not attached."),
     ("Review complete.", "Review not complete."),
     ("The draft is final.", "The draft is not final."),
     ("Approved.", "Not approved."),
     ("The form is ready.", "The form is not ready.")),
)


def noise(rng):
    def digits(n):
        return str(rng.randrange(10**(n-1), 10**n))
    lengths = dict(tiny=3, short=4, six=6, nine=9, ten=10, eleven=11,
                   twelve=12, thirteen=13, long=16, twenty=20)
    vals = {k: digits(n) for k,n in lengths.items()}
    vals.update(dash=digits(3)+"-"+digits(3), build=f"2.{digits(2)}.4.{digits(2)}",
                date=f"{rng.randint(1,28):02}.{rng.randint(1,12):02}.2025",
                month=f"{rng.randint(1,12):02}/29",
                xy=f"{digits(2)}.{digits(2)}, {rng.randint(12,75)}.{digits(2)}",
                alpha="TXXFIX4R2"+digits(8))
    return vals


def message(template, values, rng, english, negate):
    note = rng.choice(NOTES[english])[negate]
    pattern = note+"\n"+template if rng.randrange(2) else template+"\n"+note
    text, spans, pos = "", [], 0
    for hit in re.finditer(r"\{([a-zA-Z])\}", pattern):
        text += pattern[pos:hit.start()]
        key = hit.group(1)
        val = values[key]
        spans.append(dict(type=LABEL[key], start=len(text), end=len(text)+len(val)))
        text += val
        pos = hit.end()
    text += pattern[pos:]
    assert "{" not in text and "}" not in text
    assert max(map(len, text.expandtabs(8).splitlines())) <= 120, len(text)
    assert len(text.splitlines()) <= 12
    return text, spans


def generate():
    rng = random.Random(SEED)
    result = []
    for topic, forms in BRIEFS.items():
        for variant, form in enumerate(forms):
            family = f"{topic}/{variant+1}"
            for rep in range(6):
                if rep < 4:
                    vals = fields(variant + 5*rep)
                    template = form
                else:
                    vals = {}
                    template = CONTROLS[topic][variant].format(**noise(rng))
                text, entities = message(template, vals, rng, variant == 4, rep % 2)
                result.append(dict(id=f"x{rng.getrandbits(64):016x}", family=family,
                                   text=text, entities=entities))
    rng.shuffle(result)
    return result


def serialize(rows):
    return "".join(json.dumps(r, ensure_ascii=False, sort_keys=True)+"\n" for r in rows).encode()


def manifest(rows):
    assert len(set(r['id'] for r in rows)) == len({r['text'] for r in rows}) == len(rows) == 450
    words = re.compile(r"\b(?:не|not)\b", re.I)
    classes, values, balance, groups = Counter(), set(), Counter(), Counter()
    for r in rows:
        t = r["text"]
        start = 0
        neg = bool(words.search(t))
        active = bool(r["entities"])
        balance[f"entities_{int(active)}_negation_{int(neg)}"] += 1
        groups[r["family"],active,neg] += 1
        for e in r["entities"]:
            s,b,c = e["start"],e["end"],e["type"]
            assert start <= s < b <= len(t)
            v = t[s:b]
            assert v == v.strip() and "\n" not in v
            classes[c] += 1
            values.add((c," ".join(v.casefold().split())))
            start=b
    assert set(classes) == set(LABEL.values()) and len(classes) == 51
    assert set(classes.values()) == {20} and len(values)==1020
    assert len(groups)==300 and all(n == (2 if present else 1) for (_,present,_),n in groups.items())
    data = serialize(rows)
    return dict(generated_jsonl_sha256=hashlib.sha256(data).hexdigest(),
                source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                documents=len(rows), seed=SEED, negative_documents=sum(not r['entities'] for r in rows),
                topics=len(BRIEFS), families=len({r['family'] for r in rows}),
                entities=sum(classes.values()), unique_typed_values=len(values),
                class_counts=dict(classes), negation_balance=dict(balance),
                english_briefs=sum(r['family'].endswith('/5') for r in rows),
                nbsp_documents=sum(NB in r['text'] for r in rows),
                max_line_codepoints=max(len(s) for r in rows for s in r["text"].splitlines()),
                max_lines=max(len(r["text"].splitlines()) for r in rows),
                annotation="Synthetic, scripted once, no inference. Identities and identifiers are fictitious.")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    folder = parser.parse_args().out
    rows = generate()
    meta = manifest(rows)
    folder.mkdir(parents=True, exist_ok=True)
    with (folder/"cross.jsonl").open("xb") as f:
        f.write(serialize(rows))
    with (folder/"cross-manifest.json").open("x", encoding="utf-8") as f:
        print(json.dumps(meta, ensure_ascii=False, indent=2, sort_keys=True), file=f)
