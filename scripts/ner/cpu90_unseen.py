"""Independent offline control for text and raster evaluation.

Generate with python scripts/ner/cpu90_unseen.py OUTPUT_FOLDER. The --verify
flag rebuilds in memory and checks both files. No images or weights are read.
"""
from collections import Counter, defaultdict
from datetime import date
import argparse
import hashlib
import json
from pathlib import Path
import random
import re

GUIDE = Path(__file__).resolve().parents[2] / "extracted/docs/classes.md"
SEED = 49635171
# Class codes are enumerated explicitly to make changes to the guide visible.
TYPES = dict(zip(
    """last first middle dob town user pass key city road house postal country
    area savings card secret pin until route bank current clearing foreign swift
    purse vehicle pts plate motor dcode did pcode pid issued dept firm branch
    corp tax reg pension job wage mail call ip mac link session point""".split(),
    """ФАМИЛИЯ ИМЯ ОТЧЕСТВО ДАТА_РОЖДЕНИЯ МЕСТО_РОЖДЕНИЯ ЛОГИН ПАРОЛЬ ТОКЕН ГОРОД
    УЛИЦА ДОМ_КВАРТИРА ИНДЕКС СТРАНА МЕСТОПОЛОЖЕНИЕ СЧЕТ КАРТА_PAN КАРТА_CVV КАРТА_PIN
    КАРТА_СРОК БИК БАНК РАСЧЕТНЫЙ_СЧЕТ КОРР_СЧЕТ IBAN SWIFT ЭСП VIN ПТС ГОСНОМЕР ОСАГО
    ВУ_СЕРИЯ ВУ_НОМЕР ПАСПОРТ_СЕРИЯ ПАСПОРТ_НОМЕР ПАСПОРТ_КЕМ_ВЫДАН
    ПАСПОРТ_КОД_ПОДРАЗДЕЛЕНИЯ ОРГАНИЗАЦИЯ ОТРАСЛЬ ИНН_ЮЛ ИНН_ФЛ ОГРН СНИЛС
    ДОЛЖНОСТЬ ЗАРПЛАТА EMAIL ТЕЛЕФОН IP MAC URL COOKIE ГЕОЛОКАЦИЯ""".split(), strict=True))


def select(items, index):
    items = items.split(";")
    if len(items) != 20:
        raise ValueError(f"{items[0]} inventory length {len(items)}")
    return items[index]


def append_digit(base, weights):
    s = sum(int(v)*int(w) for v, w in zip(base, weights, strict=True))
    return base + str(s % 11 % 10)


def produce(i):
    rng = random.Random(SEED * 211 + i)
    def digits(n):
        return "".join(rng.choices("0123456789", k=n))

    def item(options):
        return select(options, i)

    def format_date(d):
        month = "января февраля марта апреля мая июня июля августа сентября октября ноября декабря".split()[d.month-1]
        return [d.isoformat(), d.strftime("%d.%m.%Y"), f"{d.day} {month} {d.year}",
                d.strftime("%d/%m/%Y"), d.strftime("%d-%m-%Y")][i % 5]

    root = "dusk brine ash rim stone coral foal lark oat spruce thread walnut clay mint copper soot pond cedar spice prism".split()[i]
    place = "Клестогрудск Берёзоврат Лепестковье Наливной Расписной Горностайкино Ивокрай Лестоустье Портовое Оловоборск Цветополь Крылоцветово Морошевск Маковель Зимолесье Сугробовск Крапинка Ситцеречье Дождевица Лоцманск".split()[i]
    town = item("с. Парусная Падь;д. Иголки;Яркоозёрск;пос. Дымный Берег;ст. Луговая Марка;г. Хвойнополь;Ельчатый;село Красные Утки;Ветролужье;г. Мельничный Мыс;Зорестан;Бронзолесье;д. Синяя Тропка;Остродольск;г. Слободной Клин;Утёсово;Лавандин;посёлок Архивный;хутор Мятный;село Липовый Час")
    org = item("Сфера абажуров;Щегол и плот;Брызги лета;Новые косяки;Катушка ветра;Чечевичная грань;Вешнее окно;Барабан и веник;Небесный молот;Светлая кромка;Мохнатая скала;Первый эскиз;Пряжа залива;Перламутровый куб;Ямка и сад;Кофе в мае;Мелодия террас;Компот и спицы;Шорох зимы;Янтарная бирка")
    fin = item("Этюд Резерв;Банк Тень Горы;Океан Вклад;Банк Двери;Золотая Проба;Лесная Миля;Мир Грив;Сетка Банк;Ковш Капитал;Ярус-Ресурс;Финанс Пастель;Полночь Банк;Крылатый Банк;Охра Депозит;Устав Берег;Первый Чертёжный;Северная Чашка;Банк Пруд;Стамеска Кредит;Кузов Банк")
    day = date(1963 + 2*i, 1 + (7*i) % 12, 1 + (13*i) % 28)
    ss = digits(9)
    check = sum((9-j)*int(x) for j,x in enumerate(ss)) % 101 % 100
    inn10 = append_digit("9998"+digits(5), [2,4,10,3,5,9,4,6,8])
    inn11 = append_digit("9998"+digits(6), [7,2,4,10,3,5,9,4,6,8])
    inn12 = append_digit(inn11, [3,7,2,4,10,3,5,9,4,6,8])
    reg = "1" + str(10+i%15) + "99" + digits(7)
    pan = "9908" + digits(11)
    check_pan = sum(sum(divmod(int(ch)*(1+j%2), 10)) for j,ch in enumerate(pan,1))
    pan += str(-check_pan % 10)
    iban = "00000000" + digits(10)
    iban = f"DE{98 - int(iban+'131400') % 97:02d}{iban}"
    # Fictional survey sites near the respective countries. Vary notation.
    lat, lon = [(14.71,-15.10), (39.51,21.46), (-32.49,-56.48), (61.51,15.10),
                (41.51,75.72), (28.30,83.47), (47.60,14.01), (27.02,2.38),
                (58.61,25.72), (9.21,7.19), (27.50,90.34), (49.74,6.11),
                (39.42,33.18), (52.19,5.63), (34.17,9.42), (55.51,23.91),
                (8.58,-80.35), (-1.90,29.89), (-9.29,-50.51), (22.81,-102.32)][i]
    lat += rng.uniform(-0.02, 0.02)
    lon += rng.uniform(-0.02, 0.02)
    point = f"{lat:.6f}, {lon:.6f}"
    if i % 2:
        point = f"{abs(lat):.5f} {'N' if lat > 0 else 'S'} {abs(lon):.5f} {'E' if lon > 0 else 'W'}"
    v = dict(
        last="Ночецветова Дымокрайнова Вересокова Кедролесова Розоборова Лентоглазова Жёлуднева Чеканопольская Моховикова Вишнелистова Яхтоглазова Голубоцветова Цветовейская Гранитова Бумагина Листодумова Колоколёва Лебеднёва Дождесветова Морецкая".split()[i],
        first="Тамара Варвара Дарья Галина Ирина Алёна Полина Жанна Яна Кристина Елизавета Людмила Оксана Лидия Анастасия Ульяна Элина Анна Надежда Вера".split()[i],
        middle="Олеговна Михайловна Романовна Андреевна Тарасовна Игоревна Ильинична Петровна Семёновна Александровна Максимовна Анатольевна Дмитриевна Юрьевна Глебовна Сергеевна Аркадьевна Владимировна Алексеевна Григорьевна".split()[i],
        dob=format_date(day), town=town, country=item("Сенегал;Греция;Уругвай;Швеция;Кыргызстан;Непал;Австрия;Алжир;Эстония;Нигерия;Бутан;Люксембург;Турция;Нидерланды;Тунис;Литва;Панама;Руанда;Бразилия;Мексика"),
        city=["г. ", "город ", "", "г."][i%4] + place,
        road=item("Льняной спуск;Тропинка мастеров;Парусная ул.;пер. Бирюзовых Фонарей;Кленовая линия;ул. Тёмной Глины;Сонная набережная;наб. Медного Озера;пр-д Такелажников;ул. Плодовых Мхов;Песчаный переулок;Снежный бульвар;пр-т Цветных Полос;Бумажная улица;ул. Голубых Страниц;пл. Весенних Игр;Резцовый тупик;переулок Орлиных Гнёзд;ул. Тёплой Сосны;проспект Дальних Земель"),
        house=[f"дом {i+14}, кв. {37+i}", f"д. {i+1}Б, оф. {19+i}", f"д. {90-i}, корп. 1, кв. {141-i}",
               f"дом {i+17}, помещение {28+i}", f"д. {2*i+1}/2, квартира {60+i}"][i%5],
        area=item("Степная область;Вязовский округ;Озёрный район;Дымчатый залив;перевал Заводных Часов;Отвесные скалы;Роща восьми лип;Южнокаменский район;Цаплевый остров;Сланцевый край;Грачёвский округ;Ветряной хребет;холм Пряных Трав;Лесная низина;Нефритовый район;Озёрный уступ;Заливная долина;плато Второй Звезды;Звенящий бор;Узелковая область"),
        point=point,
        postal=f"08{digits(4)}", user=f"{root}.unit_{i+61}",
        key=f"ex_demo_{rng.getrandbits(108):027x}", link=f"https://unit-{root}.invalid/view?k={i+11}",
        session=f"demo_auth={root}_{rng.getrandbits(60):015x}",
        ip=f"2001:db8:{671+i:x}::1" if i%2 else f"198.51.100.{140+i}",
        mac=("-" if i%2 else ":").join(["02","C8","1E","7D","B2",f"{93+i:02X}"]),
        mail=f"box.{root}{i+81}@post.example.invalid", call=f"+1 415 555 01{48+i}" if i%2 else f"+44 1632 960 {490+i}",
        card=["", " ", "-", " "][i%4].join(re.findall("....",pan)),
        secret=f"{600+i*7}", pin=digits(4),
        until=f"{day.month:02d}" + ("/" if i%2 else ".") + (str(2030+i//4) if i%3 else str(30+i//4)),
        bank=("АО КБ" if i%2 else "ПАО Банк") + f" «{fin}»",
        savings="40817978"+digits(12), current="40702978"+digits(12),
        route="0498"+digits(5), clearing="30101810"+digits(12),
        foreign=(" " if i%3 else "").join(re.findall(".{1,4}",iban)),
        swift="ZY"+chr(65+i)+"CDE2V"+("XXX" if i%2 else ""),
        purse="410-"+digits(10), vehicle="ZTXPAK47"+digits(1)+"NV"+digits(6),
        pts=("164"+digits(12)) if i%2 else f"{13+i} КТ {digits(6)}",
        plate=f"К{532+i}ТС"+([" ", "-", ""][i%3])+str(42+i),
        motor=["МММ-", "ХХХ № ", "РРР "][i%3]+digits(10),
        dcode=f"{41+i} АХ" if i%3 else f"{41+i} {i+37}", did=digits(6),
        pcode=f"{17+i} {1+i:02d}", pid=digits(6),
        issued=f"Отделением по вопросам миграции по г. {place}", dept=f"{789+i}-{digits(3)}",
        firm=["ООО","АО","ЗАО","ОАО"][i%4]+f" «{org}»",
        branch=item("пошив спецодежды;театральная деятельность;разработка игр;озеленение;перевод и локализация;выпуск тары;дизайн интерьера;изготовление мебели;производство оптики;доставка продуктов;бытовые услуги;монтаж подъемников;интернет-торговля;добыча песка;строительство дорог;ремонт часов;послепечатные услуги;изготовление вывесок;техническое испытание материалов;обработка кожи"),
        job=item("оператор печатного станка;финансовый контролёр;наладчик оборудования;музыкальный руководитель;секретарь;бизнес-аналитик;кладовщик;главный энергетик;инженер по сметам;переводчик;куратор выставок;закройщик;начальник цеха;управляющий салоном;техник по ремонту;экспедитор;кадровый инспектор;учётчик;директор студии;бухгалтер по расчёту зарплаты"),
        wage=[f"{81+i} 400 руб./мес.", f"{2900+i*15} EUR в месяц", f"{72000+i*780} ₽ в месяц", f"{80+i} 200 рублей ежемесячно"][i%4],
        corp=inn10, tax=inn12, reg=reg+str(int(reg)%11%10),
        pension=f"{ss[:3]}-{ss[3:6]}-{ss[6:]} {check:02d}",
        version=f"198.51.100.{140+i}", line=f"{41+i:02d}:{i+1:02d}:15:08:05:01",
        delta=f"-{10+i}.{digits(4)}, -{151+i}.{digits(4)}",
        sku=f"XTR-{root.upper()}-{710+i}", tag=digits(7),
    )
    v["pass"] = f"Dm!{root}{digits(3)}=Z"
    assert set(TYPES) <= set(v)
    return v


# The left and right sides share a setting and split group. An @ field
# is annotated; a $ field is printed as a non-entity in its own context.
# "|" is an explicit line boundary. Longer lines wrap on atom boundaries.
SCENES = """
roster
Вторую строку в ведомости прошу оставить за мной.|Я @first @middle @last, родилась @dob. Паспорт @pcode @pid. ~ Во второй строке ведомости стоит дата проведения ярмарки $dob.|По ней найдите пропуск на оборудование, серия $pcode, номер $pid.
The guest booked under @last, @first @middle. Her date of birth is @dob.|Russian passport @pcode, no. @pid. Handled on arrival. ~ The venue opened on $dob. A copy of the venue hire permit is in box $sku.|Paper admission voucher: $pcode $pid.
— Для заезда вы про какой паспорт спрашивали?|— Внутренний: @pcode № @pid. В нём @last @first @middle, дата рождения @dob. ~ — Привезёте бумажные билеты на открытие?|— Первый концерт прошёл $dob. Остался корешок билета $pcode № $pid.
В списке гостей нет моей строки.|@last @first @middle / род. @dob|Серия паспорта @pcode, номер @pid. Внесите до вечера. ~ В списке нет номера заявки $tag. Конференция состоялась $dob.|Квитанция за аренду оборудования $pcode № $pid.
Please return this slip to its owner.|Passport series @pcode, number @pid|Holder @first @middle @last (born @dob). ~ Please return this slip to the archive.|Ticket series $pcode, ticket number $pid. The original paper was printed on $dob.

origin
Справка для кадров. Уроженка населённого пункта @town.|Паспорт выдан @issued. Справа в окошке код подразделения @dept. ~ Вложение к справке. Рисунок с кодом $dept соответствует обложке.|В типографии его зарегистрировали под номером $tag.
The birthplace line reads “@town”. Under passport issuer I see “@issued”.|The issuing unit code is @dept. Could you check the stamp? ~ The stamp lists the page size and printer setting $dept.|The stockroom reference for the red cover is $sku.
В карточке место рождения стоит отдельно: @town.|Из паспорта перенесли «кем выдан» — @issued, код подразделения @dept. ~ В карточке выставки приведён индекс иллюстрации $dept.|Под ним помещена дата первой публикации $dob.
— Что писать по-английски? — Ничего не переводите.|Место рождения: @town. Паспорт выдан @issued, код органа @dept. ~ — Что делать с кодом иллюстрации $dept?|— Не переводите в число, дефис должен сохраниться. Макет $sku.
Из заявления на визу выписали три строки:|где родилась — @town|орган выдачи внутреннего паспорта — @issued|код подразделения — @dept ~ Из перечня приложений выписали две строки:|номер образца бумаги — $dept|номер макета — $tag

staff
Вчера подписала договор с @firm. Моя должность — @job.|За полный месяц положен оклад @wage. Основной вид деятельности фирмы: @branch. ~ Вчера подписала договор на зал. За аренду просят $wage.|Тема первого занятия по лексике — многозначность. Разберите слово «курс».
At @firm the main business is @branch. My new job title is “@job”.|The offer states a salary of @wage. ~ The translation exercise includes “$job” as a vocabulary entry.|The equipment lease, including maintenance, costs $wage.
Вакансию уже закрыли, в бухгалтерию передали карточку:|работодатель @firm, отрасль — @branch|сотрудник @first @last, должность @job|заработная плата @wage ~ Открыли соседнюю аудиторию для языкового курса.|В упражнении № $tag надо просклонять «$job». Стоимость курса $wage.
Не меняйте запись «@job», это моя должность в @firm.|В выписке отрасль «@branch», по договору мне платят зарплату @wage. ~ Не меняйте кавычки вокруг «$job», это словарная статья.|За доступ ко всей базе текстов берут $wage.
Перешла в @firm на позицию «@job».|Сфера компании — @branch. По трудовому договору оклад @wage. ~ Перешла в соседний корпус. Вся группа платит за прокат станков $wage.|Номер договора проката $tag остался прежним.

renewal
При повторной оплате попросили реквизиты. С карты переписала:|номер @card, до @until, проверочный код @secret. ~ При повторном оформлении билетов введите код брони $card.|На стойке назовите очередь $secret.
In the payment window the card ending date shows @until.|Above that, card number @card. The CVV underneath reads @secret. ~ In the delivery window the order number shows $card.|The small caption underneath says shelf $secret.
Подтверждаю замену карты. У новой номер @card, действует по @until.|Код CVC2 для неё @secret. ~ Подтверждаю замену пропуска. У нового штрихкод $card.|Партия $secret. Вахта выдаёт пропуска по будням.
Чек пока не нужен. Для тестовой карты @card поставьте|срок действия @until и CVV2 @secret, как на обороте. ~ Чек пока не нужен. Для накладной $card проставьте номер раздела $until.|В графе количества должно стоять $secret.
Card details scanned at checkout: PAN=@card; expiration=@until; CVC=@secret.|Receipt sent to @mail. ~ Scanned at checkout: loyalty coupon $card; lane $secret.|Scanner firmware build $version.

kiosk
В окошке ввожу логин @user и пароль @pass.|Следующий экран просит постоянный PIN банковской карты @pin. ~ В окошке ввожу код из сообщения для подтверждения заказа $pin.|Следующий экран показывает результат операции $tag.
The booth requires a card PIN (@pin) for the withdrawal.|The separate site accepts username @user and password @pass. ~ The booth provided a collection ticket ($pin) for the parcel.|The receipt gives the catalog number $sku and shipping batch $tag.
Выдали памятку. Вход под @user, исходный пароль «@pass».|Для карты в конверте напечатан ПИН-код @pin. ~ Выдали памятку. Номер бланка $pin, индекс издания $dept.|В конверте лежит квитанция о приёме пакета.
В приложении пароль @pass не подошёл, логин @user тот же.|На обороте вкладыша из конверта указан PIN банковской карты — @pin. ~ В приложении не сработал одноразовый код подтверждения покупки $pin.|Скриншот приложили к обращению $tag.
Вопрос по инструкции к терминалу. Для личного кабинета указан пользователь @user,|пароль @pass, а для банкомата отдельно написан PIN карты @pin. Это так? ~ Вопрос по инструкции к терминалу. Для версии $version на заставке написано|«Нажмите $pin, чтобы распечатать копию талона». Оставить эту фразу?

incident
Проверяли страницу @link. В запрос ушли cookie @session и токен @key.|Скопировала обе строки из отладчика. ~ Проверяли сборку $version. В журнал ушли код трассировки $key|и параметры окна layout=horizontal, size=small.
Incident export|referrer = "@link"|authorization = "Bearer @key"|session cookie = "@session" ~ Incident export|release = "$version"|trace id = "$key"|display preference = "sidebar=wide"
При загрузке @link потребовался ключ API: @key.|Из браузера передали сессионную пару @session. ~ При загрузке сборки $version записали номер работы $tag.|Из приложения передали два параметра печати copies=3, orientation=portrait.
Для повторения сбоя не хватает снимка экрана.|Адрес @link, ключ доступа @key. Cookie сеанса: @session. ~ Для повторения сбоя не хватает снимка экрана.|Версия $version, журнал задачи $key. Настройка цвета: theme=dark.
Could you remove the session cookie @session from the example?|It was sent to @link along with the access token @key. ~ Could you remove the line print_mode=short from the example?|It was added to build $version along with the job reference $key.

return
Для обратной отправки пишите на коробке индекс @postal.|Дальше @city, @road, @house. Получу лично. ~ Для возврата пишите на коробке номер заявки $postal.|Дальше следует штрихкод отправления $savings. Приём по талону.
The parcel came back. Please reprint the label in this order:|@house, @road|@city, @postal ~ The parcel came back. Please reprint the inventory sticker:|handling code $postal|tracking reference $current
Наш адрес для писем теперь такой: @postal, @city, @road, @house.|Письма открываю по пятницам. ~ Наш номер в очереди на печать теперь $postal.|Подшивка номер $pid, тираж $secret экземпляров.
Проверьте, чтобы адрес не обрезался после улицы.|@city, @road, @house, индекс @postal. ~ Проверьте, чтобы артикул $sku не обрезался после дефиса.|Под ним требуется вывести номер лота $postal.
В квитанции о доставке указано:|куда — @city, @road|дом и помещение — @house|почтовый индекс — @postal ~ В квитанции о приёме указано:|номер бандероли — $savings|номер упаковочного листа — $postal

field
Страна в маршрутной карточке — @country. В графе местоположения стоит «@area».|Координаты контрольной точки: @point. ~ В маршрутной карточке приведены высоты двух отсечек: $pin и $secret метров.|Номер документа $pid, редакция $version.
Field notebook. Country: @country. Site: @area.|The GPS reading for the marker was @point. ~ Field notebook. Sample: $sku. Two weight differences in mg: $delta.|The reading was taken on $dob.
— Как отмечен участок съёмки?|— Местоположение @area, страна @country. На навигаторе @point. ~ — Чем отмечен комплект для съёмки?|— Маркировка $sku на футляре, номер партии $postal на вкладыше.
В исходной карте нет масштаба. Подпись «@area» относится к месту наблюдения.|Страна — @country, широта и долгота — @point. ~ В исходной карте нет масштаба. Размеры листа в пикселях $pin на $secret.|Пара смещений рамки в миллиметрах: $delta.
Attach the point @point to the survey.|It should appear beside @area on the map. Country recorded as @country. ~ Attach the measurement report to the survey.|The two calibration residuals are $delta. Test run $tag.

reimbursement
Для компенсации попросили личный ИНН @tax и СНИЛС @pension.|Перечисление будет на мой банковский счёт @savings. ~ Для компенсации попросили квитанцию $tax и акт сверки $tag.|Система зарегистрировала поступление под номером $savings.
I sent my personal tax number (ИНН @tax) with my SNILS @pension.|Please pay the allowance into my individual account @savings. ~ I sent the equipment invoice $tax with the delivery receipt $tag.|Please quote the payment transaction id $savings when replying.
Расходы на дорогу вернули. Из заявления:|получатель @last @first @middle|ИНН физлица @tax|СНИЛС @pension|лицевой счёт @savings ~ Расходы на дорогу сверили. Из реестра чеков:|кассовый чек $tax|транзакция $savings|серийный номер аппарата $sku
Банковская карта для возврата не нужна, достаточно счёта физлица @savings.|Прикладываю свой СНИЛС @pension и ИНН @tax. ~ Фотография для возврата не нужна. Укажите номер покупки $tax.|Из письма скопируйте код операции возврата $savings.
Подрядчица сверила реквизиты: ИНН @tax, личный счёт @savings.|Ниже под заголовком «страховой номер индивидуального лицевого счёта» стоит @pension. ~ Сверили реквизиты накладной. Товарный штрихкод $tax, номер копии $tag.|В нижней строке номер пересылки $savings.

register
Завели карточку контрагента. Для @firm внесли ИНН @corp и ОГРН @reg.|Расчётный счёт для оплаты @current. ~ Завели карточку товара. На этикетке штрихкод $reg и артикул $corp.|Инвентарный код из старой базы $current.
For the company filing we used tax number @corp and registration number (ОГРН) @reg.|The business settlement account is @current. ~ For the print run we used the book number $corp and the barcode $reg.|The order confirmation includes a shipping reference $current.
На последней странице договора у поставщика р/с @current.|Проверьте по выписке организацию: ОГРН @reg, ИНН @corp. ~ На последней странице каталога постер с товарным кодом $reg.|Проверьте заказ $corp и номер отправления $current.
Реквизиты организации не менялись: ОГРН @reg, налоговый номер ИНН @corp.|Для перевода повторю расчётный счёт @current. ~ Артикул $corp не менялся, новый штрихкод $reg.|Бронь на пересылку $current действительна ещё неделю.
Реестр поставщиков, фрагмент|название;ИНН юрлица;ОГРН;расчётный счёт|@firm ; @corp ; @reg ; @current ~ Реестр поставок, фрагмент|номер вагона;штрихкод;номер отгрузки|$corp ; $reg ; $current

routing
В платёжке выбран банк @bank с БИК @route.|В поле корреспондентского счёта стоит @clearing. Оставить? ~ В платёжке указан номер уведомления $route.|В истории поступлений нашёл код операции $clearing. Оставить?
Wire summary: the receiving bank is @bank.|Local routing number (БИК): @route. Correspondent account: @clearing. ~ Purchase summary: invoice $route, transaction $clearing.|The last line is an internal batch reference $sku.
Куда ушёл перевод? Из квитанции читается:|Банк — @bank|БИК — @route|Кор/сч — @clearing ~ Когда ушёл перевод? Из квитанции читается:|Дата — $dob|Подтверждение платежа — $route|Операция в реестре — $clearing
В письме не хватает суммы. Привожу блок банка: @bank,|к/с @clearing, БИК @route. ~ В письме не хватает суммы. Привожу данные чека: фискальный признак $route,|номер заказа в приложении $clearing.
По коду БИК @route нашли @bank.|К нему в справочнике привязан корсчёт @clearing. ~ По коду $route нашли ведомость от $dob.|К ней в справочнике привязан акт пересчёта $clearing.

remit
В переводе за обучение проверьте вот что:|международный номер счёта @foreign и SWIFT получателя @swift. ~ В описи оборудования проверьте вот что:|модель проектора $swift и номер гарантийного талона $tag.
The remittance failed. Try IBAN @foreign and BIC @swift.|I copied them from the tuition bill. ~ The engraving failed. Try product code $swift and batch $tag.|I copied them from the packaging.
Счёт в другой стране, поэтому сначала выбрали SWIFT @swift.|После этого форма приняла IBAN @foreign. ~ Серия картриджа указана на корпусе: $swift.|После замены внесли в журнал заводской номер $vehicle.
Если платёж ещё не прошёл, сопоставьте IBAN @foreign с кодом SWIFT @swift. ~ Если отправка ещё не прошла, сопоставьте артикул $swift с кодом партии $dept.
Invoice footer|Bank identifier SWIFT/BIC / @swift|Beneficiary IBAN / @foreign ~ Shipping label|Model identifier / $swift|Production run / $sku

ownership
У машины два комплекта ключей. ПТС @pts лежит в первом конверте.|Сверили VIN @vehicle, на кузове табличка с госномером @plate. ~ У станка два комплекта ключей. Наклейка с заводским номером $vehicle|лежит в конверте вместе с гарантийным талоном $pid.
The vehicle title (ПТС) number is @pts. The plate reads @plate.|VIN from the chassis: @vehicle. ~ The warehouse lift carries factory code $vehicle.|Its inspection sticker reads $pid and expires on the date shown below.
Ставим на учёт. Госномер уже выдали: @plate.|В ПТС @pts у нас VIN @vehicle. ~ Ставим стеллаж на баланс. Метка секции $plate.|В накладной у нас товарная позиция $vehicle.
Ошибка не в VIN @vehicle, а в цвете. В ПТС @pts указан белый.|Госномер сохранили @plate. ~ Ошибка не в артикуле $vehicle, а в цвете. В заказе $tag указан белый.|Ячейку на складе сохранили $plate.
Выдержка из акта осмотра:|регистрационный знак @plate|идентификатор VIN @vehicle|документ на автомобиль (ПТС) @pts ~ Выдержка из акта осмотра оборудования:|индекс серии $plate|заводской серийный номер $vehicle|акт № $tag

insurance
Пришлось заново вписать в ОСАГО @motor данные водительских прав:|серия @dcode, номер @did. ~ Пришлось заново внести данные билета на экскурсию: серия $dcode, номер $did.|Рядом записали идентификатор заказа $corp.
The rental desk asked for driving licence @dcode / @did.|I also showed the OSAGO policy @motor. ~ The rental desk printed a voucher $dcode / $did.|A copy of the receipt is stored under confirmation number $corp.
Заявление к полису ОСАГО @motor|Добавить водителя @first @last, ВУ @dcode № @did. ~ Заявление к брони $corp|Добавить место в зал по билету $dcode № $did.
Изменение не отразилось. Полис ОСАГО @motor тот же.|В водительском удостоверении номер @did, серия @dcode. ~ Изменение не отразилось. Бронь $corp та же.|На выданном купоне номер $did, серия $dcode.
Продлили страховку, пришёл новый полис ОСАГО: @motor.|В строке «Водительское удостоверение» напечатано @dcode @did. ~ Продлили абонемент, пришёл новый номер заказа $corp.|В строке «Серия и номер квитанции» напечатано $dcode $did.

wallet
По вопросу привязки кошелька просили написать на @mail или набрать @call.|Мой номер ЭСП @purse. Жду звонка с утра. ~ По вопросу возврата просили прислать номер заказа $purse.|В системе он отмечен как выданный по талону $tag.
The wallet statement lists electronic payment instrument no. @purse.|The contact details on file are @mail and @call. ~ The statement lists order reference $purse and shipping batch $tag.|A note below says the goods were collected on $dob.
— С какого ящика писали? — @mail. Для связи оставляла номер @call.|Речь о платёжном средстве, в договоре оно идёт как ЭСП № @purse. ~ — Что указано вверху? — Номер заявки $purse и дата $dob.|Речь о возврате платы за экскурсию по квитанции $tag.
Письмо с @mail не доставлено. В теме был номер электронного средства платежа @purse.|Перезвоните, пожалуйста, на @call. ~ Уведомление о доставке не пришло. В теме был трек посылки $purse.|Повторно отправьте квитанцию номер $tag.
Отрывная часть заявления|Номер ЭСП: @purse|Электронная почта для чека: @mail|Телефон для ответа: @call ~ Отрывная часть заявления|Отправление: $purse|Квитанция: $tag|Стоимость пересылки в центах: $secret

interface
Подключили запасной принтер. Теперь его IP @ip, аппаратный адрес @mac.|Старую запись можно убрать. ~ Обновили прошивку принтера до версии $version.|На тестовой полосе осталась последовательность контрольных сумм $mac.
The access point issued IP address @ip to the device with MAC @mac.|This entry is from today's log. ~ The new software build is $version. The animation stops at timecode $line.|This is from the editing log.
В таблице соседей появилась новая строка:|IP-адрес / физический адрес|@ip / @mac ~ В таблице калибровки появилась новая строка:|версия ПО / отсчёт секундомера|$version / $line
Связи нет с утра. Сетевой интерфейс с MAC @mac получил адрес @ip.|Снимок загрузили на @link. ~ Звука нет с утра. Установили релиз $version.|При монтаже остановились на временной отметке $line.
DHCP lease renewed: address=@ip, client MAC=@mac.|Report mailed to @mail. ~ Patch applied: version=$version, six-byte payload=$mac.|The status preview now lists each byte separately.
"""


FIELD = re.compile(r"([@$])([a-z]+)")


def render(pattern, fields):
    text = ""
    entities = []
    for part in pattern.split("|"):
        if text:
            text += "\n"
        width = 0
        for atom in part.split():
            slots = list(FIELD.finditer(atom))
            assert len(slots) <= 1
            chunk = FIELD.sub(lambda m: fields[m[2]], atom)
            if chunk.endswith("..") and any(m[2] == "wage" for m in slots):
                # The period in the abbreviation also closes the sentence.
                chunk = chunk[:-1]
            assert ".." not in chunk
            if width and width + len(chunk) + 1 > 105:
                text += "\n"
                width = 0
            if width:
                text += " "
                width += 1
            if slots and slots[0][1] == "@":
                slot = slots[0]
                start = len(text) + slot.start()
                end = start + len(fields[slot[2]])
                entities.append(dict(start=start, end=end, type=TYPES[slot[2]]))
                assert (text + chunk)[start:end] == fields[slot[2]]
            text += chunk
            width += len(chunk)
    return dict(text=text, entities=entities)


def generate():
    cases = []
    for g, block in enumerate(SCENES.strip().split("\n\n")):
        topic, *lines = block.splitlines()
        assert len(lines) == 5
        order = list(range(20))
        random.Random(SEED+g).shuffle(order)
        for n, line in enumerate(lines):
            positive, negative = line.split(" ~ ")
            for j in range(4):
                fields = produce(order[4*n+j])
                family = f"{topic}-{n+1}"
                pos = render(positive, fields)
                assert pos["entities"]
                cases.append(dict(family=family, **pos))
                if j < 1+(g+n)%2:
                    neg = render(negative, fields)
                    assert not neg["entities"]
                    cases.append(dict(family=family, **neg))
    random.Random(SEED).shuffle(cases)
    return [dict(id=f"unseen-{k:04d}", **row) for k, row in enumerate(cases, 1)]


def describe(rows):
    guide_types = set(re.findall(r"\(\x60([^\x60]+)\x60\) \|", GUIDE.read_text(encoding="utf-8")))
    assert len(guide_types) == 51 and set(TYPES.values()) == guide_types
    assert len(rows) == len(set(row["text"] for row in rows)) == 440
    counts, unique, families = Counter(), defaultdict(set), defaultdict(set)
    empty = 0
    for row in rows:
        text = row["text"]
        assert "\t" not in text and len(text.splitlines()) <= 10
        assert all(0 < len(line) <= 105 and line == line.strip() for line in text.splitlines())
        families[row["family"]].add(bool(row["entities"]))
        empty += not row["entities"]
        prev = 0
        for span in row["entities"]:
            start, end, typ = span["start"], span["end"], span["type"]
            assert prev <= start < end <= len(text)
            val = text[start:end]
            assert val == val.strip() and "\n" not in val
            counts[typ] += 1
            unique[typ].add(val)
            prev = end
    n_unique = {key: len(vals) for key, vals in unique.items()}
    assert set(unique) == guide_types
    assert set(n_unique.values()) == {20}, n_unique
    assert len(families) == 80 and all(len(f) == 2 for f in families.values())
    assert empty == 120
    return dict(documents=len(rows), negatives=empty, families=len(families),
                entities=sum(counts.values()), classes=len(counts), class_counts=counts,
                unique_values_per_class=n_unique, seed=SEED,
                max_width=max(len(line) for row in rows for line in row["text"].splitlines()),
                max_lines=max(len(row["text"].splitlines()) for row in rows),
                notes=["Synthetic text only. Values are not validated against real registries.",
                       "20 fictional profiles reused across topics. Keep paired templates together.",
                       "Negative examples deliberately reuse strings in unrelated contexts."])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    rows = generate()
    report = describe(rows)
    data = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode("utf-8")
    report.update(generated_jsonl_sha256=hashlib.sha256(data).hexdigest(),
                  generator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  classes_sha256=hashlib.sha256(GUIDE.read_bytes()).hexdigest())
    manifest = (json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")
    if not args.verify:
        args.out.mkdir(exist_ok=True, parents=True)
    for name, blob in [("unseen.jsonl", data), ("unseen-manifest.json", manifest)]:
        path = args.out / name
        if args.verify:
            if path.read_bytes() != blob:
                raise ValueError(f"Mismatch in {path}")
        else:
            with path.open("xb") as file:
                file.write(blob)
    print(report["generated_jsonl_sha256"])


if __name__ == "__main__":
    main()
