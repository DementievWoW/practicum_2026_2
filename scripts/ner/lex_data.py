"""Build an offline Russian lexical-generalization NER pilot (no corpus rows used)."""

import argparse
import hashlib
import json
import random
import re
import unicodedata
from collections import Counter, defaultdict
from datetime import date, timedelta
from itertools import combinations
from pathlib import Path

if __package__:
    from .corpus import LABELS
else:
    from corpus import LABELS


VERSION = "ru-lex-pilot-v1"
DEFAULT_SEED = 20261215
DEFAULT_OUT = Path(__file__).resolve().parents[2] / "experiments/ner/lex-data"
SIZES = {"train": 4096, "dev": 512, "transfer": 512}
MAX_CHARS = 220
FIELDS = dict(zip(["surname", "name", "patron", "born", "origin", "city", "street", "door", "country", "loc", "issuer", "org", "industry", "job", "pay"], LABELS))
NAME_FIELDS = ("surname", "name", "patron")
CASES = ("nom", "gen", "dat", "ins")
SLOT = re.compile(r"\{([a-z]+)(?::([a-z]+))?\}")
MONTHS = ["января", "февраля", "марта", "апреля", "мая", "июня", "июля", "августа", "сентября", "октября", "ноября", "декабря"]

# Given names have explicit paradigms; surnames and patronymics use regular forms.
# No full identity, government number, or street address was sourced from a directory.
NAMES = (
    (
        ("Роман Романа Роману Романом|Кирилл Кирилла Кириллу Кириллом|Денис Дениса Денису Денисом|"
        "Лев Льва Льву Львом|Павел Павла Павлу Павлом|Глеб Глеба Глебу Глебом|"
        "Вера Веры Вере Верой|Марина Марины Марине Мариной|Дарья Дарьи Дарье Дарьей|"
        "Надежда Надежды Надежде Надеждой|Лидия Лидии Лидии Лидией|Нина Нины Нине Ниной"),
        "Ольхояров Брусничев Льнояров Озеросветов Пихтокрутов Медноключев Тростников Пёстробров",
        "Андре Евгень Степанов Валентинов Юрь Борисов",
    ),
    (
        ("Илья Ильи Илье Ильёй|Антон Антона Антону Антоном|Егор Егора Егору Егором|"
        "Матвей Матвея Матвею Матвеем|Ольга Ольги Ольге Ольгой|София Софии Софии Софией|"
        "Инна Инны Инне Инной|Яна Яны Яне Яной"),
        "Снегокрылов Чабрецов Можжевелов Ладанозёров Ситцеветров Полынноключев",
        "Викторов Артёмов Игорев Филиппов Семёнов",
    ),
    (
        ("Любовь Любови Любови Любовью|Таисия Таисии Таисии Таисией|Алёна Алёны Алёне Алёной|"
        "Руфь Руфи Руфи Руфью|Кузьма Кузьмы Кузьме Кузьмой|Фёдор Фёдора Фёдору Фёдором|"
        "Никита Никиты Никите Никитой|Савва Саввы Савве Саввой"),
        "Рябинозвонов Зимнеречев Крушинояров Дымноключев Верескоозёров Кремнегривов",
        "Ефимов Марков Миронов Денисов Аркадьев",
    ),
)

# Explicit inventories are partitioned by split, not partitioned after rendering.
LEXICONS = {
    "origin": (
        "посёлок Тальниковый Яр|село Моховое Поле|хутор Дальний Лён|деревня Медвежий Ключ|станица Белые Камни|село Звонкие Озёра",
        "село Сухая Ива|деревня Льняные Холмы|посёлок Тихий Увал|разъезд Берестовый|хутор Сивый Дол",
        "слобода Три Вяза|деревня Клёновый Плёс|хутор Слепая Речка|посёлок Вересковый Уступ|село Вешние Кручи",
    ),
    "city": (
        "Медноключевск|Тальнореченск|Мохогорск|Яроветр|Льнополь|Тростинск|Пихтовежск|Синичьегорск",
        "Пеплоозёрск|Камышевежск|Сланцереченск|Берестополь|Ледоключинск|Полынноград",
        "Клёнореченск|Верескополь|Кремнегорск|Вязовежск|Сланцегривск|Мшаноключинск",
    ),
    "street": (
        "Тальниковая|Медноключевая|Ковыльная|Льнопрядильная|Мостовая|Керамическая|Пихтовый Яр|Нижняя Синичья",
        "Ледоходная|Полынный Спуск|Сланцевая|Берестовая|Камышовый Вал|Ситцевая",
        "Кремнёвый Спуск|Вязовая Дуга|Клёновый Плёс|Крушиновая|Мшистый Вал|Вересковый Проезд",
    ),
    "country": (
        "Казахстан|Сербия|Монголия|Армения|Индия|Чили|Норвегия|Португалия|Грузия|Канада",
        "Болгария|Япония|Кыргызстан|Мексика|Греция|Словакия|Латвия|Уругвай",
        "Босния и Герцеговина|Новая Зеландия|Узбекистан|Эквадор|Эстония|Вьетнам|Кипр|Коста-Рика",
    ),
    "loc": (
        "за стойкой выдачи|в северном тамбуре|у стеллажа с картами|на площадке между этажами|в дальнем зале|у ворот со стороны сквера",
        "у окна возврата|под лестничным пролётом|в пристройке за лифтом|в нише напротив кассы|за внутренней проходной",
        "под навесом у пандуса|в боковом кармане двора|за дверью с матовым стеклом|у второго турникета|в переходе над путями",
    ),
    "issuer": (
        ("бюро документов Тальникового округа|отдел удостоверений Льняного округа|паспортная служба Пихтовежска|"
        "управление документов Медного Яра|паспортное бюро Тростинска|отдел учёта Мохового Поля"),
        ("отделение удостоверений Берестовой волости|служба документов Сланцевой гряды|паспортный сектор Пепельного края|"
        "бюро удостоверений Камышевого берега|отдел документов Ситцевой слободы"),
        ("ведомство удостоверений Вязовой дуги|паспортное окно Мшаного округа|документный отдел Кремнёвой гряды|"
        "бюро паспортов Вешних Круч|сектор удостоверений Клёнового Плёса"),
    ),
    "industry": (
        ("переработка древесины|упаковочное производство|грузовая логистика|приборостроение|ремонт трамваев|"
        "выращивание льна|оптовая торговля|сборка насосов|книжное дело|молочное производство"),
        "аквакультура|гальваника|производство красителей|промышленная вентиляция|музейное дело|литейное производство|городское озеленение",
        ("порошковая металлургия|судовой ремонт|переработка стеклобоя|протезирование|производство мембран|"
        "холодильная техника|наземное обслуживание рейсов|восстановление почв"),
    ),
    "job": (
        ("инженер по оснастке|мастер участка|оператор линии|кладовщик|технический редактор|снабженец|"
        "диспетчер смены|контролёр ОТК|специалист по учёту|наладчик"),
        "инженер по вентиляции|литейщик|музейный смотритель|ихтиолог|лаборант-химик|мастер-гальваник|дендролог",
        ("технолог спекания|судовой электрик|контролёр стеклобоя|техник-протезист|аппаратчик фильтрации|"
        "механик холодильных установок|координатор перрона|агрохимик"),
    ),
    "org": (
        ("ООО «Медный Тальник»|артель «Десятый Ворот»|бюро «Лён и Спица»|АО «Пихтовый Калибр»|"
        "мастерская «Синяя Цапфа»|фонд «Ржавый Компас»|кооператив «Три Струны»|студия «Латунная Скоба»"),
        ("АО «Ситцевый Кран»|ООО «Ночная Колба»|центр «Сланцевый Порог»|артель «Берестовый Шкив»|"
        "лаборатория «Камышовый Контур»|фонд «Снежный Лоток»"),
        ("«Клёновый Шпиндель»|артель «Кремень и Нить»|АО «Вязовая Форсунка»|бюро «Мшаная Шестерня»|"
        "сервис «Терракотовая Клемма»|кооператив «Вересковый Понтон»"),
    ),
}

# Genres are assigned as whole families. Braced decoys are rendered but not tagged.
FAMILIES = {
    "train": {
        "mail_handoff": (
            "Передайте {name:dat} {patron:dat} {surname:dat} копию; оригинал пока у нас.",
            "Письмо для {name:gen} {patron:gen} {surname:gen} уже ушло, вложение дошлём отдельно.",
            "Добрый день! С {name:ins} {patron:ins} {surname:ins} уже созвонились.",
            "Уточнение к письму: в списке стоит {surname} {name} {patron}, не название отдела.",
        ),
        "roster_repair": (
            "В ведомости фамилия съехала на соседнюю строку: {surname}. Имя осталось на месте.",
            "— Как по отчеству?\n— {patron}. На бейдже отчество не нужно.",
            "В поле для обращения внесли {name}; «дежурный» было подписью к кнопке.",
            "{name} {patron} подтвердили участие. «Сокол» в теме письма — название упражнения.",
        ),
        "registry_intake": (
            "Для сверки возраста: дата рождения {born}; на {otherdate} назначен повторный звонок.",
            "Я родом из этих мест. В графе о рождении указано: {origin}, {country}.",
            "Рождение: {born}, {origin}. Это не адрес для корреспонденции.",
            "— Когда родились? — {born}. Дату выдачи сообщу отдельно.",
        ),
        "courier_update": (
            "Курьер едет в город {city}, ул. {street}, {door}. Заявка {ticket} ещё открыта.",
            "Не ищите улицу по названию склада. Адрес получателя: {city}, улица {street}, {door}.",
            "Перенесите вечернюю доставку: город {city}, {street} ул., {door}.",
            "У получателя другая квартира. В навигаторе оставьте город {city} и улицу {street}, а дальше — {door}.",
        ),
        "arrival_chat": (
            "Город в профиле — {city}, страна — {country}. Посылку примут {loc}.",
            "Уже на месте, жду {loc}. В город {city} приехали ещё утром.",
            "Страна проживания: {country}. Точка встречи на объекте — {loc}.",
            "Встречаемся {loc}, а «верхний этаж» — это название канала.",
        ),
        "issuer_correction": (
            "В строке «кем выдан» должно быть «{issuer}»; дату оставьте прежней.",
            "Паспорт выдал {issuer}. Соседняя печать относится к переводу.",
            "Проверьте оборот: выдача паспорта — {issuer}, остальное тут про подачу копии.",
        ),
        "staff_note": (
            "Работодатель в карточке — {org}; должность — {job}. Старый пропуск сдать.",
            "По трудовому договору: {job} в организации {org}. Смена начинается после обеда.",
            "Новый оклад — {pay} в месяц, а {cost} — лимит на расходники.",
            "В отделе подтвердили: {job}, зарплата {pay}. Это не премия за смену.",
        ),
        "vendor_profile": (
            "У {org} профиль не перевозки, а {industry}. Это карточка подрядчика.",
            "В поле отрасли: {industry}; коды товаров идут отдельным списком.",
            "Текущее место работы — {org}. Сфера деятельности: {industry}.",
        ),
        "billing_noise": (
            "Счёт за расходники на {cost} оплатили {otherdate}. Квитанция в общей папке.",
            "Тариф за место — {cost}; лицевой счёт в выписку не включили.",
            "Цена комплекта {cost}, вторая коробка без доплаты. На выдаче назовите номер заявки {ticket}.",
        ),
        "proofreading_noise": (
            "«{word}» в этом абзаце — условное имя переменной, не подпись автора. Правка {ticket} принята.",
            "{otherdate} — срок сдачи, не заполняйте по нему пустую строку «родился».",
            "На листе {ticket} исправили пробел в заголовке; раздел с анкетами убрали целиком.",
        ),
    },
    "dev": {
        "frontdesk_dialogue": (
            "— Кого записать на приём?\n— {name:gen} {patron:gen} {surname:gen}. Утренний талон аннулирован.",
            "— Кому оставили папку?\n— {name:dat} {patron:dat} {surname:dat}. Она в запечатанном конверте.",
            "На встрече были с {name:ins} {patron:ins} {surname:ins}; фамилию секретаря не просили.",
            "— Кто подписал журнал?\n— {surname} {name} {patron}. На следующей странице подписи нет.",
        ),
        "archive_index": (
            "В именном указателе под {surname:ins} две ссылки. Год издания здесь ни при чём.",
            "Сохранилось только имя: {name}. Отчество на обрывке не прочитать.",
            "Составитель восстановил отчество «{patron}» по черновой описи.",
        ),
        "birth_check": (
            "Из выписки ясно только одно: место рождения — {origin}. Про переезд ничего нет.",
            "Дата под штампом ({otherdate}) не годится: родились {born}.",
            "Со слов владельца, при рождении: {origin}, {country}. Сама запись датирована {otherdate}.",
            "Родились {born}, это подтверждает выписка с пометкой «{origin}» в графе о рождении.",
        ),
        "intercom_dispatch": (
            "Навигатор выбрал тёзку улицы. Ищите {city}, ул. {street}, {door}; домофон на ремонте.",
            "Для доставки диктую по частям: {city} / {street} / {door}. Забор заказа после звонка.",
            "Страну получателя поправили на «{country}», город оставили: {city}.",
        ),
        "lost_property": (
            "Вещь нашли {loc}; «первый выход» относился к старой схеме.",
            "Заявку о находке приняли в городе {city}. Сам пакет пока {loc}.",
            "С места прислали только ориентир: {loc}. Улица в таком сообщении не указана.",
        ),
        "document_scan": (
            "На скане срезана шапка. После слов «паспорт выдан» различимо: {issuer}.",
            "Кто заверял копию, не видно; орган выдачи паспорта читается: {issuer}.",
            "К дате на печати вопросов нет. Размытое название выдавшего паспорт органа: {issuer}.",
        ),
        "shift_ledger": (
            "Предыдущий оклад в табеле зачёркнут. За месяц по ставке начислено {pay}, должность — {job}.",
            "За проезд вернут {cost}. Ставка по должности «{job}» — {pay} в месяц.",
            "По итогам сверки: {org} остаётся работодателем, ставка {pay} до удержаний.",
        ),
        "supplier_call": (
            "С колл-центром не соединять: поставщик — {org}, работает в отрасли «{industry}».",
            "— Что у фирмы за профиль? — {industry}. Название в разговоре не звучало.",
            "Поставщик представился как {org}; «снабжение» было названием вкладки.",
        ),
        "rehearsal_noise": (
            "На прогоне {otherdate} слово «{word}» произносят дважды. Это реплика из фонограммы.",
            "Билеты на прогон стоили {cost}; сумма с ярлыка {ticket} к выручке не относится.",
            "В афише на {otherdate} место сбора удалили, осталось только время начала.",
        ),
        "inventory_noise": (
            "На ящике маркировка «{word}», на крышке — {ticket}. Это образцы материалов.",
            "Коробки на {cost} провели как брак, не как оплату смены. Акт составлен {otherdate}.",
            "Секции стеллажа пронумерованы. {ticket} — код образца, а не адресная строка.",
        ),
    },
    "transfer": {
        "appeal_transcript": (
            "Секретарь: жалоба от {name:gen} {patron:gen} {surname:gen}. Слово «ответчик» сюда не переносим.",
            "Председатель передал слово {name:dat} {patron:dat} {surname:dat}; в протоколе дальше пауза.",
            "В протокол попал разговор с {name:ins} {patron:ins} {surname:ins}, а не пересказ секретаря.",
            "Из зала: «{name} {patron} {surname}». Микрофон отключили, других подписей не слышно.",
        ),
        "margin_restore": (
            "Под знаком переноса читается «{surname}». Справа то же место листа занято номером {ticket}.",
            "На полях дописали имя — {name}. Верхняя строка, похожая на фамилию, относится к рубрике.",
            "Инициал раскрыли по приписке: {patron}. Первое имя в этой копии закрыто.",
        ),
        "oral_history": (
            "— Переехали в первом классе. А родились где? — {origin}. — А когда? — {born}.",
            "В записи уточняют страну рождения: {country}. А {otherdate} — это дата самой беседы.",
            "Когда спросили не про детство, а про место появления на свет, назвали {origin}.",
            "День рождения по рассказу: {born}. На {otherdate} семья только назначила созвон.",
        ),
        "failed_delivery": (
            "Посылку вернули с маршрута: город {city}, {street}, {door}. Курьер перепутал секцию, а не улицу.",
            "На посылочной этикетке сверху «{country}», ниже {city} и ул. {street}, {door}. Штрихкод не читается.",
            "Улица {street} в этом городе одна: {city}. Уточнение к адресу после жалобы: {door}.",
        ),
        "wayfinding_thread": (
            "В чате пишут «мы {loc}». Капсом написали только слово «ориентир», не название улицы.",
            "Встречу перенесли {loc}? Нет, оставьте этот ориентир: так проще объяснить охране, где вас искать.",
            "Бригада доехала до города {city}; по рации передали, что стоят {loc}.",
        ),
        "consular_triage": (
            "Приёмщик не спрашивал номер: ему нужно только, кто выдал паспорт. В ответ продиктовали «{issuer}».",
            "На левой печати заверение копии, её пропускаем. В исходном паспорте орган выдачи — {issuer}.",
            "Кто оформил паспорт? Над подписью должностного лица стоит «{issuer}». Печать ниже не читается.",
        ),
        "exit_interview": (
            "Говорит, что числился по должности «{job}» и ежемесячно получал {pay}, хотя обещали поднять ставку.",
            "— За смену столько? — Нет, {pay} в месяц. «{job}» — должность по договору, не название бригады.",
            "Пособие составило {cost}, не путать с зарплатой: в {org} платили {pay} до налога.",
        ),
        "trade_brief": (
            "На стенде компании {org} сменили табличку: теперь указан профиль «{industry}», а не перечень изделий.",
            "В отраслевом обзоре это предприятие относят к разделу «{industry}». Численность не публиковалась.",
            "Под заметкой логотип {org}. Текст описывает сферу «{industry}», вакансии там нет.",
        ),
        "theatre_props": (
            "Для реквизита оставили табличку «{word}». {otherdate} её перекрасят, имя актёра не наносили.",
            "На смету по декорациям выделено {cost}. Репетицию с номером {ticket} перенесли.",
            "В строке «прибытие поезда» светится {otherdate}; это часть декорации, а не данные из анкеты.",
        ),
        "errata_feed": (
            "В примечании {ticket} «{word}» обозначает узор на печати, не владельца документа.",
            "Исправление за {otherdate}: {cost} — стоимость тиража. Сведения о сотрудниках удалены до публикации.",
            "Метка {ticket} относится к версии файла. Заголовок «Место рождения» остался без текста.",
        ),
    },
}

NEGATIVE_FAMILIES = {
    "billing_noise", "proofreading_noise", "rehearsal_noise", "inventory_noise",
    "theatre_props", "errata_feed",
}
ASIDES = (
    "", " Проверено по копии.", " Подробности будут позже.",
    " Пока без изменений.", " Вложения не было.", " Это предварительная запись.",
    " Уточнение ещё не отправили.", " Повторный ответ не нужен.",
)
LEADS = (
    "", "", "", "Из последнего сообщения: ", "Для внутренней сверки. ", "Коротко о главном. ",
    "В продолжение разговора. ", "Дополнение на сегодня. ", "Вот последняя правка. ",
)


def partitioned(items):
    # Keep ranges and surface-format distributions comparable across splits.
    items = list(items)
    random.Random(19513).shuffle(items)
    return tuple(items[i::len(SIZES)] for i in range(len(SIZES)))


BIRTH_DATES = partitioned(date(1950, 1, 1) + timedelta(days=i) for i in range(365 * 57))
DOORS = partitioned((house, unit) for house in range(1, 211) for unit in range(1, 181))
SALARIES = partitioned(range(32_000, 236_000, 100))
ROUND_SALARIES = tuple(tuple(x for x in bank if x % 1000 == 0) for bank in SALARIES)


def normalize(text):
    text = unicodedata.normalize("NFKC", text).casefold().replace("ё", "е")
    return " ".join(re.findall(r"[^\W_]+", text))


def masked(text, entities):
    for span in reversed(entities):
        text = text[:span["start"]] + " ZZSLOTZZ " + text[span["end"]:]
    return template_key(text)


def template_key(text):
    return normalize(re.sub(r"\d+", " ZZDIGITZZ ", text))


def person(rng, partition):
    given, surnames, patrons = NAMES[partition]
    forms = given.split("|")
    i = rng.randrange(len(forms))
    female = i >= len(forms) // 2
    surname = rng.choice(surnames.split())
    stem = rng.choice(patrons.split())
    if stem in {"Андре", "Евгень", "Юрь"}:
        patron = stem + ("евна" if female else "евич")
    else:
        patron = stem + ("на" if female else "ич")
    return {
        "name": forms[i].split(),
        "surname": [surname + end for end in (("а", "ой", "ой", "ой") if female else ("", "а", "у", "ым"))],
        "patron": ([patron, patron[:-1] + "ы", patron[:-1] + "е", patron[:-1] + "ой"] if female
                   else [patron + end for end in ("", "а", "у", "ем")]),
    }


def birth_date(rng, year):
    return date(year, rng.randint(1, 12), rng.randint(1, 28))


def date_text(rng, day):
    return rng.choice((f"{day:%d.%m.%Y}", day.isoformat(),
                       f"{day.day} {MONTHS[day.month - 1]} {day.year} года",
                       f"{day.day:02}/{day.month:02}/{day.year}"))


def field_value(rng, partition, field):
    if field in LEXICONS:
        value = rng.choice(LEXICONS[field][partition].split("|"))
    elif field == "born":
        day = rng.choice(BIRTH_DATES[partition])
        return date_text(rng, day), day.isoformat()
    elif field == "door":
        house, unit = rng.choice(DOORS[partition])
        suffix = rng.choice(("", "", "А", "/2"))
        value = rng.choice((f"д. {house}{suffix}, кв. {unit}", f"дом {house}{suffix}, квартира {unit}",
                            f"{house}{suffix}, кв. {unit}", f"д.{house}{suffix} / кв.{unit}"))
        return value, f"{house}{suffix}:{unit}"
    elif field in {"pay", "cost"}:
        if field == "cost":
            rubles = 1000 * rng.randint(32, 235)
        else:
            bank = SALARIES if rng.random() < 0.45 else ROUND_SALARIES
            rubles = rng.choice(bank[partition])
        thousands, rest = divmod(rubles, 1000)
        amount = rng.choice((f"{thousands} {rest:03}", f"{thousands}\u202f{rest:03}", f"{thousands}{rest:03}"))
        return f"{amount}{rng.choice((' ₽', ' руб', ' рублей'))}", str(rubles)
    elif field == "otherdate":
        value = date_text(rng, birth_date(rng, rng.randint(2023, 2026)))
    elif field == "ticket":
        value = str(rng.randint(12, 870))
    elif field == "word":
        value = rng.choice(("Синица", "Май", "Фонарь", "Вьюга", "Мята", "Рассвет", "Ока", "Лада"))
    else:
        raise ValueError(f"Unknown slot: {field}")
    return value, normalize(value)


def render(rng, partition, pattern):
    names = person(rng, partition) if any(f"{{{field}" in pattern for field in NAME_FIELDS) else {}
    text, spans, evidence = "", [], []
    pos = 0
    for match in SLOT.finditer(pattern):
        field, case = match.groups()
        text += pattern[pos:match.start()]
        lemma = None
        if field in names:
            forms = names[field]
            value = forms[CASES.index(case or "nom")]
            lemma = normalize(forms[0])
            canonical = normalize(value)
        else:
            value, canonical = field_value(rng, partition, field)
        if field in FIELDS:
            spans.append({"start": len(text), "end": len(text) + len(value), "type": FIELDS[field]})
            evidence.append((value, canonical, lemma, bool(case and case != "nom")))
        text += value
        pos = match.end()
    return text + pattern[pos:], spans, evidence


def generate(seed):
    rng = random.Random(seed)
    seen = set()
    for partition, (split, size) in enumerate(SIZES.items()):
        families = FAMILIES[split]
        by_polarity = [tuple(f for f in families if (f in NEGATIVE_FAMILIES) == negative)
                       for negative in (False, True)]
        usage = Counter()
        for i in range(size):
            negative = i % 5 == 4
            choices = by_polarity[negative]
            family = choices[(i // 5 if negative else i - i // 5) % len(choices)]
            variants = families[family]
            base = variants[usage[family] % len(variants)]
            for _ in range(500):
                pattern = rng.choice(LEADS) + base + rng.choice(ASIDES)
                text, spans, evidence = render(rng, partition, pattern)
                key = normalize(text)
                if key not in seen and len(text) <= MAX_CHARS:
                    break
            else:
                raise ValueError(f"Exhausted unique rows for {split}/{family}: {base}")
            seen.add(key)
            usage[family] += 1
            row = {"id": f"lex-{split}-{i:05d}", "split": split, "language": "ru", "text": text,
                   "entities": spans, "family_id": family, "source": "synthetic", "generator_version": VERSION}
            yield row, evidence, template_key(SLOT.sub(" ZZSLOTZZ ", pattern)), template_key(SLOT.sub(" ZZSLOTZZ ", base))


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")


def build(out, seed):
    rows = defaultdict(list)
    keys = defaultdict(lambda: defaultdict(set))
    values = defaultdict(lambda: defaultdict(set))
    canonical = defaultdict(lambda: defaultdict(set))
    lemmas = defaultdict(lambda: defaultdict(set))
    support, families = defaultdict(Counter), defaultdict(Counter)
    negatives, inflected_rows, lengths = Counter(), Counter(), Counter()
    for row, evidence, full_mask, base_mask in generate(seed):
        split, text, spans = row["split"], row["text"], row["entities"]
        last_end = 0
        if not (0 < len(text) <= MAX_CHARS) or len(spans) != len(evidence) or "{" in text:
            raise ValueError(f"Invalid rendering: {row}")
        if bool(spans) == (row["family_id"] in NEGATIVE_FAMILIES):
            raise ValueError(f"Unexpected family polarity: {row}")
        for span, (surface, semantic, lemma, _) in zip(spans, evidence):
            start, end, label = span["start"], span["end"], span["type"]
            if not (last_end <= start < end <= len(text) and text[start:end] == surface):
                raise ValueError(f"Invalid offsets: {row}")
            last_end = end
            support[split][label] += 1
            values[split][label].add(normalize(text[start:end]))
            canonical[split][label].add(normalize(semantic))
            if lemma is not None:
                lemmas[split][label].add(lemma)
        part = keys[split]
        normalized = normalize(text)
        if normalized in part["normalized_texts"]:
            raise ValueError(f"Duplicate text: {row}")
        part["normalized_texts"].add(normalized)
        part["family_ids"].add(row["family_id"])
        part["entity_masked_templates"].add(masked(text, spans))
        part["all_slot_masked_templates"].add(full_mask)
        part["base_templates_without_asides"].add(base_mask)
        rows[split].append(row)
        lengths[split] = max(lengths[split], len(text))
        families[split][row["family_id"]] += 1
        negatives[split] += not spans
        inflected_rows[split] += any(item[3] and normalize(item[0]) != item[2] for item in evidence)

    name_labels = [FIELDS[field] for field in NAME_FIELDS]
    overlap = {}
    for left, right in combinations(SIZES, 2):
        pair = {kind: len(items & keys[right][kind]) for kind, items in keys[left].items()}
        pair["normalized_values_by_class"] = {label: len(values[left][label] & values[right][label]) for label in LABELS}
        pair["canonical_values_by_class"] = {label: len(canonical[left][label] & canonical[right][label]) for label in LABELS}
        pair["name_lemmas_by_class"] = {label: len(lemmas[left][label] & lemmas[right][label]) for label in name_labels}
        pair["name_lemmas_any_class"] = len(set().union(*lemmas[left].values()) & set().union(*lemmas[right].values()))
        if any(any(count.values()) if isinstance(count, dict) else count for count in pair.values()):
            raise ValueError(f"Leakage between {left} and {right}: {pair}")
        overlap[f"{left}/{right}"] = pair

    manifest = {
        "version": VERSION, "seed": seed, "language": "ru", "labels": LABELS,
        "source": "Handwritten synthetic scenarios and lexicons, no input dataset or network",
        "offsets": "Zero-based, end-exclusive Python Unicode code-point offsets; all spans checked against rendered values",
        "normalization": "NFKC, casefold, ё→е, non-alphanumeric token separators collapsed; canonical checks also compare birth dates, house/unit pairs and ruble amounts across formats",
        "masking": "Untyped entity spans masked, digit runs masked, then normalized; separately mask every generator slot including unlabeled decoys, with and without optional leads/asides",
        "overlap_counts": overlap, "splits": {},
    }
    payloads = {}
    for split, expected in SIZES.items():
        if (len(rows[split]) != expected or set(support[split]) != set(LABELS)
                or not negatives[split] or not inflected_rows[split]):
            raise ValueError(f"Incomplete coverage in {split}")
        random.Random(f"{seed}:{split}:shuffle").shuffle(rows[split])
        filename = f"{split}.jsonl"
        payloads[filename] = b"".join(map(json_bytes, rows[split]))
        manifest["splits"][split] = {
            "file": filename, "sha256": sha256(payloads[filename]), "documents": expected,
            "negatives": negatives[split], "inflected_name_documents": inflected_rows[split],
            "max_chars": lengths[split], "entities": sum(support[split].values()),
            "label_support": support[split], "family_documents": families[split],
            "unique_keys": {kind: len(items) for kind, items in keys[split].items()},
            "unique_normalized_values_by_class": {label: len(values[split][label]) for label in LABELS},
            "unique_canonical_values_by_class": {label: len(canonical[split][label]) for label in LABELS},
            "unique_name_lemmas_by_class": {label: len(lemmas[split][label]) for label in name_labels},
        }
    out.mkdir(parents=True, exist_ok=True)
    for filename, payload in payloads.items():
        (out / filename).write_bytes(payload)
    (out / "manifest.json").write_bytes(json_bytes(manifest))
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()
    manifest = build(args.out, args.seed)
    for split, info in manifest["splits"].items():
        print(f"{split}: {info['documents']} rows, {info['negatives']} negatives, {info['entities']} spans, "
              f"{len(info['family_documents'])} families, {info['inflected_name_documents']} inflected-name rows, "
              f"max {info['max_chars']} chars; {info['sha256']}")
    print(f"Verified all pairwise overlaps are zero. Manifest: {args.out / 'manifest.json'}")


if __name__ == "__main__":
    main()
