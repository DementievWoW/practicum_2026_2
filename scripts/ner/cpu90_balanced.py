"""Frozen balanced control. Generate synthetic records with paired contexts only.

No detector imports, model feedback or network. Write into a new directory or
use --verify against an existing pair of files. Offsets count Unicode points.
"""
import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GUIDE = ROOT / "extracted/docs/classes.md"
SEED = 83054197
# One alias per official type, in classes.md order.
KEYS = """fam name patron born where login pwd token city street home zip nation
region acc pan cvv pin expiry bik bank settlement corr iban swift wallet vin
title plate policy dseries dnum series num issuer unit org sector legal personal
ogrn snils role pay mail tel ip mac url cookie gps""".split()
LABELS = """ФАМИЛИЯ ИМЯ ОТЧЕСТВО ДАТА_РОЖДЕНИЯ МЕСТО_РОЖДЕНИЯ ЛОГИН ПАРОЛЬ ТОКЕН
ГОРОД УЛИЦА ДОМ_КВАРТИРА ИНДЕКС СТРАНА МЕСТОПОЛОЖЕНИЕ СЧЕТ КАРТА_PAN КАРТА_CVV
КАРТА_PIN КАРТА_СРОК БИК БАНК РАСЧЕТНЫЙ_СЧЕТ КОРР_СЧЕТ IBAN SWIFT ЭСП VIN ПТС
ГОСНОМЕР ОСАГО ВУ_СЕРИЯ ВУ_НОМЕР ПАСПОРТ_СЕРИЯ ПАСПОРТ_НОМЕР ПАСПОРТ_КЕМ_ВЫДАН
ПАСПОРТ_КОД_ПОДРАЗДЕЛЕНИЯ ОРГАНИЗАЦИЯ ОТРАСЛЬ ИНН_ЮЛ ИНН_ФЛ ОГРН СНИЛС
ДОЛЖНОСТЬ ЗАРПЛАТА EMAIL ТЕЛЕФОН IP MAC URL COOKIE ГЕОЛОКАЦИЯ""".split()
TYPE = dict(zip(KEYS, LABELS, strict=True))
CUE = re.compile(r'\b(?:без|нет|не|удалены|пуст\w*|убрали|скрыт\w*|no|not|blank|removed|omitted)\b|=""', re.I)


def tax(s, weights):
    return s + str(sum(int(c) * w for c, w in zip(s, weights, strict=True)) % 11 % 10)


def values(i):
    rng = random.Random(SEED + i)

    def digits(n):
        return "".join(str(rng.randrange(10)) for _ in range(n))

    def pick(text):
        choices = text.split("/")
        if len(choices) != 16:
            raise ValueError("Check value inventory")
        return choices[i]

    surname = "Можжекрылов Рунопортов Венцелов Лозомеров Флейтодымов Ситомиров Сланцегоров Гравюркин Крапозвонов Складноладов Нитеборов Эхоходов Мохолунов Рябоковров Вишнебродов Светозарцев".split()[i]
    name = "Артём Семён Евгений Вадим Глеб Игнат Руслан Мирон Дмитрий Матвей Антон Леонид Фёдор Пётр Михаил Яков".split()[i]
    patron = "Юрьевич Антонович Ильич Петрович Андреевич Борисович Львович Денисович Яковлевич Романович Викторович Олегович Вадимович Дмитриевич Григорьевич Матвеевич".split()[i]
    mark = pick("Лён и бук/Зимняя мозаика/Ровный шов/Мелкий такт/Малиновый шум/Резной фонарь/Жёлтый воск/Лунная нота/Час резца/Певучий лист/Морской брус/Тонкий след/Соловьиный бег/Кедровый звук/Ясный метр/Белый тираж")
    root = "spire wave kite bark ridge moss rain shell leaf hail owl moth ray twig reed vine".split()[i]
    town = "Эхоречье Млечногорск Озероград Плашкино Бусинск Факелогорск Сказоброд Пихтополь Желудино Кистеград Серебропруд Ладоберг Стеклогорье Зёрновица Лесосвет Мачтодоль".split()[i]
    place = pick("село Ольховые Крылья/Вересковый Скат/пос. Камышовая Луна/г. Синедымск/д. Белый Платок/Аметистовое/г. Тихоброд/деревня Кленовый Лог/г. Мрамороград/посёлок Янтарный Ток/Нижнеречный Яр/Соловьёв Плес/Горный Лотос/с. Три Паруса/Чернильное/село Ягодный Ключ")
    nation = "Норвегия Чили Германия Вьетнам Индия Болгария Танзания Армения Латвия Польша Ирландия Япония Словения Бельгия Монголия Сербия".split()[i]
    sector = pick("ремонт музыкальных инструментов/мебельное производство/грузоперевозки/производство красителей/ремонт обуви/прокат снаряжения/пчеловодство/звуковая запись/книгоиздание/внутренний туризм/маркетинговые исследования/ковроткачество/ремонт электроники/пищевая промышленность/обработка стекла/приборостроение")
    role = pick("столяр/методист/конструктор оснастки/инженер-технолог/сценограф/менеджер по прокату/ветеринарный врач/мастер участка/редактор/директор по продажам/старший кассир/инструктор по охране труда/дежурный техник/повар холодного цеха/главный механик/специалист по закупкам")
    street = pick("ул. Зелёной Нити/проспект Дальних Птиц/Сапфировый проезд/ул. Белых Нот/Горная петля/пер. Тигровых Лилий/наб. Чайного Ручья/Керамическая ул./просп. Золотых Вёсел/ул. Старого Баркаса/ул. Утреннего Мха/Ореховая аллея/пер. Трёх Мельниц/Медовая ул./ул. Лунного Театра/проезд Чистых Прудов")
    region = pick("Клинчатый край/Верхнекленовая область/Рассветный округ/Ладогорский край/Синеглазая долина/Луговая область/Снежнореченский район/Кипарисовый край/Ладейный округ/Ветроярская область/Парчовый край/Заливной округ/Картонная область/Равнинный округ/Тихопрудная область/Стеклянный край")
    d, m, y = 10 + i, 1 + (7 * i) % 12, 1970 + 2 * i
    born = (f"{d:02}.{m:02}.{y}", f"{y}-{m:02}-{d:02}", f"{d} марта {y} года", f"{d:02}/{m:02}/{y}")[i % 4]
    pan = "998" + digits(12)
    pan += str((-sum((int(c) * 2 - 9 * (c >= '5')) if j % 2 == 0 else int(c)
                    for j, c in enumerate(pan))) % 10)
    iban = "00000000" + digits(10)
    iban = "DE%02d%s" % (98 - int(iban + "131400") % 97, iban)
    if i % 2:
        iban = " ".join(re.findall(".{1,4}", iban))
        pan = (" " if i % 3 else "-").join(re.findall("....", pan))
    nn = digits(9)
    check = sum((9-j)*int(c) for j,c in enumerate(nn)) % 101 % 100
    reg = "19999" + digits(7)
    return dict(
        fam=surname, name=name, patron=patron, born=born, where=place, nation=nation,
        login=f"lab_{root}-{i+20}", pwd=f"Demo!{root.title()}{digits(4)}~x",
        token=f"mock_{root}_{rng.getrandbits(84):021x}",
        city=("г. " if i % 3 else "") + town, street=street,
        home=f"д. {i+3}, " + ("корп. 2, " if i%2 else "") + "кв. " + str(i*5+4),
        zip="00"+digits(4), region=region, gps=f"-{15+i}.{digits(5)}, -{124+i}.{digits(5)}",
        acc="40817810"+digits(12), pan=pan, cvv=digits(3), pin=digits(4),
        expiry=f"{m:02}/{30+i//4}", bik="0499"+digits(5), bank=f"КБ «{mark}»",
        settlement="40702810"+digits(12), corr="30101810"+digits(12),
        iban=iban, swift="ZX"+chr(65+i)+"VDE0X" + ("ZZZ" if i%2 else ""),
        wallet=f"200-{digits(10)}", vin="ZZZ8KM2T"+digits(1)+"RT"+digits(6),
        title=f"{21+i} ЕМ {digits(6)}" if i%3 else "165"+digits(12),
        plate=f"С{240+i}АМ {30+i}", policy=("ААС-" if i%2 else "ТТТ № ")+digits(10),
        dseries=f"{20+i} МК" if i%2 else f"48 {20+i}", dnum=digits(6),
        series=f"{49+i} {10+i}", num=digits(6),
        issuer=f"Отделом МВД по району {town}", unit=f"{810+i}-{digits(3)}",
        org=("ООО" if i%3 else "АО")+f" «{mark}»", sector=sector,
        legal=tax("9999"+digits(5), [2,4,10,3,5,9,4,6,8]),
        personal=tax(tax("9999"+digits(6), [7,2,4,10,3,5,9,4,6,8]), [3,7,2,4,10,3,5,9,4,6,8]),
        ogrn=reg+str(int(reg)%11%10), snils=f"{nn[:3]}-{nn[3:6]}-{nn[6:]} {check:02}",
        role=role, pay=f"{72+i*3} 500 руб. в месяц",
        mail=f"lab-{root}@relay.example.invalid", tel=f"+1 (202) 555-01{20+i}",
        ip=f"192.0.2.{31+i}" if i%3 else f"2001:db8:31::{i+1:x}",
        mac="02:74:00:fe:ab:%02x" % (17+i), url=f"https://{root}.example.invalid/forms/{30+i}",
        cookie=f"trial_sid={rng.getrandbits(80):020x}",
    )


# Each block has four topic-level pairs. Negative instances reuse literal
# values from two of the positives, but in unrelated, explicitly non-PII roles.
PAIRS = """
sign
Утром пришло заявление. Подписал %name %patron %fam. ~ Листы заявления подшей в папку %dnum. Сегодня заберут.
From the visitor book: %fam, %name %patron. He left early. ~ Visitor book printing job %num was delivered early.
С подписью не ошиблись? Там %fam %name %patron. ~ Чек не потеряли? В кассе остался талон %num.
Внизу страницы стоит подпись: %name %patron %fam. ~ Внизу страницы остался номер версии макета %unit.

birth
В заявлении указал дату рождения %born и место рождения %where.|Гражданство — %nation. ~ В заявлении указал дату открытия выставки %born.|Пришлите старый плакат и номер заявки.
Country of citizenship: %nation. Born on %born in %where. ~ The workshop opened on %born. The photo shows the first exhibit.
Это не адрес. Место рождения — %where, дата рождения %born.|Страна проживания сейчас %nation. ~ Это не его день рождения. %born состоялся первый спектакль.
Из анкеты для обмена|Рождён %born|Место рождения %where|Гражданство %nation ~ Из музейной карточки|Начало реставрации %born

access
Заходи как %login с паролем %pwd.|Для запросов выдали ключ API %token. ~ Скрипт сборки %login запускают дважды в сутки по расписанию.
Use %login to sign in. The password is %pwd.|API token: %token ~ The event trace reference %token links the two lines of the log.
Пароль %pwd пока не меняли. Логин %login.|Ключ доступа для обмена %token. ~ Эта строка не для входа. На тесте шрифта набери %pwd и сравни кегль.
Карточка доступа|Учётная запись %login|Пароль %pwd|Bearer %token ~ Карточка испытаний|Артикул изделия %login|Номер испытания %num

delivery
Отвезите заказ сюда: %city, %street, %home. Буду до пяти. ~ Отвезите коробки по накладной %num. На складе спросите про упаковку.
Mailing address: %home, %street, %city. ~ Order reference: %num. Package label print job: %dnum.
Адрес не менялся — %city, %street, %home. Звонок работает. ~ Пломбу на коробке не снимали, номер пломбы %num.
Отправление с уведомлением|Город %city|Улица %street|Дом и квартира %home ~ Отправление %num|Секция склада %unit|Код накладной %dnum

map
Индекс для писем %zip. Регион: %region.|Место выдачи на карте — %gps. ~ Партия %zip. На схеме сдвиг по двум осям в миллиметрах: %gps.
Postcode %zip, region %region. GPS coordinates: %gps ~ Batch number %zip. Two temperature readings in degrees: %gps.
Адрес не забудь: регион %region, индекс %zip.|Координаты входа %gps. ~ Трек %zip пока не виден. Два отклонения датчика, мкм: %gps.
В путевом листе указали регион %region.|Геолокация %gps, почтовый индекс %zip. ~ Таблица замеров|Серийный номер %zip|Поправки к диаметру, мкм: %gps

deposit
Личный счёт %acc открыт в %bank.|БИК %bik, к/с %corr. ~ Перевод поступил. В истории операция %acc, чек %bik.|Номер возврата из почтовой квитанции %corr.
Personal bank account %acc at %bank.|Routing code (БИК) %bik, correspondent a/c %corr. ~ Your payment reference is %acc.|Receipt number %bik was printed twice.
Получатель не менялся. Банк %bank, БИК %bik.|Корсчёт %corr, личный счёт %acc. ~ Нужен чек, не выписка. Номер платежа %corr, номер чека %bik.
Возврат физлицу|Лицевой счёт %acc|Банк %bank|БИК %bik|Корр. счёт %corr ~ Возврат на склад|Идентификатор партии %acc|Номер акта %bik

card
Номер карты %pan, срок %expiry.|На обороте CVV %cvv. PIN для карты %pin. ~ Бронь %pan. Очередь %cvv, ячейка хранения %pin.
Card %pan expires %expiry. Security code (CVV) %cvv, card PIN %pin. ~ Booking reference %pan. Ticket %cvv is for seat block %pin.
На карте срок %expiry, номер %pan.|Не путай код CVV %cvv и PIN %pin. ~ Это не дата, а номер выпуска журнала %expiry. Тираж %pin экземпляров.
Для оплаты|Карта %pan|CVC %cvv|Срок действия %expiry|ПИН карты %pin ~ Для выдачи билета|Бронь %pan|Сектор %cvv|Код подтверждения из SMS %pin

wire
Сверил международный перевод. IBAN %iban, SWIFT %swift.|Номер ЭСП клиента %wallet. ~ Сверил перемещение товара. Накладная %wallet, артикул %swift.
International transfer|SWIFT %swift|IBAN %iban|Electronic payment instrument number %wallet ~ Freight audit|Part number %swift|Consignment tracking code %wallet
IBAN %iban не исправляли. В карточке SWIFT %swift.|Отдельно вписали номер кошелька ЭСП %wallet. ~ Бирку не меняли. Серийный номер коробки %wallet. Модель %swift.
Номер электронного средства платежа %wallet.|Реквизиты для перевода: SWIFT %swift, IBAN %iban. ~ Номер брони билета %wallet. Вагон собран на платформе %swift.

car
В полисе ОСАГО %policy указан VIN %vin.|У машины госномер %plate и ПТС %title. ~ В каталоге под кодом %vin лежит фильтр. Заказ детали %num.
Vehicle file|VIN %vin|Plate %plate|Vehicle title (ПТС) %title|OSAGO %policy ~ Workshop file|Machine serial %vin|Job ticket %num
Номер ПТС %title не изменился. VIN %vin.|Новый госномер %plate, полис ОСАГО %policy. ~ Машина ещё не приехала. На складе ждет деталь с артикулом %vin.
Запиши VIN %vin и госномер %plate.|В конверте полис ОСАГО %policy, рядом ПТС %title. ~ Запиши заводскую маркировку насоса %vin и номер заказа %num.

license
При выдаче ключей сверили водительское удостоверение %dseries № %dnum. ~ При выдаче груза сверили серию квитанции %dseries № %dnum.
Driver's licence series %dseries, number %dnum. Scanned this morning. ~ The maintenance coupon has series %dseries and number %dnum.
Серию ВУ %dseries не переписывай дважды. Номер ВУ %dnum. ~ Серию билета %dseries не переписывай дважды. Номер билета %dnum.
Аренда на выходные|ВУ: %dseries / %dnum ~ Аренда на выходные|Бланк брони: %dseries / %dnum

identity
Паспорт %series № %num выдан %issuer.|Код подразделения %unit. ~ Билет %series № %num выдан вчера. Номер брони %unit.
Russian internal passport %series %num.|Issued by %issuer. Division code %unit. ~ Archive ticket %series %num. The carton number is %unit.
Код подразделения %unit не затёрт.|Паспорт %series %num, кем выдан: %issuer. ~ Талон %series %num ещё не использован. Код партии %unit.
Анкета|Паспорт: серия %series, номер %num|Выдан %issuer|Код подразделения %unit ~ Проверка печати|Тиражная серия %series|Номер листа %num|Код макета %unit

supplier
У фирмы %org в графе «Отрасль» стоит «%sector».|Из выписки: ИНН %legal, ОГРН %ogrn. ~ В магазине заказ %legal готов. Штрихкод товара %ogrn.|Когда забирать посылку?
Vendor: %org. Industry: %sector.|Company tax ID %legal. ОГРН %ogrn. ~ Stock counting sheet|Product barcode %ogrn. Purchase order %legal.
Не забудь проверить ОГРН %ogrn и ИНН %legal.|Поставщик %org, сфера деятельности — %sector. ~ Не забудь про поставку. Номер накладной %legal, штрихкод %ogrn.
Новый контрагент|%org|Отрасль: %sector|ИНН юрлица %legal|ОГРН %ogrn ~ Новый каталог|Код издания %legal|Штрихкод %ogrn

work
В штате он %role, оклад %pay.|Личный ИНН %personal, СНИЛС %snils. ~ В задании по языку склоняйте слово «%role». Аренда класса %pay.
Employee job title: %role. Salary: %pay.|Personal tax ID %personal, SNILS %snils. ~ Translate the phrase «%role» in class. Room rental costs %pay.
Она не возражает. Должность %role, зарплата %pay.|ИНН физлица %personal. СНИЛС %snils. ~ В словаре нет статьи «%role». Плата за аренду помещения %pay.
Кадры|ИНН сотрудника %personal|СНИЛС %snils|Должность %role|Оклад %pay ~ Учебное задание|Разберите по составу «%role»|Бюджет на аренду %pay

contact
Позвоните по номеру %tel или пришлите копию на %mail. ~ Проверьте сумму по заказу %personal. Номер квитанции %dnum.
Please call %tel. Send a copy to %mail as well. ~ Please find order %personal. Its receipt number is %dnum.
Письмо на %mail не дошло, вот телефон %tel. ~ Скан не открылся, повторите отправку квитанции %personal.
Обратная связь|Почта: %mail|Телефон: %tel ~ Журнал доставки писем|Номер рассылки %personal|Всего писем %cvv

network
Открывал %url с IP %ip. В журнале cookie %cookie.|MAC устройства %mac. ~ В журнале сборка 192.0.2.%tail и время на таймере %clock. Тема compact.
Browser log|Source IP: %ip|MAC: %mac|GET %url|Cookie: %cookie ~ Release log|Package version: 192.0.2.%tail|Frame time: %clock|theme=compact
Сайт %url не открывается. IP %ip, MAC %mac.|В запросе Cookie: %cookie. ~ Версия 192.0.2.%tail не запускается. Кадр %clock. Настройка theme=compact.
Проверили страницу %url. Клиент с адресом %ip.|Аппаратный адрес %mac. Пара cookie %cookie. ~ Проверили пакет 192.0.2.%tail. Отметка в видеоредакторе %clock.|Параметр заставки theme=compact.

payment
Получатель %org, расчётный счёт %settlement.|Вопросы по договору принимает %name %patron %fam. ~ Заказ %settlement закрыт. Платёж прошёл %born.
Transfer to %org, corporate settlement account %settlement.|For payment queries email %mail. ~ Delivery reference %settlement. Goods received %born.
Счёт для расчётов %org не менялся: %settlement.|Выписку попросил сотрудник %fam %name %patron. ~ Код заказа %settlement не менялся. Выписку запросили %born.
Получатель по договору %org|ИНН %legal|Р/с %settlement|Банк %bank|Телефон %tel ~ Отчёт по накладной|Код отгрузки %settlement|Заказ %legal|Дата %born
"""


def render(pattern, fields, has_entities):
    text = ""
    pos = 0
    entities = []
    for line in pattern.split("|"):
        if text:
            text += "\n"
        pos = 0
        for atom in line.split():
            chunk = re.sub("%([a-z]+)", lambda m: fields[m[1]], atom)
            if pos + 1 + len(chunk) > 75:
                text += "\n"
                pos = 0
            if pos:
                text += " "
                pos += 1
            if has_entities:
                for m in re.finditer("%([a-z]+)", atom):
                    start = len(text) + m.start()
                    entities.append(dict(start=start, end=start+len(fields[m[1]]), type=TYPE[m[1]]))
            text += chunk
            pos += len(chunk)
    return dict(text=text, entities=entities)


def generate():
    data = []
    rng = random.Random(SEED)
    for block in PAIRS.strip().split("\n\n"):
        group, *lines = block.splitlines()
        assert len(lines) == 4
        for j, pair in enumerate(lines):
            positive, negative = pair.split(" ~ ")
            for k in range(4):
                i = k*4+j
                fields = values(i)
                fields.update(tail=str(31+i), clock=f"02:14:00:28:10:{10+i}")
                for label in ([True, False] if k%2 == 0 else [True]):
                    row = render(positive if label else negative, fields, label)
                    data.append(dict(family=f"{group}/{j}", **row))
    rng.shuffle(data)
    for i, row in enumerate(data):
        row["id"] = f"balanced-{i+1:04d}"
    return data


def describe(rows):
    official = set(re.findall(r"\(\x60([^\x60]+)\x60\) \|", GUIDE.read_text(encoding="utf-8")))
    assert set(LABELS) == official and len(official) == 51
    counts, unique, families, cues = Counter(), defaultdict(set), defaultdict(Counter), Counter()
    assert len({r["text"] for r in rows}) == len({r["id"] for r in rows}) == len(rows)
    for row in rows:
        t = row["text"]
        kind = "positive" if row["entities"] else "negative"
        families[row["family"]][kind] += 1
        cues[kind] += bool(CUE.search(t))
        assert "\t" not in t and all(0 < len(l) <= 75 and l.strip() == l for l in t.split("\n"))
        last = 0
        for e in row["entities"]:
            a, b, label = e["start"], e["end"], e["type"]
            assert 0 <= last <= a < b <= len(t)
            v = t[a:b]
            assert "\n" not in v and v == v.strip()
            counts[label] += 1
            unique[label].add(v)
            last = b
    assert all(v == {"positive": 4, "negative": 2} for v in families.values())
    assert set(counts) == official and min(map(len, unique.values())) >= 12
    assert cues["positive"] == 2*cues["negative"]
    return dict(rows=len(rows), negative_rows=sum(not r["entities"] for r in rows),
                families=len(families), entities=sum(counts.values()), class_counts=counts,
                unique_values_per_class={k:len(v) for k,v in unique.items()},
                max_line_length=max(len(l) for r in rows for l in r["text"].splitlines()),
                max_lines=max(len(r["text"].splitlines()) for r in rows),
                explicit_negative_cue=CUE.pattern, cue_counts=cues, seed=SEED,
                grouping="Keep whole paired family together. Values repeat across families.",
                generator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    rows = generate()
    report = describe(rows)
    blob = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True)+"\n" for r in rows).encode()
    report["generated_jsonl_sha256"] = hashlib.sha256(blob).hexdigest()
    meta = (json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2)+"\n").encode()
    args.out.mkdir(exist_ok=True, parents=True)
    for name, content in [("balanced.jsonl",blob), ("balanced-manifest.json",meta)]:
        path = args.out / name
        if args.verify:
            if path.read_bytes() != content:
                raise ValueError(f"{name} mismatch")
        else:
            with path.open("xb") as f:
                f.write(content)
    print(report["generated_jsonl_sha256"])


if __name__ == "__main__":
    main()
