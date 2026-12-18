"""Sealed contrast control: non-PII lookalikes and unrelated negation."""
import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from string import Formatter


ROOT = Path(__file__).resolve().parents[2]
DIRECTORY = ROOT / "experiments/ner/ml_scraber/cpu90-12"
DATASET = DIRECTORY / "contrast.jsonl"
MANIFEST = DIRECTORY / "contrast-manifest.json"

# Six distinct stems are used per positive family, with nine distinct
# negative documents. Each context has its own meaningful non-PII numbers.
_ITEMS = ("рамки", "петли", "ролики", "стойки", "шкивы", "гильзы",
          "чехлы", "линейки", "пружины", "валы", "скобы", "шпули")
_WORDS = ("piston", "ferrule", "hinge", "fulcrum", "jig", "louver",
          "collet", "lantern", "washer", "spindle", "crank", "bridge")
_MONTHS = ("января", "февраля", "марта", "апреля", "мая", "июня",
           "июля", "августа", "сентября", "октября", "ноября", "декабря")

# Lookalike values are not annotated: internal references, dimensions,
# prices of goods, stock quantities, deadlines, device versions and
# permissions in a system independent of any particular person.
_NEGATIVE = {
    "order": (
        "Заказ {n} поступил на склад. Комплектов «{item}» — {k}.",
        "Order #{n}; rack section {k}. Shipment contains {item_en}.",
        "Партия {n} готова к отгрузке. В накладной строка {k}.",
    ),
    "serial": (
        "Серийный номер ткацкого станка: {s}. Проверить ремень.",
        "Asset serial {s}. Spare part {item_en}; shelf {k}.",
        "Заводской номер учебного насоса {s}; цикл проверки {k}.",
    ),
    "money": (
        "Цена изделия в каталоге: {price} руб. Заказано {k} шт.",
        "Unit price GBP {price}, quantity {k}. Item: {item_en}.",
        "За аренду витрины начислено {price} руб. за месяц.",
    ),
    "calendar": (
        "Дата доставки: {date}. Курьер забирает {k} коробок.",
        "Deadline for parts: {iso}. Total pages: {k}.",
        "Дата поверки измерителя — {day} {month} 2036 года.",
    ),
    "ticket": (
        "Входной билет № {n}. Сеанс {hh}:{mm}; сектор {k}.",
        "Session slot {hh}:{mm}, ticket reference {n}, row {k}.",
        "Номер ремонтной заявки {n}, подъёмная платформа {k}.",
    ),
    "version": (
        "Версия прошивки 4.{k}.1.{v}. Запуск стенда через минуту.",
        "Firmware build 7.{k}.{small}.{v}; release channel stable.",
        "Пакет сборки {s}; версия алгоритма 3.{k}.{v}.",
    ),
    "inventory": (
        "Каталог оборудования: позиция {n}, полка {k}, секция {v}.",
        "Item {item_en}: stock code {s}, bin {k}, count {small}.",
        "На складе хранятся {item}. Инвентарный код — {n}.",
    ),
    "dimensions": (
        "Размер рамы {k}×{v} см. Масса груза {price} г.",
        "Width {price} mm; height {v} mm; depth {k} mm.",
        "Деталь имеет диаметр {v} мм и толщину {k} мм.",
    ),
    "coordinates": (
        "Позиция плитки на экране: x={x}, y={y}. Масштаб {k}%.",
        "Screen position ({x}, {y}), unit pixels; tile {small}.",
        "Точечный рисунок: x={x}, y={y} мм от края листа.",
    ),
    "roles": (
        "В сценарии игры роль «{role}», уровень {k}, фаза {v}.",
        "Permission role: {role_en}; priority {k}, revision {v}.",
        "Роль модуля в схеме: {module}; номер канала {k}.",
    ),
    "codes": (
        "Код ошибки {n}; узел испытательной схемы {k}.",
        "Part assembly code {s}; cycle {k}, phase {v}.",
        "Код подтверждения операции из SMS: {otp}.",
    ),
    "formal-reference": (
        "Образец методички: раздел {k}, параграф {v}, лист {small}.",
        "Reference document revision {s}, appendix {k}.",
        "Купон на пробную печать {n}. Номер образца {k}.",
    ),
}

# Positive controls keep the unrelated negation separate from the annotated
# value, and vary their position in the sentence/document.
_POSITIVE = {
    "order": (
        "Комплект не собран. Связь с получателем: {EMAIL}.",
        "Order is not ready. Phone for dispatch: {ТЕЛЕФОН}.",
        "Заказ {n} ещё не оплачен. Расчётный счёт {РАСЧЕТНЫЙ_СЧЕТ}.",
    ),
    "serial": (
        "Станок не запущен. В журнале машины указан VIN {VIN}.",
        "Запасная деталь ещё не прибыла. Госномер автомобиля {ГОСНОМЕР}.",
        "Inspection is not complete. Vehicle title (ПТС): {ПТС}.",
    ),
    "money": (
        "Тариф аренды не менялся. Зарплата сотрудника {ЗАРПЛАТА}.",
        "The invoice is not settled. Personal bank account: {СЧЕТ}.",
        "Сумма заказа не подтверждена. IBAN получателя: {IBAN}.",
    ),
    "calendar": (
        "Срок печати не переносили. Дата рождения заявителя {ДАТА_РОЖДЕНИЯ}.",
        "The delivery date is not fixed. Card expires {КАРТА_СРОК}.",
        "Дата поверки не согласована. Место рождения {МЕСТО_РОЖДЕНИЯ}.",
    ),
    "ticket": (
        "Билет не напечатан. Серия паспорта РФ {ПАСПОРТ_СЕРИЯ}.",
        "The seat is not reserved. Passport number (RF) {ПАСПОРТ_НОМЕР}.",
        "Место в зале не выбрано. Для связи оставили {EMAIL}.",
    ),
    "version": (
        "Версию модуля ещё не меняли. IP-адрес клиента {IP}.",
        "Firmware update is not started. MAC of device: {MAC}.",
        "Сборка не завершена. URL тестового кабинета {URL}.",
    ),
    "inventory": (
        "Поставка ещё не принята. ИНН юрлица {ИНН_ЮЛ}.",
        "The rack is not assembled. URL of the request: {URL}.",
        "Инвентаризацию не закончили. СНИЛС представителя {СНИЛС}.",
    ),
    "dimensions": (
        "Раму не окрасили. Адрес получателя: {УЛИЦА}, {ДОМ_КВАРТИРА}.",
        "The carton is not sealed. Town: {ГОРОД}; postcode {ИНДЕКС}.",
        "Размер коробки не утверждён. Телефон адресата {ТЕЛЕФОН}.",
    ),
    "coordinates": (
        "Масштаб рисунка не сохранился. GPS-точка курьера {ГЕОЛОКАЦИЯ}.",
        "The preview is not rendered. Exact URL: {URL}.",
        "Калибровка ещё не прошла. IP терминала {IP}.",
    ),
    "roles": (
        "Новый уровень игры не открыт. Должность сотрудника {ДОЛЖНОСТЬ}.",
        "The permission change is not approved. Login: {ЛОГИН}.",
        "Канал модуля не переключили. Cookie сеанса {COOKIE}.",
    ),
    "codes": (
        "Ошибка не устранена. Токен тестового API {ТОКЕН}.",
        "The repair is not logged. Temporary password: {ПАРОЛЬ}.",
        "Заявка не закрыта. PIN банковской карты {КАРТА_PIN}.",
    ),
    "formal-reference": (
        "Правку не согласовали. Водительское удостоверение № {ВУ_НОМЕР}.",
        "The appendix is not printed. E-mail for review {EMAIL}.",
        "Лист согласования не подписан. ОГРН организации {ОГРН}.",
    ),
}


def _inn(num):
    return num + str(sum(int(d)*w for d,w in zip(num,(2,4,10,3,5,9,4,6,8)))%11%10)


def _negative_values(group, index):
    unique=group*9+index
    word_index=(group*5+index*7)%len(_ITEMS)
    return {
        "n": 241083+unique*781, "s": f"QX-{7831+unique*19}-{31+index}",
        "k": 3+unique%47, "v": 11+unique%89, "small": 2+unique%29,
        "price": f"{891+unique*137:,}".replace(","," "),
        "date": f"{1+unique%26:02}.{1+unique%12:02}.2036",
        "iso": f"2037-{1+unique%12:02}-{1+unique%26:02}",
        "day":1+unique%24,"month":_MONTHS[unique%12],
        "hh": f"{8+unique%10:02}","mm":f"{(unique*7)%60:02}",
        "x":f"{12.04+unique*.371:.2f}", "y":f"{22.04+unique*.531:.2f}",
        "item":_ITEMS[word_index], "item_en":_WORDS[word_index],
        "role":("следопыт","алхимик","лучник","летописец","картограф-герой",
                "проводник-герой","страж башни","кузнец-герой","певец-герой")[index],
        "role_en":("read only","review queue","preview mode","build approval",
                   "guest view","test operator","status view","editor access",
                   "draft preview")[index],
        "module":("буфер","секвенсор","развилка","фильтр","приёмник","коммутатор",
                  "матрица","разветвитель","ретранслятор")[index],
        "otp": f"{4107+unique*31:04}",
    }


def _values(group,index):
    unique=group*6+index
    token=hashlib.sha256(f"contrast-fake-{unique}".encode()).hexdigest()
    prefix=_WORDS[(group*5+index*7)%len(_WORDS)]
    tail=61237981+unique*91631
    ogrn=f"126990{483916+unique*491:06}"
    snils=f"{741826317-unique*601273:09}"
    snils_checksum=sum(int(d)*w for d,w in zip(snils,range(9,0,-1)))%101%100
    iban_data=f"00000000{4173181931+unique*7419:010}"
    letters="АВЕКМНОРСТУХ"
    return {
        "EMAIL":f"{prefix}{unique}@draft.example.invalid",
        "ТЕЛЕФОН":f"+1 (512) 555-{100+unique:04}",
        "РАСЧЕТНЫЙ_СЧЕТ":f"40702810{tail:012}",
        "VIN":f"ZXZMOCK7B1T{673119+unique*716:06}".replace("O","0"),
        "ГОСНОМЕР":f"{letters[unique%12]}{273+unique*5:03}МР {51+unique%40}",
        "ПТС":f"{41+unique%45} УТ {461729+unique*317:06}",
        "ЗАРПЛАТА":f"{78+unique*2} 900 рублей в месяц",
        "СЧЕТ":f"40817810{tail:012}",
        "IBAN":"DE"+f"{98-int(iban_data+'131400')%97:02}"+iban_data,
        "ДАТА_РОЖДЕНИЯ":f"{1+unique%24:02}.{1+unique%12:02}.{1970+unique%26}",
        "КАРТА_СРОК":f"{1+unique%12:02}/{31+unique//12}",
        "МЕСТО_РОЖДЕНИЯ":f"пос. {_ITEMS[unique%12].capitalize()}ный Лог",
        "ПАСПОРТ_СЕРИЯ":f"{51+unique%40:02} {12+unique%58:02}",
        "ПАСПОРТ_НОМЕР":f"{136471+unique*619:06}",
        "IP":f"192.0.2.{39+unique}",
        "MAC":f"0A:{51+unique:02X}:B1:87:AD:E3",
        "URL":f"https://{prefix}.example.invalid/t/{331+unique}",
        "ИНН_ЮЛ":_inn(f"99{4183729+unique*651:07}"),
        "СНИЛС":f"{snils[:3]}-{snils[3:6]}-{snils[6:]} {snils_checksum:02}",
        "УЛИЦА":f"пер. Тихих {_ITEMS[unique%12].capitalize()}",
        "ДОМ_КВАРТИРА":f"д. {7+unique}, кв. {51+2*unique}",
        "ГОРОД":f"г. Берёзосклонск", "ИНДЕКС":f"{3007+unique*163:06}",
        "ГЕОЛОКАЦИЯ":f"{-43.081731+unique*.1831:.6f}, {-137.621941+unique*.313:.6f}",
        "ДОЛЖНОСТЬ":("реставратор станков","мастер переплёта","монтажник",
                     "технический редактор","архивист","керамист")[index],
        "ЛОГИН":f"{prefix}_fixture{unique}",
        "COOKIE":f"test_cookie={token[:15]}",
        "ТОКЕН":f"mock_{token[-27:]}", "ПАРОЛЬ":f"!{prefix}{731+unique}#Sq",
        "КАРТА_PIN":f"{3171+unique*53:04}",
        "ВУ_НОМЕР":f"{871639-unique*761:06}",
        "ОГРН":ogrn+str(int(ogrn)%11%10),
    }


def _make(identifier,family,template,values):
    pieces,entities=[],[]
    offset=0
    for literal,kind,_,_ in Formatter().parse(template):
        pieces.append(literal)
        offset+=len(literal)
        if kind is not None:
            value=str(values[kind])
            pieces.append(value)
            if kind.isupper():
                entities.append({"start":offset,"end":offset+len(value),"type":kind})
            offset+=len(value)
    return {"id":identifier,"family":family,"text":"".join(pieces),"entities":entities}


def generate():
    for group,(family,forms) in enumerate(_NEGATIVE.items()):
        for index in range(9):
            template=forms[(index+group)%len(forms)]
            yield _make(f"contrast-negative-{family}-{index:02}",f"{family}/negative",
                        template,_negative_values(group,index))
    for group,(family,forms) in enumerate(_POSITIVE.items()):
        for index in range(6):
            template=forms[(index+group)%len(forms)]
            values={**_negative_values(group,index),**_values(group,index)}
            yield _make(f"contrast-positive-{family}-{index:02}",f"{family}/positive",
                        template,values)


def _canonical(row):
    return json.dumps(row,ensure_ascii=False,sort_keys=True,separators=(",",":"))


def selfcheck():
    official=set(re.findall(r"^\|.*?\(`([^`]+)`\)",
                            (ROOT/"extracted/docs/classes.md").read_text(),re.M))
    rows=list(generate())
    markers=re.compile(r"\b(?:не|нет|без|no|not|never|none|nil|null|missing|"
                       r"unavailable|absent|unknown|blank|empty|отсутств\w*|"
                       r"пуст\w*|скры\w*|удал\w*|лишен\w*|исключ\w*)\b",re.I)
    negative=positive=0
    classes=Counter()
    for row in rows:
        last=0
        if row["entities"]:
            positive+=1
            assert markers.search(row["text"])
        else:
            negative+=1
            assert not markers.search(row["text"]),(row["id"],markers.search(row["text"]))
        assert len(row["text"])<=180 and "\t" not in row["text"] and "\r" not in row["text"]
        for item in row["entities"]:
            a,b,kind=item["start"],item["end"],item["type"]
            assert last<=a<b<=len(row["text"]) and kind in official
            assert row["text"][a:b].strip()==row["text"][a:b]
            classes[kind]+=1
            last=b
    assert 80<=negative<=150 and positive>=60
    assert len(rows)==len({r["id"] for r in rows})==len({r["text"] for r in rows})
    payload="".join(_canonical(r)+"\n" for r in rows)
    return {"source_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "generated_jsonl_sha256":hashlib.sha256(payload.encode()).hexdigest(),
            "documents":len(rows),"negative_documents":negative,
            "positive_documents":positive,"entities":sum(classes.values()),
            "classes":len(classes),"class_counts":dict(sorted(classes.items())),
            "families":dict(Counter(r["family"] for r in rows)),
            "negative_marker_hits":0,"positive_marker_hits":positive,
            "annotation":"single programmatic annotation from official classes",
            "notes":"Synthetic positives use negation of another fact. Negatives contain no matching marker tokens. Independent semantic review remains necessary.",
            "detector_run":False}


def write():
    result=selfcheck()
    payload="".join(_canonical(r)+"\n" for r in generate())
    assert hashlib.sha256(payload.encode()).hexdigest()==result["generated_jsonl_sha256"]
    DIRECTORY.mkdir(parents=True,exist_ok=True)
    DATASET.write_text(payload,encoding="utf-8")
    MANIFEST.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write",action="store_true")
    args=parser.parse_args()
    print(json.dumps(write() if args.write else selfcheck(),ensure_ascii=False,indent=2))
