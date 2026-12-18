"""Deterministic detectors for the 51 PII classes. Standard library only.

    scan(text)             every candidate with its rule, anchor and checksum status
    select(found)          candidates cleared for publication, without overlaps
    predict(text, classes) scorer rows for one document

Label rules fire on a label next to the value. Shape rules fire on the value
alone and publish only when the value validates itself (checksum, known
prefix, unambiguous format); the rest stay as unpublished hints.
"""
from dataclasses import dataclass
from functools import partial
import math
import re
from urllib.parse import urlsplit

from pii_checks import (card_bin_ok, digits, iban_valid, inn_valid, ip_valid, luhn_valid,
                        ogrn_valid, plate_region_ok, snils_valid, swift_valid)
from pii_names import TOKEN as NAME_TOKEN
from pii_names import find_names

COLON = r"[ \t]*[\"'»”]?[ \t]*[:=][ \t]*"
SPACE = r"[ \t]+"
BOTH = rf"(?:{COLON}|{SPACE})"
START = r"(?<![\w-])"
STOP = r"(?![\w-])"
OPEN_QUOTES = {'"': '"', "'": "'", "«": "»", "“": "”"}


@dataclass(frozen=True, slots=True)
class Candidate:
    start: int
    end: int
    type: str
    rule: str
    anchor: str = ""
    checksum: str = ""
    publish: bool = True


# ---------------------------------------------------------------- value patterns

PAN = re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)")
EXPIRY = re.compile(r"(?<![\d/])(?:0[1-9]|1[0-2])[/.](?:\d{4}|\d{2})(?![\d]|[./]\d)")
CVV = re.compile(r"(?<!\d)\d{3,4}(?!\d)")
PIN = re.compile(r"(?<!\d)\d{4,6}(?!\d)")
ESP = re.compile(r"(?<!\d)\d{3}-\d{10}(?![\d-])")
ACCOUNT = re.compile(r"(?<!\d)(?:\d[ .]?){19}\d(?!\d)")
BIK = re.compile(r"(?<!\d)\d{9}(?!\d)")
SWIFT = re.compile(r"(?<![\w])[A-Za-z]{4}[A-Za-z]{2}[A-Za-z0-9]{2}(?:[A-Za-z0-9]{3})?(?!\w)")
IBAN = re.compile(r"(?<!\w)[A-Za-z]{2}\d{2}(?:[ ]?[A-Za-z0-9]{1,4}){2,8}(?!\w)")
OGRN = re.compile(r"(?<!\d)\d{13}(?!\d)|(?<!\d)\d{15}(?!\d)")
INN = re.compile(r"(?<!\d)\d{12}(?!\d)|(?<!\d)\d{10}(?!\d)")
SNILS = re.compile(r"(?<!\d)\d{3}[- ]\d{3}[- ]\d{3}[ -]?\d{2}(?!\d)")
SNILS_ANY = re.compile(rf"{SNILS.pattern}|(?<!\d)\d{{11}}(?!\d)")
DEPT = re.compile(r"(?<!\d)\d{3}-?\d{3}(?!\d)")
OSAGO = re.compile(r"[А-ЯA-Z]{3}(?:[ \t]*№[ \t]*|[ \t]*-[ \t]*|[ \t]+)\d{10}(?!\d)", re.IGNORECASE)
PTS = re.compile(r"(?:\d{2}[ ]?[А-ЯA-Z]{2}[ ]?\d{6}|\d{15})(?!\d)", re.IGNORECASE)
PLATE_LETTERS = "АВЕКМНОРСТУХABEKMHOPCTYX"
PLATE = re.compile(rf"[{PLATE_LETTERS}]\d{{3}}[{PLATE_LETTERS}]{{2}}[- ]?(\d{{2,3}})(?!\w)")
VIN = re.compile(r"(?<!\w)[A-HJ-NPR-Z0-9]{17}(?!\w)", re.IGNORECASE)
DATE = re.compile(r"(?<![\d./-])\d{4}-\d{2}-\d{2}(?![\d-])|(?<![\d./-])\d{1,2}[./]\d{1,2}[./]\d{4}(?![\d./])")
INDEX = re.compile(r"(?<!\d)\d{6}(?!\d)")
PHONE_RUN = re.compile(r"(?<![\w-])\+?\d[\d \t()\-]{6,24}\d(?!\w|-)")
EMAIL = re.compile(r"(?<![\w@.+-])[\w.+-]+@(?:[\w-]+\.)+(?:[^\W\d_]{2,63}|xn--[\w-]+)(?![\w@-]|\.[\w-])",
                   re.IGNORECASE)
IPV4 = re.compile(r"(?<![\w.])(?:[0-9]{1,3}\.){3}[0-9]{1,3}(?![\w]|\.[0-9])")
IPV6 = re.compile(r"(?<![\w:])[0-9A-Fa-f:]*:[0-9A-Fa-f:.]*(?![\w:])")
MAC = re.compile(r"(?<![\w:-])(?:[0-9A-Fa-f]{2})([:-])(?:[0-9A-Fa-f]{2}\1){4}[0-9A-Fa-f]{2}(?![\w:-])")
URL_SCHEME = re.compile(r"(?<![\w@])https?://[^\s<>\"'\[\]{}|\\^`]+", re.IGNORECASE)
BARE_URL = re.compile(
    r"(?<![\w@./:-])(?:[A-Za-z0-9](?:[\w-]*[A-Za-z0-9])?\.)+([A-Za-zа-яА-Я]{2,63})(?::\d{2,5})?"
    r"(?:[/#?][^\s<>\"'\[\]{}|\\^`]*)?"
)
GEO_DECIMAL = re.compile(r"(?<![\w.])(-?\d{1,3}\.\d{4,})[ \t]*[,;][ \t]*(-?\d{1,3}\.\d{4,})(?![\w.])")
GEO_DMS = re.compile(
    r"\d{1,3}°[ \t]*\d{1,2}[′'][ \t]*\d{1,2}(?:[.,]\d+)?[″\"]?[ \t]*[NSEWСЮЗВ]"
    r"[ \t,]+(?:\d{1,3}°[ \t]*\d{1,2}[′'][ \t]*\d{1,2}(?:[.,]\d+)?[″\"]?[ \t]*[NSEWСЮЗВ])",
    re.IGNORECASE,
)
GEO_HEMI = re.compile(r"(?<![\w.])([NSEWСЮЗВ])(\d{1,3}\.\d{3,})[ \t]+([NSEWСЮЗВ])(\d{1,3}\.\d{3,})(?![\w.])",
                      re.IGNORECASE)
TOKEN_PREFIX = re.compile(
    r"(?<![\w-])(?:glpat-[A-Za-z0-9_-]{16,}|xox[abopsr]-[A-Za-z0-9-]{10,}|"
    r"(?:sk|rk)_(?:live|test|prod)_[A-Za-z0-9]{10,}|gh[pousr]_[A-Za-z0-9]{20,}|"
    r"github_pat_[A-Za-z0-9_]{20,}|gd_pat_[A-Za-z0-9]{16,}|(?:AKIA|ASIA)[A-Z0-9]{16}|"
    r"ya29\.[A-Za-z0-9_-]{20,}|AIza[A-Za-z0-9_-]{20,})"
)
JWT = re.compile(r"(?<![\w-])eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}")
LOGIN = re.compile(r"[A-Za-z][A-Za-z0-9_@+-]*(?:\.[A-Za-z0-9_@+-]+)*")
PASSWORD = re.compile(r"[^\s\"'<>{};,|]{4,64}")
TOKEN_VALUE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._~+/=-]{7,511}")
SALARY = re.compile(
    r"(?:[$€£][ \t]*)?(?:\d{1,3}(?:[ \u00a0,]\d{3})*(?:[.,]\d{1,2})?|\d+(?:[.,]\d{1,2})?)[ \t]*"
    r"(?:(?:тыс|млн)\.?[ \t]*)?(?:руб(?:лей|ля|ль)?\.?|₽|USD|EUR|RUB|[$€£])[ \t]*"
    r"(?:(?:/|в)[ \t]*мес(?:яц)?\.?)?",
    re.IGNORECASE,
)
STREET_TYPE = (r"улица|улице|улицы|ул\.|проспект|проспекте|пр-т|пр\.|пер\.|переулок|бульвар|б-р|шоссе|ш\.|"
                r"набережная|наб\.|проезд|тракт|аллея|тупик|линия|площадь|пл\.|микрорайон|мкр\.|квартал")
STREET_WORD = r"[А-ЯЁ](?!(?:Дом|Город|Улица|Переулок|Проспект|Бульвар|Шоссе|Площадь)(?![\w-]))[А-Яа-яЁё-]+"
STREET_WORDS = rf"{STREET_WORD}(?:[ \t]+{STREET_WORD}){{0,2}}"
STREET_NUMBER = rf"\d{{1,4}}(?:-[а-яё]+|-летия)?(?:[ \t]+(?i:лет|года|летия))?(?:[ \t]+{STREET_WORD}){{0,2}}"
STREET_NAME = rf"(?:(?i:им(?:ени)?\.?)[ \t]+)?(?:{STREET_NUMBER}|{STREET_WORDS})"
STREET_FORWARD = re.compile(rf"(?<![\w-])(?i:{STREET_TYPE})[ \t]+{STREET_NAME}(?![\w-])")
STREET_REVERSE = re.compile(rf"(?<![\w-]){STREET_WORD}(?:[ \t]+{STREET_WORD}){{0,2}}[ \t]+(?i:{STREET_TYPE})(?![\w-])")
HOUSE = re.compile(
    r"(?<![\w-])(?i:д(?:ом)?\.?|вл(?:адение)?\.?)[ \t]*\d+[А-Яа-яA-Za-z]?(?:/\d+)?"
    r"(?:\s*,\s*(?i:корп(?:ус)?\.?|стр(?:оение)?\.?|кв(?:артира)?\.?|оф(?:ис)?\.?|пом(?:ещение)?\.?|подъезд|этаж|вл(?:адение)?\.?)"
    r"[ \t]*\d+[А-Яа-яA-Za-z]?)*"
)
CITY_MARK = re.compile(r"(?<![\w-])(?i:город|гор\.|г\.)[ \t]*([А-ЯЁ][А-Яа-яЁё-]+)")
REGION = re.compile(
    r"(?<![\w-])[А-ЯЁ][а-яё]+(?:-[А-ЯЁ][а-яё]+)?[ \t]+(?:(?i:автономный|автономная)[ \t]+)?"
    r"(?i:край|края|краю|краем|крае|область|области|областью|"
    r"район|района|району|районом|районе|округ|округа|округу|округом|округе|обл\.|р-н|р-на|р-ну|р-ном|р-не)(?![\w-])"
    r"|(?<![\w-])(?i:республика)[ \t]+[А-ЯЁ][а-яё]+(?:-[А-ЯЁ][а-яё]+)?(?:[ \t]*\([А-ЯЁ][а-яё]+\))?(?![\w-])"
)
GEO_PHRASE = re.compile(
    r"(?:(?i:г\.|гор\.|город|село|с\.|деревня|дер\.|пос[её]лок|пос\.|пгт|ст-ца|станица|хутор|аул|мкр\.)[ \t]*)?"
    r"[А-ЯЁ][А-Яа-яЁё-]+(?:\s*,\s*[А-ЯЁ][А-Яа-яЁё-]+){0,2}"
)
ORG_FORM = r"ООО|АО|ПАО|ЗАО|ОАО|НКО|АНО|ФГУП|ГУП|МУП|КБ|НПФ|ИП|ОДО|ТОО"
ORG_QUOTED = r"(?:«[^»\r\n]{2,80}»|\"[^\"\r\n]{2,80}\")"
ORG = re.compile(
    rf"(?<![\w-])(?:{ORG_FORM})[ \t]+(?:(?i:КБ|Банк)[ \t]+)?{ORG_QUOTED}(?:[ \t]*\((?:{ORG_FORM})\))?(?![\w-])"
    rf"|(?<![\w-])(?i:КБ|Банк)[ \t]+{ORG_QUOTED}(?:[ \t]*\((?:{ORG_FORM})\))?(?![\w-])"
    rf"|(?<![\w-]){ORG_QUOTED}[ \t]*\((?:{ORG_FORM})\)(?![\w-])"
    rf"|(?<![\w-])ИП[ \t]+(?:{NAME_TOKEN.pattern})(?:[ \t]+(?:{NAME_TOKEN.pattern})){{1,2}}(?![\w-])"
)
BANK_WORD = re.compile(r"(?i)\b(?:банк|кб)\b")
CAMEL_ORG = re.compile(r"(?<![\w-])[А-ЯЁ][а-яё]{1,}[А-ЯЁ][а-яё]{1,}(?![\w-])")
JOB_HEADS = (
    r"директор|руководитель|начальник|заведующий|управляющий|менеджер|специалист|инженер|бухгалтер|аналитик|"
    r"консультант|секретарь|референт|юрист|экономист|финансист|кассир|продавец|оператор|диспетчер|водитель|"
    r"экспедитор|курьер|кладовщик|товаровед|мерчендайзер|супервайзер|тренер|преподаватель|учитель|врач|"
    r"фельдшер|фармацевт|лаборант|технолог|конструктор|проектировщик|архитектор|дизайнер|верстальщик|"
    r"программист|разработчик|тестировщик|администратор|инспектор|контролёр|аудитор|ревизор|казначей|логист|"
    r"закупщик|снабженец|маркетолог|копирайтер|редактор|корректор|журналист|переводчик|библиотекарь|"
    r"архивариус|делопроизводитель|механик|электрик|слесарь|токарь|фрезеровщик|сварщик|монтажник|маляр|"
    r"штукатур|плотник|столяр|пекарь|повар|кондитер|бармен|официант|уборщик|охранник|грузчик|"
    r"комплектовщик|фасовщик|упаковщик|машинист|моторист|рулевой|бортпроводник|пилот|штурман|капитан|"
    r"матрос|проводник|кондуктор|монтёр|наладчик|регулировщик|испытатель|стажёр|практикант|ассистент|"
    r"помощник|заместитель|агент|представитель|куратор|координатор|модератор|хостес|промоутер|рекрутер|"
    r"бариста|флорист|ветеринар|зоотехник|агроном|геодезист|картограф|оценщик|страховщик|брокер|трейдер|"
    r"мастер|прораб|бригадир"
)
JOB_HEADS += (
    r"|воспитатель|педагог|методист|тьютор|логопед|дефектолог|психолог|социолог|историк|филолог|лингвист|биолог|химик|"
    r"физик|математик|геолог|геофизик|эколог|гидролог|метеоролог|адвокат|нотариус|судья|прокурор|следователь|дознаватель|"
    r"пристав|участковый|криминалист|кинолог|пожарный|спасатель|полицейский|военнослужащий|офицер|телохранитель|"
    r"сторож|вахтёр|консьерж|дворник|садовник|озеленитель|лесник|егерь|охотник|рыбак|животновод|дояр|скотник|"
    r"птичник|свиновод|механизатор|тракторист|комбайнёр|рыбообработчик|мясник|обвальщик|шеф|су-шеф|сомелье|батлер|"
    r"горничная|посудомойка|мойщик|прачка|гладильщица|портной|швея|закройщик|обувщик|ювелир|часовщик|оптик|гравёр|"
    r"реставратор|экскурсовод|гид|документовед|социальный[ \t]+работник|музейный[ \t]+работник|дорожный[ \t]+рабочий|"
    r"почтальон|телефонист|телеграфист|радист|связист|кабельщик|линейщик|газовщик|энергетик|теплотехник|сантехник|"
    r"газосварщик|электрогазосварщик|шлифовщик|сверловщик|строгальщик|зуборезчик|инструментальщик|станочник|"
    r"прессовщик|штамповщик|литейщик|формовщик|модельщик|кузнец|металлург|сталевар|прокатчик|вальцовщик|"
    r"горнорабочий|шахтёр|бурильщик|крановщик|стропальщик|такелажник|бульдозерист|экскаваторщик|асфальтоукладчик|"
    r"путеец|обходчик|кочегар|истопник|аппаратчик|стекольщик|паркетчик|печник|трубоукладчик|каменщик|бетонщик|"
    r"арматурщик|кровельщик|плиточник|медсестра|медбрат|санитар|сиделка|няня|гувернантка|провизор|стоматолог|"
    r"терапевт|хирург|педиатр|гинеколог|кардиолог|невролог|офтальмолог|отоларинголог|дерматолог|эндокринолог|"
    r"онколог|анестезиолог|реаниматолог|рентгенолог|акушер|акушерка|массажист|косметолог|парикмахер|визажист|"
    r"стилист|имиджмейкер|фотограф|видеограф|режиссёр|звукорежиссёр|монтажёр|актёр|певец|музыкант|хореограф|"
    r"балетмейстер|продюсер|иллюстратор|аниматор|геймдизайнер|блогер|таргетолог|контекстолог|арбитражник|"
    r"веб-мастер|сисадмин|дата-сайентист|юрисконсульт|риелтор|актуарий|андеррайтер|маркшейдер|землемер|"
    r"кадастровый[ \t]+инженер|страховой[ \t]+агент|кредитный[ \t]+инспектор|коллектор|операционист|судебный[ \t]+пристав|"
    r"учредитель|партнёр|председатель|президент|вице-президент|министр|депутат|мэр|губернатор|посол|консул|атташе|"
    r"советник|эксперт|техник|наставник|коуч|волонтёр|боцман|стюард|стюардесса|шофёр|таксист|диетолог|нутрициолог|"
    r"эпидемиолог|гигиенист|инструктор|арбитр|вожатый|завхоз|комендант|табельщик|кадровик|сорсер|хантер|тендерщик|"
    r"нормировщик|плановик|обмерщик"
    r"|тимлид|техлид|лид|руководитель[ \t]+группы|руководитель[ \t]+отдела|руководитель[ \t]+проекта|руководитель[ \t]+направления"
)
JOB_MODS = (
    r"генеральный|главный|старший|ведущий|младший|персональный|финансовый|коммерческий|технический|"
    r"исполнительный|системный|административный|региональный|корпоративный|сервисный|проектный|арт|hr|it|"
    r"бизнес|юридический|производственный|операционный|кредитный|страховой|транспортный|складской|"
    r"маркетинговый|продуктовый|дежурный|клиентский|розничный|оптовый|международный|таможенный|строительный|"
    r"монтажный|ремонтный|медицинский|научный|учебный|методический|воспитательный|лабораторный|химический|"
    r"биологический|фармацевтический|аварийный|диспетчерский|полевой|выездной|стационарный|мобильный|"
    r"удалённый|внештатный|штатный|первый|второй|третий|замещающий|исполняющий|уполномоченный|ответственный|"
    r"доверенный"
)
JOB_LATIN = (
    r"ceo|cto|cfo|coo|cmo|cio|ciso|hrd|hr|qa|devops|sysadmin|helpdesk|copywriter|recruiter|accountant|lawyer|"
    r"product[ \t]+manager|project[ \t]+manager|account[ \t]+manager|sales[ \t]+manager|marketing[ \t]+manager|"
    r"software[ \t]+engineer|(?:frontend|backend|fullstack|web|mobile|android|ios|java|python|1c)[ \t]+developer|"
    r"qa[ \t]+engineer|data[ \t]+scientist|data[ \t]+analyst|business[ \t]+analyst|ux/ui[ \t]+designer|"
    r"ui/ux[ \t]+designer|graphic[ \t]+designer|content[ \t]+manager|smm[ \t]+manager|seo[ \t]+specialist|"
    r"product[ \t]+owner|scrum[ \t]+master|team[ \t]+lead|tech[ \t]+lead|system[ \t]+administrator|"
    r"devops[ \t]+engineer|support[ \t]+engineer|it[ \t]+specialist|it[ \t]+manager|hr[ \t]+manager|"
    r"hr[ \t]+specialist|office[ \t]+manager|personal[ \t]+assistant|executive[ \t]+assistant|"
    r"general[ \t]+director|managing[ \t]+director|chief[ \t]+accountant|head[ \t]+of[ \t]+[a-z]+"
)
def _group_heads(heads):
    # All job heads start with a literal Cyrillic letter. Keep priority within each group.
    groups = {}
    for head in heads.split('|'):
        groups.setdefault(head[0], []).append(head[1:])
    return '|'.join(f"{initial}(?:{'|'.join(tails)})" for initial, tails in groups.items())


JOB = re.compile(
    rf"(?<![\w-])(?:(?i:{JOB_MODS})[ \t]+)?(?:[A-Za-z]{{2,10}}-)?(?i:{_group_heads(JOB_HEADS)})(?:-[а-яёa-z]+)?(?!\w)"
    r"(?:[ \t]+[а-яёa-z][а-яёa-z0-9-]*(?:[ \t]+[а-яёa-z][а-яёa-z0-9-]*){0,3})?"
    rf"|(?<![\w-])(?i:{JOB_LATIN})(?!\w)"
)
COOKIE_HEADER = re.compile(r"(?<![\w-])(?:Set-Cookie|Cookies|Cookie[ \t]+header|Cookie)[ \t]*:[ \t]*", re.IGNORECASE)
SESSION_COOKIE = frozenset("phpsessid jsessionid asp.net_sessionid sessionid session sid connect.sid gd_session "
                           "uid _ym_uid csrftoken token auth user_id laravel_session _session_id".split())
EMPTY_VALUE = re.compile(r"(?i)(?:не[ \t]+(?:указан\w*|заполнен\w*)|нет|пусто|отсутствует|n/a|none|null|[-—]+)")

TLDS = frozenset("""
ru com org net info biz name pro mobi asia tel travel jobs cat coop aero museum int edu gov mil arpa xyz
top site online store tech app dev cloud space website live life world today news media digital agency
studio design group team works solutions services systems network center company business finance bank
capital fund money pay shop market sale deals discount gift club fun run io ai me co tv cc gg su рф moscow
xn--p1ai by kz uz kg am ge az ua md tj tm lv lt ee fi de fr uk us eu it es pt nl be at ch se no dk pl cz
sk hu ro bg gr tr il ae sa qa kw bh om jo lb sy iq ir af pk in cn jp kr vn th id my sg ph au nz ca mx br
ar cl pe ve uy py bo ec cr pa cu do pr jm tt bs bb ht lu mc li sm va ad gi fo gl is ie mt cy si hr rs
ba mk al me xk eg ma dz tn ly za ng ke gh tz ug zw sn ci cm ao mz zm bw na sz ls mw rw bi dj so sd
ss er et
""".split())

COUNTRIES = frozenset("""
Россия Российская Федерация РФ СССР Беларусь Белоруссия Украина Казахстан Узбекистан Кыргызстан Киргизия
Таджикистан Туркменистан Армения Азербайджан Грузия Молдова Латвия Литва Эстония Германия Франция
Великобритания Англия Шотландия Ирландия Италия Испания Португалия Греция Турция Китай Япония Индия
Корея Вьетнам Таиланд США Канада Мексика Бразилия Аргентина Австралия Египет Марокко Израиль ОАЭ
Саудовская Аравия Катар Иран Ирак Сирия Ливан Иордания Пакистан Афганистан Монголия Финляндия Швеция
Норвегия Дания Нидерланды Бельгия Швейцария Австрия Польша Чехия Словакия Венгрия Румыния Болгария
Сербия Хорватия Словения Черногория Албания Македония Кипр Мальта Исландия Люксембург Монако
Лихтенштейн Андорра Сан-Марино Ватикан Куба Ямайка Доминикана Перу Чили Колумбия Венесуэла Уругвай
Парагвай Боливия Эквадор Гватемала Гондурас Никарагуа Панама Коста-Рика Сальвадор Белиз Гаити
Индонезия Малайзия Сингапур Филиппины Мьянма Камбоджа Лаос Непал Шри-Ланка Бангладеш Бутан Мальдивы
Бруней Ангола Алжир Бенин Ботсвана Буркина-Фасо Бурунди Габон Гамбия Гана Гвинея Джибути Замбия
Зимбабве Камерун Кения Конго Кот-д’Ивуар Лесото Либерия Ливия Маврикий Мавритания Мадагаскар Малави
Мали Мозамбик Намибия Нигер Нигерия Руанда Сенегал Сейшелы Сомали Судан Сьерра-Леоне Танзания Того
Тунис Уганда Чад Экваториальная Гвинея Эритрея Эфиопия ЮАР Южный Судан Новая Зеландия Фиджи Самоа
Тонга Папуа Восточный Тимор
""".split())

CITIES = frozenset("""
Москва Санкт-Петербург Новосибирск Екатеринбург Казань Нижний Новгород Самара Омск Челябинск
Ростов-на-Дону Уфа Красноярск Пермь Волгоград Воронеж Саратов Краснодар Тольятти Ижевск Ульяновск
Барнаул Владивосток Ярославль Иркутск Тюмень Хабаровск Оренбург Кемерово Новокузнецк Рязань Томск
Астрахань Пенза Набережные Челны Липецк Тула Киров Чебоксары Калининград Курск Ставрополь Сочи
Белгород Владимир Архангельск Чита Сургут Сыктывкар Грозный Йошкар-Ола Саранск Тамбов Тверь Магадан
Анапа Гатчина Берёзовский Березовский Мурманск Петрозаводск Псков Великий Новгород Нижний Тагил
Магнитогорск Курган Нижневартовск Старый Оскол Брянск Орёл Орел Иваново Смоленск Калуга Кострома
Вологда Череповец Петропавловск-Камчатский Южно-Сахалинск Якутск Улан-Удэ Элиста Черкесск Нальчик
Владикавказ Махачкала Симферополь Севастополь Керчь Евпатория Ялта Феодосия Алушта Судак Саки
Джанкой Красноперекопск Армянск Инкерман Балаклава Минск Гомель Брест Витебск Гродно Могилёв Могилев
Астана Алматы Алма-Ата Шымкент Караганда Актобе Тараз Павлодар Усть-Каменогорск Семей Атырау Костанай
Кызылорда Уральск Петропавловск Актау Темиртау Туркестан Бишкек Ош Джалал-Абад Каракол Токмак
Кара-Балта Нарын Талас Баткен Кант Ташкент Самарканд Бухара Наманган Андижан Фергана Нукус Карши
Термез Коканд Маргилан Чирчик Алмалык Ангрен Бекабад Душанбе Худжанд Бохтар Куляб Хорог Ашхабад
Туркменабад Дашогуз Мары Балканабад Ереван Гюмри Ванадзор Баку Гянджа Сумгаит Мингечевир Ленкорань
Тбилиси Батуми Кутаиси Рустави Сухум Цхинвал Кишинёв Кишинев Бельцы Тирасполь Рига Даугавпилс Лиепая
Вильнюс Каунас Клайпеда Таллин Тарту Нарва
""".split())

PERSONAL_PREFIX = frozenset({"40817", "40820", "40821", *(f"4230{i}" for i in range(1, 8))})
SETTLEMENT_PREFIX = frozenset({"40501", "40502", "40503", "40601", "40602", "40603", "40701", "40702", "40703", "40802"})
CORRESPONDENT_PREFIX = frozenset({"30101", "30102"})
ACCOUNT_CLASSES = ("СЧЕТ", "РАСЧЕТНЫЙ_СЧЕТ", "КОРР_СЧЕТ")

# Classes that own the words inside their span, so a name inside one of them
# is part of an address and not a person.
ADDRESS_TYPES = frozenset(("УЛИЦА", "ГОРОД", "МЕСТОПОЛОЖЕНИЕ", "ДОМ_КВАРТИРА", "ИНДЕКС", "СТРАНА"))

ABBREVIATIONS = (
    r"(?<!\bг)(?<!\bд)(?<!\bул)(?<!\bкв)(?<!\bкорп)(?<!\bстр)(?<!\bоф)(?<!\bпом)(?<!\bпер)(?<!\bпр)"
    r"(?<!\bнаб)(?<!\bш)(?<!\bмкр)(?<!\bруб)(?<!\bтыс)(?<!\bмлн)(?<!\bмес)(?<!\bдр)(?<!\bим)(?<!\bст)(?<!\bвл)"
    r"(?<!\bрис)(?<!\bтабл)(?<!\bгл)(?<!\bразд)(?<!\bвкл)(?<!\bискл)(?<!\bдоп)"
)
CLAUSE_END = re.compile(rf"\r|\n|[!?;|]|{ABBREVIATIONS}\.(?=\s|$)", re.IGNORECASE)
NEXT_LABEL = re.compile(
    r"[;,][ \t]*(?=(?:БИК|Счёт|Счет|Расчётный|Расчетный|Корр|к/с|р/с|ИНН|ОГРН|КПП|SWIFT|IBAN|Телефон|Тел|Моб|"
    r"Email|Сайт|Адрес|Юр|Отрасль|Должность|Организация|Банк|Номер|Срок|CVV|PIN|Дата|Кем|Код|Место|СНИЛС|Паспорт|"
    r"Полис|Серия|VIN|Госномер|ПТС|Оклад|Зарплата|Логин|Пароль|ФИО|Работник|Держатель|Клиент|Сотрудник|"
    r"Пользователь|Собственник|Контактное|Водительское|Управляющий|Генеральный)\b)",
    re.IGNORECASE,
)
VERSION_BEFORE = re.compile(
    r"(?:[A-Za-z][\w.-]*/|(?<![\w])(?:верси[ияюейе]\w*|релиз\w*|version|release|build|сборк\w*|v\.|ver\.)|"
    r"(?<![\w])(?:п\.п\.|п|рис|табл|гл|стр|разд|§)\.|(?:браузер|browser)[ \t]+[\w.-]+)[ \t:=]*$",
    re.IGNORECASE,
)
PLACEHOLDER = re.compile(
    r"(?:password|passwd|secret|changeme|null|none|true|false|test|x{3,}|\*{3,}|\.{3,}|<.*>|\$\{.*\}|%[sd])",
    re.IGNORECASE,
)
SIGNATURE_ADDRESS = re.compile(
    r"(?<![\w-])\d{6}[ \t]*,[ \t]*(?=(?:г\.|гор\.|город|Россия|РФ|[А-ЯЁ][а-яё]+[ \t]+(?:край|область|обл\.|район|р-н)))",
    re.IGNORECASE,
)
CAPITAL_WORD = re.compile(r"(?<![\w-])[А-ЯЁ][А-Яа-яЁё-]+(?![\w-])")


def _entropy(value):
    counts = {char: value.count(char) for char in set(value)}
    return -sum(count / len(value) * math.log2(count / len(value)) for count in counts.values())


def _date_ok(value):
    parts = re.split(r"[-./]", value)
    try:
        numbers = [int(part) for part in parts]
    except ValueError:
        return False
    if len(numbers) != 3:
        return False
    if len(parts[0]) == 4:
        year, first, second = numbers
        return 1900 <= year <= 2026 and 1 <= first <= 12 and 1 <= second <= 31
    day, month, year = numbers
    return 1900 <= year <= 2026 and ((1 <= day <= 31 and 1 <= month <= 12)
                                     or (1 <= month <= 31 and 1 <= day <= 12))


def _phone_kind(value, anchored):
    number = digits(value)
    if not 10 <= len(number) <= 15:
        return None
    if value[0] == "+":
        return "strong" if 11 <= len(number) <= 15 else None
    if value[0] in "78" and len(number) == 11:
        return "strong"
    return "anchored" if anchored else None


def _vin_ok(value):
    letters = sum(char.isalpha() for char in value)
    return letters >= 3 and len(value) - letters >= 3


def _link_ok(value, bare):
    value = value.rstrip(".,;!?")
    for opening, closing in (("(", ")"), ("[", "]"), ("{", "}")):
        while value.endswith(closing) and value.count(closing) > value.count(opening):
            value = value[:-1]
    try:
        parsed = urlsplit("//" + value if bare else value)
        host = parsed.hostname
        parsed.port  # raises when the port is out of range
    except ValueError:
        return None
    if not host or not re.fullmatch(r"[\w.:%-]+", host):
        return None
    return value


def _geo_ok(regex, hit):
    if regex is GEO_DECIMAL:
        return abs(float(hit[1])) <= 90 and abs(float(hit[2])) <= 180
    if regex is GEO_HEMI:
        return (hit[1].upper() in "NSСЮ" and hit[3].upper() in "EWЗВ"
                and abs(float(hit[2])) <= 90 and abs(float(hit[4])) <= 180)
    return True


class _Scan:
    def __init__(self, text):
        self.text = text
        self.found = []
        self.labels = []
        self.addresses = []

    # ------------------------------------------------------------ helpers
    def add(self, start, end, kind, rule, *, anchor="", checksum="", publish=True):
        if 0 <= start < end <= len(self.text):
            self.found.append(Candidate(start, end, kind, rule, anchor, checksum, publish))

    def owned_by(self, start, *kinds):
        """True when no label ends right before start, or its classes are all in kinds."""
        allowed, best_end, best = frozenset(kinds), -1, frozenset()
        for _, label_end, label_kinds in self.labels:
            if 0 <= start - label_end <= 12 and label_end > best_end and "\n" not in self.text[label_end:start]:
                best_end, best = label_end, label_kinds
        return not best or best <= allowed

    def value_pos(self, pos):
        text = self.text
        while pos < len(text) and text[pos] in " \t":
            pos += 1
        quote = ""
        if pos < len(text) and text[pos] in OPEN_QUOTES:
            quote = OPEN_QUOTES[text[pos]]
            pos += 1
        return pos, quote

    def region(self, pos, quote):
        text = self.text
        if quote:
            end = text.find(quote, pos)
            return pos, len(text) if end < 0 else end
        stop = CLAUSE_END.search(text, pos)
        end = stop.start() if stop else len(text)
        following = NEXT_LABEL.search(text, pos, end)
        return pos, following.start() if following else end

    # ------------------------------------------------------------ label handlers
    def pattern(self, match, kind, regex, rule, *, validate=None, publish_on_fail=True):
        pos, _ = self.value_pos(match.end())
        hit = regex.match(self.text, pos)
        if hit is None or hit.end() == pos:
            return
        status = ""
        if validate is not None:
            status = "pass" if validate(hit[0]) else "fail"
            if status == "fail" and not publish_on_fail:
                return
        self.add(pos, hit.end(), kind, rule, anchor="field", checksum=status)

    def line(self, match, kind, rule):
        pos, quote = self.value_pos(match.end())
        start, end = self.region(pos, quote)
        text = self.text
        while start < end and text[start] in " \t":
            start += 1
        while end > start and text[end - 1] in " \t.,;:!?":
            end -= 1
        value = text[start:end]
        if sum(char.isalpha() for char in value) >= 2 and not EMPTY_VALUE.fullmatch(value):
            self.add(start, end, kind, rule, anchor="field")

    def account(self, match, kind):
        pos, _ = self.value_pos(match.end())
        hit = ACCOUNT.match(self.text, pos)
        if hit is not None and len(digits(hit[0])) == 20:
            self.add(pos, hit.end(), kind, "account.field", anchor="field")

    def inn(self, match):
        pos, _ = self.value_pos(match.end())
        hit = INN.match(self.text, pos)
        if hit is not None:
            kind = "ИНН_ФЛ" if len(hit[0]) == 12 else "ИНН_ЮЛ"
            self.add(pos, hit.end(), kind, "inn.field", anchor="field",
                     checksum="pass" if inn_valid(hit[0]) else "fail")

    def passport(self, match):
        pos, _ = self.value_pos(match.end())
        hit = re.compile(r"(\d{2}[ ]?\d{2})[ -](\d{6})(?!\d)").match(self.text, pos)
        if hit is not None:
            self.add(hit.start(1), hit.end(1), "ПАСПОРТ_СЕРИЯ", "passport.field", anchor="field")
            self.add(hit.start(2), hit.end(2), "ПАСПОРТ_НОМЕР", "passport.field", anchor="field")

    def licence(self, match):
        pos, _ = self.value_pos(match.end())
        hit = re.compile(r"(\d{2}[А-ЯA-Zа-яa-z]{2}|\d{4})[ \t]*(?:№|N|No)?[ \t]*(\d{6})(?!\d)").match(self.text, pos)
        if hit is not None:
            self.add(hit.start(1), hit.end(1), "ВУ_СЕРИЯ", "licence.field", anchor="field")
            self.add(hit.start(2), hit.end(2), "ВУ_НОМЕР", "licence.field", anchor="field")

    def phone(self, match):
        pos, _ = self.value_pos(match.end())
        hit = PHONE_RUN.match(self.text, pos)
        if hit is not None and _phone_kind(hit[0], anchored=True):
            self.add(pos, hit.end(), "ТЕЛЕФОН", "phone.field", anchor="field")

    def geo(self, match):
        pos, _ = self.value_pos(match.end())
        for regex in (GEO_DECIMAL, GEO_DMS, GEO_HEMI):
            hit = regex.match(self.text, pos)
            if hit is not None and _geo_ok(regex, hit):
                self.add(pos, hit.end(), "ГЕОЛОКАЦИЯ", "geo.field", anchor="field")
                return

    def login(self, match):
        pos, _ = self.value_pos(match.end())
        if EMAIL.match(self.text, pos):
            return
        hit = LOGIN.match(self.text, pos)
        if (hit is not None and hit.end() - pos >= 3 and self.text[hit.end():hit.end() + 1] != "@"
                and not PLACEHOLDER.fullmatch(hit[0])):
            self.add(pos, hit.end(), "ЛОГИН", "login.field", anchor="field")

    def password(self, match):
        pos, _ = self.value_pos(match.end())
        hit = PASSWORD.match(self.text, pos)
        if hit is not None and not PLACEHOLDER.fullmatch(hit[0]):
            self.add(pos, hit.end(), "ПАРОЛЬ", "password.field", anchor="field")

    def token(self, match, mode):
        pos, _ = self.value_pos(match.end())
        hit = TOKEN_VALUE.match(self.text, pos)
        if hit is None:
            return
        value = hit[0]
        known = TOKEN_PREFIX.match(value) is not None or JWT.match(value) is not None
        strong = known or (len(value) >= (16 if mode == "loose" else 12) and _entropy(value) >= 3.2)
        if mode == "bearer" or strong:
            self.add(pos, hit.end(), "ТОКЕН", "token.field", anchor="field")

    def name_field(self, match, kind=None):
        pos, quote = self.value_pos(match.end())
        start, end = self.region(pos, quote)
        if kind is None:
            for name_start, name_end, name_kind in find_names(self.text, start, end, anchored=True):
                self.add(name_start, name_end, name_kind, "name.field", anchor="field")
            return
        hit = NAME_TOKEN.search(self.text, start, end)
        if hit is not None:
            self.add(hit.start(), hit.end(), kind, "name.field", anchor="field")

    def address(self, match):
        pos, _ = self.value_pos(match.end())
        self.addresses.append((pos, self.region(pos, "")[1]))

    def org(self, match):
        pos, _ = self.value_pos(match.end())
        hit = ORG.match(self.text, pos)
        if hit is not None:
            self.add(pos, hit.end(), "БАНК" if BANK_WORD.search(hit[0]) else "ОРГАНИЗАЦИЯ", "org.field", anchor="field")

    def birth_place(self, match):
        pos, _ = self.value_pos(match.end())
        hit = GEO_PHRASE.match(self.text, pos)
        if hit is not None:
            self.add(pos, hit.end(), "МЕСТО_РОЖДЕНИЯ", "birthplace.field", anchor="field")

    # ------------------------------------------------------------ shapes
    def shapes(self):
        text = self.text
        for hit in EMAIL.finditer(text):
            self.add(hit.start(), hit.end(), "EMAIL", "email.syntax")
        for regex, bare in ((URL_SCHEME, False), (BARE_URL, True)):
            for hit in regex.finditer(text):
                value = _link_ok(hit[0], bare)
                if not value:
                    continue
                if bare and (hit[1].lower() not in TLDS
                             or not (any(char in value for char in "/#?") or ":" in value)):
                    self.add(hit.start(), hit.start() + len(value), "URL", "url.bare", publish=False)
                    continue
                self.add(hit.start(), hit.start() + len(value), "URL", "url.bare" if bare else "url.scheme")
        for hit in IPV4.finditer(text):
            before = text[max(0, hit.start() - 40):hit.start()]
            if not before.endswith("://") and VERSION_BEFORE.search(before):
                continue
            if ip_valid(hit[0]):
                self.add(hit.start(), hit.end(), "IP", "ip.syntax")
        for hit in IPV6.finditer(text):
            if ip_valid(hit[0]):
                self.add(hit.start(), hit.end(), "IP", "ip.syntax")
        for hit in MAC.finditer(text):
            self.add(hit.start(), hit.end(), "MAC", "mac.syntax")
        for hit in PAN.finditer(text):
            if not self.owned_by(hit.start(), "КАРТА_PAN"):
                continue
            number = digits(hit[0])
            ok = luhn_valid(number) and card_bin_ok(number)
            self.add(hit.start(), hit.end(), "КАРТА_PAN", "card.luhn",
                     checksum="pass" if ok else "fail", publish=ok)
        for hit in IBAN.finditer(text):
            if iban_valid(hit[0]):
                self.add(hit.start(), hit.end(), "IBAN", "iban.mod97", checksum="pass")
        for hit in INN.finditer(text):
            if not self.owned_by(hit.start(), "ИНН_ЮЛ", "ИНН_ФЛ"):
                continue
            ok = inn_valid(hit[0])
            kind = "ИНН_ФЛ" if len(hit[0]) == 12 else "ИНН_ЮЛ"
            self.add(hit.start(), hit.end(), kind, "inn.checksum", checksum="pass" if ok else "fail", publish=ok)
        for hit in OGRN.finditer(text):
            if len(hit[0]) == 13 and self.owned_by(hit.start(), "ОГРН"):
                ok = ogrn_valid(hit[0])
                self.add(hit.start(), hit.end(), "ОГРН", "ogrn.checksum", checksum="pass" if ok else "fail",
                         publish=ok and hit[0][0] in "125")
        for hit in SNILS.finditer(text):
            if self.owned_by(hit.start(), "СНИЛС"):
                ok = snils_valid(hit[0])
                self.add(hit.start(), hit.end(), "СНИЛС", "snils.checksum", checksum="pass" if ok else "fail", publish=ok)
        for hit in ACCOUNT.finditer(text):
            number = digits(hit[0])
            if len(number) != 20 or not self.owned_by(hit.start(), *ACCOUNT_CLASSES):
                continue
            prefix = number[:5]
            kind = ("СЧЕТ" if prefix in PERSONAL_PREFIX else "РАСЧЕТНЫЙ_СЧЕТ" if prefix in SETTLEMENT_PREFIX
                    else "КОРР_СЧЕТ" if prefix in CORRESPONDENT_PREFIX else "СЧЕТ")
            self.add(hit.start(), hit.end(), kind, "account.prefix", publish=kind != "СЧЕТ" or prefix in PERSONAL_PREFIX)
        for hit in BIK.finditer(text):
            if self.owned_by(hit.start(), "БИК"):
                self.add(hit.start(), hit.end(), "БИК", "bik.prefix", publish=hit[0].startswith("04"))
        for hit in SWIFT.finditer(text):
            if swift_valid(hit[0]) and self.owned_by(hit.start(), "SWIFT"):
                self.add(hit.start(), hit.end(), "SWIFT", "swift.syntax", publish=False)
        for hit in VIN.finditer(text):
            if _vin_ok(hit[0]):
                self.add(hit.start(), hit.end(), "VIN", "vin.syntax")
        for hit in PLATE.finditer(text):
            if plate_region_ok(hit[1]):
                self.add(hit.start(), hit.end(), "ГОСНОМЕР", "plate.syntax")
        for regex in (GEO_DECIMAL, GEO_DMS, GEO_HEMI):
            for hit in regex.finditer(text):
                if _geo_ok(regex, hit):
                    self.add(hit.start(), hit.end(), "ГЕОЛОКАЦИЯ", "geo.syntax")
        for regex, rule in ((TOKEN_PREFIX, "token.prefix"), (JWT, "token.jwt")):
            for hit in regex.finditer(text):
                self.add(hit.start(), hit.end(), "ТОКЕН", rule)
        for hit in PHONE_RUN.finditer(text):
            if not self.owned_by(hit.start(), "ТЕЛЕФОН"):
                continue
            kind = _phone_kind(hit[0], anchored=False)
            if kind is not None:
                self.add(hit.start(), hit.end(), "ТЕЛЕФОН", "phone.syntax", publish=kind == "strong")

    def cookies(self):
        text = self.text
        for header in COOKIE_HEADER.finditer(text):
            line_end = text.find("\n", header.end())
            line_end = len(text) if line_end < 0 else line_end
            for index, pair in enumerate(text[header.end():line_end].split(";")):
                if "=" not in pair or (header[0].lower().startswith("set-") and index):
                    continue
                name, value = (part.strip() for part in pair.split("=", 1))
                identifying = len(value) >= 8 and (any(char.isdigit() for char in value) or value != value.lower())
                start = text.find(name + "=", header.end(), line_end)
                if start >= 0 and (identifying or name.lower() in SESSION_COOKIE):
                    self.add(start, start + len(name) + 1 + len(value), "COOKIE", "cookie.header", anchor="field")

    # ------------------------------------------------------------ addresses
    def in_address(self, start, end):
        return any(a_start <= start and end <= a_end for a_start, a_end in self.addresses)

    def address_shapes(self):
        text = self.text
        for hit in SIGNATURE_ADDRESS.finditer(text):
            line_end = text.find("\n", hit.start())
            self.addresses.append((hit.start(), len(text) if line_end < 0 else line_end))
        for hit in STREET_FORWARD.finditer(text):
            self.add(hit.start(), hit.end(), "УЛИЦА", "street.marker")
        for hit in STREET_REVERSE.finditer(text):
            self.add(hit.start(), hit.end(), "УЛИЦА", "street.marker")
        for hit in HOUSE.finditer(text):
            self.add(hit.start(), hit.end(), "ДОМ_КВАРТИРА", "house.marker")
        for hit in REGION.finditer(text):
            if self.in_address(hit.start(), hit.end()):
                self.add(hit.start(), hit.end(), "МЕСТОПОЛОЖЕНИЕ", "region.address", anchor="context")
            else:
                self.add(hit.start(), hit.end(), "МЕСТОПОЛОЖЕНИЕ", "region.syntax", publish=False)
        for hit in CITY_MARK.finditer(text):
            if self.in_address(hit.start(), hit.end()) or hit[1] in CITIES:
                self.add(hit.start(), hit.end(), "ГОРОД", "city.marker")
        for a_start, a_end in list(self.addresses):
            for hit in INDEX.finditer(text, a_start, a_end):
                self.add(hit.start(), hit.end(), "ИНДЕКС", "index.address", anchor="context")
            for hit in CAPITAL_WORD.finditer(text, a_start, a_end):
                if hit[0] in COUNTRIES:
                    self.add(hit.start(), hit.end(), "СТРАНА", "country.address", anchor="context")
                elif hit[0] in CITIES and not re.search(r"(?i)(?:г\.|гор\.|город)[ \t]*$", text[a_start:hit.start()]):
                    self.add(hit.start(), hit.end(), "ГОРОД", "city.address", anchor="context")

    # ------------------------------------------------------------ context classes
    def names(self):
        # A street or a settlement owns the words inside it: «проспект Льва
        # Толстого» is one street, not a first name and a surname.
        address_spans = [(candidate.start, candidate.end) for candidate in self.found
                          if candidate.type in ADDRESS_TYPES]
        for start, end, kind in find_names(self.text):
            if self.in_address(start, end):
                continue
            if any(start < span_end and span_start < end for span_start, span_end in address_spans):
                continue
            self.add(start, end, kind, "name.sequence", anchor="context")

    def titles(self):
        text = self.text
        for hit in JOB.finditer(text):
            line_start = text.rfind("\n", 0, hit.start()) + 1
            line_end = text.find("\n", hit.end())
            line_end = len(text) if line_end < 0 else line_end
            alone = not text[line_start:hit.start()].strip() and not text[hit.end():line_end].strip(" \t.,")
            labelled = text[hit.end():hit.end() + 1] == ":"
            addressed = re.search(r"(?i)(?<![\w-])(?:ваш|наш)[ \t]+$", text[max(0, hit.start() - 6):hit.start()]) is not None
            if alone or labelled or addressed:
                self.add(hit.start(), hit.end(), "ДОЛЖНОСТЬ", "job.dictionary", anchor="context")
        for hit in ORG.finditer(text):
            self.add(hit.start(), hit.end(), "БАНК" if BANK_WORD.search(hit[0]) else "ОРГАНИЗАЦИЯ", "org.syntax",
                     anchor="context")
        for hit in CAMEL_ORG.finditer(text):
            line_start = text.rfind("\n", 0, hit.start()) + 1
            line_end = text.find("\n", hit.end())
            line_end = len(text) if line_end < 0 else line_end
            if not text[line_start:hit.start()].strip() and not text[hit.end():line_end].strip():
                self.add(hit.start(), hit.end(), "ОРГАНИЗАЦИЯ", "org.camel", anchor="context")
        for hit in DATE.finditer(text):
            if _date_ok(hit[0]) and re.match(r"[ \t]*,?[ \t]*паспорт(?!\w)", text[hit.end():hit.end() + 24], re.IGNORECASE):
                self.add(hit.start(), hit.end(), "ДАТА_РОЖДЕНИЯ", "birthdate.passport", anchor="context")


def _rules():
    """(label + separator, handler, classes the label owns). Longest label wins on overlap."""
    rules = []

    def add(pattern, separator, handler, *kinds):
        pattern = pattern.replace(r"[ \t]+", r"[ \t_]+")
        rules.append((re.compile(START + pattern + STOP + separator, re.IGNORECASE), handler, frozenset(kinds)))

    def field(pattern, separator, kind, regex, rule, **kwargs):
        add(pattern, separator, partial(_Scan.pattern, kind=kind, regex=regex, rule=rule, **kwargs), kind)

    def line(pattern, kind, rule, separator=COLON):
        add(pattern, separator, partial(_Scan.line, kind=kind, rule=rule), kind)

    card = r"(?:номер[ \t]+(?:банковской[ \t]+|платёжной[ \t]+|платежной[ \t]+)?карты|карта[ \t]+для[ \t]+зарплаты|зарплатная[ \t]+карта|card[ \t]+number|pan)"
    field(card, COLON, "КАРТА_PAN", PAN, "card.field", validate=luhn_valid)
    add(r"(?:на[ \t]+)?карт[ауе]", SPACE, partial(_Scan.pattern, kind="КАРТА_PAN", regex=PAN, rule="card.field", validate=luhn_valid),
        "КАРТА_PAN")
    field(r"(?:срок[ \t]+действия(?:[ \t]+карты)?|valid[ \t]+thru|exp(?:iry|iration)?[ \t]+date|действительна[ \t]+до|годен[ \t]+до)", BOTH,
          "КАРТА_СРОК", EXPIRY, "expiry.field")
    field(r"(?:cvv2?|cvc2?|код[ \t]+безопасности|код[ \t]+на[ \t]+обороте|код[ \t]+проверки)", BOTH, "КАРТА_CVV", CVV, "cvv.field")
    field(r"(?:pin[ \t_]?code|pin|пин|пин-код|pin-код|пин[ \t]+код)", BOTH, "КАРТА_PIN", PIN, "pin.field")
    field(r"(?:номер[ \t]+эсп|эсп|номер[ \t]+электронного[ \t]+средства[ \t]+платежа|электронный[ \t]+кошел[её]к|номер[ \t]+кошелька|кошел[её]к)",
          BOTH, "ЭСП", ESP, "esp.field")
    add(r"(?:лицевой[ \t]+сч[её]т|номер[ \t]+сч[её]та|банковский[ \t]+сч[её]т|сч[её]т[ \t]+получателя|сч[её]т)", BOTH,
        partial(_Scan.account, kind="СЧЕТ"), "СЧЕТ")
    add(r"(?:расч[её]тный[ \t]+сч[её]т|р/сч[её]т|р/с|р\.с\.|сч[её]т[ \t]+организации)", BOTH, partial(_Scan.account, kind="РАСЧЕТНЫЙ_СЧЕТ"),
        "РАСЧЕТНЫЙ_СЧЕТ")
    add(r"(?:корр(?:еспондентский)?\.?[ \t]+сч[её]т|к/с)", BOTH, partial(_Scan.account, kind="КОРР_СЧЕТ"), "КОРР_СЧЕТ")
    field(r"(?:бик|бик[ \t]+банка|bic)", BOTH, "БИК", BIK, "bik.field")
    field(r"(?:swift[ \t_]?code|swift|bic/swift|swift/bic|свифт|swift-код)", BOTH, "SWIFT", SWIFT, "swift.field", validate=swift_valid)
    field(r"(?:iban|ибан)", BOTH, "IBAN", IBAN, "iban.field", validate=iban_valid)
    field(r"(?:огрн|огрнип|огрн[ \t]+ип|ogrn)", BOTH, "ОГРН", OGRN, "ogrn.field", validate=ogrn_valid)
    add(r"(?:инн|inn|employerinn|employer_inn|инн[ \t]+юл|инн[ \t]+фл|инн/кпп|инн[ \t]+организации|инн[ \t]+работодателя|"
        r"инн[ \t]+контрагента|tax[ \t_]?id)", BOTH, _Scan.inn, "ИНН_ЮЛ", "ИНН_ФЛ")
    field(r"(?:снилс|snils|страховой[ \t]+номер|пенсионное[ \t]+свидетельство|снилс[ \t]+сотрудника)", BOTH, "СНИЛС", SNILS_ANY,
          "snils.field", validate=snils_valid)
    add(r"(?:паспорт(?:[ \t]+рф|[ \t]+гражданина)?|серия[ \t]+и[ \t]+номер[ \t]+паспорта)", BOTH, _Scan.passport,
        "ПАСПОРТ_СЕРИЯ", "ПАСПОРТ_НОМЕР")
    add(r"(?:водительское[ \t]+удостоверение|водительские[ \t]+права|ву)", BOTH, _Scan.licence, "ВУ_СЕРИЯ", "ВУ_НОМЕР")
    field(r"(?:серия[ \t]+ву|ву[ \t]+серия|серия[ \t]+водительского[ \t]+удостоверения)", BOTH, "ВУ_СЕРИЯ",
          re.compile(r"\d{2}[А-ЯA-Zа-яa-z]{2}|\d{4}(?!\d)"), "licence.series")
    field(r"(?:номер[ \t]+ву|ву[ \t]+номер|номер[ \t]+водительского[ \t]+удостоверения)", BOTH, "ВУ_НОМЕР",
          re.compile(r"(?<!\d)\d{6}(?!\d)"),
          "licence.number")
    add(r"(?:ву|водительское[ \t]+удостоверение|водительские[ \t]+права)[ \t]*(?:№|N|No)", COLON,
        partial(_Scan.pattern, kind="ВУ_НОМЕР", regex=re.compile(r"(?<!\d)\d{6}(?!\d)"), rule="licence.number"), "ВУ_НОМЕР")
    field(r"(?:код[ \t]+подразделения(?:[ \t]+(?:умвд|уфмс|мвд|овд))?|код[ \t]+подразд\.?|к/п)", BOTH,
          "ПАСПОРТ_КОД_ПОДРАЗДЕЛЕНИЯ", DEPT, "passport.dept")
    line(r"(?:кем[ \t]+выдан(?:[ \t]+паспорт)?|паспорт[ \t]+выдан|выдан)", "ПАСПОРТ_КЕМ_ВЫДАН", "passport.issuer")
    field(r"(?:полис[ \t]+осаго|осаго|страховой[ \t]+полис|номер[ \t]+полиса|полис)", BOTH, "ОСАГО", OSAGO, "osago.field")
    field(r"(?:птс|эптс|паспорт[ \t]+транспортного[ \t]+средства|паспорт[ \t]+тс)", BOTH, "ПТС", PTS, "pts.field")
    field(r"(?:госномер|гос\.?[ \t]+номер|государственный[ \t]+номер|регистрационный[ \t]+знак|г/н)", BOTH, "ГОСНОМЕР", PLATE,
          "plate.field")
    field(r"(?:vin|вин|идентификационный[ \t]+номер)", BOTH, "VIN", VIN, "vin.field")
    add(r"(?:телефон[ \t]+для[ \t]+связи[ \t]+за[ \t]+рубежом|телефон[ \t]+за[ \t]+границей|зарубежный[ \t]+телефон|"
        r"телефон[ \t]+для[ \t]+связи|контактный[ \t]+телефон|номер[ \t]+телефона|мобильный[ \t]+телефон|контактный[ \t]+номер|"
        r"телефон|тел\.?|моб\.?|мобильный|сотовый|phone|telephone|mobile|tel)",
        BOTH, _Scan.phone, "ТЕЛЕФОН")
    add(r"(?:location|coords|coordinates|координаты|геолокация|геопозиция|geo|lat,?[ \t]*lon)", BOTH, _Scan.geo, "ГЕОЛОКАЦИЯ")
    field(r"(?:дата[ \t]+рождения|дата[ \t]+рожд\.?|год[ \t]+рождения|др\.?|birth_date|birthdate|date[ \t]+of[ \t]+birth|dob|"
          r"родил(?:ся|ась)|рожд[её]н)",
          BOTH,
          "ДАТА_РОЖДЕНИЯ", DATE, "birthdate.field", validate=_date_ok)
    field(r"(?:почтовый[ \t]+индекс|индекс)", BOTH, "ИНДЕКС", INDEX, "index.field")
    add(r"(?:место[ \t]+рождения|место[ \t]+рожд\.?|birthplace|birth_place|place[ \t]+of[ \t]+birth|родился[ \t]+в|"
        r"где[ \t]+родил(?:ся|ась)|уроженец)", BOTH, _Scan.birth_place,
        "МЕСТО_РОЖДЕНИЯ")
    line(r"(?:полное[ \t]+наименование|наименование[ \t]+организации|юридическое[ \t]+лицо|название[ \t]+компании|организация|"
         r"место[ \t]+работы|работодатель|организация-работодатель|employer|компания|предприятие|учреждение)",
         "ОРГАНИЗАЦИЯ", "org.field")
    add(r"(?:реквизиты|сч[её]т[ \t]+на)", COLON, _Scan.org, "ОРГАНИЗАЦИЯ", "БАНК")
    line(r"(?:наименование[ \t]+банка|кредитная[ \t]+организация|банковская[ \t]+организация|банк[ \t]+получателя|"
         r"банк[ \t]+отправителя|банк|bank)", "БАНК", "bank.field")
    line(r"(?:должность|занимаемая[ \t]+должность|должность[ \t]+сотрудника|position|job[ \t]+title|role|роль|title|профессия|специальность)",
         "ДОЛЖНОСТЬ", "job.field")
    line(r"(?:отрасль[ \t]+экономики|отрасль|сфера[ \t]+деятельности|вид[ \t]+деятельности|industry|сектор[ \t]+экономики)", "ОТРАСЛЬ",
         "industry.field")
    field(r"(?:заработная[ \t]+плата|зарплата|оклад|salary|wage|income|доход|ставка|оплата[ \t]+труда)", BOTH, "ЗАРПЛАТА", SALARY,
          "salary.field")
    login = r"(?:логин[ \t]+замещающего|логин[ \t]+пользователя|логин[ \t]+сотрудника|учётная[ \t]+запись|учетная[ \t]+запись|под[ \t]+учёткой|под[ \t]+учеткой|username|user_name|user_login|db_user|db_username|database[ \t_]?user|пользователь[ \t]+бд|логин|login|user)"
    add(login, COLON, _Scan.login, "ЛОГИН")
    add(r"(?:логин[ \t]+замещающего|логин[ \t]+пользователя|логин[ \t]+сотрудника|учётная[ \t]+запись|учетная[ \t]+запись|под[ \t]+учёткой|под[ \t]+учеткой|логин)",
        SPACE, _Scan.login, "ЛОГИН")
    add(r"(?:под|user|login)", r"[ \t]+(?=[\"']?[A-Za-z][A-Za-z0-9._@+-]*[._\d-])", _Scan.login, "ЛОГИН")
    add(r"(?:временный[ \t]+пароль|пароль[ \t]+пользователя|пароль[ \t]+бд|код[ \t]+доступа|секретный[ \t]+код|db_password|db_pass|password|passwd|pwd|пароль|pass)",
        BOTH, _Scan.password, "ПАРОЛЬ")
    add(r"bearer", BOTH, partial(_Scan.token, mode="bearer"), "ТОКЕН")
    add(r"(?:token|access_token|auth_token|api_key|apikey|x-api-key|токен|ключ|key|secret)", COLON, partial(_Scan.token, mode="strict"), "ТОКЕН")
    add(r"(?:token|access_token|auth_token|api_key|apikey|токен|ключ|key|secret)", SPACE, partial(_Scan.token, mode="loose"), "ТОКЕН")
    add(r"(?:фамилия[ \t]+имя[ \t]+отчество|ф\.и\.о\.|фио|держатель|работник|клиент|сотрудник|пользователь|собственник|контактное[ \t]+лицо|"
        r"генеральный[ \t]+директор|директор|управляющий|руководитель|получатель|заявитель|исполнитель|заказчик|подписант|"
        r"fullname|full_name|name|от[ \t]+кого|от|кому)", COLON, _Scan.name_field, "ФАМИЛИЯ", "ИМЯ", "ОТЧЕСТВО")
    add(r"(?:last_name|фамилия|surname|family_name)", COLON, partial(_Scan.name_field, kind="ФАМИЛИЯ"), "ФАМИЛИЯ")
    add(r"(?:first_name|имя|given_name|name_first)", COLON, partial(_Scan.name_field, kind="ИМЯ"), "ИМЯ")
    add(r"(?:middle_name|отчество|patronymic|second_name)", COLON, partial(_Scan.name_field, kind="ОТЧЕСТВО"), "ОТЧЕСТВО")
    add(r"(?:юридический[ \t]+адрес|юр\.[ \t]*адрес|адрес[ \t]+регистрации|адрес[ \t]+проживания|адрес[ \t]+доставки|почтовый[ \t]+адрес|"
        r"фактический[ \t]+адрес|адрес[ \t]+прописки|место[ \t]+жительства|место[ \t]+пребывания|место[ \t]+регистрации|"
        r"новый[ \t]+юридический[ \t]+адрес|проживаю[ \t]+по[ \t]+адресу|зарегистрирован[ \t]+по[ \t]+адресу|адрес)", BOTH,
        _Scan.address)
    field(r"(?:регион|местонахождение|место[ \t]+нахождения|субъект[ \t]+рф|область|край|республика|прописка)", BOTH,
          "МЕСТОПОЛОЖЕНИЕ", REGION, "region.field")
    field(r"(?:гражданство|страна|country|государство)", BOTH, "СТРАНА", CAPITAL_WORD, "country.field",
          validate=lambda value: value in COUNTRIES, publish_on_fail=False)
    return rules


RULES = _rules()
# Match positions, not labels: different rules may start at the same or nested positions.
_FIELD_START = re.compile(START + '(?=' + '|'.join(
    regex.pattern.removeprefix(START) for regex, _, _ in RULES
) + ')', re.IGNORECASE)

# Ties on anchor, checksum and length are broken by this order.
CLASS_ORDER = (
    "БАНК", "ОРГАНИЗАЦИЯ", "ДОЛЖНОСТЬ", "ОТРАСЛЬ", "ЗАРПЛАТА", "ПАСПОРТ_КЕМ_ВЫДАН", "МЕСТО_РОЖДЕНИЯ",
    "УЛИЦА", "ДОМ_КВАРТИРА", "ИНДЕКС", "СТРАНА", "МЕСТОПОЛОЖЕНИЕ", "ГОРОД", "ФАМИЛИЯ", "ИМЯ", "ОТЧЕСТВО",
    "ДАТА_РОЖДЕНИЯ", "ТЕЛЕФОН", "EMAIL", "URL", "IP", "MAC", "ТОКЕН", "COOKIE", "ЛОГИН", "ПАРОЛЬ",
    "КАРТА_PAN", "КАРТА_СРОК", "КАРТА_CVV", "КАРТА_PIN", "СЧЕТ", "РАСЧЕТНЫЙ_СЧЕТ", "КОРР_СЧЕТ", "БИК",
    "SWIFT", "IBAN", "ЭСП", "ИНН_ЮЛ", "ИНН_ФЛ", "ОГРН", "СНИЛС", "ПАСПОРТ_СЕРИЯ", "ПАСПОРТ_НОМЕР",
    "ПАСПОРТ_КОД_ПОДРАЗДЕЛЕНИЯ", "ВУ_СЕРИЯ", "ВУ_НОМЕР", "VIN", "ПТС", "ГОСНОМЕР", "ОСАГО", "ГЕОЛОКАЦИЯ",
)
_ANCHOR_RANK = {"field": 2, "context": 1, "": 0}
_CHECKSUM_RANK = {"pass": 1, "": 0, "unknown": 0, "fail": -1}


def _key(candidate):
    order = CLASS_ORDER.index(candidate.type) if candidate.type in CLASS_ORDER else len(CLASS_ORDER)
    return (-_ANCHOR_RANK[candidate.anchor], -_CHECKSUM_RANK[candidate.checksum],
            -(candidate.end - candidate.start), order, candidate.start)


def scan(text):
    state = _Scan(text)
    # Preserve each rule's non-overlapping finditer semantics even for discarded labels.
    next_start = [0] * len(RULES)
    taken_end = 0
    for position in _FIELD_START.finditer(text):
        start = position.start()
        best = None
        for i, (regex, handler, kinds) in enumerate(RULES):
            if start < next_start[i]:
                continue
            hit = regex.match(text, start)
            if hit is not None:
                next_start[i] = hit.end()
                if best is None or hit.end() > best[0]:
                    best = hit.end(), hit, handler, kinds
        if start < taken_end or best is None:
            continue
        end, match, handler, kinds = best
        taken_end = end
        state.labels.append((start, end, kinds))
        handler(state, match)
    state.shapes()
    state.cookies()
    state.address_shapes()
    state.names()
    state.titles()
    return state.found


def select(found):
    best = {}
    for candidate in found:
        if candidate.publish:
            key = (candidate.start, candidate.end, candidate.type)
            if key not in best or _key(candidate) < _key(best[key]):
                best[key] = candidate
    result, taken = [], bytearray(max((item.end for item in best.values()), default=0))
    for candidate in sorted(best.values(), key=_key):
        if any(taken[candidate.start:candidate.end]):
            continue
        taken[candidate.start:candidate.end] = b"\x01" * (candidate.end - candidate.start)
        result.append(candidate)
    return sorted(result, key=lambda item: (item.start, item.end, item.type))


def predict(text, classes):
    rows = []
    for candidate in select(scan(text)):
        if candidate.type not in classes:
            continue
        confidence = 1.0 if candidate.anchor == "field" and candidate.checksum != "fail" else 0.8
        rows.append({"start": candidate.start, "end": candidate.end, "type": candidate.type,
                     "category": classes[candidate.type], "confidence": confidence})
    return rows
