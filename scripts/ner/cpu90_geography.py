"""Conservative geographic extraction from explicit captions and address structure."""
import re

import cpu90_answers as answers
import cpu90_context as context
import cpu90_fields as fields
import cpu90_places as places
import cpu90_typography as ty


TOWN = places.TOWN
LAND = places.LAND
LAND_SUFFIX = (r"(?i:остров|край|бор|лес|низина|долина|гора|озеро|река|область|район|"
               r"мыс|бухта|перевал|плато|залив|гребень|холм|падь|пустошь|урочище|хребет|гряда|"
               r"bay|island|lake|peak|valley|forest|cape|ridge|harbour)")
SITE = rf"(?:{TOWN} +{LAND_SUFFIX}|{LAND} +{TOWN}|{TOWN})"
BIRTHPLACE = rf"(?:(?i:ст\.|станция|пос\.|дер\.|[гсд]\.|город|село|деревня|пос[её]лок|хутор) *{TOWN}|{SITE})"
END = places.END

ORIGIN = (
    places.after(r"урожен(?:ец|ка) насел[её]нного пункта|(?:где|в каком насел[её]нном пункте) родил(?:ся|ась)"
                 r"|насел[её]нный пункт, в котором родил(?:ся|ась) (?:заявитель(?:ница)?|сотрудник(?:ница)?)"
                 r"|место рождения(?: стоит отдельно| в анкете| в карточке)?|birthplace(?: line reads| on the form)?"
                 r"|place of birth(?: field reads| on the form)?", BIRTHPLACE,
                 rf"(?:{END}|(?= +(?i:орган выдачи|паспорт|passport|issuing authority)\b))"),
)
COUNTRY = (
    places.after(r"страна(?: в (?:маршрутной карточке|анкете|форме|профиле|документе|заявлении))"
                 r"|country(?: (?:recorded|listed|shown|entered) as| field reads)", TOWN),
)
LOCATION = (
    places.after(r"местоположение|в графе местоположения(?: стоит| записано| указано)?"
                 r"|(?:ближайший )?ориентир(?: на карте)?|место наблюдения|(?:nearby )?landmark"
                 r"|location(?: field reads| on the map)?|survey site|meeting point", SITE),
    places.after(r"beside|next to", SITE, r"(?= +(?i:on the map|on our route)\b)"),
    re.compile(rf"[«\"'](?P<value>{SITE})[»\"'] +(?i:относится к месту наблюдения|указывает место наблюдения)\b"),
    places.before(SITE, r"is the name of the (?:lake|river|hill|island|site) on (?:our|the) route"),
)
STREET = (rf"(?:(?i:ул\.|пер\.|пр-т|наб\.|бул\.|ш\.|улица|переулок|бульвар|проспект|набережная|"
          rf"проезд|тупик|шоссе) *{TOWN}|{TOWN} +(?i:ул\.|пер\.|пр-т|улица|переулок|бульвар|проспект|"
          rf"тупик|road|street|avenue|lane|drive))")
HOUSE = r"(?i:д\.|дом|корп\.|кв\.|квартира|apt\.?|house) *\d|\d{1,5}, *[Aa]pt\.? *\d"
CITY = rf"(?:(?i:г\.|город|пос\.|с\.|дер\.) *)?{TOWN}"
ADDRESS = re.compile(rf"(?<!\w)(?:(?i:дальше|далее|затем) +)?(?P<value>{CITY}), *{STREET}, *(?:{HOUSE})")
REVERSE_ADDRESS = re.compile(rf"(?i:дом|д\.) *\d+[^\r\n]{{0,35}}?(?i:кв\.|квартира) *\d+, *{STREET} +(?P<value>{TOWN}), *\d{{6}}\b")
CITY_FIELD = (
    places.after(r"город назначения|город в (?:сопроводительном письме|анкете|форме|адресе)"
                 r"|city field(?: reads)?|destination city", CITY,
                 rf"(?:{END}|(?= +(?i:почтовый индекс|postal code|postcode)\b))"),
    ADDRESS, REVERSE_ADDRESS,
)

REPLACE = {
    "МЕСТО_РОЖДЕНИЯ": {"ГОРОД", "МЕСТОПОЛОЖЕНИЕ", "ИМЯ", "ФАМИЛИЯ", "ОТЧЕСТВО", "ОТРАСЛЬ"},
    "СТРАНА": {"ИМЯ", "ФАМИЛИЯ", "МЕСТОПОЛОЖЕНИЕ"},
    "МЕСТОПОЛОЖЕНИЕ": {"УЛИЦА", "ГОРОД", "ИМЯ", "ФАМИЛИЯ", "ОТЧЕСТВО"},
    "ГОРОД": {"ИМЯ", "ФАМИЛИЯ", "ОТЧЕСТВО", "МЕСТОПОЛОЖЕНИЕ"},
}
GROUPS = (("МЕСТО_РОЖДЕНИЯ", ORIGIN), ("СТРАНА", COUNTRY),
          ("МЕСТОПОЛОЖЕНИЕ", LOCATION), ("ГОРОД", CITY_FIELD))
LOCATION_CAPTION = re.compile(r"местоположение\s+|location\s+", re.I)


def extend(text, predictions):
    t = text.translate(ty.TRANSLATION)
    result = set(predictions)
    for kind, patterns in GROUPS:
        for pattern in patterns:
            for m in pattern.finditer(t):
                a, b = m.span("value")
                value = t[a:b]
                if (not ty.eligible(t, m) or answers.MISSING.fullmatch(value)
                        or fields.BLANK.fullmatch(value) or not context.allowed(t, a, b, kind)):
                    continue
                conflicts = {(i, j, k) for i, j, k in result if i < b and j > a}
                if all((a <= i < j <= b and (k == kind or k in REPLACE[kind]))
                       or (kind == k == "МЕСТОПОЛОЖЕНИЕ" and i < a and j == b
                           and LOCATION_CAPTION.fullmatch(t[i:a])) for i, j, k in conflicts):
                    result.difference_update(conflicts)
                    result.add((a, b, kind))
    return result
