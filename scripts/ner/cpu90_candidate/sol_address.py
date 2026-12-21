"""Conservative structured-address postprocessing."""

import re

FLAGS = re.I
WORD = r"[A-ZА-ЯЁ][A-Za-zА-Яа-яЁёÀ-ÖØ-öø-ÿ'’]*(?:[-'][A-Za-zА-Яа-яЁёÀ-ÖØ-öø-ÿ]+)*"
# Lowercase particles can occur between proper-name components.
ACTION = r"(?:Указать|Указываю|Сообщить|Сообщаю|Внести|Вношу|Записать|Записываю|Зафиксировать|Подтверждаю|Представить|Ввести|Enter|Record|Recorded|Show|Specify|Confirm|Provide|Use|Select)"
NAME = rf"(?!(?i:{ACTION})\b){WORD}(?:[ ]+(?:(?:de|del|la|van|von|of|на|де)[ ]+)?{WORD}){{0,3}}"
CITY_MARK = r"(?:г\.|город|пос[.]|пос[её]лок|село|деревня)"
STREET_MARK = r"(?:улица|ул\.|проспект|пр-т|просп\.|переулок|пер\.|бульвар|бул\.|шоссе|набережная|наб\.|проезд|площадь|пл\.|тупик|тракт|аллея)"
STREET_EN = r"(?:Street|St\.|Road|Rd\.|Avenue|Ave\.|Lane|Ln\.|Boulevard|Blvd\.|Drive|Dr\.|Way|Court|Ct\.|Place|Pl\.|Terrace|Highway)"
HOUSE_MARK = r"(?:д\.|дом|корп(?:ус|\.)|к\.|строение|стр\.|кв\.|квартира|пом(?:ещение|\.)|офис|house|building|no\.|bldg\.?|flat|apartment|apt\.?|unit|suite)"
NUMBER = r"[0-9]{1,5}(?:[A-Za-zА-Яа-яЁё]|[-/][0-9]{1,4}[A-Za-zА-Яа-яЁё]?)?"
HOUSE_PART = rf"(?i:{HOUSE_MARK})[ ]*(?:№|#)?[ ]*{NUMBER}"
HOUSE = rf"{HOUSE_PART}(?:[ ]*[,;]?[ ]+{HOUSE_PART}){{0,4}}"
ZIP = r"(?:[0-9]{5}(?:-[0-9]{4})?|[0-9]{6}|[A-Z]{1,2}[0-9][A-Z0-9]?[ ]+[0-9][A-Z]{2}|[A-Z][0-9][A-Z][ ]?[0-9][A-Z][0-9])"

LABELS = {
    "ГОРОД": r"(?:(?:recipient['’]s|destination|delivery)[ ]+(?:city|locality|town)|city[ ]+or[ ]+town|city|town|город(?:[ ]+(?:по адресу|получателя|доставки|назначения))?|насел[её]нный[ ]+пункт)",
    "УЛИЦА": r"(?:(?:recipient['’]s|destination|delivery)[ ]+street|road[ ]+at[ ]+destination|street[ ]+address|street|улица(?:[ ]+(?:получателя|доставки|назначения))?|элемент[ ]+уличной[ ]+сети)",
    "ДОМ_КВАРТИРА": r"(?:house[ ]+and[ ]+(?:flat(?:[ ]+number)?|apartment)|building[ ]+and[ ]+unit|dwelling[ ]+address|house[ ]+number|flat[ ]+number|apartment[ ]+number|номер[ ]+дома[ ]+и[ ]+квартиры|адрес[ ]+дома[ ]+с[ ]+квартирой|дом[ ]*(?:,[ ]*|и[ ]+)(?:квартира|помещение)|номер[ ]+дома|номер[ ]+квартиры)",
    "ИНДЕКС": r"(?:(?:recipient['’]s|delivery|destination)[ ]+(?:postal[ ]+code|postcode|zip[ ]+code)|postal[ ]+code|post[ ]?code|zip(?:[ ]+code)?|почтовый[ ]+индекс|индекс[ ]+(?:отделения[ ]+доставки|места[ ]+назначения|доставки|получателя)|индекс)",
    "СТРАНА": r"(?:country[ ]+of[ ]+citizenship|state[ ]+of[ ]+citizenship|nationality|citizenship|country(?:[ ]+of[ ]+(?:residence|destination|origin))?|государство,[ ]+гражданином[ ]+которого[ ]+является[ ]+заявитель|государство[ ]+гражданской[ ]+принадлежности|страна(?:[ ]+(?:гражданства|проживания|назначения))?|гражданство)",
}
VALUES = {
    "ГОРОД": rf"(?:(?i:{CITY_MARK})[ ]+)?{NAME}",
    "УЛИЦА": rf"(?:(?i:{STREET_MARK})[ ]+{NAME}|{NAME}[ ]+(?i:{STREET_MARK}|{STREET_EN})|{NAME})",
    "ДОМ_КВАРТИРА": rf"(?:{HOUSE}|{NUMBER}(?:[ ]*,[ ]*{HOUSE_PART})*)",
    "ИНДЕКС": ZIP,
    "СТРАНА": NAME,
}
OPEN = r'["«„“‘\[]?'
CLOSE = r'["»”“’\]]?'
# Field names followed by separators or conventional form wording.
AFTER = rf"{CLOSE}[ ]*(?:(?:\([^\n()]{{1,32}}\)[ ]*)?[:=—–-][ ]*|,[ ]*(?:enter|указать)[ ]+|(?:запись|значение|внесено|записано|подтверждено|is|was|equals)[ ]+|(?:сверена[ ]+запись)[ ]+)"
# The same fields can be annotated after the value.
BEFORE = rf"{CLOSE}[ ]*(?:\([ ]*{OPEN}|(?:for|under|in[ ]+field|в[ ]+позиции|в[ ]+поле|в[ ]+графе)[ ]+{OPEN})"
END = r'(?=$|[\s"»”“’;.,)\]])'
ADDRESS_CONTEXT = re.compile(
    r"\b(?:адрес(?:а|у|е|ом)?|доставк\w*|почтов\w*|postal|post(?:code|al)|address|delivery|shipping|recipient)\b",
    FLAGS,
)
BIRTH_CONTEXT = re.compile(
    r"\b(?:место[ ]+рождения|город[ ]+рождения|родил\w*|birthplace|birth[ ]+(?:city|locality|country|place)|born[ ]+in)\b",
    FLAGS,
)
NEG_LABEL_SUFFIX = re.compile(
    r"^[ ]+(?:рождения|выдачи|эмитента|birth|of[ ]+birth|индексирования|активности|цен|эффективности|массы|производительности)\b",
    FLAGS,
)
CODE_NEG = re.compile(
    r"\b(?:OTP|PIN|CVV|CVC|verification|confirmation|проверочн\w*|одноразов\w*|код[ ]+подтверждения|серийный|серия[ ]+паспорта)\b",
    FLAGS,
)
FIELD_STOP = re.compile(
    r"\b(?:record|verified|schedule|the|for|under|entry|country|city|street|postal|address|birth|house|building|is|was|гражданство|город|улица|индекс|адрес|сведения|запись|расхождений|указан|не[ ]+указан|получателя|доставки|рождения|заявителя|паспорт)\b",
    FLAGS,
)


# Capitalization is significant for names; labels alone are case-insensitive.
def _case(pattern):
    return "(?i:" + pattern + ")"


def _candidate_valid(label, value):
    if label in ("ГОРОД", "УЛИЦА", "СТРАНА"):
        cleaned = re.sub(rf"^(?i:{CITY_MARK}|{STREET_MARK})[ ]+", "", value)
        cleaned = re.sub(rf"[ ]+(?i:{STREET_MARK}|{STREET_EN})$", "", cleaned)
        if not cleaned or FIELD_STOP.search(cleaned):
            return False
    if label == "ДОМ_КВАРТИРА" and not re.search(r"\d", value):
        return False
    return True


def _explicit(text):
    for label, field in LABELS.items():
        value = VALUES[label]
        prefix = re.compile(
            rf"(?<![\w-]){_case(field)}(?![\w-]){_case(AFTER)}{OPEN}(?P<value>{value}){END}"
        )
        suffix = re.compile(
            rf"(?<![\w@./-]){OPEN}(?P<value>{value}){_case(BEFORE)}{_case(field)}(?![\w-])(?=[ \t]*(?:{CLOSE}[ \t]*)?(?:[).,;\n]|$))"
        )
        for rule, pattern in (("labeled_prefix", prefix), ("labeled_suffix", suffix)):
            for match in pattern.finditer(text):
                a, b = match.span("value")
                v = match.group("value")
                if label == "ГОРОД" and re.search(
                    r"(?i)\b(?:родной|родном|birth|home)\s+$",
                    text[max(0, match.start() - 16) : match.start()],
                ):
                    continue
                if not _candidate_valid(label, v):
                    continue
                if (
                    label == "ИНДЕКС"
                    and not re.search(
                        r"(?i)postal|postcode|zip|почтов|доставк|получателя|назначения",
                        match.group(),
                    )
                    and not ADDRESS_CONTEXT.search(text[max(0, a - 90) : min(len(text), b + 50)])
                ):
                    # A bare generic index may be numeric without meaning a postcode.
                    continue
                yield (a, b, label), rule


COMPOUND_HOUSE = re.compile(rf"(?<![\w])(?P<value>{HOUSE})(?![\w/])")
RUS_STREET = re.compile(
    rf"(?<![\w-])(?P<value>(?i:{STREET_MARK})[ ]+{NAME}|{NAME}[ ]+(?i:{STREET_MARK}))(?![\w-])"
)
ENG_STREET = re.compile(rf"(?<![\w-])(?P<value>{NAME}[ ]+(?i:{STREET_EN}))(?![\w-])")
MARKED_CITY = re.compile(rf"(?<![\w-])(?P<value>(?i:{CITY_MARK})[ ]+{NAME})(?![\w-])")


def _address_near(text, start, end):
    context = text[max(0, start - 100) : min(len(text), end + 100)]
    return bool(
        ADDRESS_CONTEXT.search(context)
        or re.search(r"(?i)\b(?:ул\.|улица|д\.|кв\.|apt\.|building)\s", context)
    )


def _form(text):
    for pattern, label, rule in (
        (COMPOUND_HOUSE, "ДОМ_КВАРТИРА", "house_components"),
        (RUS_STREET, "УЛИЦА", "street_marker_ru"),
        (ENG_STREET, "УЛИЦА", "street_marker_en"),
        (MARKED_CITY, "ГОРОД", "city_marker"),
    ):
        for m in pattern.finditer(text):
            start, end = m.span("value")
            val = m.group("value")
            if rule == "street_marker_en" and re.match(
                r"(?i)(?:my|our|your|their|which|what|the|this)\s+", val
            ):
                continue
            before = text[max(0, start - 55) : start]
            if not _candidate_valid(label, val):
                continue
            if label == "ГОРОД" and (
                BIRTH_CONTEXT.search(before)
                or re.search(r"(?i)выда[нч]|миграци|подразделени|полици|issuing[ ]+office", before)
                or not _address_near(text, start, end)
            ):
                continue
            if label != "ГОРОД" and not _address_near(text, start, end):
                continue
            # A single house number can be a year or reference; require a clear marker and context.
            if label == "ДОМ_КВАРТИРА" and not _address_near(text, start, end):
                continue
            yield (start, end, label), rule
    # Six digits adjacent to an address fragment, e.g. "123456, г. ...".
    for m in re.finditer(r"(?<![\w./-])\d{6}(?![\w./-])", text):
        a, b = m.span()
        before = text[max(0, a - 55) : a]
        after = text[b : min(len(text), b + 55)]
        if CODE_NEG.search(before[-40:]):
            continue
        if not re.match(r"[ ]*,[ ]*(?i:" + CITY_MARK + "|" + STREET_MARK + r")\s", after):
            continue
        if _address_near(text, a, b):
            yield (a, b, "ИНДЕКС"), "postal_before_address"


def extend(text, predictions, trace=None):
    out = set(predictions)
    candidates = list(_explicit(text)) + list(_form(text))
    candidates.sort(key=lambda t: (not t[1].startswith("labeled"), -(t[0][1] - t[0][0]), t[0]))
    for span, subtype in candidates:
        if span in out:
            continue
        a, b, label = span
        overlaps = [p for p in out if p[0] < b and a < p[1]]
        if overlaps:
            # Explicit labels can resolve a competing name or geographic type at the same boundaries.
            # Street/house markers can expand a shorter span of the same official type.
            explicit = subtype.startswith("labeled")
            replaceable = all(
                (
                    p[2] == label
                    and label in {"УЛИЦА", "ДОМ_КВАРТИРА", "ГОРОД"}
                    and a <= p[0]
                    and p[1] <= b
                )
                or (
                    explicit
                    and (a, b) == p[:2]
                    and label in {"СТРАНА", "ГОРОД", "УЛИЦА"}
                    and p[2]
                    in {
                        "ИМЯ",
                        "ФАМИЛИЯ",
                        "ГОРОД",
                        "СТРАНА",
                        "МЕСТОРОЖДЕНИЯ",
                        "МЕСТО_РОЖДЕНИЯ",
                        "МЕСТОПОЛОЖЕНИЕ",
                    }
                )
                for p in overlaps
            )
            if not replaceable:
                continue
            out.difference_update(overlaps)
        out.add(span)
        if trace is not None:
            trace[span] = subtype
    return out
