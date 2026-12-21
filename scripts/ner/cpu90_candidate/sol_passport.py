"""Passport fields from local, bilingual evidence. All offsets are code points."""

import re

FLAGS = re.I
PREFIX = "ПАСПОРТ_"
SERIES, NUMBER, ISSUER, CODE = (
    PREFIX + k for k in ("СЕРИЯ", "НОМЕР", "КЕМ_ВЫДАН", "КОД_ПОДРАЗДЕЛЕНИЯ")
)
RU_DOC = r"(?:внутреннего[ _]+|российского[ _]+)?паспорта(?:[ _]+рф)?|документа[ _]+гражданина"
EN_DOC = r"(?:internal[ _]+|russian[ _]+)?passport(?:[ _]+document)?"
CAPTIONS = {
    SERIES: rf"паспортная серия|сери[яию] (?:{RU_DOC})|(?:{EN_DOC})[ _]+series|series[ _]+of[ _]+(?:the[ _]+)?(?:{EN_DOC})|паспорт(?: рф)?[ _]+сери[яию]",
    NUMBER: rf"паспортный номер|номер (?:{RU_DOC})|(?:{EN_DOC})[ _]+number|number[ _]+of[ _]+(?:the[ _]+)?(?:{EN_DOC})|паспорт(?: рф)?[ _]+номер",
    CODE: r"(?:паспортный[ _]+)?код[ _]+(?:выдавшего[ _]+)?подразделения(?:[ _]+(?:органа[ _]+выдачи[ _]+паспорта|паспорта(?:[ _]+рф)?))?|(?:passport[ _]+)?(?:issuing[ _]+)?(?:division|department|subdivision|dept)[ _]+code|code[ _]+of[ _]+(?:the[ _]+)?issuing[ _]+(?:department|subdivision)|passport[ _]+subdivision|passport[ _]+authority[ _]+unit[ _]+code",
    ISSUER: r"кем[ _]+выдан(?:[ _]+паспорт(?:[ _]+рф)?)?|паспорт(?:[ _]+рф)?[ _]+выдан|(?:наименование[ _]+)?органа?,?[ _]+выдавш(?:ий|его)[ _]+паспорт|(?:выдавший[ _]+паспорт[ _]+орган|орган[ _]+выдачи[ _]+паспорта)|passport[ _]+(?:issuing[ _]+authority|issued[ _]+by|issuer)|issuing[ _]+authority[ _]+of[ _]+(?:the[ _]+)?passport|authority[ _]+that[ _]+issued[ _]+(?:the[ _]+)?passport",
}
SHAPES = {
    SERIES: r"(?<![\w\d])(?:[0-9]{2}[ \u00a0\u202f-]?[0-9]{2})(?!\w)",
    NUMBER: r"(?<!\w)[0-9]{6}(?!\w)",
    CODE: r"(?<!\w)[0-9]{3}[-‐‑– \u00a0]?[0-9]{3}(?!\w)",
}
LABELS = {
    label: re.compile(r"(?<!\w)(?:" + expr + r")(?!\w)", FLAGS) for label, expr in CAPTIONS.items()
}
# A value may follow a caption through separators, quotation, or a short form-field verb.
AFTER = re.compile(
    r"""[ \t"»”'’\)]*(?:\([ \t]*(?:заполненное поле|filled field)[ \t]*\))?[ \t]*(?:(?:[:=—–→/№?]|,|\r?\n)[ \t"«“'’\-—–]*)*(?:(?:внесен[оа]?|записан[оа]?|подтвержден[оа]?|указан[оа]?|значение|запись|сверена?[ \t]+запись|is|enter|recorded[ \t]+as|was[ \t]+entered)[ \t]*(?:(?:[:=—–]|,)[ \t]*)?)*[ \t"«“'’]*""",
    FLAGS,
)
BEFORE = re.compile(
    r"""[ \t"»”'’]*(?:\([ \t"«“'’]*|(?:for|under|в[ \t]+(?:позиции|графе|поле|строке)|по[ \t]+реквизиту)[ \t"«“'’]+|[ \t]*[—–=:/-][ \t"«“'’]*)$""",
    FLAGS,
)
NEG = re.compile(
    r"(?:\b(?:не|not|no|без|пример|sample|placeholder|неверный|invalid)\s+(?:the\s+|a\s+)?)$", FLAGS
)
VEHICLE = re.compile(r"\b(?:птс|стс|ву|водительск\w*|vehicle|driver'?s?|driving)\b", FLAGS)
PASSPORT = re.compile(r"\b(?:паспорт\w*|passport|документ[а-я]* гражданина)\b", FLAGS)
AUTHORITY = re.compile(
    r"""(?<!\w)(?:
(?:[Оо]тдел(?:ом|ением|а)?|[Уу]правлени(?:ем|е|я)|[Дд]епартамент(?:ом)?|[Гг]лавным\s+управлением|[Мм]ежрайонным\s+отделом|[Пп]аспортным\s+столом|[Тт]ерриториальным\s+(?:пунктом|отделом))(?=\s+)
|(?:ГУ\s+МВД|УМВД|УФМС|ОУФМС|УВД|ОВД|ОМВД|МВД|ФМС|МФЦ|ОВМ)(?!\w)
|(?:Department|Ministry|Directorate|Office|Police|Federal\s+Migration\s+Service|Migration\s+Service|Consulate|Embassy)\b
)""",
    re.X | FLAGS,
)
AUTH_SIGNAL = re.compile(
    r"\b(?:мвд|умвд|уфмс|оуфмс|увд|овд|омвд|фмс|овм|полици\w*|миграци\w*|паспорт\w*|внутренних\s+дел|police|migration|passport|internal\s+affairs|immigration|consulate|embassy)\b",
    FLAGS,
)
AUTH_STOP = re.compile(
    r"""[;|\r\n"»”\]\}]|\s*\((?=[^)]*(?:паспорт|passport|выдавш))|[.!?](?=\s|$)|,\s*(?=(?:код|номер|дата|серия|code|date|number|series)\b)|\s+(?=(?:for|under)\s+(?:passport\b|authority\s+that\s+issued\s+(?:the\s+)?passport\b)|(?:код подразделения|дата выдачи|паспортный код|passport department code|issuing department code)\b)""",
    FLAGS,
)
ABBR = re.compile(r"\b(?:г|гор|р|обл|пос|пгт|с|дер|ул|district|st)\.$", FLAGS)
AUTH_END = re.compile(r"""[,;|\r\n"»”\]\}]|[.!?](?=\s|$)|\s+(?:for|under)\s+|\s+\(""", FLAGS)
PAIR = re.compile(
    r"(?<!\w)(?P<series>[0-9]{2}[ \u00a0\u202f-]?[0-9]{2})[ \t]*(?:[,/№#-]|number\s*[:=]?|номер\s*[:=]?)?[ \t]*(?P<number>[0-9]{6})(?!\w)",
    FLAGS,
)
PAIR_CAP = re.compile(
    r"(?<!\w)(?:серия (?:и|/) номер (?:паспорта(?: рф)?|документа гражданина)|паспорт(?: рф)?(?:\s+сери[яию])?|passport(?:[ _]+(?:rf|series(?: and number)?))?)(?!\w)",
    FLAGS,
)


def _trim(text, start, end):
    while end > start and text[end - 1] in " \t.?!,:;—–":
        end -= 1
    return end


def _issuer_forward(text, start):
    if not AUTHORITY.match(text, start):
        return None
    end = min(len(text), start + 145)
    for stop in AUTH_STOP.finditer(text, start, end):
        if stop[0] == "." and ABBR.search(text[start : stop.end()]):
            continue
        end = stop.start()
        break
    end = _trim(text, start, end)
    value = text[start:end]
    if len(value.split()) < 2 and not AUTH_SIGNAL.fullmatch(value):
        return None
    if not AUTH_SIGNAL.search(value):
        return None
    return end


def _conflicting_context(text, match):
    left = text[max(0, match.start() - 24) : match.start()]
    return bool(
        NEG.search(left)
        or re.search(r"vehicle[ _]+$|транспортного[ _]+средства[ _]+$", left, FLAGS)
    )


def _proposals(text):
    for label, caption in LABELS.items():
        for match in caption.finditer(text):
            if _conflicting_context(text, match):
                continue
            begin, end = match.span()
            if (
                label == CODE
                and not PASSPORT.search(text[max(0, begin - 200) : min(len(text), end + 200)])
                and VEHICLE.search(text[max(0, begin - 70) : end])
            ):
                continue
            after = AFTER.match(text, end).end()
            # Whitespace is also a valid delimiter for compact forms.
            if after > end:
                if label == ISSUER:
                    stop = _issuer_forward(text, after)
                    if stop is not None:
                        yield (after, stop, label), "issuer_caption_prefix"
                else:
                    value = re.compile(SHAPES[label]).match(text, after)
                    if value:
                        yield (*value.span(), label), "field_prefix"
            left = text[max(0, begin - 175) : begin]
            gap = BEFORE.search(left)
            if not gap:
                continue
            value_end = max(0, begin - len(left)) + gap.start()
            if label == ISSUER:
                for start in AUTHORITY.finditer(text, max(0, value_end - 145), value_end):
                    between = text[start.start() : value_end]
                    if any(
                        m[0] != "." or not ABBR.search(between[: m.end()])
                        for m in AUTH_END.finditer(between)
                    ):
                        continue
                    if AUTH_SIGNAL.search(between) and len(between.split()) >= 2:
                        yield (start.start(), value_end, label), "issuer_caption_suffix"
                        break
            else:
                value = re.search(SHAPES[label] + r"$", text[max(0, value_end - 15) : value_end])
                if value:
                    yield (value_end - len(value[0]), value_end, label), "field_suffix"
    for cap in PAIR_CAP.finditer(text):
        if _conflicting_context(text, cap):
            continue
        after = AFTER.match(text, cap.end()).end()
        value = PAIR.match(text, after)
        if value:
            yield (*value.span("series"), SERIES), "combined_series"
            yield (*value.span("number"), NUMBER), "combined_number"


REPLACE = {
    ISSUER: {"ОРГАНИЗАЦИЯ", "ГОРОД", "МЕСТОПОЛОЖЕНИЕ", "СТРАНА", "ИМЯ", "ФАМИЛИЯ", "ОТЧЕСТВО"},
    SERIES: {"ИМЯ", "ИНДЕКС"},
    NUMBER: {"ИНДЕКС", "ИМЯ"},
    CODE: {"ИНДЕКС", "ИМЯ"},
}


def extend(text, predictions, trace=None):
    """Add/repair passport fields supported by a caption and compatible value."""
    result = set(predictions)
    for proposal, subtype in sorted(
        set(_proposals(text)), key=lambda p: (p[0][0], -(p[0][1] - p[0][0]), p[0][2], p[1])
    ):
        a, b, label = proposal
        if proposal in result or a >= b:
            continue
        conflicts = {(x, y, kind) for x, y, kind in result if x < b and a < y}
        if conflicts and not all(
            (kind == label or kind in REPLACE[label])
            and (
                (a <= x and (y <= b or (label == ISSUER and text[b:y] in {"»", '"', "”"})))
                or kind == label
            )
            for x, y, kind in conflicts
        ):
            continue
        result.difference_update(conflicts)
        result.add(proposal)
        if trace is not None:
            trace[proposal] = subtype
    return result
