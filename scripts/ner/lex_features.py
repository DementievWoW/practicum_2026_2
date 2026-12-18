"""Cumulative, label-free lexical features for E1 through E6.

Column order (zero-based):
E1  0 word hash, 1 capitalization, 2 character kinds, 3 length,
    4 preceding gap, 5 following gap
E2  6 first-name form, 7 frozen surname match, 8 base first-name match
E3  9 common-word ambiguity flags
E4  10 name morphology family, 11 gender mask, 12 case mask,
    13 left agreement, 14 right agreement
E5  15 field cue, 16 delimited field context, 17 layout flags
E6  18-20 prefix hashes, 21-23 suffix hashes (lengths 2, 3, 4)
"""

from __future__ import annotations

import itertools
import re
from zlib import crc32

import pii_names

DIM = 24
CHAR_DIM = 16
_TOKEN = re.compile(r"\w+|[^\w\s]")
_WORD = re.compile(r"\w+")
_CYRILLIC = re.compile(r"[а-яё]+", re.IGNORECASE)
_LINE_BREAKS = frozenset("\n\r\v\f\x1c\x1d\x1e\x85\u2028\u2029")


def _fold(word):
    return word.lower().replace("ё", "е")


_FIRST_FORMS = frozenset(map(_fold, pii_names.FIRST_NAMES))
_FIRST_GENDER = {}
_BASE_FIRST = set()
for _gender, _names in enumerate((pii_names.MASCULINE, pii_names.FEMININE), 1):
    for _name in _names:
        _BASE_FIRST.add(_fold(_name))
        for _form in pii_names._forms(_name):
            _key = _fold(_form)
            _FIRST_GENDER[_key] = _FIRST_GENDER.get(_key, 0) | _gender
_BASE_FIRST = frozenset(_BASE_FIRST)

# Small frozen seed lexicon: both regular and suffix-resistant surnames.
# No dependency on Faker or on any project corpus.
_SURNAMES = frozenset(["абрамов", "алексеев", "андреев", "антонов", "белов", "беляев", "богданов", "борисов", "васильев", "виноградов", "волков", "воробьев", "голубев", "гончаров", "григорьев", "гусев", "данилов", "демидов", "егоров", "журавлев", "зайцев", "захаров", "иванов", "ильин", "калинин", "карпов", "кириллов", "киселев", "козлов", "колосов", "комаров", "королев", "котов", "кузнецов", "кузьмин", "лебедев", "макаров", "максимов", "медведев", "мельников", "михайлов", "морозов", "никитин", "николаев", "новиков", "орлов", "осипов", "павлов", "петров", "попов", "романов", "семенов", "сергеев", "сидоров", "смирнов", "соколов", "соловьев", "степанов", "тарасов", "тихонов", "федоров", "филимонов", "фролов", "цветков", "чернов", "шмелев", "яковлев", "александровский", "белозерский", "вяземский", "донской", "достоевский", "московский", "оболенский", "салтыков", "суриков", "толстой", "тургенев", "чайковский", "чехов", "шишкин", "щербаков", "бондарь", "бондаренко", "гоголь", "горький", "жук", "коваленко", "коваль", "короленко", "кравец", "кулик", "лысенко", "мельник", "петренко", "полищук", "руденко", "рыжих", "седых", "шевченко", "шульц", "блок", "брамс", "гейне", "гете", "дарвин", "кант", "кеплер", "кюри", "латыф", "огай", "ремарк", "франк", "юнг"])
_REGULAR_SURNAME_ENDINGS = (
    "а", "у", "ым", "е", "ой", "ою", "ы", "ых", "ыми",
)
_SURNAME_FORMS = _SURNAMES | frozenset(
    base + ending for base in _SURNAMES if base.endswith(("ов", "ев", "ин", "ын"))
    for ending in _REGULAR_SURNAME_ENDINGS
)

_COMMON = frozenset(map(_fold, pii_names.STOPWORDS | pii_names.NOT_NAMES)) | frozenset(["вера", "надежда", "любовь", "роза", "лилия", "лев", "роман", "мир", "май", "марка", "марке", "марки", "поля", "ария", "муза", "слава", "свет", "искра", "лада", "звезда", "мила", "надежды", "веры", "любви", "версия", "заявка", "новый", "белый", "черный", "серый", "малый", "русских", "рядовых", "красный", "добрый", "зимний", "южный", "лесов", "домов", "городов", "столов", "слов", "окон", "районов", "адресов", "банков", "отделов", "картин"])
_CALENDAR = frozenset(map(_fold, pii_names.SOFT_STOPWORDS)) - {"мир"}

# IDs denote observed cue groups, not predictions or training labels.
_FIELD = {
    word: field_id
    for field_id, words in enumerate((
        "фио фамилия имя отчество инициалы получатель отправитель контакт",
        "адрес город улица ул дом квартира кв индекс прописка",
        "телефон тел моб факс email e_mail почта",
        "паспорт серия номер снилс инн огрн бик кпп полис",
        "дата рождение рождения гражданство",
        "организация компания должность отдел",
        "счет карта банк iban",
    ), 1)
    for word in words.split()
}
_FIELD_SEPARATORS = frozenset(":=№")
_FIELD_BREAKS = frozenset(",;|")
_FIELD_WINDOW = 5


def _hash(value, buckets):
    return 1 + crc32(value.encode("utf-8", "surrogatepass")) % buckets


def _char_id(char):
    code = ord(char)
    if code < 128:
        return code + 1
    if 0x0400 <= code <= 0x04FF:
        return code - 0x0400 + 129
    return 384 + _hash(char, 639)


def _gap(gap, edge):
    if any(char in _LINE_BREAKS for char in gap):
        return 5
    if edge:
        return 1 if not gap else 6
    return 2 if not gap else 3 if gap == " " else 4


# Coarse Russian ending hypotheses; multiple possible cases share a bitmask.
_NOM, _GEN, _DAT, _ACC, _INS, _PREP = (1 << bit for bit in range(6))
_CASES = (
    (("ого", "его"), _GEN | _ACC),
    (("ому", "ему"), _DAT),
    (("ыми", "ими", "ою", "ею", "ью"), _INS),
    (("ой", "ей"), _NOM | _GEN | _DAT | _INS | _PREP),
    (("ым", "им"), _INS),
    (("ом", "ем"), _INS | _PREP),
    (("ах", "ях", "ых", "их"), _GEN | _PREP),
    (("ам", "ям"), _DAT),
    (("ую", "юю"), _ACC),
    (("а", "я"), _NOM | _GEN | _ACC),
    (("у", "ю"), _DAT | _ACC),
    (("ы", "и"), _NOM | _GEN | _DAT | _PREP),
    (("е",), _DAT | _PREP),
)
_FEM_PATRONYMIC = re.compile(r"(?:овн|евн|ичн)(?:а|ы|е|у|ой)$")
_FEM_SURNAME = re.compile(r"(?:ов|ев|ин|ын)(?:а|ой|ою)$|(?:ск|цк)(?:ая|ую|ой|ою)$")
_MASC_SURNAME = re.compile(r"(?:ов|ев|ин|ын)(?:у|ым|ом|е)?$|(?:ск|цк)(?:ий|ого|ому|им|ом)$")


def _morphology(word, first, surname):
    if not _CYRILLIC.fullmatch(word):
        return 0, 0, 0
    title = word.capitalize()
    if pii_names.is_patronymic(title):
        family, gender = 1, 2 if _FEM_PATRONYMIC.search(word) else 1
    elif first and not surname:
        family, gender = 2, _FIRST_GENDER.get(word, 0)
        if word in _BASE_FIRST:
            return family, gender, _NOM
    elif surname or pii_names.is_surname(title):
        if _FEM_SURNAME.search(word):
            family, gender = 3, 3 if word.endswith("а") and word not in _SURNAMES else 2
        elif _MASC_SURNAME.search(word):
            family, gender = 3, 1
        else:
            family, gender = 4, 0  # Other surname shape; gender unknown.
    else:
        return 0, 0, 0
    cases = next((mask for endings, mask in _CASES if word.endswith(endings)), _NOM)
    return family, gender, cases


def _static(raw, stage):
    word = _fold(raw)
    cols = [0] * DIM
    case = (1 if raw.islower() else 2 if raw.istitle() else 3 if raw.isupper()
            else 4 if word != raw or raw.upper() != raw else 5)
    kinds = 0
    for char in raw:
        lower = char.lower()
        if "а" <= lower <= "я" or lower == "ё":
            kinds |= 1
        elif char.isascii() and char.isalpha():
            kinds |= 2
        elif char.isalpha():
            kinds |= 4
        elif char.isnumeric():
            kinds |= 8
        elif char == "_":
            kinds |= 16
        else:
            kinds |= 32
    cols[:4] = _hash(word, 8191), case, kinds, min(len(raw), 16)
    if stage >= 2:
        cols[6:9] = int(word in _FIRST_FORMS), int(word in _SURNAME_FORMS), int(word in _BASE_FIRST)
    if stage >= 3:
        cols[9] = (int(word in _COMMON) | ((word in _CALENDAR) << 1)
                   | (pii_names.is_title(word) << 2))
    if stage >= 4:
        cols[10:13] = _morphology(word, cols[6], cols[7])
    if stage >= 5:
        cols[15] = _FIELD.get(word, 0)
    if stage >= 6 and word.isalpha():
        for i, size in enumerate((2, 3, 4)):
            if len(word) >= size:
                cols[18 + i] = _hash(word[:size], 8191)
                cols[21 + i] = _hash(word[-size:], 8191)
    chars = [_char_id(char) for char in raw[:CHAR_DIM]]
    chars.extend([0] * (CHAR_DIM - len(chars)))
    return tuple(cols), tuple(chars)


def _agreement(left, right):
    if not (left[10] and right[10]):
        return 0
    gender = 0
    if left[11] and right[11]:
        gender = 1 if left[11] & right[11] else 2
    case = 1 if left[12] & right[12] else 2
    return 3 * case + gender


def encode(text: str, stage: int, cache: bool = True
           ) -> tuple[list[tuple[int, int]], list[list[int]], list[list[int]]]:
    """Return Python character offsets, categorical rows and character rows.

    Stages are cumulative. The optional cache reuses static features for exact
    raw tokens within this call only; gaps, agreement and layout are per occurrence.
    """
    if type(stage) is not int or not 1 <= stage <= 6:
        raise ValueError("stage must be an integer from 1 through 6")
    matches = list(_TOKEN.finditer(text))
    if not matches:
        return [(0, 0)], [[0] * DIM], [[0] * CHAR_DIM]
    offsets = [match.span() for match in matches]
    tokens = [match[0] for match in matches]
    gaps = [_gap(text[:offsets[0][0]], True)]
    gaps.extend(_gap(text[left[1]:right[0]], False) for left, right in itertools.pairwise(offsets))
    gaps.append(_gap(text[offsets[-1][1]:], True))

    memo = {} if cache else None
    rows, chars = [], []
    for i, raw in enumerate(tokens):
        static = memo.get(raw) if memo is not None else None
        if static is None:
            static = _static(raw, stage)
            if memo is not None:
                memo[raw] = static
        cols, char_ids = map(list, static)
        cols[4:6] = gaps[i:i + 2]
        rows.append(cols)
        chars.append(char_ids)

    if stage >= 4:
        for i in range(1, len(tokens)):
            if gaps[i] in (3, 4):
                rows[i - 1][14] = rows[i][13] = _agreement(rows[i - 1], rows[i])

    if stage >= 5:
        pending = active = remaining = 0
        for i, (raw, cols) in enumerate(zip(tokens, rows)):
            layout = int(i == 0 or gaps[i] == 5)
            abbreviation_dot = (
                raw == "." and gaps[i] == 2 and i > 0 and (pending or rows[i - 1][17] & 2)
            )
            if layout or raw in _FIELD_BREAKS or (raw == "." and not abbreviation_dot):
                pending = active = remaining = 0
            if (len(raw) == 1 and raw.isalpha() and raw.isupper()
                    and i + 1 < len(tokens) and gaps[i + 1] == 2 and tokens[i + 1] == "."):
                layout |= 2
            if raw in _FIELD_SEPARATORS:
                layout |= 4
                active, remaining = pending, _FIELD_WINDOW if pending else 0
                pending = 0
            else:
                if cols[15]:
                    pending = cols[15]
                elif raw != ".":
                    pending = 0
                if remaining and _WORD.fullmatch(raw):
                    cols[16] = active
                    remaining -= 1
            cols[17] = layout
    return offsets, rows, chars
