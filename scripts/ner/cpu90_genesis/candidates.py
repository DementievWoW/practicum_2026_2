"""A shared high-recall pool. No control templates, document IDs or labels."""

import re
import unicodedata
from functools import lru_cache

from cpu90_candidate.structure import aliases, normalize, valid

from . import Candidate


# Whole terms only; prefer the most specific role within the current field.
TERMS = dict(aliases)
TERMS.update({
    'bic bank code': 'БИК', 'bank routing code': 'БИК', 'bank routing number': 'БИК',
    'корр счет': 'КОРР_СЧЕТ', 'корреспондирующий счет': 'КОРР_СЧЕТ',
    'счет корреспондентский': 'КОРР_СЧЕТ', 'corr account': 'КОРР_СЧЕТ', 'к/с банка': 'КОРР_СЧЕТ',
    'р/с': 'РАСЧЕТНЫЙ_СЧЕТ', 'расчетный счет': 'РАСЧЕТНЫЙ_СЧЕТ',
    'снилса': 'СНИЛС', 'snils number': 'СНИЛС', 'company registration number': 'ОГРН',
    'дата рожд': 'ДАТА_РОЖДЕНИЯ', 'родился': 'ДАТА_РОЖДЕНИЯ', 'dob': 'ДАТА_РОЖДЕНИЯ',
    'born': 'ДАТА_РОЖДЕНИЯ', 'страна': 'СТРАНА', 'country': 'СТРАНА',
    'местоположение': 'МЕСТОПОЛОЖЕНИЕ', 'местность': 'МЕСТОПОЛОЖЕНИЕ',
    'issuing body': 'ПАСПОРТ_КЕМ_ВЫДАН', 'паспорт выдан': 'ПАСПОРТ_КЕМ_ВЫДАН',
    'шифр доступа': 'ПАРОЛЬ', 'passphrase': 'ПАРОЛЬ', 'password': 'ПАРОЛЬ',
    'username': 'ЛОГИН', 'secret token': 'ТОКЕН', 'ip address': 'IP', 'mac address': 'MAC',
})
KINDS = frozenset(aliases.values())
ALIASES = re.compile(r'(?<!\w)(?:' + '|'.join(map(re.escape, sorted(TERMS, key=lambda x: (-len(x), x)))) + r')(?!\w)')
SEPARATOR = re.compile(r'(?<!\d)[:：](?!//)|\s+[–—→|│]\s*|\t+|\s*=>?\s*|'
                       r'\b(?:reads|contains|equals|указано|значится|составляет)\s+', re.I)
NEGATIVE = re.compile(r'\b(?:артикул\w*|детал\w*|заказ\w*|оборудован\w*|макет\w*|образец|'
                      r'предпросмотр\w*|тираж\w*|складск\w*|партии|каталог\w*|формат\w*|'
                      r'order|example|sample|product|part|stock|item|placeholder|inventory|catalog\w*|'
                      r'equipment|serial|not|без|не)\b', re.I)
OTHER_DATE = re.compile(r'\b(?:издан\w*|регистрац\w*|выдач\w*|печат\w*|обнов\w*|провер\w*|'
                        r'срок\w*|created|issued|registration|expiry|revision|update\w*|print\w*|release)\b', re.I)
VALUE_DATE = re.compile(r'(?:\d{1,2}[./-]\d{1,2}[./-]\d{4}|\d{4}[-./]\d\d[-./]\d\d)')
DIGITS = {3: ('КАРТА_CVV',), 4: ('КАРТА_PIN', 'ПАСПОРТ_СЕРИЯ'),
          6: ('ИНДЕКС', 'ПАСПОРТ_НОМЕР', 'ВУ_НОМЕР'), 9: ('БИК',), 10: ('ИНН_ЮЛ',),
          11: ('СНИЛС',), 12: ('ИНН_ФЛ',), 13: ('ОГРН',), 16: ('КАРТА_PAN',),
          20: ('СЧЕТ', 'КОРР_СЧЕТ', 'РАСЧЕТНЫЙ_СЧЕТ')}


@lru_cache(maxsize=8192)
def role(prefix):
    name = normalize(unicodedata.normalize('NFKC', prefix).strip(' \t.,:;•«»\'"|[]()'))
    if name in TERMS:
        return TERMS[name], 1.
    matches = list(ALIASES.finditer(name))
    if not matches:
        return None, 0.
    last = matches[-1]
    return TERMS[last.group()], .88 if len(name) - last.end() < 36 else .4


def plausible(value):
    if VALUE_DATE.fullmatch(value):
        return ('ДАТА_РОЖДЕНИЯ',)
    digits = re.sub(r'[\s./\-‐‑–]', '', value)
    if digits.isdecimal():
        return DIGITS.get(len(digits), ())
    if re.fullmatch(r'\w[^\s@]*@[^\s@]+\.[^\s@]+', value):
        return ('EMAIL',)
    if re.fullmatch(r'[A-Za-z]{2}\d{2}[A-Za-z\d\s]{11,38}', value):
        return ('IBAN',)
    if re.fullmatch(r'[a-zA-Z0-9]{17}', value):
        return ('VIN',)
    return ()


def propose(text, base):
    """Preserve every original candidate, including overlaps with new ones."""
    found = {}

    def region(a, b, prefix, original=None):
        value = text[a:b]
        predicted, strength = role(prefix)
        choices = plausible(value)
        if original is not None:
            kinds = [original]
        else:
            kinds = list(choices)
            if predicted and predicted not in kinds:
                kinds.append(predicted)
            if not kinds:
                return
        bad = bool(NEGATIVE.search(prefix))
        canonical = unicodedata.normalize('NFKC', value).replace('‑', '-').replace('‐', '-')
        for label in kinds:
            if label not in KINDS:
                raise ValueError(f'Unsupported 46a class: {label}')
            shape = 1. if valid(label, canonical) else .55 if label in choices else .12
            negative = bad or (label == 'ДАТА_РОЖДЕНИЯ' and bool(OTHER_DATE.search(prefix)))
            if not negative and predicted and predicted != label:
                negative = .45 * strength
            c = Candidate(a, b, label, original is not None, prefix, strength if predicted == label else 0.,
                          shape, float(negative))
            old = found.get(c.key)
            if old is None or (c.base, c.context) > (old.base, old.context):
                found[c.key] = c

    for a, b, label in base:
        if not 0 <= a < b <= len(text):
            raise ValueError('Bad source coordinates')
        prefix = re.split(r'[\r\n;]', text[max(0, a-96):a])[-1]
        region(a, b, prefix, label)
    for m in re.finditer(r'[^\r\n;]+', text):
        line = m.group()
        start = 0
        for sep in SEPARATOR.finditer(line):
            prefix = line[max(start, sep.start()-96):sep.start()].strip()
            start = sep.end()
            if not prefix or not any(ch.isalpha() for ch in prefix):
                continue
            suffix = line[start:]
            if not 1 <= len(suffix) <= 190:
                continue
            rest = suffix.lstrip(' \t\u00a0\u202f«“‘\'"')
            a = m.end() - len(rest)
            value = rest.rstrip(' \t»”’\'".,!')
            if value and any(ch.isalnum() for ch in value):
                region(a, a + len(value), prefix)
            # Also offer the first unquoted token as a boundary alternative.
            token = re.match(r'[\w@.+/-]+', value)
            if token and 2 <= token.end() < len(value) and value[token.end()].isspace():
                short = token.group().rstrip('.,')
                if short and plausible(short):
                    region(a, a + len(short), prefix)
    return tuple(sorted(found.values(), key=lambda c: c.key))
