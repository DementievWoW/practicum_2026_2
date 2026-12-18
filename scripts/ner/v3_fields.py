"""Local field proposals, independent of arbitration.

Pass the original text and ``list(pii_rules.scan(text))`` (not selected rows).
Yields additive Candidate objects with original Python string offsets. Exact
already-published triples are omitted; raw candidates are never changed. Weak
labels yield unpublished hints, and validation status is separate from the
strength of the field cue. No OCR repair, schema inference across distant
fields, or interpretation of arbitrary prose is attempted here.
"""

from collections.abc import Iterable
import re

import pii_rules as rules
from pii_checks import digits, iban_valid, luhn_valid, swift_valid


_H = r"[ \t\u00a0]"
_S = _H + "+"
_T = _H + "*"
_OPEN = r'''["'«“]'''
_CLOSE = r'''["'»”]'''
_START = r"(?<![\w@./?&=%#-])"
_LABEL_END = r"(?![\w-])"
# Do not take a prefix/suffix of a longer identifier or a fragmented number.
_NUM_START = _START + r"(?<![0-9][ \t\u00a0-])"
_NUM_END = rf"(?![\w@-]|[./][\w/]|{_S}[0-9])"
_ATOM_END = r"(?![\w@-]|[./][\w/])"
_SEP = rf"(?:{_T}[:=→⇒—–|]{_T}(?:\r?\n{_T})?|{_T}\r?\n{_T}|{_S})"
_POST = (rf"(?:{_T}\({_T}(?:{{label}}){_T}\)|"
         rf"(?:{_T}[/—–:|]{_T}|{_S}(?:это|как|подписан(?:а|о)?{_S}как|в{_S}(?:строке|поле)){_S})"
         r"(?:{label})" + _LABEL_END + r")")
_NEG = re.compile(r"(?i)\b(?:не(?:[ \t]+(?:мой|наш|его|е[её]|настоящий))?|not(?:[ \t]+(?:an?|the|my))?|без)[ \t]+$")
_NEG_TAIL = re.compile(r"(?i)[ \t]+(?:не[ \t]+(?:указан\w*|использу\w*|явля\w*)|not\b)")

_SERIES = rf"[0-9]{{2}}{_H}?[0-9]{{2}}"
_LICENCE = rf"[0-9]{{2}}{_H}?[0-9A-ZА-ЯЁ]{{2}}"
_NUMBER = r"[0-9]{6}"
_DEPT = rules.DEPT.pattern
_ESP = rf"(?:{rules.ESP.pattern}|[0-9]{{3}}{_S}[0-9]{{10}})"
# IBAN paper format has groups of four, with only the final group shorter.
# Compact values can be lowercase; grouped values keep uppercase to avoid
# absorbing short following prose words as BBAN groups.
_IBAN = (rf"(?-i:[A-Z]{{2}}[0-9]{{2}}(?:{_S}[A-Z0-9]{{4}}){{2,7}}"
         rf"(?:{_S}[A-Z0-9]{{1,4}})?)|[A-Z]{{2}}[0-9]{{2}}[A-Z0-9]{{11,30}}")
_EXPIRY = rf"(?:{rules.EXPIRY.pattern}|[0-9]{{2}}{_T}[/.-]{_T}(?:[0-9]{{4}}|[0-9]{{2}}))"
_PASSWORD = rules.PASSWORD.pattern
_TOKEN = r"[A-Za-z0-9](?:[A-Za-z0-9_~+/=-]|[.:](?=[A-Za-z0-9])){7,511}"
_COOKIE = r"(?P<name>[A-Za-z0-9!#$%&*+.^_`|~-]{1,128})=(?P<cookie>[A-Za-z0-9!#$%&()*+./:<=>?@\[\]^_`{|}~-]{1,512})"
_ATTRS = frozenset("path domain expires max-age samesite secure httponly priority partitioned version".split())
_EMPTY = re.compile(r"(?i)(?:undefined|redacted|masked|changeme|unset|placeholder|example|sample|пароль|секрет|[*xх•]+)")


def _field(kind, label, value, *, strong=True, numeric=False, suffix=True):
    right = _NUM_END if numeric else _ATOM_END
    left = _NUM_START if numeric else _START
    # Keep quotes out of spans and do not accept truncated quoted fields.
    quoted = rf"(?P<open>{_OPEN})?"
    cell = rf"{quoted}(?P<value>{value}){right}(?(open)(?P<close>{_CLOSE}))"
    before = re.compile(rf"{_START}(?P<label>{label}){_LABEL_END}(?:{_CLOSE})?{_SEP}(?:№{_T})?{cell}", re.I)
    after = re.compile(left + cell + _POST.replace("{label}", label), re.I) if suffix else None
    return kind, strong, before, after


_FIELDS = (
    _field("IBAN", r"iban|ибан|международный номер банковского сч[её]та", _IBAN),
    _field("SWIFT", r"swift(?:[-_ ]?code|[- ]код)?|bic/swift|swift/bic|свифт", rules.SWIFT.pattern),
    _field("SWIFT", r"bic", rules.SWIFT.pattern, strong=False),
    _field("КАРТА_PAN", r"pan|(?:номер[ау]? )?(?:банковской|плат[её]жной) карты|номер[ау]? карты|card number|карта(?: к нему)?", rules.PAN.pattern, numeric=True),
    _field("КАРТА_PIN", r"(?:пин(?:[- ]код)?|pin(?:[- ]code)?) (?:банковской )?карты|card[-_ ]pin|pin for (?:the )?card", rules.PIN.pattern, numeric=True),
    _field("КАРТА_PIN", r"пин(?:[- ]код)?|pin(?:[- ]code)?", rules.PIN.pattern, strong=False, numeric=True),
    _field("КАРТА_СРОК", r"срок (?:действия )?карты|действительна до|годна до|valid thru|card expir(?:y|ation)(?: date)?", _EXPIRY, numeric=True),
    _field("КАРТА_СРОК", r"срок действия|expiry(?: date)?|expiration date", _EXPIRY, strong=False, numeric=True),
    _field("ПАСПОРТ_СЕРИЯ", r"серия паспорта|паспорт(?: рф)?[ _]серия|passport[ _]series", _SERIES, numeric=True),
    _field("ПАСПОРТ_НОМЕР", r"номер паспорта|паспорт(?: рф)?[ _]номер|passport[ _]number", _NUMBER, numeric=True),
    _field("ПАСПОРТ_КОД_ПОДРАЗДЕЛЕНИЯ", r"(?:код|шифр) подразделения|код подразд\.?|passport[ _]department[ _]code", _DEPT, numeric=True),
    _field("ВУ_СЕРИЯ", r"серия (?:ву|прав|водительского удостоверения)|ву[ _]серия|driver'?s? licen[cs]e series", _LICENCE, numeric=True),
    _field("ВУ_НОМЕР", r"номер (?:ву|прав|водительского удостоверения)|ву[ _]номер|(?:ву|водительское удостоверение) *(?:№|#)|driver'?s? licen[cs]e number", _NUMBER, numeric=True),
    _field("РАСЧЕТНЫЙ_СЧЕТ", r"расч[её]тный(?: сч[её]т)?|р/с(?:ч[её]т)?|р\.с\.|сч[её]т организации|settlement account", rules.ACCOUNT.pattern, numeric=True),
    _field("СЧЕТ", r"сч[её]т (?:физлица|физического лица)|банковский сч[её]т|личный банковский сч[её]т|personal bank account", rules.ACCOUNT.pattern, numeric=True),
    _field("СЧЕТ", r"сч[её]т|номер сч[её]та|account number", rules.ACCOUNT.pattern, strong=False, numeric=True),
    _field("ЭСП", r"(?:номер )?эсп|номер электронного средства платежа|номер (?:электронного )?кошелька", _ESP, numeric=True),
    _field("ПАРОЛЬ", r"(?:временный )?пароль(?: там| пользователя)?|пароль, который пришлось задать,|password|passwd|db_password", _PASSWORD),
    _field("ТОКЕН", r"(?:сессионный|api)[-_ ]ключ|ключ (?:сессии|доступа|api)|токен (?:сессии|доступа)|session[ _-]token|access[ _-]token|auth[ _-]token|api[ _-]?key|x-api-key|(?:authorization *: *)?bearer|под строкой [«\"]bearer[»\"] читается", _TOKEN),
    _field("ТОКЕН", r"токен|token", _TOKEN, strong=False),
    _field("COOKIE", r"(?:пара )?cookies?|cookie браузера|cookie header|set-cookie", _COOKIE),
)

_PASSPORT = re.compile(r"(?i)\b(?:паспорт(?:е|а| рф)?(?! (?:тс\b|транспортного\b))|паспортн\w+ (?:служб\w+|бюро))\b")
_LICENCE_LABEL = r"(?:водительское удостоверение|водительские права|по водительскому|ву)"
_PAIR_GAP = rf"(?:{_T}[/·№-]{_T}|{_S})"


def _pair(label, series, post_label=None):
    values = (rf"(?P<open>{_OPEN})?(?P<series>{series}){_PAIR_GAP}"
              rf"(?P<number>{_NUMBER}){_NUM_END}(?(open)(?P<close>{_CLOSE}))")
    before = re.compile(rf"{_START}(?P<label>{label}){_LABEL_END}{_SEP}{values}", re.I)
    after = re.compile(_NUM_START + values + _POST.replace("{label}", post_label or label), re.I)
    return before, after


_PASSPORT_PAIR = _pair(r"паспорт(?: рф)?|серия и номер паспорта|в паспорте блок", _SERIES)
_LICENCE_PAIR = _pair(_LICENCE_LABEL, _LICENCE, r"(?:серия и номер )?(?:ву|водительского удостоверения|прав)")
_READBACK = re.compile(rf"{_NUM_START}(?P<series>{_LICENCE}),{_S}затем{_S}(?P<number>{_NUMBER})"
                       r"\.[ \t]+(?P<label>это серия и номер (?:водительских прав|прав|ву))\b", re.I)
_PASSPORT_BLOCK = re.compile(rf"\b(?P<label>блок){_SEP}(?P<series>{_SERIES}){_T}·{_T}(?P<number>{_NUMBER}){_NUM_END}", re.I)
_PASSPORT_SPLIT = re.compile(rf"\b(?P<label>номер(?: паспорта)?){_SEP}(?P<number>{_NUMBER}){_NUM_END}"
                             rf"[,;]{_T}(?:не склеивать с )?сери(?:я|ей){_SEP}(?P<series>{_SERIES}){_NUM_END}", re.I)
_LOCAL_DEPT = re.compile(rf"\b(?P<label>(?:ниже )?код|подразделение){_SEP}(?P<value>{_DEPT}){_NUM_END}", re.I)
_ISSUER = re.compile(r"(?i)\b(?:паспортн\w+ (?:служб\w+|бюро)|служб\w+ удостоверений)\b")
_WALLET_REF = re.compile(rf"\bэлектронным средством[^\r\n;.!?]{{0,48}}\b(?P<label>его номер){_SEP}(?P<value>{_ESP}){_NUM_END}", re.I)
_PAYMENT_REF = re.compile(rf"\b(?P<label>средства на){_S}(?P<value>{rules.ACCOUNT.pattern}){_NUM_END}"
                          rf",{_T}(?:к/с|корр(?:еспондентский)?\.? сч[её]т){_SEP}{rules.ACCOUNT.pattern}{_NUM_END}", re.I)
_CARD_ROW = re.compile(rf"\b(?P<label>поля карты){_T}:{_T}(?P<value>{_EXPIRY}){_NUM_END}{_S}(?:и{_S})?(?:cvv2?|cvc2?)\b", re.I)
_COOKIE_NEXT = re.compile(rf";{_T}(?P<value>{_COOKIE}){_ATOM_END}")
_CHECKS = {"IBAN": iban_valid, "SWIFT": swift_valid, "КАРТА_PAN": luhn_valid}
_INTL = re.compile(r"(?i)\b(?:международн\w+|валютн\w+|international|cross-border)\b")
_IBAN_LABEL = re.compile(r"(?i)\b(?:iban|ибан)\b")


def _negated(text, hit):
    start = hit.start("label") if "label" in hit.re.groupindex else -1
    head = start if start >= 0 else hit.start()
    return (_NEG.search(text[max(0, head - 32):head]) is not None
            or _NEG.search(text[max(0, hit.start() - 32):hit.start()]) is not None
            or _NEG_TAIL.match(text, hit.end()) is not None)


def _quality(kind, value, hit):
    """Return None for a rejected shape, else whether the format is strong."""
    if kind == "COOKIE":
        name, secret = hit["name"].lower(), hit["cookie"]
        if name in _ATTRS or rules.EMPTY_VALUE.fullmatch(secret) or _EMPTY.fullmatch(secret):
            return None
        session = name in rules.SESSION_COOKIE or any(
            part in {"session", "sessionid", "sid", "auth"} for part in re.split(r"[._-]", name))
        opaque = len(secret) >= 8 and (any(c.isdigit() for c in secret)
                                      or (name.endswith("_id") and rules._entropy(secret) >= 2.5))
        return len(secret) >= 4 and (session or opaque)
    if kind in {"ПАРОЛЬ", "ТОКЕН"}:
        if (rules.EMPTY_VALUE.fullmatch(value) or _EMPTY.fullmatch(value)
                or rules.PLACEHOLDER.fullmatch(value.rstrip(".!?")) or "//" in value):
            return None
        if kind == "ПАРОЛЬ":
            return bool(hit["open"] or any(c.isdigit() or not c.isalnum() for c in value))
        return (rules.TOKEN_PREFIX.fullmatch(value) is not None or rules.JWT.fullmatch(value) is not None
                or (len(value) >= 12 and rules._entropy(value) >= 2.8))
    if kind == "IBAN" and not 15 <= sum(map(len, value.split())) <= 34:
        return None
    return True


def _local_bounds(text, start, end):
    left = max(0, start - 112)
    left = max(left, text.rfind("\n", left, start) + 1)
    right = min(len(text), end + 112)
    line_end = text.find("\n", end, right)
    if line_end >= 0:
        right = line_end
    return left, right


def _international_bic(text, hit):
    left, right = _local_bounds(text, hit.start(), hit.end())
    return bool(_INTL.search(text, left, right) and _IBAN_LABEL.search(text, left, right))


def proposals(text: str, raw: list[rules.Candidate]) -> Iterable[rules.Candidate]:
    """Yield new candidates (including weak hints), never final selections."""
    existing = {(c.start, c.end, c.type) for c in raw if c.publish}
    found = {}

    def add(kind, hit, direction, strong=True, group="value"):
        start, end = hit.span(group)
        value = text[start:end]
        if "open" in hit.re.groupindex and hit["open"]:
            if rules.OPEN_QUOTES[hit["open"]] != hit["close"]:
                return
        if kind in {"ПАРОЛЬ", "COOKIE"} and not hit.groupdict().get("open"):
            # A bare field can end in sentence punctuation. A password's !/?
            # are retained, as are dots inside either value.
            end -= len(value) - len(value.rstrip("."))
            value = text[start:end]
        if not value:
            return
        quality = _quality(kind, value, hit)
        if quality is None:
            return
        status = ""
        if kind in _CHECKS:
            check_value = " ".join(value.split()) if kind == "IBAN" else value
            status = "pass" if _CHECKS[kind](check_value) else "fail"
        elif kind == "КАРТА_СРОК":
            status = "" if rules.EXPIRY.fullmatch(re.sub(r"\s", "", value)) else "fail"
        key = start, end, kind
        if key in existing:
            return
        publish = bool(strong and quality)
        if key not in found or (publish and not found[key].publish):
            found[key] = rules.Candidate(*key, f"v3.fields.{direction}",
                                         "field" if publish else "context", status, publish)

    for kind, strong, before, after in _FIELDS:
        for direction, regex in (("before", before), ("after", after)):
            if regex is None:
                continue
            for hit in regex.finditer(text):
                if _negated(text, hit):
                    continue
                explicit = strong or (kind == "SWIFT" and _international_bic(text, hit))
                add(kind, hit, direction, explicit)
                if (kind == "COOKIE" and direction == "before"
                        and hit["label"].lower() in {"cookie", "cookies", "cookie header"}
                        and ":" in text[hit.end("label"):hit.start("value")]):
                    pos = hit.end()
                    while (pair := _COOKIE_NEXT.match(text, pos)) is not None:
                        add(kind, pair, "cookie-list", strong)
                        pos = pair.end()

    for kind, regexes in (("ПАСПОРТ", _PASSPORT_PAIR), ("ВУ", (*_LICENCE_PAIR, _READBACK))):
        for regex in regexes:
            for hit in regex.finditer(text):
                if not _negated(text, hit):
                    add(kind + "_СЕРИЯ", hit, "pair", group="series")
                    add(kind + "_НОМЕР", hit, "pair", group="number")

    # Generic passport component labels are only used inside a short local
    # bundle. A bare “номер”, “блок” or “код” is not a document cue.
    for regex in (_PASSPORT_BLOCK, _PASSPORT_SPLIT, _PASSPORT_PAIR[0]):
        for hit in regex.finditer(text):
            if _negated(text, hit):
                continue
            left, right = _local_bounds(text, hit.start(), hit.end())
            dept = _LOCAL_DEPT.search(text, hit.end(), right)
            named = _PASSPORT.search(text, left, hit.end()) is not None
            issuer = bool(dept and _ISSUER.search(text, hit.end(), dept.start()))
            if named or issuer:
                add("ПАСПОРТ_СЕРИЯ", hit, "document", group="series")
                add("ПАСПОРТ_НОМЕР", hit, "document", group="number")
                if dept and not _negated(text, dept):
                    add("ПАСПОРТ_КОД_ПОДРАЗДЕЛЕНИЯ", dept, "document")

    for kind, regex in (("ЭСП", _WALLET_REF), ("РАСЧЕТНЫЙ_СЧЕТ", _PAYMENT_REF), ("КАРТА_СРОК", _CARD_ROW)):
        for hit in regex.finditer(text):
            if _negated(text, hit):
                continue
            strong = True
            if regex is _PAYMENT_REF:
                # Require the preceding domestic bank field as well as the
                # following correspondent account, not just “средства на”.
                strong = bool(re.search(r"(?i)\bбик\s+[0-9]{9}\s*,\s*$", text[max(0, hit.start() - 40):hit.start()]))
                strong = strong and digits(hit["value"])[:5] not in rules.CORRESPONDENT_PREFIX
            add(kind, hit, "layout", strong)

    # Contradictory strong labels on the same span are hints, not an arbitrary
    # choice. Overlapping spans are deliberately left to the caller.
    labels = {}
    for candidate in (*raw, *found.values()):
        if candidate.publish and candidate.anchor == "field":
            labels.setdefault((candidate.start, candidate.end), set()).add(candidate.type)
    for key, candidate in sorted(found.items()):
        if candidate.publish and len(labels[key[:2]]) > 1:
            candidate = rules.Candidate(*key, "v3.fields.conflict", "context", candidate.checksum, False)
        yield candidate
