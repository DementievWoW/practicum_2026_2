"""Candidate features from input text alone. Offsets index Unicode code points."""
import ipaddress
import re
from dataclasses import dataclass
from urllib.parse import urlsplit

from corpus import FIELDS, LABELS

CHANNELS = ("IP", "MAC", "URL", *LABELS)
URL = re.compile(r"https?://[^\s<>\"'\[\]]+", re.IGNORECASE)
MAC = re.compile(r"(?<![\w:])(?:[0-9a-f]{2})([:-])(?:[0-9a-f]{2}\1){4}[0-9a-f]{2}(?![\w:])", re.IGNORECASE)
IP = re.compile(r"(?<![\w.:])(?:[0-9]{1,3}(?:\.[0-9]{1,3}){3}|[0-9a-f:]*:[0-9a-f:]+)(?![\w.:])", re.IGNORECASE)
FIELD_INDEX = {key.casefold(): index for keys in FIELDS.values() for index, key in enumerate(keys)}
FIELD = re.compile(
    r"(?<!\w)(?P<key>" + "|".join(map(re.escape, sorted(FIELD_INDEX, key=len, reverse=True)))
    + r")\b[ \t]*(?:[:=→—]|\[)[ \t]*(?P<value>[^|;\r\n\]]+)",
    re.IGNORECASE,
)


def candidates(text):
    occupied = bytearray(len(text))
    for name, pattern in (("URL", URL), ("MAC", MAC), ("IP", IP)):
        for match in pattern.finditer(text):
            start, end = match.span()
            value = match[0].rstrip(".,);") if name == "URL" else match[0]
            end = start + len(value)
            if any(occupied[start:end]):
                continue
            if name == "IP":
                try:
                    ipaddress.ip_address(value)
                except ValueError:
                    continue
            occupied[start:end] = bytes([1]) * (end - start)
            yield start, end, CHANNELS.index(name)
    for match in FIELD.finditer(text):
        start, end = match.span("value")
        value = match["value"].strip()
        if value:
            start += len(match["value"]) - len(match["value"].lstrip())
            yield start, start + len(value), 3 + FIELD_INDEX[match["key"].casefold()]


def encode(texts, width):
    import torch

    result = torch.zeros((len(texts), width, len(CHANNELS)))
    for index, text in enumerate(texts):
        for start, end, channel in candidates(text):
            result[index, start:end, channel] = 1
    return result


TYPED_CLASSES = CHANNELS + ("EMAIL", "ИНН_ФЛ", "ИНН_ЮЛ")
_TYPED_INDEX = {name: i * 3 for i, name in enumerate(TYPED_CLASSES)}
_EXPLICIT_URL = re.compile(r"(?<![\w@])https?://[^\s<>\"']+", re.IGNORECASE)
_LINK_HOST = r"(?:[\w-]+\.)+(?:[^\W\d_]{2,63}|xn--[\w-]+)"
_BARE_URL = re.compile(rf"(?<![\w@./:-]){_LINK_HOST}(?::[0-9]+)?[/#?][^\s<>\"']+", re.IGNORECASE)
_IPV4 = re.compile(r"(?<![\w.])(?:[0-9]{1,3}\.){3}[0-9]{1,3}(?![\w]|\.[0-9])")
_IPV6 = re.compile(r"(?<![\w:])(?:[0-9a-f]{0,4}:){2,}[0-9a-f:.]*(?![\w:])", re.IGNORECASE)
_EMAIL = re.compile(rf"(?<![\w@.+-])[\w.+-]+@{_LINK_HOST}(?![\w@-]|\.[\w-])", re.IGNORECASE)
_INN = re.compile(r"(?<!\w)(?:ИНН|INN)[ \t]*[:=]?[ \t]*(?P<value>[0-9]{12}|[0-9]{10})(?!\w)", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class Candidate:
    start: int
    end: int
    type: str
    source: str
    evidence: tuple[str, ...] = ()


def _link(match, bare):
    value = match[0].rstrip(".,;!}")
    for opening, closing in (("(", ")"), ("[", "]")):
        while value.endswith(closing) and value.count(closing) > value.count(opening):
            value = value[:-1]
    try:
        parsed = urlsplit("//" + value if bare else value)
        host = parsed.hostname
        parsed.port  # also validates its range
        if not host or not re.fullmatch(r"[\w.:%-]+", host):
            return None
    except ValueError:
        return None
    return Candidate(match.start(), match.start() + len(value), "URL",
                     "url.syntax", ("bare_link" if bare else "http_scheme",))


def _has_inn_checksum(value):
    digits = tuple(map(int, value))
    weights = ((2, 4, 10, 3, 5, 9, 4, 6, 8),) if len(digits) == 10 else (
        (7, 2, 4, 10, 3, 5, 9, 4, 6, 8), (3, 7, 2, 4, 10, 3, 5, 9, 4, 6, 8),
    )
    return all(sum(a * b for a, b in zip(digits, factors)) % 11 % 10 == digits[len(factors)]
               for factors in weights)


def detect(text):
    """Propose typed spans against the input string, keeping competing evidence."""
    found = set()
    for pattern, bare in ((_EXPLICIT_URL, False), (_BARE_URL, True)):
        for match in pattern.finditer(text):
            if candidate := _link(match, bare):
                found.add(candidate)
    for pattern in (_IPV4, _IPV6):
        for match in pattern.finditer(text):
            value = match[0].rstrip(".")
            try:
                ipaddress.ip_address(value)
            except ValueError:
                continue
            found.add(Candidate(match.start(), match.start() + len(value), "IP", "ip.syntax", ("valid_ip",)))
    for pattern, kind in ((MAC, "MAC"), (_EMAIL, "EMAIL")):
        for match in pattern.finditer(text):
            found.add(Candidate(match.start(), match.end(), kind, f"{kind.lower()}.syntax"))
    for match in _INN.finditer(text):
        value = match["value"]
        kind = "ИНН_ФЛ" if len(value) == 12 else "ИНН_ЮЛ"
        checksum = "valid_checksum" if _has_inn_checksum(value) else "invalid_checksum"
        found.add(Candidate(*match.span("value"), kind, "inn.field", ("field_anchor", checksum)))
    for match in FIELD.finditer(text):
        value = match["value"].strip()
        if value:
            start = match.start("value") + len(match["value"]) - len(match["value"].lstrip())
            kind = LABELS[FIELD_INDEX[match["key"].casefold()]]
            found.add(Candidate(start, start + len(value), kind, "field.alias", ("field_anchor",)))
    return sorted(found, key=lambda c: (c.start, c.end, c.type, c.source, c.evidence))


EVIDENCE_KEYS = ("street_marker", "negative_field", "invalid_checksum", "validated_format")
STREET = re.compile(
    r"(?<!\w)(?i:ул\.|улица|улице|улицы|пер\.|переулок|проспект)\s+"
    r"[А-ЯЁ][А-Яа-яЁё-]+(?:[ \t]+[А-ЯЁ][А-Яа-яЁё-]+){0,2}"
)
NEGATIVE_FIELD = re.compile(
    r"\b(?:не\s+(?:указан\w*|указано|заполнен\w*|приводится)|"
    r"опущен\w*|заголовок|heading|placeholder|blank|omitted|not\s+(?:stated|provided)|"
    r"field\s+(?:disabled|left\s+blank))\b", re.IGNORECASE,
)


def detect_evidence(text):
    result = []
    for hint in detect(text):
        evidence = hint.evidence
        if hint.source == "field.alias" and NEGATIVE_FIELD.search(text[hint.start:hint.end]):
            evidence += ("negative_field",)
        if hint.source in {"ip.syntax", "mac.syntax", "url.syntax", "email.syntax"} or "valid_checksum" in evidence:
            evidence += ("validated_format",)
        result.append(Candidate(hint.start, hint.end, hint.type, hint.source, evidence))
    result.extend(Candidate(match.start(), match.end(), "УЛИЦА", "street.marker", ("street_marker",))
                  for match in STREET.finditer(text))
    return result


def rasterize(documents, width, *, evidence=False):
    """Encode candidate occupancy and both endpoints as separate per-class channels."""
    import torch

    offset = len(TYPED_CLASSES) * 3
    channels = offset + (len(EVIDENCE_KEYS) if evidence else 0)
    result = torch.zeros((len(documents), width, channels))
    for row, (text, hints) in enumerate(documents):
        if len(text) > width:
            raise ValueError("Hint tensor width is shorter than the source text")
        for item in hints:
            if not 0 <= item.start < item.end <= len(text):
                raise ValueError("Candidate offsets must index the source text")
            base = _TYPED_INDEX[item.type]
            result[row, item.start:item.end, base] = 1
            result[row, item.start, base + 1] = 1
            result[row, item.end - 1, base + 2] = 1
            if evidence:
                for index, key in enumerate(EVIDENCE_KEYS, start=offset):
                    if key in item.evidence:
                        result[row, item.start:item.end, index] = 1
    return result


def encode_typed(texts, width, keep_candidate=None):
    documents = []
    for text in texts:
        hints = detect(text)
        if keep_candidate is not None:
            hints = [item for item in hints if keep_candidate(item)]
        documents.append((text, hints))
    return rasterize(documents, width)


def encode_evidence(texts, width):
    return rasterize([(text, detect_evidence(text)) for text in texts], width, evidence=True)


def schema_for_channels(channels):
    if channels == len(CHANNELS):
        return "legacy"
    if channels == 3 * len(TYPED_CLASSES):
        return "typed"
    if channels == 3 * len(TYPED_CLASSES) + len(EVIDENCE_KEYS):
        return "evidence"
    raise ValueError(f"Unrecognized hint projection width: {channels}")
