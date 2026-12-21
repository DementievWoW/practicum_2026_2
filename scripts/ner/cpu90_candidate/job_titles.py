"""Conservative variant. A quoted role by itself does not establish employment."""

import re

from .context import augment, combine, title

role_label = re.compile(
    r'\bроль(?:[ \t]+(?:в штате|указана|значится|записана|как|занимаю|это)){0,4}[ \t:=—-]{1,8}[«“"]$',
    re.I,
)
post_label = re.compile(
    r'[«“"](?P<value>[^«“"»”\r\n]{3,70})[»”"][ \t]*[—–:-][ \t]*'
    r"(?:это[ \t]+)?(?:моя|ваша|его|её|ее|занимаемая (?:мной|мною|им|ею)|моя текущая|штатная)"
    r"[ \t]+должность\b(?=[,.!?\s]|$)",
    re.I,
)


def guarded(text, baseline):
    baseline = set(baseline)
    updated = augment(text, baseline)
    for start, end, kind in updated - baseline:
        if kind == "ДОЛЖНОСТЬ" and role_label.search(text[max(0, start - 96) : start]):
            updated.discard((start, end, kind))
    additions = set()
    for m in post_label.finditer(text):
        value = m["value"]
        if title.fullmatch(value) and value == value.strip() and len(value.split()) <= 5:
            additions.add((*m.span("value"), "ДОЛЖНОСТЬ"))
    return combine(updated, additions)
