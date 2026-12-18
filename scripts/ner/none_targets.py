"""Conservative targets for original, fully annotated 70-class synthetic rows.

API: samples(row, foundation), where foundation is a scraber80.Foundation (or
a proposal-compatible test double). No projection to the 51-class inventory.
The caller MUST verify synthetic provenance and complete 70-label annotation;
text/id/entities alone cannot prove either. Never use on real, disputed,
partially annotated, or projected rows. This module reads no files.

Outside labels are weak negatives, not adjudications. Only explicit technical
or product cues qualify natural proposals. For verified empty rows only, up to
three closed-class prose words may fill the remaining negative budget. These
must be whole words outside every proposal, so uncertain proposed regions are
never silently relabeled by fallback. Arbitrary names/identifiers are masked.
"""

import re

import scraber as s

_PLACEHOLDER = re.compile(
    r"(?:\{\{\s*[A-Za-z_][\w.]*\s*\}\}|\$\{[A-Za-z_][\w.]*\}|<[A-Z_]+>)"
)
_TECHNICAL = re.compile(
    r"(?:template|schema|encoding|content[_ ]type|log[_ ]level|http[_ ]method)\s*[:=]\s*[\"']?\s*$",
    re.IGNORECASE,
)
_PRODUCT = re.compile(
    r"(?:software|hardware|device|product)\s+(?:name|model|version|sku)\s*[:=]\s*[\"']?\s*$",
    re.IGNORECASE,
)
_SWIFT_WORDS = frozenset(
    {
        "CHALLENGE",
        "FUNCTION",
        "HARDWARE",
        "SOFTWARE",
        "STANDARD",
        "CUSTOMER",
        "DIAGNOSTICS",
        "INDUSTRY",
        "REGISTER",
        "FINGERPRINT",
        "TRACKING",
        "SPELLING",
    }
)
_PROSE = frozenset(
    {
        "a",
        "an",
        "the",
        "and",
        "or",
        "but",
        "this",
        "that",
        "is",
        "are",
        "was",
        "were",
        "with",
        "without",
        "for",
        "и",
        "а",
        "для",
        "из",
        "на",
        "в",
        "без",
        "если",
        "по",
        "или",
        "что",
        "это",
    }
)


def _outside_cue(text, interval, votes):
    a, b = interval
    value = text[a:b].strip()
    # Keep cues local to the same field, never borrow a cue across fields.
    left = re.split(r"[\n;|,{}]", text[max(0, a - 96) : a])[-1]
    if _PLACEHOLDER.fullmatch(value):
        return True
    if _TECHNICAL.search(left):
        return bool(re.fullmatch(r"[A-Za-z][A-Za-z0-9_./+ -]*", value))
    if _PRODUCT.search(left):
        return bool(re.fullmatch(r"[A-Za-z][A-Za-z0-9_. -]*", value))
    return bool(votes and set(votes) <= {"SWIFT"} and value.upper() in _SWIFT_WORDS)


def samples(row, foundation):
    """Yield (observable features, type or None, ds, de, IoU).

    The two boundary targets are signed gold-minus-proposed corrections, not
    absolute offsets. Exact positives have (0, 0, 1); NONE has (0, 0, 0).
    At most one near miss per gold is selected by highest IoU, then smallest
    boundary distance, then offsets; natural proposals precede +/-2 jitter.
    """
    text = row["text"]
    if not isinstance(text, str) or "id" not in row:
        raise ValueError("Expected an original synthetic document")
    gold = set()
    types = {}
    for entity in row["entities"]:
        a, b, label = entity["start"], entity["end"], entity["type"]
        if (
            type(a) is not int
            or type(b) is not int
            or not 0 <= a < b <= len(text)
            or not isinstance(label, str)
            or not label
        ):
            raise ValueError("Invalid gold entity")
        if (a, b) in types and types[a, b] != label:
            raise ValueError("Multitype gold at one interval")
        types[a, b] = label
        gold.add((a, b, label))
    gold = sorted(gold)
    pool = foundation.propose(text)

    def hits(interval):
        a, b = interval
        return [e for e in gold if a < e[1] and e[0] < b]

    def quality(interval, entity):
        a, b = interval
        x, y, _ = entity
        return max(0, min(b, y) - max(a, x)) / (max(b, y) - min(a, x))

    for x, y, label in gold:
        yield s.features(text, (x, y), pool), label, 0, 0, 1.0
        entity = (x, y, label)
        alternatives = []
        for candidates in (pool, s.variants(text, (x, y), 2)):
            alternatives = [
                ab
                for ab in candidates
                if ab != (x, y)
                and max(abs(x - ab[0]), abs(y - ab[1])) <= 2
                and hits(ab) == [entity]
                and quality(ab, entity) >= 0.5
            ]
            if alternatives:
                break
        if alternatives:
            a, b = min(
                alternatives,
                key=lambda ab: (
                    -quality(ab, entity),
                    abs(x - ab[0]) + abs(y - ab[1]),
                    ab,
                ),
            )
            yield (
                s.features(text, (a, b), pool),
                label,
                x - a,
                y - b,
                quality((a, b), entity),
            )

    negatives = []
    for interval in sorted(pool):
        if not hits(interval) and _outside_cue(text, interval, pool[interval]):
            negatives.append(interval)
            if len(negatives) == 3:
                break
    if not gold and len(negatives) < 3:
        for match in re.finditer(r"\b[^\W\d_]+\b", text):
            interval = match.span()
            a, b = interval
            if (
                match[0].lower() in _PROSE
                and not any(a < y and x < b for x, y in pool)
                and (not a or text[a - 1].isspace())
                and (
                    b == len(text)
                    or text[b].isspace()
                    or (
                        text[b] in ".,;!?"
                        and (b + 1 == len(text) or text[b + 1].isspace())
                    )
                )
            ):
                negatives.append(interval)
                if len(negatives) == 3:
                    break
    for interval in negatives:
        yield s.features(text, interval, pool), None, 0, 0, 0.0
