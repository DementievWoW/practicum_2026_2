"""Audit synthetic text gold independently of the generator, detector and scorer.

The second annotation has id, text_sha256 and entities only. It must be frozen
before comparing with the original. Report rows never contain source excerpts.
"""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from ipaddress import ip_address
import json
from pathlib import Path
import re


CLASSES = Path(__file__).resolve().parents[2] / "extracted/docs/classes.md"


def class_categories():
    pairs = re.findall(r"\x60([A-ZА-ЯЁ_]+)\x60\) \|.*\| ([^|]+?) \|", CLASSES.read_text("utf-8"))
    if len(dict(pairs)) != 51:
        raise ValueError("Check classes.md table format")
    return dict(pairs)


def digest(s):
    return sha256(s.encode("utf-8")).hexdigest()


def read(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(row) for row in handle]


def canonical(rows):
    return digest("".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in rows))


def index(rows):
    result = {}
    for i, row in enumerate(rows):
        key = row["id"]
        if not isinstance(key, str) or not key or key in result:
            raise ValueError(f"Bad or repeated identifier on line {i+1}")
        result[key] = row
    return result


def triples(entities, text, categories):
    if not isinstance(entities, list):
        raise ValueError("Missing or invalid entities")
    result = []
    for span in entities:
        s, e, label = span["start"], span["end"], span["type"]
        if label not in categories or span.get("category", categories[label]) != categories[label]:
            raise ValueError("Class or category mismatch")
        if type(s) is not int or type(e) is not int or not 0 <= s < e <= len(text):
            raise ValueError("Bad offsets")
        result.append((s, e, label))
    result.sort()
    if any(left[1] > right[0] for left, right in zip(result, result[1:])):
        raise ValueError("Overlapping spans")
    return result


# Advisory shape checks on the synthetic formats only. No checksum or registry
# validation is required by the task, and synthetic identifiers can be fictitious.
DIGITS = {
    "ИНДЕКС": 6, "СЧЕТ": 20, "КОРР_СЧЕТ": 20, "РАСЧЕТНЫЙ_СЧЕТ": 20,
    "ИНН_ФЛ": 12, "ИНН_ЮЛ": 10, "ОГРН": 13, "БИК": 9, "ПАСПОРТ_СЕРИЯ": 4,
    "ПАСПОРТ_НОМЕР": 6, "ПАСПОРТ_КОД_ПОДРАЗДЕЛЕНИЯ": 6,
    "СНИЛС": 11, "КАРТА_CVV": 3, "КАРТА_PIN": 4, "ВУ_НОМЕР": 6,
}
FORMATS = {
    "КАРТА_PAN": r"\d{13,19}",
    "КАРТА_СРОК": r"(?:0[1-9]|1[0-2])(?:[/.])(?:\d{2}|\d{4})",
    "ОСАГО": r"[A-ZА-Я]{3}\d{10}",
    "VIN": r"[A-HJ-NPR-Z0-9]{17}",
    "SWIFT": r"[A-Z]{6}[A-Z0-9]{2}(?:[A-Z0-9]{3})?",
    "IBAN": r"[A-Z]{2}\d{2}[A-Z0-9]{11,30}",
    "ПТС": r"(?:\d{2}[А-ЯA-Z]{2}\d{6}|\d{15})",
    "ГОСНОМЕР": r"[А-ЯA-Z]\d{3}[А-ЯA-Z]{2}\d{2,3}",
    "MAC": r"(?:[a-fA-F0-9]{2}:){5}[a-fA-F0-9]{2}|[a-fA-F0-9]{12}",
}


def plausible(label, value):
    compact = re.sub(r"[\s-]", "", value)
    if label in DIGITS:
        return compact.isdecimal() and len(compact) == DIGITS[label]
    if label in FORMATS:
        return bool(re.fullmatch(FORMATS[label], compact))
    if label == "IP":
        try:
            ip_address(value)
        except ValueError:
            return False
    if label == "EMAIL":
        return bool(re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", value))
    if label == "COOKIE":
        return bool(re.fullmatch(r"[^=\s]+=.+", value))
    if label == "ГЕОЛОКАЦИЯ":
        try:
            lat, lon = map(float, re.split(r"[,;]\s*", value))
            return abs(lat) <= 90 and abs(lon) <= 180
        except ValueError:
            return False
    return True


def compare(documents, second, categories):
    audit = index(second)
    if not set(audit) <= documents.keys():
        raise ValueError("Second pass has unknown IDs")
    differences = []
    agree, labelled, blanks, also_blank = Counter(), Counter(), 0, 0
    for key, row in audit.items():
        doc = documents[key]
        text = doc["text"]
        if row["text_sha256"] != digest(text):
            raise ValueError("Source text changed since reannotation")
        base = set(triples(doc["entities"], text, categories))
        other = set(triples(row["entities"], text, categories))
        labelled.update(c for _, _, c in base)
        agree.update(c for _, _, c in other & base)
        blanks += not base
        also_blank += not base and not other
        if base != other:
            differences.append(dict(id=key, original_only=sorted(base - other),
                                    second_only=sorted(other - base)))
    return dict(documents=len(audit), identical_documents=len(audit) - len(differences),
                original_blanks=blanks, confirmed_blanks=also_blank, original_entities=sum(labelled.values()),
                matched_entities=sum(agree.values()), original_classes=len(labelled),
                matches_by_class=dict(sorted(agree.items())), differences=differences,
                canonical_sha256=canonical(second))


def normalize(text):
    return " ".join(text.casefold().split())


def form(text):
    """Keep punctuation and script, collapse runs of digits and letters."""
    for pattern, marker in [(r"[а-яё]+", "К"), (r"[a-z]+", "L"), (r"\d+", "#")]:
        text = re.sub(pattern, marker, text)
    return text


def review(rows, second=None):
    docs, categories = index(rows), class_categories()
    texts, positive, negative, signatures, flags = set(), Counter(), Counter(), set(), []
    distinct, counts, families = defaultdict(set), Counter(), Counter()
    after_header = set()
    forms = defaultdict(set)
    class_templates = defaultdict(set)
    for key, row in docs.items():
        text = row["text"]
        if not isinstance(text, str):
            raise ValueError("Missing or invalid text")
        spans = triples(row["entities"], text, categories)
        texts.add(normalize(text))
        families[row.get("family", row.get("style"))] += 1
        bag, parts, start = [], [], 0
        for s, e, label in spans:
            value = text[s:e]
            counts[label] += 1
            distinct[label].add(normalize(value))
            forms[label].add(form(normalize(value)))
            bag.append((label, normalize(value)))
            parts.append(text[start:s])
            parts.append(f"<{label}>")
            start = e
            if value.strip() != value or "\n" in value or "\r" in value:
                flags.append((key, s, label, "space_or_line_break"))
            if not plausible(label, value):
                flags.append((key, s, label, "review_shape"))
            if value.endswith((",", ";", ":")) or value.endswith(".") and not value.endswith(("мес.", "руб.", "г.")):
                flags.append((key, s, label, "trailing_punctuation"))
            if text[e-1:e+1] == "..":
                flags.append((key, s, label, "doubled_period"))
        parts.append(text[start:])
        outside = " ".join(parts[::2])
        if re.search(r"@|https?://|(?<!\d)\d{6,}|\b\d{1,3}(?:\.\d{1,3}){3}\b", outside):
            flags.append((key, None, None, "review_unlabelled_signal"))
        # These are discussion points, not errors. E.g. a word can denote
        # a participant's generic role or an employee's formal job title.
        if re.search(r"\b(?:секретар\w+|оператор\w*|курьер\w*|администратор\w*|administrator|courier|диспетчер\w*|менеджер\w*)\b", outside, re.I):
            flags.append((key, None, None, "context_role"))
        if re.search(r"\bРФ\b", outside, re.I):
            flags.append((key, None, None, "context_country"))
        template = re.sub(r"\d+", "#", normalize("".join(parts)))
        if spans:
            positive[template] += 1
            signatures.add(tuple(sorted(bag)))
            for label, _ in bag:
                class_templates[label].add(template)
        else:
            negative[template] += 1
            if "style" in row:
                header, sep, body = text.partition("\n")
                if sep and re.fullmatch(re.escape(row["style"]) + r"\s*/\s*\d+", header, re.I):
                    after_header.add(normalize(body))
    result = dict(canonical_sha256=canonical(rows), documents=len(rows),
                  distinct_normalized_texts=len(texts), groups=len(families),
                  positives=sum(positive.values()), negatives=sum(negative.values()),
                  distinct_positive_value_bags=len(signatures), positive_templates=len(positive),
                  negative_templates=len(negative), total_entities=sum(counts.values()), classes=len(counts),
                  entity_counts=dict(sorted(counts.items())),
                  distinct_typed_values=sum(map(len, distinct.values())),
                  distinct_values_per_class={t: len(distinct[t]) for t in sorted(distinct)},
                  coarse_forms_per_class={t: len(forms[t]) for t in sorted(forms)},
                  templates_per_class={t: len(class_templates[t]) for t in sorted(class_templates)},
                  review_counts=dict(Counter(issue[-1] for issue in flags)), review_flags=flags)
    if after_header:
        result["distinct_blank_bodies_with_style_header"] = len(after_header)
    if second is not None:
        result["second_pass"] = compare(docs, second, categories)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--second", type=Path)
    args = parser.parse_args()
    data = review(read(args.source), read(args.second) if args.second else None)
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(data, out, ensure_ascii=False, indent=2)
        out.write("\n")
