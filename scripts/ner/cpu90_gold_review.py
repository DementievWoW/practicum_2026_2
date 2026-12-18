"""Independent, CPU-only gold audit. No detector, scoring code, or prediction inputs.

Reports contain counts, row/entity coordinates and file digests only. Never edit
the originals. Treat ambiguous semantics separately from mechanical conflicts.
"""
import argparse
import hashlib
import io
import json
import re
import subprocess
import zipfile
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations
from pathlib import Path

from PIL import Image, ImageFont

ROOT = Path(__file__).resolve().parents[2]
PUBLIC = ROOT / "extracted/example_dataset/public"
NER = ROOT / "experiments/ner"
C200 = NER / "ml_scraber/c200"
E7 = NER / "ml_scraber/roadmap/ocr_e7/pages.jsonl"
MIXED = NER / "cycle/mixed.jsonl"
GUIDE = ROOT / "extracted/docs/classes.md"
RULES = ROOT / "extracted/docs/solution_estimation.md"
SCHEMA = NER / "dual-v3/schema.json"
# Narrow concordance search, not an automatic annotation policy. In particular
# Mixed 276 explicitly uses NZ as a UI abbreviation, not the country.
COUNTRIES = re.compile(r"\b(?:РФ|Росс(?:ия|ии|ию|ией)|Германии|Новой Зеландии|RU|RF|US|UK|USA|Russia|NZ)\b")
FIXED_DIGITS = {
    "КАРТА_PAN": range(13, 20), "ВУ_НОМЕР": (6,), "ПАСПОРТ_КОД_ПОДРАЗДЕЛЕНИЯ": (6,),
    "ИНН_ФЛ": (12,), "ИНН_ЮЛ": (10,), "ОГРН": (13,), "СНИЛС": (11,),
    "СЧЕТ": (20,), "КОРР_СЧЕТ": (20,), "РАСЧЕТНЫЙ_СЧЕТ": (20,),
    "БИК": (9,), "ИНДЕКС": (6,), "ПАСПОРТ_НОМЕР": (6,), "ПАСПОРТ_СЕРИЯ": (4,),
}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def rows(path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def schema():
    guide = dict(re.findall(r"\(`([^`]+)`\) \| .* \| .* \| ([^|]+) \|$", GUIDE.read_text(encoding="utf8"), re.M))
    local = json.loads(SCHEMA.read_text(encoding="utf8"))
    if len(guide) != 51 or guide != {k: v["category"] for k, v in local.items() if v["official"]}:
        raise ValueError("Check official class definitions")
    return guide, {k: v["category"] for k, v in local.items()}


def public_offsets(text, entities):
    """Diagnose only the exact @fake. insertion. Reject any other mismatch.

    Check alignment in the input and reversibility back to label coordinates.
    No nearest-string matching, even with repeated names.
    """
    corrected, issues, insertions = [], [], []
    shift = last = 0
    for i, e in enumerate(entities):
        a, b, label, value = e["start"], e["end"], e["type"], e["text"]
        if not (0 <= last <= a < b and b - a == len(value)):
            raise ValueError("Invalid source label interval")
        left, right = a + shift, b + shift
        if text[left:right] != value:
            if label != "EMAIL" or value.count("@") != 1:
                raise ValueError("Unexpected content discrepancy")
            domain = left + value.index("@") + 1
            if text[left:right + 5] != value.replace("@", "@fake."):
                raise ValueError("Unexpected email edit")
            insertions.append(domain)
            shift += 5
            right += 5
        if text[a:b] != value:
            issues.append({"entity_index": i, "type": label, "original": [a, b],
                           "diagnostic": [left, right], "delta": [left - a, right - b],
                           "cause": "domain_insertion" if right - left != b - a else "after_insertion"})
        corrected.append(dict(e, start=left, end=right))
        last = b
    for pos in reversed(insertions):
        text = text[:pos] + text[pos + 5:]
    if any(text[e["start"]:e["end"]] != e["text"] for e in entities):
        raise ValueError("Insertion reversal does not reproduce labels")
    return corrected, issues


def read_public(report):
    labels = list(rows(PUBLIC / "labels/text_labels.jsonl"))
    source = list(rows(PUBLIC / "input/text_input.jsonl"))
    texts = {r["id"]: r["text"] for r in source}
    if len(texts) != len(source) or len(labels) != len(source) or set(texts) != {r["id"] for r in labels}:
        raise ValueError("Non-bijective public input / label IDs")
    issues, out = [], []
    for r in labels:
        text = texts[r["id"]]
        corrected, changed = public_offsets(text, r["entities"])
        issues.extend({"id": r["id"], **e} for e in changed)
        out.append({"id": r["id"], "text": text, "entities": corrected})
    report["public_offsets"] = {
        "mismatches": len(issues), "documents": len({e["id"] for e in issues}),
        "original_matches": sum(len(r["entities"]) for r in out) - len(issues),
        "causes": Counter(e["cause"] for e in issues),
        "delta_start_end": Counter("%d,%d" % tuple(e["delta"]) for e in issues),
        "by_class": Counter(e["type"] for e in issues), "issues": issues,
    }
    return out


def audit_rows(data, official, allowed):
    """Uniform structural checks; fixed-format warnings are not hard failures."""
    ids, families, contents = set(), set(), {}
    distinct = defaultdict(set)
    issues, warnings, counts, flags = Counter(), Counter(), Counter(), Counter()
    entities_per_row, causes = Counter(), Counter()
    n = extension_only = country_docs = missing = 0
    examples = defaultdict(list)

    def issue(code):
        issues[code] += 1
        if len(examples[code]) < 5:
            examples[code].append(n)

    for n, row in enumerate(data, 1):
        key, t, entities = row["id"], row["text"], row["entities"]
        if key in ids:
            issue("duplicate_id")
        ids.add(key)
        if "family_id" in row:
            families.add(row["family_id"])
        if not isinstance(t, str) or not 1 <= len(t) <= 25000:
            issue("document_length")
        # No document hashes are published; compare exact original strings.
        signature = tuple(sorted((e["start"], e["end"], e["type"]) for e in entities))
        if t in contents and contents[t] != signature:
            issue("conflicting_exact_copy")
        contents[t] = signature
        official_n = sum(e["type"] in official for e in entities)
        entities_per_row[official_n] += 1
        extension_only += bool(entities) and not official_n
        last = 0
        for e in sorted(entities, key=lambda x: x["start"]):
            a, b, c = e["start"], e["end"], e["type"]
            counts[c] += 1
            if c not in allowed:
                issue("undefined_type")
            elif "category" in e and e["category"] != allowed[c]:
                issue("category_disagreement")
            if type(a) is not int or type(b) is not int or not 0 <= a < b <= len(t):
                issue("bounds")
                continue
            if a < last:
                issue("overlap")
            last = max(last, b)
            s = t[a:b]
            if c in official:
                distinct[c].add(s)
            if s != s.strip():
                issue("whitespace_edges")
            digits = sum(map(str.isdigit, s))
            if c in FIXED_DIGITS and digits not in FIXED_DIGITS[c]:
                warnings[f"{c}/{digits}"] += 1
            if c == "VIN" and re.search("[IOQ]", s, re.I):
                flags["VIN_has_IOQ"] += 1
            if c == "IBAN" and s[2:4] == "00":
                flags["IBAN_check_00"] += 1
            if c in official and re.match("000", s):
                flags["prefix_000"] += 1
        if any(c in t for c in ("РФ", "Росс", "Германии", "Новой", "RU", "RF", "US", "UK", "Russia", "NZ")):
            uncovered = [m for m in COUNTRIES.finditer(t)
                         if not any(a < m.end() and m.start() < b for a, b, _ in signature)]
            if uncovered:
                country_docs += 1
                missing += len(uncovered)
                causes["with_official" if official_n else "without_official"] += 1
                if len(examples["country_candidate_rows"]) < 20:
                    examples["country_candidate_rows"].append(n)
    support = {k: counts[k] for k in official}
    return {"rows": n, "unique_texts": len(contents), "families_if_provided": len(families),
            "entities": sum(counts.values()), "official_entities": sum(support.values()),
            "official_types": sum(v > 0 for v in support.values()),
            "unique_values_per_official_type": {k: len(distinct[k]) for k in official},
            "by_official_type": support, "rows_by_official_entity_count": entities_per_row,
            "extension_only_rows": extension_only, "structural_issues": issues,
            "unusual_digit_count": warnings, "artificial_value_flags": flags,
            "uncovered_country_candidates": {"rows": country_docs, "mentions": missing,
                                             "rows_by_other_labels": causes},
            "sample_row_numbers_1based": examples}


def overlaps(boxes):
    """Integer rectangles are half-open. Report intersections, not verdicts."""
    pairs = []
    for (i, a), (j, b) in combinations(enumerate(boxes), 2):
        width = min(a[2], b[2]) - max(a[0], b[0])
        height = min(a[3], b[3]) - max(a[1], b[1])
        if width > 0 and height > 0:
            pairs.append({"indices": [i, j], "intersection_px": width * height})
    return pairs


def public_pdf(official):
    docs = []
    paths = [PUBLIC / "input/text_input.jsonl", PUBLIC / "labels/text_labels.jsonl",
             PUBLIC / "labels/imgs_labels.jsonl"]
    counts = Counter()
    for i, row in enumerate(rows(paths[2]), 1):
        path = PUBLIC / "input/imgs" / (row["id"] + ".pdf")
        paths.append(path)
        # One page per PDF here. Never save renders or publish PDF IDs.
        raster = subprocess.check_output(["pdftoppm", "-singlefile", "-r", "150", "-gray", str(path)])
        with Image.open(io.BytesIO(raster)) as page:
            w, h = row["width"], row["height"]
            invalid, empty, bad_class = [], [], []
            boxes = [e["bbox"] for e in row["entities"]]
            for j, (e, box) in enumerate(zip(row["entities"], boxes)):
                x, y, u, v = box
                counts[e["type"]] += 1
                if row["page"] != 0 or not (0 <= x < u <= min(page.width, w) and
                                            0 <= y < v <= min(page.height, h)):
                    invalid.append(j)
                elif page.crop(box).getextrema()[0] > 170:
                    empty.append(j)
                if e["type"] not in official or e["category"] != official[e["type"]]:
                    bad_class.append(j)
            docs.append({"label_row": i, "sha256": digest(path), "boxes": len(boxes),
                         "declared": [w, h], "poppler_at_150": list(page.size),
                         "overlap_pairs": overlaps(boxes), "out_of_bounds": invalid,
                         "no_dark_pixels": empty, "unknown_type_or_category": bad_class})
    with zipfile.ZipFile(ROOT / "example_dataset.zip") as archive:
        members = {n for n in archive.namelist() if not n.endswith("/")}
        names = {path.relative_to(PUBLIC.parent).as_posix(): path for path in paths}
        if set(names) != members or not all(path.read_bytes() == archive.read(n)
                                            for n, path in names.items()):
            raise ValueError("Public copies differ from example_dataset.zip")
    return {"pdfs": docs, "by_type": counts, "exact_archive_members": len(paths)}


def envelope(boxes):
    return [fn(b[i] for b in boxes) for i, fn in enumerate([min, min, max, max])]


def geometry(text, spans, font):
    """Trace E7 word wrapping by source lines, independent of box y-coordinates.

    The legacy dataset uses columns of width round(advance), breaks before
    overflowing words, and positions each character separately. Compare the
    old envelope to per-line boxes. Do not feed this geometry to a model.
    """
    dx, dy = round(font.getlength("0")), sum(font.getmetrics()) + 8
    width = line = col = 0
    glyphs = {}

    @lru_cache(None)
    def mask(c):
        bitmap, (x, y) = font.getmask2(c, mode="L")
        l, t, r, b = bitmap.getbbox()
        return l + x, t + y, r + x, b + y

    if "\r" in text or "\t" in text:
        raise ValueError("Unexpected E7 control character")
    for item in re.finditer(r"\n|[^\S\n]+|\S+", text):
        s = item.group()
        if s == "\n" or (not s.isspace() and col and col + len(s) > 76):
            line += 1
            col = 0
        if s == "\n":
            continue
        for offset, char in enumerate(s, item.start()):
            if col == 76:
                line += 1
                col = 0
            if not char.isspace():
                l, t, r, b = mask(char)
                x, y = 24 + col * dx, 24 + line * dy
                glyphs[offset] = line, [x + l, y + t, x + r, y + b]
            col += 1
            width = max(width, col)
    legacy, split, wrapped = [], [], []
    for a, b, label in spans:
        fragments = defaultdict(list)
        for pos in range(a, b):
            if pos in glyphs:
                number, box = glyphs[pos]
                fragments[number].append(box)
        pieces = [envelope(group) for group in fragments.values()]
        if len(pieces) > 1:
            wrapped.append(label)
        legacy.append([label, envelope(pieces)])
        split.extend([label, piece] for piece in pieces)
    return legacy, {"boxes": split, "size": [48 + width * dx, 48 + (line + 1) * dy]}, wrapped


def e7_rows():
    # Keep only the gold fields and PNG digest. Predictions in the same file
    # are beyond this delimiter and are never parsed.
    with E7.open(encoding="utf-8") as file:
        for line in file:
            prefix, sep, _ = line.partition(',"predictions":')
            if not sep:
                raise ValueError("E7 cache format changed")
            row = json.loads(prefix + "}")
            yield {k: row[k] for k in ("id", "gold", "gold_text", "gold_boxes",
                                       "quality", "layout", "png_sha256")}


def check_e7(official, replay=None):
    font = ImageFont.truetype("DejaVuSansMono.ttf", 32)
    groups = defaultdict(list)
    wrapped, geometry_issues, totals = Counter(), Counter(), Counter()
    expected = None
    if replay:
        expected = json.loads((replay / "gold.json").read_text(encoding="utf8"))["image"]
        expected = {key: value for key, value in expected.items() if key.startswith("seen-")}
    for i, page in enumerate(e7_rows()):
        groups[page["id"]].append(page)
        old, new, multiline = geometry(page["gold_text"], page["gold"], font)
        if old != page["gold_boxes"]:
            geometry_issues["legacy_boxes_not_reproduced"] += 1
        for kind, boxes in (("legacy", old), ("per_line", new["boxes"])):
            totals[kind + "_boxes"] += len(boxes)
            totals[kind + "_overlap_pairs"] += len(overlaps([box for _, box in boxes]))
        totals["pages"] += 1
        totals["pages_with_wrap"] += bool(multiline)
        if page["quality"] == "clean":
            wrapped.update(multiline)
        if expected is not None:
            key = f"seen-{i:04d}"
            if expected.pop(key, None) != new:
                geometry_issues["e2e_size_or_boxes"] += 1
            if digest(replay / "input/images" / (key + ".png")) != page["png_sha256"]:
                geometry_issues["e2e_png_digest"] += 1
    if expected:
        geometry_issues["e2e_surplus_pages"] += len(expected)
    unique = []
    for key, pages in groups.items():
        first = pages[0]
        if sorted(p["quality"] for p in pages) != ["clean", "degraded"]:
            geometry_issues["quality_pair"] += 1
        if any(p[k] != first[k] for p in pages for k in ("gold", "gold_text", "gold_boxes")):
            geometry_issues["unequal_pair"] += 1
        unique.append({"id": key, "text": first["gold_text"],
                       "family_id": re.sub(r"-(?:[01]-)?\d+$", "", key),
                       "entities": [{"type": c, "start": a, "end": b} for a, b, c in first["gold"]]})
    return {"base_texts": audit_rows(unique, official, official),
            "wrapped_spans_clean": wrapped, "both_qualities": totals, "issues": geometry_issues,
            "font_sha256": digest(Path(font.path)), "compared_replay": bool(replay)}


def review(replay=None):
    official, all_types = schema()
    inputs = {"guide": GUIDE, "rules": RULES, "schema": SCHEMA, "public_archive": ROOT / "example_dataset.zip",
              "public_text": PUBLIC / "input/text_input.jsonl", "public_gold": PUBLIC / "labels/text_labels.jsonl",
              "public_image_gold": PUBLIC / "labels/imgs_labels.jsonl", "mixed": MIXED, "e7_cache": E7}
    report = {}
    public = read_public(report)
    report["public_aligned"] = audit_rows(public, official, official)
    report["public_images"] = public_pdf(official)
    report["mixed"] = audit_rows(rows(MIXED), official, all_types)
    report["e7"] = check_e7(official, replay)
    if replay:
        inputs["replay_gold"] = replay / "gold.json"
    for split in ("cal", "dev", "blind", "train"):
        key = "c200_" + split
        inputs[key] = C200 / (split + ".jsonl")
        report[key] = audit_rows(rows(inputs[key]), official, all_types if split == "train" else official)
    report["input_sha256"] = {name: digest(path) for name, path in inputs.items()}
    report["script_sha256"] = digest(Path(__file__))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--replay", type=Path, help="E2E directory containing gold.json and input/images")
    args = parser.parse_args()
    result = review(args.replay)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(result, out, ensure_ascii=False, sort_keys=True, indent=2)
        out.write("\n")
