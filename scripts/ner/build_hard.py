"""Compile reviewed contrast pairs without modifying existing splits."""

import hashlib
import importlib
import json
import re
from collections import Counter
from pathlib import Path

from synthetic56 import norm

BASE = Path(__file__).resolve().parents[2] / "experiments/ner"
OUT = BASE / "hard-c4"
MODULES = [
    "dates",
    "address",
    "names",
    "tech",
    "ocr",
    "jobs",
    "special",
    "payment",
    "threads",
    "docs",
]
MARK = re.compile(r"\[\[([^|\[\]]+)\|([^\[\]]+)\]\]")
ALTERNATIVES = {
    "passport_number_client_id": "ID_КЛИЕНТА",
    "driver_number_client_id": "ID_КЛИЕНТА",
    "login_client_id": "ID_КЛИЕНТА",
    "person_inn_client_id": "ID_КЛИЕНТА",
    "esp_client_id": "ID_КЛИЕНТА",
    "passport_number_foreign": "ИНОСТРАННЫЙ_ПАСПОРТ",
    "token_international_passport": "ЗАГРАНПАСПОРТ",
    "pts_sts": "СТС",
    "card_pan_oms": "ПОЛИС_ОМС",
}


def parse(marked, schema):
    text = ""
    end = 0
    entities = []
    for m in MARK.finditer(marked):
        text += marked[end : m.start()]
        label, value = m.groups()
        if label not in schema or value != value.strip() or not value:
            raise ValueError((label, value))
        entities.append(
            {"type": label, "start": len(text), "end": len(text) + len(value)}
        )
        text += value
        end = m.end()
    text += marked[end:]
    if "[[" in text or "]]" in text or not text.strip():
        raise ValueError("Invalid annotation delimiters")
    return text, entities


def correct(domain, family, positive, contrast):
    value = MARK.search(positive)[2]
    alt = ALTERNATIVES.get(family) if domain == "docs" else None
    if domain == "threads" and family.startswith("client_code_or_"):
        alt = "ID_КЛИЕНТА"
    if alt:
        if contrast.count(value) != 1 or MARK.search(contrast):
            raise ValueError(family)
        contrast = contrast.replace(value, f"[[{alt}|{value}]]")
    if domain == "ocr" and family.startswith("age_"):
        contrast = re.sub(
            re.escape(value) + r"(?: лет| years)?",
            lambda m: f"[[ВОЗРАСТ|{m[0]}]]",
            contrast,
            count=1,
        )
    return contrast


def build():
    schema = json.loads((BASE / "dual-v3/schema.json").read_text())
    seen = set()
    for folder in ("dual-v2", "dual-v3"):
        for path in (BASE / folder / "input").glob("*.jsonl"):
            for line in path.read_text().splitlines():
                seen.add(norm(json.loads(line)[1]))
    for name in ("mixed", "data/train", "data/dev", "data/holdout"):
        for line in (BASE / "cycle" / f"{name}.jsonl").read_text().splitlines():
            seen.add(norm(json.loads(line)["text"]))
    counts = Counter()
    labels = Counter()
    corrected = Counter()
    rows = []
    for domain in MODULES:
        pairs = list(importlib.import_module("hc_" + domain).pairs())
        if len(pairs) != 500:
            raise ValueError(domain)
        for i, (family, pos, raw) in enumerate(pairs):
            neg = correct(domain, family, pos, raw)
            if neg != raw:
                corrected[domain] += 1
            pair = f"{domain}:{i:03d}"
            group = f"{domain}/{family}"
            counts[group] += 1
            for side, marked in enumerate((pos, neg)):
                text, entities = parse(marked, schema)
                key = norm(text)
                if key in seen:
                    raise ValueError(f"Duplicate {pair}:{side}")
                seen.add(key)
                labels.update(e["type"] for e in entities)
                rows.append(
                    {
                        "id": f"{pair}:{side}",
                        "pair_id": pair,
                        "family_id": group,
                        "text": text,
                        "entities": entities,
                    }
                )
            first, second = rows[-2:]

            def switched(e, first=first, second=second):
                v = first["text"][e["start"] : e["end"]]
                return first["text"].count(v) == second["text"].count(
                    v
                ) == 1 and not any(
                    second["text"][s["start"] : s["end"]] == v
                    and e["type"] == s["type"]
                    for s in second["entities"]
                )

            if not any(map(switched, first["entities"])):
                raise ValueError(f"No change of role: {pair}")
    if len(counts) != 200 or set(counts.values()) != {25}:
        raise ValueError("Family distribution")
    data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode()
    manifest = {
        "documents": len(rows),
        "pairs": len(rows) // 2,
        "families": len(counts),
        "empty": sum(not r["entities"] for r in rows),
        "corrected": corrected,
        "labels": labels,
        "spans": sum(labels.values()),
        "types": len(labels),
        "sha256": hashlib.sha256(data).hexdigest(),
        "status": "synthetic candidate; not added to training",
    }
    OUT.mkdir(exist_ok=True)
    (OUT / "pairs.jsonl").write_bytes(data)
    (OUT / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2)
    )
    print({k: v for k, v in manifest.items() if k != "labels"})


if __name__ == "__main__":
    build()
