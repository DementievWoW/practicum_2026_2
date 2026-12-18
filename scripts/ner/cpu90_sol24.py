"""Produce or verify the Sol24 corpus. No detector, network or GPU required."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re

from cpu90_external_overlap import norm
from cpu90_unseen import TYPES, GUIDE
from sol24 import letters, records, dialogues, protocols, narratives
from sol24.values import slots

GROUPS = {"train": (letters, records, dialogues), "dev": (protocols,), "test": (narratives,)}
TOPICS = dict(
    staff="last first middle job", origin="dob town country", reply="mail call link",
    login="user pass", session="ip mac session key", mailing="postal city road house",
    fieldwork="area point", bank="bank route clearing swift", refund="savings current foreign purse",
    card="card secret pin until", vehicle="vehicle plate pts motor", driver="dcode did",
    passport="pcode pid issued dept", vendor="firm branch corp reg", payroll="tax pension wage")
MARKER = re.compile(r"\{([a-z0-9]+)\}")


def uid(data):
    return sha256(data.encode()).hexdigest()[:20]


def template_key(template):
    return " ".join(re.findall(r"\w+", norm(template)))


def render(template, fields):
    pos, text, entities = 0, "", []
    for m in MARKER.finditer(template):
        text += template[pos:m.start()]
        name = m[1]
        value = fields[name]
        if name in TYPES:
            entities.append(dict(type=TYPES[name], start=len(text), end=len(text)+len(value)))
        text += value
        pos = m.end()
        if value.endswith(".") and template[pos:pos+1] == ".":
            pos += 1
    text += template[pos:]
    if "{" in text or "}" in text:
        raise ValueError("Unresolved field")
    return text, entities


def example(split, language, template, key, blocked, seen):
    names = [name for name in MARKER.findall(template) if name in TYPES]
    for nonce in range(500):
        fields = slots(split, language, (key, nonce))
        typed = {(name, norm(fields[name])) for name in names}
        if typed & blocked:
            continue
        text, entities = render(template, fields)
        if norm(text) in seen:
            continue
        seen.add(norm(text))
        return text, entities, typed
    raise ValueError(f"No distinct sample for {key}")


def generate(split, blocked, seen, templates):
    docs, typed = [], set()
    for module in GROUPS[split]:
        genre = module.__name__.split(".")[-1]
        counts = Counter()
        for topic, family, lang, template in module.generate():
            if lang != ("ru" if int(family) <= 6 else "en"):
                raise ValueError("Unexpected language")
            key = template_key(template)
            if key in templates:
                raise ValueError("Duplicate template")
            templates.add(key)
            kind = f"{genre}/{topic}/{family}"
            markers = MARKER.findall(template)
            labels = [x for x in markers if x in TYPES]
            if not markers or (labels and sorted(labels) != sorted(TOPICS[topic].split())):
                raise ValueError(f"Incorrect fields in {kind}")
            counts[topic, family, bool(labels)] += 1
            for n in range(2):
                doc = uid(f"{key}#{n}")
                text, entities, values = example(split, lang, template, doc, blocked, seen)
                typed.update(values)
                docs.append(dict(id=doc, family=kind, template_id=uid(key), language=lang,
                                 text=text, entities=entities))
        expected = Counter({(t, str(f), pos): (14 if pos else 6) for t in TOPICS
                            for f in range(1, 9) for pos in (True, False)})
        if counts != expected:
            raise ValueError(f"Wrong template distribution in {genre}")
    blocked.update(typed)
    return sorted(docs, key=lambda x: x["id"])


def publish(path, data, verify):
    if verify:
        if path.read_bytes() != data:
            raise ValueError(f"Mismatch in {path}")
    else:
        with path.open("xb") as stream:
            stream.write(data)


def main(out, verify):
    if set(TYPES.values()) != set(re.findall(r"\(\x60([^\x60]+)\x60\) \|", GUIDE.read_text(encoding="utf-8"))):
        raise ValueError("Schema mismatch")
    if not verify:
        out.mkdir(exist_ok=True, parents=True)
    templates, seen, blocked, ids, report = set(), set(), set(), set(), {}
    for split, modules in GROUPS.items():
        docs = generate(split, blocked, seen, templates)
        ids.update(r["id"] for r in docs)
        classes = Counter(e["type"] for r in docs for e in r["entities"])
        if classes != Counter({k: 224*len(modules) for k in TYPES.values()}):
            raise ValueError("Unbalanced classes")
        data = "".join(json.dumps(r, ensure_ascii=False, separators=(",", ":"))+"\n" for r in docs).encode()
        publish(out/(split+".jsonl"), data, verify)
        report[split] = dict(documents=len(docs), negatives=sum(not r["entities"] for r in docs),
                             families=len({r["family"] for r in docs}),
                             templates=len({r["template_id"] for r in docs}),
                             languages=Counter(r["language"] for r in docs),
                             classes=classes, sha256=sha256(data).hexdigest())
        print(split, len(docs), len(classes), sum(classes.values()), flush=True)
    if len(templates) != 12000 or len(seen) != 24000 or len(ids) != 24000:
        raise ValueError("Incomplete corpus")
    publish(out/"manifest.json", (json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2)+"\n").encode(), verify)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    main(args.out, args.verify)
