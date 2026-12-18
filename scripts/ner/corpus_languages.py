"""Matched language probes with an untouched C1 base and reserved probe values."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

from corpus import LABELS

FIELDS = (0, 1, 3, 6)
# These deliberately narrow manual examples exercise four types and original offsets.
VALUES = {
    "ru": (
        ("Серов", "Быкова", "Лыков", "Котова"),
        ("Яна", "Семён", "Тамара", "Даниил"),
        ("12 ноября 1983", "3 июня 1976", "8 мая 2002", "17 апреля 1999"),
        ("Маячная", "Вокзальная", "Ольховая", "Красная"),
    ),
    "en": (
        ("Hale", "Glen", "Wells", "Holt"),
        ("Aria", "Hugo", "Lena", "Finn"),
        ("8 February 1979", "29 March 1993", "4 March 1987", "21 July 2004"),
        ("Cloud Lane", "Marsh Road", "Holly Street", "River Avenue"),
    ),
    "zh": (
        ("林", "何", "方", "周"),
        ("晓梅", "嘉明", "雨桐", "子轩"),
        ("1989年6月3日", "1992年11月8日", "1998年4月7日", "2002年9月12日"),
        ("青松路", "星湖街", "竹影大道", "白云巷"),
    ),
    "hi": (
        ("शर्मा", "वर्मा", "जोशी", "मेहरा"),
        ("आरव", "काव्या", "मीरा", "दीपक"),
        ("15 मार्च 1994", "8 जून 1988", "12 जुलाई 2001", "30 मई 1996"),
        ("नेहरू मार्ग", "गुलमोहर गली", "कमल पथ", "चंदन मार्ग"),
    ),
}
KEYS = {
    "ru": ("фамилия", "имя", "дата рождения", "улица"),
    "en": ("surname", "given name", "date of birth", "street"),
    "zh": ("姓氏", "名字", "出生日期", "街道"),
    "hi": ("उपनाम", "नाम", "जन्मतिथि", "सड़क"),
}
FORMATS = {
    "ru": ("По записи {id}: {key} — {value}. ", "Лист {id}; {value} стоит в графе «{key}». "),
    "en": ("Record {id}: {key} — {value}. ", "Sheet {id}; {value} appears under {key}. "),
    "zh": ("登记记录{id}：{key}为{value}。", "第{id}页，「{key}」一栏填了{value}。"),
    "hi": ("रिकॉर्ड {id}: {key} — {value}। ", "पृष्ठ {id} पर {key} के लिए {value} दर्ज है। "),
}


def rows(languages, count, holdout=False):
    for index in range(count):
        lang = languages[index % len(languages)]
        example = index // len(languages)
        doc_id = f'lang-{"check" if holdout else "train"}-{lang}-{example:06d}'
        text, entities = "", []
        for offset in range(1 + example % len(FIELDS)):
            field = (example // len(FIELDS) + offset) % len(FIELDS)
            choice = (example // 7 + offset) % 2 + 2 * holdout
            value = VALUES[lang][field][choice]
            before, after = FORMATS[lang][holdout].format(
                id=doc_id, key=KEYS[lang][field], value="\0"
            ).split("\0")
            start = len(text) + len(before)
            text += before + value + after
            entities.append({"type": LABELS[FIELDS[field]], "start": start, "end": start + len(value), "value": value})
        assert all(text[s["start"]:s["end"]] == s["value"] for s in entities)
        yield {"id": doc_id, "text": text, "entities": entities, "language": lang,
               "family_id": f"lang-{lang}-{int(holdout)}", "source": "synthetic"}


def append(path, additions):
    with path.open("a", encoding="utf-8") as stream:
        for row in additions:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--extra", type=int, default=2000)
    args = parser.parse_args()
    if args.extra < 2 or args.extra % 2:
        parser.error("--extra must be positive and even")
    args.out.mkdir(parents=True, exist_ok=False)
    append(args.out / "language-check.jsonl", rows(("zh", "hi"), 200, holdout=True))
    manifest = {}
    for name, languages in (("control", ("ru", "en")), ("multilingual", ("zh", "hi"))):
        out = args.out / name
        out.mkdir()
        for split in ("train", "dev", "test"):
            shutil.copyfile(args.base / f"{split}.jsonl", out / f"{split}.jsonl")
        append(out / "train.jsonl", rows(languages, args.extra))
        manifest[name] = {"extra": args.extra, "languages": languages, "classes": [LABELS[i] for i in FIELDS],
                          "sha256": {s: hashlib.sha256((out/f"{s}.jsonl").read_bytes()).hexdigest()
                                     for s in ("train", "dev", "test")}}
    (args.out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
