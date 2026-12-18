"""Run the rule registry over external datasets and collect the errors.

    python eval_external.py <dataset> --data DATA_DIR --out OUT_DIR [--workers N] [--limit N]

Each dataset is converted to documents with gold spans. A gold label is either
one contest class or a group of classes, because most datasets annotate a whole
name, address or passport number where the contest wants the parts. Scoring is
therefore approximate and is reported per gold label and per predicted class.

Per gold label: how many spans exist and how many the rules cover.
Per predicted class: how many predictions fall inside gold, fall on a gold span
of another class, fall on a label the contest has no class for, or are false.
"""
import argparse
import collections
import json
import multiprocessing
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from pii_rules import predict  # noqa: E402

NAMES = ("ФАМИЛИЯ", "ИМЯ", "ОТЧЕСТВО")
ADDRESS = ("ИНДЕКС", "СТРАНА", "МЕСТОПОЛОЖЕНИЕ", "ГОРОД", "УЛИЦА", "ДОМ_КВАРТИРА")
PASSPORT = ("ПАСПОРТ_СЕРИЯ", "ПАСПОРТ_НОМЕР")
INN = ("ИНН_ЮЛ", "ИНН_ФЛ")
LICENCE = ("ВУ_СЕРИЯ", "ВУ_НОМЕР")
ACCOUNT = ("СЧЕТ", "РАСЧЕТНЫЙ_СЧЕТ", "КОРР_СЧЕТ")

MAPPINGS = {
    "rmr": {
        "FIRST_NAME": ("ИМЯ",), "LAST_NAME": ("ФАМИЛИЯ",), "MIDDLE_NAME": ("ОТЧЕСТВО",),
        "COUNTRY": ("СТРАНА",), "REGION": ("МЕСТОПОЛОЖЕНИЕ",), "DISTRICT": ("МЕСТОПОЛОЖЕНИЕ",),
        "CITY": ("ГОРОД",), "STREET": ("УЛИЦА",), "HOUSE": ("ДОМ_КВАРТИРА",),
        "EMAIL": ("EMAIL",), "PHONE": ("ТЕЛЕФОН",), "URL": ("URL",), "IP_ADDRESS": ("IP",),
        "PASSPORT": PASSPORT, "INN": INN, "SNILS": ("СНИЛС",), "CREDIT_CARD": ("КАРТА_PAN",),
        "DRIVER_LICENSE": LICENCE,
    },
    "scanpatch": {
        "name": NAMES, "first_name": ("ИМЯ",), "middle_name": ("ОТЧЕСТВО",), "last_name": ("ФАМИЛИЯ",),
        "name_initials": NAMES, "address": ADDRESS, "address_country": ("СТРАНА",),
        "address_region": ("МЕСТОПОЛОЖЕНИЕ",), "address_city": ("ГОРОД",), "address_district": ("МЕСТОПОЛОЖЕНИЕ",),
        "address_street": ("УЛИЦА",), "address_house": ("ДОМ_КВАРТИРА",), "address_building": ("ДОМ_КВАРТИРА",),
        "address_apartment": ("ДОМ_КВАРТИРА",), "address_postal_code": ("ИНДЕКС",),
        "address_geolocation": ("ГЕОЛОКАЦИЯ",), "mobile_phone": ("ТЕЛЕФОН",), "email": ("EMAIL",),
        "nickname": ("ЛОГИН",), "ip": ("IP",), "tin": INN, "snils": ("СНИЛС",),
        "vehicle_number": ("ГОСНОМЕР",), "organization": ("ОРГАНИЗАЦИЯ",), "date": ("ДАТА_РОЖДЕНИЯ",),
    },
    "alrosa": {"NAME": NAMES, "ADDRESS": ADDRESS},
    "holdout7": {
        "PERSON": NAMES, "ADDRESS": ADDRESS, "ORG": ("ОРГАНИЗАЦИЯ",), "PHONE": ("ТЕЛЕФОН",), "EMAIL": ("EMAIL",),
        "DATE_OF_BIRTH": ("ДАТА_РОЖДЕНИЯ",), "PASSPORT_RU": PASSPORT, "SNILS": ("СНИЛС",), "INN": INN,
        "BANK_ACCOUNT_RU": ACCOUNT, "CARD": ("КАРТА_PAN",), "IBAN": ("IBAN",),
    },
    "hivetrace": {
        "NAME": NAMES, "PHONE_NUMBER": ("ТЕЛЕФОН",), "EMAIL": ("EMAIL",), "ADDRESS": ADDRESS,
        "BANK_CARD_NUMBER": ("КАРТА_PAN",), "CVC": ("КАРТА_CVV",), "INN": INN, "OGRN": ("ОГРН",),
        "OGRNIP": ("ОГРН",), "SNILS": ("СНИЛС",), "PASSPORT_NUMBER": PASSPORT, "TOKEN": ("ТОКЕН",),
    },
    "gretel": {
        "name": NAMES, "first_name": ("ИМЯ",), "last_name": ("ФАМИЛИЯ",), "date_of_birth": ("ДАТА_РОЖДЕНИЯ",),
        "company": ("ОРГАНИЗАЦИЯ",), "street_address": ADDRESS, "email": ("EMAIL",), "phone_number": ("ТЕЛЕФОН",),
        "swift_bic_code": ("SWIFT",), "iban": ("IBAN",), "bban": ACCOUNT, "ipv4": ("IP",), "ipv6": ("IP",),
        "passport_number": PASSPORT, "credit_card_security_code": ("КАРТА_CVV",), "account_pin": ("КАРТА_PIN",),
        "driver_license_number": LICENCE, "credit_card_number": ("КАРТА_PAN",), "api_key": ("ТОКЕН",),
        "user_name": ("ЛОГИН",), "local_latlng": ("ГЕОЛОКАЦИЯ",), "password": ("ПАРОЛЬ",),
    },
    "privy": {
        "PER": NAMES, "ORG": ("ОРГАНИЗАЦИЯ",), "MAC_ADDRESS": ("MAC",), "PASSWORD": ("ПАРОЛЬ",),
        "CREDIT_CARD": ("КАРТА_PAN",),
    },
    # The large Privy splits use the fine label set of the dataset card, where URL, IBAN, IP,
    # email, phone and SWIFT have their own labels instead of the coarse PER/ORG/LOC of the small splits.
    "privy_full": {
        "PERSON": NAMES, "ORGANIZATION": ("ОРГАНИЗАЦИЯ",), "TITLE": ("ДОЛЖНОСТЬ",),
        "MAC_ADDRESS": ("MAC",), "PASSWORD": ("ПАРОЛЬ",), "CREDIT_CARD": ("КАРТА_PAN",),
        "URL": ("URL",), "IBAN_CODE": ("IBAN",), "IP_ADDRESS": ("IP",), "EMAIL_ADDRESS": ("EMAIL",),
        "PHONE_NUMBER": ("ТЕЛЕФОН",), "SWIFT_CODE": ("SWIFT",), "COORDINATE": ("ГЕОЛОКАЦИЯ",),
    },
    "kaznerd": {
        "PERSON": NAMES, "GPE": ("СТРАНА", "ГОРОД", "МЕСТОПОЛОЖЕНИЕ"), "LOCATION": ("СТРАНА", "ГОРОД", "МЕСТОПОЛОЖЕНИЕ"),
        "ORGANISATION": ("ОРГАНИЗАЦИЯ",), "POSITION": ("ДОЛЖНОСТЬ",),
    },
    "kyrgyzner": {
        "PERSON": NAMES, "LOCATION": ("СТРАНА", "ГОРОД", "МЕСТОПОЛОЖЕНИЕ"), "INSTITUTION": ("ОРГАНИЗАЦИЯ",),
        "ORGANISATION": ("ОРГАНИЗАЦИЯ",), "TITLE": ("ДОЛЖНОСТЬ",), "WEBSITE": ("URL",),
    },
    "tiny": {"IP": ("IP",), "URL": ("URL",)},
    "fixtures": {},
}
NEGATIVE = "__neg__"


def read_classes(path):
    result = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        cells = line.split("|")
        if len(cells) >= 6 and "(`" in cells[1]:
            result[cells[1].split("(`", 1)[1].split("`", 1)[0]] = cells[4].strip()
    if not result:
        raise ValueError(f"Missing class definitions in {path}")
    return result


# ---------------------------------------------------------------- adapters
def bio_spans(text, tokens, tags):
    """Character spans of BIO entities; None when the tokens do not line up with the text."""
    position, spans, start, kind = 0, [], None, None
    for token, tag in zip(tokens, tags):
        index = text.find(token, position)
        if index < 0 or index - position > 40:
            return None
        if tag.startswith("B-"):
            if start is not None:
                spans.append((start, index, kind))
            start, kind = index, tag[2:]
        elif tag.startswith("I-"):
            if start is None or tag[2:] != kind:
                if start is not None:
                    spans.append((start, index, kind))
                start = None
        elif start is not None:
            spans.append((start, index, kind))
            start = None
        position = index + len(token)
    if start is not None:
        spans.append((start, position, kind))
    return spans


def load_rmr(path, limit):
    import csv
    skipped = 0
    with open(path, encoding="utf-8", newline="") as source:
        for number, row in enumerate(csv.DictReader(source)):
            if limit and number >= limit:
                break
            text = row["text"]
            spans = bio_spans(text, json.loads(row["tokens"]), json.loads(row["ner_tags"]))
            if spans is None:
                skipped += 1
                continue
            yield f"{Path(path).stem}-{number}", text, spans
    yield None, None, skipped


def load_scanpatch(path, limit):
    rows = read_parquet(path)
    for number, row in enumerate(rows):
        if limit and number >= limit:
            break
        spans = list(zip(row["entity_starts"], row["entity_ends"], row["entity_labels"]))
        yield f"{Path(path).stem}-{number}", row["text"], spans
    yield None, None, 0


def load_alrosa(path, limit):
    for number, line in enumerate(open(path, encoding="utf-8")):
        if limit and number >= limit:
            break
        row = json.loads(line)
        text, spans = row["text"], []
        for entity in row["entities"]:
            value, position = entity["text"], 0
            while True:
                index = text.find(value, position)
                if index < 0:
                    break
                spans.append((index, index + len(value), entity["type"]))
                position = index + len(value)
        yield row["id"], text, spans
    yield None, None, 0


def load_holdout7(path, limit):
    for number, line in enumerate(open(path, encoding="utf-8")):
        if limit and number >= limit:
            break
        row = json.loads(line)
        spans = [(entity["start"], entity["end"], entity["type"]) for entity in row["entities"]]
        yield row["id"], text_of(row), spans
    yield None, None, 0


def text_of(row):
    return row["text"]


def load_hivetrace(path, limit):
    rows = read_parquet(path)
    for number, row in enumerate(rows):
        if limit and number >= limit:
            break
        spans = [(entity["start"], entity["end"], entity["type"]) for entity in row["entities"]]
        yield f"{Path(path).stem}-{number}", row["text"], spans
    yield None, None, 0


def read_parquet(path):
    import pyarrow.parquet as pq
    return pq.ParquetFile(path).read().to_pylist()


def load_gretel(path, limit):
    for number, row in enumerate(read_parquet(path)):
        if limit and number >= limit:
            break
        spans = row["pii_spans"]
        if isinstance(spans, str):
            spans = json.loads(spans)
        yield f"{Path(path).stem}-{number}", row["generated_text"], [(item["start"], item["end"], item["label"]) for item in spans or []]
    yield None, None, 0


def load_privy(path, limit):
    rows = json.load(open(path, encoding="utf-8"))
    for number, row in enumerate(rows):
        if limit and number >= limit:
            break
        spans = [(item["start_position"], item["end_position"], NEGATIVE if item["entity_type"] == "O" else item["entity_type"])
                 for item in row["spans"]]
        yield f"{Path(path).stem}-{number}", row["full_text"], spans
    yield None, None, 0


def load_conll(path, limit, columns):
    """Sentences of token-per-line files with the tag in the last column, joined by a space."""
    tokens, tags, number, skipped = [], [], 0, 0

    def flush():
        text = " ".join(tokens)
        spans = bio_spans(text, tokens, tags)
        return text, spans

    for line in open(path, encoding="utf-8"):
        line = line.rstrip("\n")
        if line.startswith("#"):
            continue
        if not line.strip():
            if tokens:
                number += 1
                if not limit or number <= limit:
                    text, spans = flush()
                    if spans is None:
                        skipped += 1
                    else:
                        yield f"{Path(path).stem}-{number}", text, spans
                tokens, tags = [], []
            continue
        parts = line.split("\t") if "\t" in line else line.rsplit(" ", 1)
        if len(parts) < columns:
            continue
        tokens.append(parts[0])
        tags.append(parts[-1])
    if tokens and (not limit or number < limit):
        number += 1
        text, spans = flush()
        if spans is None:
            skipped += 1
        else:
            yield f"{Path(path).stem}-{number}", text, spans
    yield None, None, skipped


def load_kaznerd(path, limit):
    return load_conll(path, limit, 2)


def load_kyrgyzner(path, limit):
    return load_conll(path, limit, 4)


def load_tiny(path, limit):
    for number, line in enumerate(open(path, encoding="utf-8")):
        if limit and number >= limit:
            break
        row = json.loads(line)
        spans = []
        for key, kind in (("ip", "IP"), ("remote_addr", "IP"), ("referer", "URL")):
            value = row.get(key)
            if not value or value == "-":
                continue
            index = line.find(value)
            if index >= 0:
                spans.append((index, index + len(value), kind))
        yield f"{Path(path).stem}-{number}", line.rstrip("\n"), spans
    yield None, None, 0


FIXTURE_SUFFIXES = (".yaml", ".yml", ".conf", ".toml", ".json", ".txt", ".env", ".ini", ".tpl", ".sh", ".go", ".md")


def load_fixtures(path, limit):
    """Text files of a repository without labels; every prediction is a candidate false positive."""
    count = 0
    for file in sorted(Path(path).rglob("*")):
        if not file.is_file() or file.suffix.lower() not in FIXTURE_SUFFIXES or ".git" in file.parts:
            continue
        try:
            if file.stat().st_size > 300_000:
                continue
            text = file.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        count += 1
        if limit and count > limit:
            break
        yield str(file.relative_to(path)), text, []
    yield None, None, 0


LOADERS = {
    "rmr_train": (load_rmr, "rmr/train.csv", "rmr"),
    "rmr_test": (load_rmr, "rmr/test.csv", "rmr"),
    "scanpatch_train": (load_scanpatch, "scanpatch/train.parquet", "scanpatch"),
    "scanpatch_test": (load_scanpatch, "scanpatch/test.parquet", "scanpatch"),
    "alrosa": (load_alrosa, "alrosa/synthetic_pii.jsonl", "alrosa"),
    "holdout7_ru": (load_holdout7, "holdout7/ru.jsonl", "holdout7"),
    "holdout7_uk": (load_holdout7, "holdout7/uk.jsonl", "holdout7"),
    "hivetrace_domain": (load_hivetrace, "hivetrace/domain.parquet", "hivetrace"),
    "hivetrace_entity": (load_hivetrace, "hivetrace/entity.parquet", "hivetrace"),
    "gretel_train": (load_gretel, "gretel/train.parquet", "gretel"),
    "gretel_test": (load_gretel, "gretel/test.parquet", "gretel"),
    "privy_dev_small": (load_privy, "privy/dev-small.json", "privy"),
    "privy_test_small": (load_privy, "privy/test-small.json", "privy"),
    "privy_dev_large": (load_privy, "privy/dev-large.json", "privy"),
    "privy_test_large": (load_privy, "privy/test-large.json", "privy"),
    "privy_train_small": (load_privy, "privy/train-small.json", "privy"),
    "privy_train_large": (load_privy, "privy/train-large.json", "privy"),
    "privy_dev_large_full": (load_privy, "privy/dev-large.json", "privy_full"),
    "privy_test_large_full": (load_privy, "privy/test-large.json", "privy_full"),
    "privy_train_large_full": (load_privy, "privy/train-large.json", "privy_full"),
    "kaznerd_train": (load_kaznerd, "kaznerd/KazNERD/IOB2_train.txt", "kaznerd"),
    "kaznerd_valid": (load_kaznerd, "kaznerd/KazNERD/IOB2_valid.txt", "kaznerd"),
    "kaznerd_test": (load_kaznerd, "kaznerd/KazNERD/IOB2_test.txt", "kaznerd"),
    "kyrgyzner_train": (load_kyrgyzner, "kyrgyzner/data/KyrgyzNER_TRAIN.jsonl.txt", "kyrgyzner"),
    "kyrgyzner_test": (load_kyrgyzner, "kyrgyzner/data/KyrgyzNER_TEST.jsonl.gold.txt", "kyrgyzner"),
    "tiny_http": (load_tiny, "tiny/logs/http-access-50k.jsonl", "tiny"),
    "tiny_nginx": (load_tiny, "tiny/logs/nginx-access-12.jsonl", "tiny"),
    "fixtures_gateway_api": (load_fixtures, "gateway-api", "fixtures"),
    "fixtures_ingress_nginx": (load_fixtures, "ingress-nginx", "fixtures"),
    "fixtures_traefik": (load_fixtures, "traefik", "fixtures"),
    "fixtures_compose": (load_fixtures, "compose", "fixtures"),
}


# ---------------------------------------------------------------- scoring
def overlap(a, b):
    return max(0, min(a[1], b[1]) - max(a[0], b[0]))


def score_document(text, gold, mapping, classes):
    """Counters and error records for one document."""
    preds = predict(text, classes)
    result = {"gold": collections.Counter(), "found": collections.Counter(), "pred": collections.Counter(),
              "inside": collections.Counter(), "wrong": collections.Counter(), "unlabelled": collections.Counter(),
              "false": collections.Counter(), "ignored": collections.Counter(), "unmapped": collections.Counter(),
              "errors": [], "values": collections.Counter()}
    known = {kind for kind, allowed in mapping.items() for kind in allowed}
    mapped_gold = [(start, end, kind, mapping[kind]) for start, end, kind in gold if kind in mapping]
    other_gold = [(start, end, kind) for start, end, kind in gold if kind not in mapping]
    negative_gold = [(start, end) for start, end, kind in other_gold if kind == NEGATIVE]
    other_gold = [(start, end, kind) for start, end, kind in other_gold if kind != NEGATIVE]
    for start, end, kind, _ in mapped_gold:
        result["gold"][kind] += 1
    taken = set()
    for index, pred in enumerate(preds):
        span = (pred["start"], pred["end"])
        length = max(1, span[1] - span[0])
        result["pred"][pred["type"]] += 1
        best, best_share = None, 0.0
        for g_index, (start, end, kind, allowed) in enumerate(mapped_gold):
            share = overlap(span, (start, end)) / length
            if share > best_share:
                best, best_share = g_index, share
        if best is not None and best_share >= 0.5:
            start, end, kind, allowed = mapped_gold[best]
            if pred["type"] in allowed:
                result["inside"][pred["type"]] += 1
                taken.add(best)
                continue
            result["wrong"][pred["type"]] += 1
            result["errors"].append(("wrong_class", pred["type"], text, span, kind))
            continue
        if any(overlap(span, (start, end)) / length >= 0.5 for start, end in negative_gold):
            result["false"][pred["type"]] += 1
            result["errors"].append(("false_positive", pred["type"], text, span, "размеченный негатив"))
            continue
        if any(overlap(span, (start, end)) / length >= 0.5 for start, end, _ in other_gold):
            result["ignored"][pred["type"]] += 1
            continue
        if pred["type"] not in known:
            result["unlabelled"][pred["type"]] += 1
            result["errors"].append(("no_label_in_dataset", pred["type"], text, span, ""))
            continue
        result["false"][pred["type"]] += 1
        result["errors"].append(("false_positive", pred["type"], text, span, ""))
    for g_index, (start, end, kind, allowed) in enumerate(mapped_gold):
        if g_index in taken:
            result["found"][kind] += 1
            continue
        covered = sum(1 for pred in preds if pred["type"] in allowed
                      and overlap((pred["start"], pred["end"]), (start, end)) >= 0.5 * max(1, pred["end"] - pred["start"]))
        if covered:
            result["found"][kind] += 1
        else:
            result["errors"].append(("missed", kind, text, (start, end), ""))
            result["values"][(kind, text[start:end][:60])] += 1
    for start, end, kind in other_gold:
        result["unmapped"][kind] += 1
    return result


def merge(target, source, caps):
    for name in ("gold", "found", "pred", "inside", "wrong", "unlabelled", "false", "ignored", "unmapped"):
        target[name].update(source[name])
    for key, count in source["values"].items():
        target["values"][key] += count
    if isinstance(source["errors"], dict):
        buckets = source["errors"].items()
    else:
        buckets = (((record[0], record[1]), [record[2:]]) for record in source["errors"])
    for bucket, items in buckets:
        room = caps - len(target["errors"][bucket])
        if room > 0:
            target["errors"][bucket].extend(items[:room])


def new_result():
    return {"gold": collections.Counter(), "found": collections.Counter(), "pred": collections.Counter(),
            "inside": collections.Counter(), "wrong": collections.Counter(), "unlabelled": collections.Counter(),
            "false": collections.Counter(), "ignored": collections.Counter(), "unmapped": collections.Counter(),
            "errors": collections.defaultdict(list), "values": collections.Counter()}


_STATE = {}


def _init(classes_path, mapping):
    _STATE["classes"] = read_classes(classes_path)
    _STATE["mapping"] = mapping


def _work(batch):
    result = new_result()
    for doc_id, text, gold in batch:
        merge(result, score_document(text, gold, _STATE["mapping"], _STATE["classes"]), caps=40)
    return result


def show(text, span, left=45, right=20):
    def visible(value):
        return value.replace("\r", "\\r").replace("\n", "\\n").replace("\t", "\\t")
    return f"{visible(text[max(0, span[0] - left):span[0]])}<<{visible(text[span[0]:span[1]])}>>{visible(text[span[1]:span[1] + right])}"


def write_report(name, result, documents, skipped, out_dir, examples):
    gold_total = sum(result["gold"].values())
    found_total = sum(result["found"].values())
    pred_total = sum(result["pred"].values())
    share = f" ({found_total / gold_total:.1%})" if gold_total else ""
    lines = [f"# {name}", "",
             f"Документов {documents}, золотых спанов {gold_total}, найдено {found_total}{share}.",
             f"Предсказаний {pred_total}: внутри золота {sum(result['inside'].values())}, "
             f"чужой класс {sum(result['wrong'].values())}, ложных {sum(result['false'].values())}, "
             f"на метках без класса конкурса {sum(result['ignored'].values())}, "
             f"классов без разметки в датасете {sum(result['unlabelled'].values())}.",
             f"Строк пропущено из-за расхождения токенов: {skipped}.", "",
             "## По золотым меткам", "", "| Метка датасета | Спанов | Найдено | Доля |", "|---|---:|---:|---:|"]
    for kind, count in result["gold"].most_common():
        lines.append(f"| {kind} | {count} | {result['found'][kind]} | {result['found'][kind] / count:.1%} |")
    lines += ["", "## По предсказанным классам", "",
              "| Класс | Всего | Внутри золота | Чужой класс | Ложных | Метка без класса | Нет разметки |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for kind, count in result["pred"].most_common():
        lines.append(f"| {kind} | {count} | {result['inside'][kind]} | {result['wrong'][kind]} | {result['false'][kind]} | "
                     f"{result['ignored'][kind]} | {result['unlabelled'][kind]} |")
    rng = random.Random(0)
    lines += ["", "## Ошибки", ""]
    titles = {"missed": "Пропуски", "false_positive": "Ложные срабатывания", "wrong_class": "Чужой класс",
              "no_label_in_dataset": "Класс без разметки в датасете"}
    for error, bucket in sorted(result["errors"].items()):
        records = bucket if len(bucket) <= examples else rng.sample(bucket, examples)
        lines += [f"### {titles[error[0]]}: {error[1]}", ""]
        for text, span, other in records:
            suffix = " (размеченный негатив)" if other == "размеченный негатив" else (f" (золото {other})" if other else "")
            lines.append(f"- `{show(text, span)}`{suffix}")
        lines.append("")
    lines += ["", "## Частые значения", ""]
    for (kind, value), count in result["values"].most_common(40):
        lines.append(f"- {kind}: `{value}` — {count}")
    if result["unmapped"]:
        lines += ["", "## Метки, для которых нет класса в конкурсе", ""]
        for kind, count in result["unmapped"].most_common():
            lines.append(f"- {kind}: {count}")
    (out_dir / f"{name}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out_dir / f"{name}.json").write_text(json.dumps({"documents": documents, "skipped": skipped,
                                                        "gold": dict(result["gold"]), "found": dict(result["found"]),
                                                        "pred": dict(result["pred"]), "inside": dict(result["inside"]),
                                                        "wrong": dict(result["wrong"]), "false": dict(result["false"]),
                                                        "ignored": dict(result["ignored"]),
                                                        "unmapped": dict(result["unmapped"]),
                                                        "unlabelled": dict(result["unlabelled"])},
                                                       ensure_ascii=False, indent=1), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", choices=sorted(LOADERS))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--classes", type=Path, default=HERE / "classes.md")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--examples", type=int, default=12)
    args = parser.parse_args()
    loader, relative, mapping_name = LOADERS[args.dataset]
    mapping = MAPPINGS[mapping_name]
    args.out.mkdir(parents=True, exist_ok=True)
    result = new_result()
    state = {"documents": 0, "skipped": 0}

    def batched():
        batch = []
        for doc_id, text, gold in loader(args.data / relative, args.limit):
            if doc_id is None:
                state["skipped"] = gold
                break
            state["documents"] += 1
            batch.append((doc_id, text, gold))
            if len(batch) >= 200:
                yield batch
                batch = []
        if batch:
            yield batch

    with multiprocessing.Pool(args.workers, initializer=_init, initargs=(str(args.classes), mapping)) as pool:
        for part in pool.imap_unordered(_work, batched()):
            merge(result, part, caps=40)
    documents, skipped = state["documents"], state["skipped"]
    write_report(args.dataset, result, documents, skipped, args.out, args.examples)
    gold_total = sum(result["gold"].values())
    print(f"{args.dataset}: documents {documents}, gold {gold_total}, found {sum(result['found'].values())}, "
          f"pred {sum(result['pred'].values())}, false {sum(result['false'].values())}, "
          f"wrong {sum(result['wrong'].values())}, unlabelled {sum(result['unlabelled'].values())}, skipped {skipped}")


if __name__ == "__main__":
    main()
