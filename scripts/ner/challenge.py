"""Build and evaluate a synthetic challenge for text NER and rule candidates."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import torch
from corpus import LABELS
from predict_cpu import infer, load_model
from rule_hints import CHANNELS, candidates

CONTEXT = {
    "ru": (
        ("В протоколе её назвали по фамилии — {}.", "Прудникова|Светличный"),
        ("На вопрос, как её зовут, она ответила: {}.", "Кира|Ульяна"),
        ("Он попросил обращаться к нему по отчеству — {}.", "Яковлевич|Аркадьевич"),
        ("Он появился на свет {}.", "9 сентября 1971 года|14 февраля 1983 года"),
        ("Родилась под утро в населённом пункте {}.", "деревня Моховая|посёлок Вишнёвый"),
        ("Письмо следует доставить по адресу: г. {}, до востребования.", "Томск|Иркутск"),
        ("Курьеру сказали свернуть на улицу {}.", "Ткацкую|Кленовую"),
        ("Вход с торца здания. Получатель живёт по адресу {}.", "дом 17, квартира 8|корпус 2, помещение 16"),
        ("В графе гражданства указано государство {}.", "Дания|Болгария"),
        ("Встреча назначена {}.", "под часами у входа|у станции Южная"),
        ("Паспорт заявителю оформил {}.", "отдел документов Приозёрья|миграционный сектор № 11"),
        ("По договору услуги оказывает {}.", "ООО Сланцевый Круг|АО Ровный Мыс"),
        ("Его рабочая отрасль связана с направлением «{}».", "кораблестроение|геодезия"),
        ("В штатном расписании она проходит как {}.", "оператор связи|специалист по кадрам"),
        ("За месяц работы платят {} до вычетов.", "71 250 рублей|83 410 рублей"),
    ),
    "en": (
        ("The clerk addressed her by her surname, {}.", "Marlowe|Huxley"),
        ("Asked what she was called, she answered {}.", "Amelia|Isla"),
        ("She goes by her middle name, {}.", "Paige|Claire"),
        ("He came into the world on {}.", "17 April 1977|28 August 1986"),
        ("The village where she was born was {}.", "Dove Hamlet|Upper Ferry"),
        ("Send the parcel to {}, care of the central post office.", "Stonewick|Harborfield"),
        ("The courier should turn down {} at the lights.", "Acacia Avenue|Linden Boulevard"),
        ("Use the side entrance of the recipient's residence at {}.", "building 17, flat 8|block 2, suite 16"),
        ("The applicant holds citizenship in {}.", "Sweden|Denmark"),
        ("They agreed to meet {}.", "by the station clock|under the front canopy"),
        ("The applicant obtained the passport from {}.", "Bay District Document Bureau|Citizenship Unit Eleven"),
        ("Under the agreement, {} provides the service.", "Slate Compass LLC|Even Cape Ltd"),
        ("Her line of work is in {}.", "shipbuilding|surveying"),
        ("On the team, she serves as {}.", "network operator|personnel specialist"),
        ("The job pays {} per month before deductions.", "$71,250|$83,410"),
    ),
}
WRAPS = {
    "ru": ("Из переписки: {}", "После разговора записали: {} Нужна обратная связь.",
           "В архив поступила заметка. {} Запись сверят утром.", "🧾 Из черновика\r\n{}"),
    "en": ("From the correspondence: {}", "After the call they wrote: {} Please follow up.",
           "An archived note says: {} It will be reviewed tomorrow.", "🧾 From the draft\r\n{}"),
}
DECOYS = {
    "ru": ("имя: заголовок поля; ", "город: пример категории; ", "зарплата: не указана; ",
           "организация: служебная метка; "),
    "en": ("given name: field heading; ", "city: example category; ", "salary: not stated; ",
           "organization: internal label; "),
}
TECHNICAL = (
    ("IPv4={}; порт 443", "Address {}; port 443", "192.0.2.", "IP"),
    ("IPv6 [{}] через туннель", "Tunnel through IPv6 [{}]", "2001:db8::", "IP"),
    ("Кадр принят с MAC {}", "Frame source MAC {}", "02:00:00:00:01:", "MAC"),
    ("Интерфейс указан как {}", "Interface recorded as {}", "02-00-00-00-01-", "MAC"),
    ("Открыли ссылку {}.", "Followed the link {}.", "https://192.0.2.1/case/", "URL"),
)


def make_row(doc_id, text, marker, value, kind, language, subset):
    entities = []
    if marker is not None:
        start = text.index(marker)
        text = text.replace(marker, value, 1)
        entities.append({"start": start, "end": start + len(value), "type": kind, "value": value})
    return {"id": doc_id, "text": text, "entities": entities, "language": language, "slice": subset}


def build():
    marker = "\0"
    for lang, classes in CONTEXT.items():
        for field, (sentence, pool) in enumerate(classes):
            for option, value in enumerate(pool.split("|")):
                for style, wrapper in enumerate(WRAPS[lang]):
                    for subset in ("free", "false_anchor", "ocr_noise"):
                        block = sentence.format(marker)
                        observed = value
                        if subset == "false_anchor":
                            block = DECOYS[lang][style] + block
                        if subset == "ocr_noise":
                            # Preserve the gold span in the observed string after inserting a glyph error.
                            pos = next((i for i, ch in enumerate(value) if ch.isalpha()), 0)
                            observed = value[:pos] + "�" + value[pos+1:]
                            block = block.replace(" ", "  ", 1)
                        doc_id = f"{lang}-{subset}-{field}-{option}-{style}"
                        yield make_row(doc_id, wrapper.format(block), marker, observed, LABELS[field], lang, subset)
        for style, decoy in enumerate(DECOYS[lang]):
            for index in range(10):
                text = WRAPS[lang][style].format(decoy + f" #{index:02}.")
                doc_id = f"{lang}-negative-{style}-{index}"
                yield make_row(doc_id, text, None, "", "", lang, "negative")
        for family, (ru, en, prefix, kind) in enumerate(TECHNICAL):
            for index in range(16, 32):
                value = f"{prefix}{index}"
                doc_id = f"{lang}-technical-{family}-{index}"
                yield make_row(doc_id, (ru if lang == "ru" else en).format(marker),
                               marker, value, kind, lang, "technical")


def run_model(rows, checkpoint, width, batch_size=32):
    model = load_model(checkpoint, width)
    results = {}
    for start in range(0, len(rows), batch_size):
        _, predicted = infer([(r["id"], r["text"]) for r in rows[start:start + batch_size]], model=model)
        results.update((doc_id, {(a, b, LABELS[k]) for a, b, k in spans}) for doc_id, spans in predicted)
    return results


def score(rows, outputs):
    totals = defaultdict(Counter)
    for row in rows:
        truth = {(e["start"], e["end"], e["type"]) for e in row["entities"]}
        predicted = outputs[row["id"]]
        for key in ("all", row["slice"], f'{row["language"]}/{row["slice"]}'):
            totals[key].update(documents=1, tp=len(truth & predicted), fp=len(predicted - truth),
                               fn=len(truth - predicted), documents_with_fp=int(bool(predicted - truth)))
    result = {}
    for key, count in totals.items():
        denominator = 2 * count["tp"] + count["fp"] + count["fn"]
        result[key] = dict(count) | {"span_f1": 2 * count["tp"] / denominator if denominator else None}
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--hinted", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--width", type=int, default=96)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    rows = list(build())
    corpus = (args.out / "challenge.jsonl")
    corpus.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    rules = {row["id"]: {(a,b,CHANNELS[k]) for a,b,k in candidates(row["text"])} for row in rows}
    # Keep the correct candidate tier unchanged across both learned configurations.
    technical = {key: {span for span in entities if span[2] in CHANNELS[:3]} for key, entities in rules.items()}
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    baseline = run_model(rows, args.baseline, args.width)
    hinted = run_model(rows, args.hinted, args.width)
    comparisons = {"rules": rules}
    for name, prediction in (("tcn", baseline), ("hints", hinted)):
        comparisons[name] = {key: entities | technical[key] for key, entities in prediction.items()}
    report = {
        "documents": len(rows), "data_sha256": hashlib.sha256(corpus.read_bytes()).hexdigest(),
        "checkpoint_sha256": {name: hashlib.sha256(path.read_bytes()).hexdigest()
                              for name,path in (("tcn", args.baseline), ("hints", args.hinted))},
        "metrics": {name: score(rows, predictions) for name, predictions in comparisons.items()},
    }
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
