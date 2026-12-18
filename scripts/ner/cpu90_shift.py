"""Post-freeze synthetic formatting and language stress test. Same values across styles."""
import argparse
import hashlib
import json
import os
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from random import Random

import torch
from PIL import ImageFont

import cpu90_audit as audit
import cpu90_context as context
import cpu90_images as images
import cpu90_ocr as replay
import cpu90_text as texts
import scraber80
import v3_ocr as geo


# Invented records for local inference only. Labels are explicit, independent of model order.
FIELDS = """ФАМИЛИЯ|Фамилия|Last name|Верескальская
ИМЯ|Имя|First name|Нелли
ОТЧЕСТВО|Отчество|Patronymic|Леонидовна
ДАТА_РОЖДЕНИЯ|Дата рождения|DOB|18.11.1984
МЕСТО_РОЖДЕНИЯ|Место рождения|Birthplace|Сосновый Лог
ЛОГИН|Логин|User ID|frost.birch-72
ПАРОЛЬ|Пароль|Password|Quiz?pine_14
ТОКЕН|Ключ API|API key|sk_demo_zero7.invalid
ГОРОД|Город|City|г. Новодольск
УЛИЦА|Улица|Street name|ул. Тихой Гавани
ДОМ_КВАРТИРА|Дом и квартира|House and apartment|д. 38, кв. 9
ИНДЕКС|Почтовый индекс|ZIP|000714
СТРАНА|Гражданство|Citizenship|Португалия
МЕСТОПОЛОЖЕНИЕ|Область|Region|Туманная область
СЧЕТ|Банковский счёт|Personal bank account|00001810033000000714
КАРТА_PAN|Номер карты|Payment card number|0000 0000 0042 6710
КАРТА_CVV|Код CVC|Security code on card|419
КАРТА_PIN|ПИН карты|PIN for card|6184
КАРТА_СРОК|Срок действия карты|Valid thru|07/31
БИК|БИК|Bank routing BIK|000001372
БАНК|Банк|Bank|Банк «Северный Скат»
РАСЧЕТНЫЙ_СЧЕТ|Расчётный счёт|Settlement account|00002810402000000816
КОРР_СЧЕТ|Корсчёт|Correspondent account|00003810900000000402
IBAN|IBAN|International bank account number|ZZ01 0400 1713 2000 0000 19
SWIFT|SWIFT|SWIFT code|VETRZZ31
ЭСП|Номер ЭСП|Wallet number|721-0000005712
VIN|VIN|Vehicle identification number|ZZZAV78BX6M407102
ПТС|ПТС|Vehicle title|00 ВЮ 127413
ГОСНОМЕР|Госномер|License plate|Т247АЕ 00
ОСАГО|Полис ОСАГО|OSAGO|ТСС 0000055138
ВУ_СЕРИЯ|Серия ВУ|Driver's license series|00 ЕК
ВУ_НОМЕР|Номер ВУ|Driver's license number|008192
ПАСПОРТ_СЕРИЯ|Серия паспорта|Passport series|00 15
ПАСПОРТ_НОМЕР|Номер паспорта|Passport number|008192
ПАСПОРТ_КЕМ_ВЫДАН|Кем выдан паспорт|Passport issuer|ОТДЕЛОМ МВД ПО МОРСКОМУ ОКРУГУ
ПАСПОРТ_КОД_ПОДРАЗДЕЛЕНИЯ|Код подразделения|Passport division code|000-153
ОРГАНИЗАЦИЯ|Компания|Company|ООО «Две Тропы»
ОТРАСЛЬ|Отрасль|Industry|производство витражей
ИНН_ЮЛ|ИНН организации|Corporate tax number|0000975012
ИНН_ФЛ|ИНН физлица|Taxpayer ID of person|000013821973
ОГРН|ОГРН|Company registration OGRN|0000108429110
СНИЛС|СНИЛС|SNILS|000-048-924 06
ДОЛЖНОСТЬ|Должность|Job title|мастер оптической сборки
ЗАРПЛАТА|Зарплата|Monthly salary|89 000 руб. в месяц
EMAIL|Электронная почта|Email address|north.wind@quartz.invalid
ТЕЛЕФОН|Телефон|Phone number|+1 202 555 0146
IP|IP-адрес|Client IP|203.0.113.42
MAC|MAC-адрес|MAC address|02:AA:CE:11:02:44
URL|Ссылка|Web page|https://ice.invalid/u/14
COOKIE|Cookie сессии|Session cookie|sid=offline-demo-32
ГЕОЛОКАЦИЯ|Координаты|Coordinates|-23.1089, 61.0172"""

NEGATIVES = (
    "Промокод: 6184. Срок годности: 07/31.",
    "Номер заявки: 008192. Индекс выпуска: весна.",
    "The courier code is 419. Delivery date: 18.11.1984.",
    "Имя файла: sketch_014. Редакция 14.7.3.",
    "Введите фамилию и имя. Оба поля пока пусты.",
)
STYLES = ("ru", "en", "log", "dialogue", "backward")


def generate():
    data = [line.split("|") for line in FIELDS.splitlines()]
    if len(data) != 51 or {r[0] for r in data} != set(audit.LABELS):
        raise ValueError("Unexpected type inventory")
    Random(143).shuffle(data)
    for style in STYLES:
        for i in range(0, len(data), 3):
            text, entities = "", []
            for label, ru, en, value in data[i:i+3]:
                prefix, suffix = {
                    "ru": (ru + ": ", ""),
                    "en": (en + " = ", ""),
                    "log": ('  "' + en.lower().replace(" ", "_") + '": "', '"'),
                    "dialogue": ("— Уточните, пожалуйста, поле «" + ru + "».\n— ", "."),
                    "backward": ("«", "» — так заполнена графа «" + ru + "»."),
                }[style]
                text += ("\n" if text else "") + prefix
                entities.append({"start": len(text), "end": len(text) + len(value), "type": label})
                text += value + suffix
            yield {"id": f"{style}-{i}", "style": style, "text": text, "entities": entities}
        for i, negative in enumerate(NEGATIVES):
            yield {"id": f"{style}-negative-{i}", "style": style,
                   "text": f"{style.upper()} / {i + 1}\n{negative}", "entities": []}


def render(row):
    with tempfile.TemporaryDirectory(prefix="cpu90-shift-") as directory:
        path = Path(directory) / "shift.png"
        font = ImageFont.truetype("DejaVuSansMono.ttf", 24)
        glyphs = geo._render(row["text"], path, font)
        step = sum(font.getmetrics()) + 8
        truth = []
        for e in row["entities"]:
            parts = {}
            for box in glyphs[e["start"]:e["end"]]:
                if box:
                    parts.setdefault((box[1] - 24) // step, []).append(box)
            truth.extend((e["type"], geo._envelope(g)) for g in parts.values())
        return truth, replay.recognize(shutil.which("tesseract"), path, "rus+eng")


def models():
    import micro_full_eval as micro
    manifest = json.loads((micro.OUT / "manifest.json").read_text())
    frozen = json.loads((micro.OUT / "frozen.json").read_text())
    nets = {}
    for w in (128, 256):
        spec, meta = micro.checkpoint(w, manifest)
        if meta["sha256"] != frozen["models"][str(w)]["sha256"]:
            raise ValueError("Changed weights")
        nets[w] = micro.micro_eval.load(spec)

    def predict(text, base):
        guarded = context.extend(text, base)
        a, b = [set(micro.proposals(net, manifest["labels"], text)) for net in nets.values()]
        agreed = {s for s in a & b if not audit.rush_engine._overlaps(s, guarded)}
        return {"v6": base, "guarded": guarded, "micro128": a, "micro256": b,
                "guarded_agreement": guarded | agreed}

    return predict


def check(rows):
    keys = {scraber80.text_hash(row["text"]) for row in rows}
    if len(keys) != len(rows):
        raise ValueError("Duplicate probe")
    with (audit.c200.DIRECTORY / "train.jsonl").open(encoding="utf-8") as train:
        if any(scraber80.text_hash(json.loads(line)["text"]) in keys for line in train):
            raise ValueError("Train collision")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    rows = list(generate())
    predict, _ = audit.load()
    versions = models()

    @lru_cache(maxsize=2 * len(rows))
    def predictions(text):
        return versions(text, predict(text))
    with ThreadPoolExecutor(len(os.sched_getaffinity(0))) as pool:
        future = [pool.submit(render, row) for row in rows]
        check(rows)
        report = {}
        for group in (*STYLES, "all"):
            select = [i for i, r in enumerate(rows) if group in ("all", r["style"])]
            text_scores, box_scores = {}, {}
            for i in select:
                row = rows[i]
                text = row["text"]
                truth, ocr = future[i].result()
                for name, result in predictions(text).items():
                    texts.validate(text, result)
                    if name not in text_scores:
                        text_scores[name] = scraber80.Metrics(audit.LABELS)
                    text_scores[name].add(row, result)
                for name, result in predictions(ocr["text"]).items():
                    texts.validate(ocr["text"], result)
                    if name not in box_scores:
                        box_scores[name] = images.Scores()
                    box_scores[name].add(truth, list(images.by_line(ocr["text"], ocr["boxes"], result)), geo._iou)
            report[group] = {}
            for name, meter in text_scores.items():
                txt = texts.summary(meter)
                box = box_scores[name].report()
                report[group][name] = {
                    "text": {k: v for k, v in txt.items() if k != "per_class"},
                    "image": box, "local_mix": .7 * txt["Q_active"] + .3 * box["Q_active"]}
            print(group, {k: round(v["local_mix"], 4) for k, v in report[group].items()}, flush=True)
    audit.save(args.out, {"probe": "synthetic, 51 repeated values across five formats",
                          "rows": len(rows), "exact_train_collisions": 0, "results": report,
                          "inputs": hashlib.sha256(json.dumps(rows).encode()).hexdigest(),
                          "code": {p.name: scraber80.file_hash(p) for p in
                                   (Path(__file__), Path(context.__file__), Path(images.__file__))}})


if __name__ == "__main__":
    main()
