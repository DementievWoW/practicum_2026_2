"""One fixed Q51 comparison on newly authored, benign synthetic Russian text."""

import argparse
import json
import platform
import re
from collections import Counter
from functools import partial
from hashlib import sha256
from pathlib import Path
from random import Random

from balance_hybrid import (
    OUT, foundations_with_e8, load_checkpoint, measure, n, predict, s, save, torch,
)

# Copied from the existing calibration-selected report, not selected on this set.
ARMS = (("+25", 0.90), ("+50", 0.70))
REPORT_HASH = "b34dbd5dd35d334d77bd839884f631f3de238a78e6d0018c17685225f07c8006"
RULES_HASH = "8fc338e35a844c6f62f20171eb92356fe5001862881f699cb0417bb7c6e10d38"
SEED = 483711
SLOT = re.compile(r"\{(\d{2})\}")

# Slots are official class IDs. Values are invented; network identifiers use
# reserved domains/address ranges, and administrative/payment IDs use dummy prefixes.
VALUES = (
    "Инеегранов|Тихошелестов|Мелоснежин|Луновересков|Траволистин|Ветросветов",
    "Лиорен|Таирин|Невелий|Аэлина|Фиорель|Элвесия",
    "Лиоренович|Таиринович|Невелиевич|Аэлиновна|Фиорелевна|Элвесиевна",
    "{dd} апреля 1894 года", "Соннокамень|Речетишь|Верескопад|Пухозёрье|Звездомель|Ивоплеск",
    "paper-owl_{dd}", "DEMO~chalk.{dd}!", "DEMO_ONLY.{dd}.unusable",
    "Янтаросклон|Зоревые Мхи|Тихоборье|Лучесойск|Вымполесье|Искролуга",
    "переулок Льняных Комет|улица Синих Волн|проезд Картонных Садов|аллея Камышовых Лун|"
    "улица Шёлковых Ив|переулок Медовых Звёзд",
    "д. {dd}, кв. 8{d}", "0004{dd}",
    "Листания|Люмирата|Тумария|Облакера|Акварельда|Ветролея",
    "Мшистозвонный округ|Окраина Серебряных Дюн|Тростниковый край|"
    "Полуостров Тихих Штормов|Сланцевая долина|Сосновересковый округ",
    "00000 000 0 00000014{dd}", "0000 1234 5678 91{dd}", "0{dd}", "00{dd}",
    "{dd}/32", "0000312{dd}", "Банк «Бумажный Фонарь {d}»", "00001 000 0 00000021{dd}",
    "00002 000 0 00000043{dd}", "ZZ19 1234 5678 9000 42{dd}", "FICTZZ{dd}ZXY",
    "000-0043210{dd}", "ZZQ0SAMPLE04210{dd}", "00 ЬЬ 0123{dd}", "Х07{d}ХХ 00",
    "УЧБ 07281000{dd}", "00 {dd}", "0731{dd}", "00 4{d}", "0622{dd}",
    "Палатой картонных переправ № {d}", "000-73{d}", "АО «Глиняный Спутник {d}»",
    "изготовление бумажных планет|шлифовка восковых созвездий|сборка пробковых мостов|"
    "литьё стеклянных облаков|пошив театральных комет|роспись фарфоровых метеоров",
    "00005270{dd}", "0000834900{dd}", "00006008931{dd}", "000-073-{dd}6 00",
    "настройщик бумажных орбит|хранитель восковых карт|макетчик пробковых мостов|"
    "рисовальщик стеклянных облаков|реквизитор тканевых комет|моделист фарфоровых метеоров",
    "{dd} 500 руб. в месяц", "paper-owl-{d}@notice.invalid", "+1 (303) 555-010{d}",
    "198.51.100.18{d}", "02:54:45:53:54:0{d}", "https://gallery.invalid/orbits/{d}",
    "papier_session=DEMO_INVALID_{d}", "0.00{dd} N, 0.04{dd} E",
)

# Two independently worded forms per scene: structured fields and prose/dialogue.
SCENES = {
    "cast": ("Лист распределения ролей\nФамилия артиста → {01}\nИмя → {02}\nОтчество → {03}",
             "Суфлёр сверил три графы по порядку: фамилию «{01}», имя «{02}» и отчество «{03}»."),
    "backstory": ("Поля музейной биографии\nРождён: {04}\nМесто рождения: {05}\nСтрана: {13}",
                  "Переписчик отмечает, что персонаж появился на свет {04}, в селении {05}."
                  " Страна в его биографии записана как «{13}»."),
    "booth-access": ("Настройка стенда\nлогин = {06}\nпароль = {07}\nтокен доступа = {08}",
                     "Для входа в учебный стенд диктуют логин «{06}» и пароль «{07}»;"
                     " токен приложения лежит в соседней ячейке: «{08}»."),
    "delivery": ("Бирка реквизиторской тележки\nГород: {09}\nУлица: {10}\nДом/квартира: {11}\nИндекс: {12}",
                 "Курьер в пьесе читает адрес: {09}, {10}, {11}; почтовый индекс {12}."),
    "cartography": ("Путевой журнал куклы\nРегион пребывания: {14}\nКоординаты: {51}",
                    "На выдуманной карте широта и долгота записаны как {51}, а регион подписан «{14}»."),
    "requisite": ("Муляж чека\nЛичный банковский счёт: {15}\nНазвание банка: {21}\nБИК: {20}",
                  "В черновике перевода указан {21}; его БИК «{20}», а счёт владельца «{15}»."),
    "card-prop": ("Стороны бутафорской карты\nНомер карты: {16}\nДействует до: {19}\nCVV: {17}\nPIN: {18}",
                  "В эскизе виден номер карты {16} со сроком {19}."
                  " Код CVV подписан как «{17}», а карточный PIN как «{18}»."),
    "clearing": ("Сверка ведомости\nРасчётный счёт: {22}\nКорреспондентский счёт: {23}\nIBAN: {24}\nSWIFT: {25}",
                 "Бухгалтер в сценке зачитывает расчётный {22} и корсчёт {23}."
                 " Для международной графы переписывает IBAN {24} и SWIFT {25}."),
    "gift": ("Испытание подарочного автомата\nНомер электронного кошелька: {26}\nПочта владельца: {45}",
             "Автомат печатает номер электронного средства платежа «{26}», а чек отправляет на {45}."),
    "garage": ("Гараж кукол\nVIN: {27}\nБумажный ПТС: {28}\nРегистрационный знак: {29}\nПолис ОСАГО: {30}",
               "На машинке стоит госномер {29}, а в её папке лежат ПТС {28} и полис ОСАГО {30}."
               " Номер кузова VIN читается как {27}."),
    "licence": ("Карточка инструктора\nВодительское удостоверение\nСерия: {31}\nНомер: {32}\nТелефон: {46}",
                "У реквизитных водительских прав серия {31} и номер {32};"
                " телефон персонажа для обратного звонка: {46}."),
    "passport": ("Паспортная вкладка\nПаспорт РФ\nСерия: {33}\nНомер: {34}\nКем выдан: {35}\nКод подразделения: {36}",
                 "На копии внутреннего паспорта серия {33}, номер {34}, выдан {35},"
                 " код подразделения {36}. Печать пририсуют позже."),
    "guild": ("Плакат гильдии\nОрганизация: {37}\nОтрасль: {38}\nОГРН: {41}\nИНН юрлица: {39}",
              "Для выставки заявилась организация {37}, её отрасль — {38}."
              " В карточке этой компании два номера: ОГРН {41} и ИНН {39}."),
    "payroll": ("Записка бутафорского отдела кадров\nИНН физлица: {40}\nСНИЛС: {42}\nДолжность: {43}\nОклад: {44}",
                "В ведомости у героя должность «{43}» и оклад {44};"
                " на обороте стоят личный ИНН {40} и СНИЛС {42}."),
    "terminal": ("Отладка настольного экспоната\nIPv4: {47}\nMAC: {48}\nСтраница профиля: {49}\nCookie: {50}",
                 "Экран декорации показывает адрес интерфейса {47} и аппаратный адрес {48}."
                 " Профиль открывался бы по ссылке {49}, cookie записано как «{50}»."),
}

# None of these numbers/words denote an annotated entity in context.
DECOYS = {
    "cue": "В режиссёрской партитуре 07:{dd} — таймкод звона, не строка из анкеты.",
    "dummy-form": "На распечатке видны подписи «Логин», «Пароль», «Токен»; ячейки оставлены пустыми. Лист {d}.",
    "scoreboard": "На табло счёт тура 00:{dd}. Это итог игры в кегли; номер дорожки {d}.",
    "pattern": "Выкройка для фонаря: {dd}/32 — отношение ширины к высоте. Измерять по краям.",
    "catalogue": "Архив слайдов: {dd}.07.1934 — дата премьеры спектакля, а не день рождения участника.",
    "caliper": "Ряд отсчётов штангенциркуля: 0,00{dd}; 0,04{dd}; 0,12{dd} мм.",
    "abbreviations": "На уроке разобрали сокращения БИК, ПТС и VIN. Упражнение {d} просит найти расшифровки.",
    "colour": "Смесь пигментов записана {dd}:54:45:53:54:01; это пропорции шести сухих красок.",
    "code": "На щите репетиции 000-73{d} — код смены декораций; после третьего звонка щит уберут.",
    "slides": "Маркер @cursor на слайде {d} обозначает положение курсора и не связан с почтой.",
    "abstract": "Пример {d}: банк слов, улица в шахматной задаче и паспорт проекта употреблены как метафоры.",
    "version": "Версия учебного чертежа 4.12.0.{d}; ниже строка ревизии без сетевых настроек.",
}


def generate():
    rows = []
    for i in range(6):
        d = i + 1
        fmt = {"d": d, "dd": f"{d:02d}"}
        values = [parts[i if len(parts) == 6 else 0].format(**fmt)
                  for spec in VALUES for parts in [spec.split("|")]]
        templates = {f"{name}-{i % 2}": pair[i % 2] for name, pair in SCENES.items()}
        templates.update(DECOYS)
        for family, template in templates.items():
            family = "confirm-v1-" + family
            text, entities, cursor = "", [], 0
            for slot in SLOT.finditer(template):
                idx = int(slot[1]) - 1
                text += template[cursor:slot.start()]
                value = values[idx]
                entities.append({"start": len(text), "end": len(text) + len(value),
                                 "type": n.LABELS[idx], "text": value})
                text += value
                cursor = slot.end()
            text += template[cursor:].format(**fmt)
            rows.append({"id": f"{family}-{d}", "family_id": family, "language": "ru",
                         "synthetic": True, "text": text, "entities": entities})
    Random(SEED).shuffle(rows)
    return rows


def masked_hash(row):
    text = row["text"]
    pieces, end = [], 0
    for entity in sorted(row["entities"], key=lambda e: (e["start"], e["end"])):
        a, b = entity["start"], entity["end"]
        if a >= end:
            pieces.extend((text[end:a], "<span>"))
        end = max(end, b)
    pieces.append(text[end:])
    return s.text_hash(re.sub(r"\d+", "#", "".join(pieces)))


def audit(rows, inputs):
    texts = {s.text_hash(row["text"]) for row in rows}
    masks = {masked_hash(row) for row in rows}
    families = {row["family_id"] for row in rows}
    if len(texts) != len(rows) or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Duplicated confirmation text or ID")
    for row in rows:
        s.project(row, n.LABELS, n.ALL)
        end = 0
        for entity in row["entities"]:
            a, b = entity["start"], entity["end"]
            if a < end or row["text"][a:b] != entity["text"]:
                raise ValueError(f"Invalid gold span in {row['id']}")
            end = b
    checks = {}
    for name, path in inputs.items():
        counts = dict.fromkeys(("documents", "normalized_text", "masked", "family_id"), 0)
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                old = json.loads(line)
                counts["documents"] += 1
                counts["normalized_text"] += s.text_hash(old["text"]) in texts
                counts["masked"] += masked_hash(old) in masks
                counts["family_id"] += old.get("family_id", old.get("template_id")) in families
        if any(counts[key] for key in ("normalized_text", "masked", "family_id")):
            raise ValueError(f"Confirmation overlaps {name}: {counts}")
        checks[name] = {"sha256": s.file_hash(path), **counts}
    return checks


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e8-data", type=Path, required=True,
                        help="Directory with E8's original train/dev/transfer JSONL files")
    parser.add_argument("--output", type=Path, default=OUT / "confirmation.json")
    args = parser.parse_args()
    output = args.output.resolve()
    if (output.parent != OUT.resolve() or output.suffix != ".json"
            or not output.name.startswith("confirmation") or output.exists()):
        parser.error("--output must be a new confirmation*.json file in balance")

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    report_path = OUT / "hybrid-report.json"
    checkpoint = OUT / "B7/model.pt"
    e8_path = s.ROOT / "experiments/ner/lex-pilot/E8.pt"
    rules_path = Path(__file__).with_name("pii_rules.py")
    if s.file_hash(report_path) != REPORT_HASH or s.file_hash(rules_path) != RULES_HASH:
        raise ValueError("Prior report or rules differs from frozen input")
    prior = json.loads(report_path.read_text(encoding="utf-8"))
    for path, key in ((checkpoint, "b7_sha"), (e8_path, "e8_sha"),
                      (Path(__file__).with_name("balance_hybrid.py"), "script_sha")):
        if s.file_hash(path) != prior[key]:
            raise ValueError(f"Frozen input changed: {path.name}")
    configs = {"rules": {"mode": "rules", "source": "no_e8"}}
    for budget, threshold in ARMS:
        key = f"e8/1/additive/{threshold:g}"
        arm, = (a for a in prior["arms"] if a["evaluation_key"] == key and a["policy"] == budget)
        if arm["calibration"]["threshold"] != threshold:
            raise ValueError(f"Frozen threshold differs from prior report: {key}")
        configs[f"E8 additive {budget}"] = {**arm, "calibration_fp_cap": prior["fp_caps"][budget]}

    model, meta = load_checkpoint(checkpoint)
    if (meta["arm"], meta["types"], meta["train"]) != ("B7", n.TYPES, prior["train_sha"]):
        raise ValueError("Unexpected B7 metadata")
    inputs = {"B7_strict_source": s.STRICT, "balance_calibration": OUT / "calibration.jsonl",
              "balance_seen_final": OUT / "final.jsonl", "none_probe": n.OUT / "probe.jsonl"}
    train_metadata = s.load(n.BASE).metadata["inputs"]["train"]
    for path, expected in ((s.STRICT, train_metadata["sha256"]),
                           (inputs["balance_calibration"], prior["calibration_sha"]),
                           (inputs["balance_seen_final"], prior["final_sha"])):
        if s.file_hash(path) != expected:
            raise ValueError(f"Unexpected overlap reference: {path.name}")
    if train_metadata["selected_sha256"] != meta["train"]:
        raise ValueError("Strict source does not cover the B7 training split")
    e8_meta = torch.load(e8_path, weights_only=True, map_location="cpu")
    for split, expected in e8_meta["hashes"].items():
        path = args.e8_data / f"{split}.jsonl"
        if s.file_hash(path) != expected:
            raise ValueError(f"Reference does not match E8's original {split} split")
        inputs[f"E8_{split}"] = path
    del e8_meta
    foundations = foundations_with_e8(e8_path)
    predictors = {"rules": foundations["no_e8"].raw}
    for name, config in list(configs.items())[1:]:
        predictors[name] = partial(predict, foundation=foundations[config["source"]], model=model,
                                   mode=config["mode"], offsets=config["offsets"],
                                   threshold=config["calibration"]["threshold"])
    print("Frozen: rules; E8 additive offsets-on +25 @ 0.90, +50 @ 0.70", flush=True)

    rows = generate()
    gold = Counter(entity["type"] for row in rows for entity in row["entities"])
    if len(VALUES) != len(n.LABELS) or gold != dict.fromkeys(n.LABELS, 6):
        raise ValueError("Unexpected Q51 class coverage")
    overlap = audit(rows, inputs)
    payload = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows)
    results = {}
    for name, predictor in predictors.items():
        result = results[name] = measure(rows, predictor)
        result["classes_with_exact_tp"] = sum(c["tp"] > 0 for c in result["per_class"].values())
        print(name, {k: round(result[k], 4) for k in (
            "Q", "exact_f1", "FP", "empty_fp", "p50_wall_ms", "p95_wall_ms", "docs_s",
            "classes_with_exact_tp",
        )}, flush=True)
    baseline = results["rules"]
    deltas = {name: {metric: result[metric] - baseline[metric]
                     for metric in ("Q", "exact_f1", "FP", "empty_fp")}
              for name, result in results.items() if name != "rules"}
    save(output, {
        "protocol": "Fresh hand-authored Russian synthetic scenes, not sampled from prior data; "
                    "no training, threshold search, or arm selection on confirmation.",
        "limitations": "Small, family-correlated, synthetic-only sample, including intentionally "
                       "invalid dummy IDs. Calibration FP budgets are not confirmation caps. "
                       "Overlap checks do not prove semantic disjointness.",
        "frozen": configs,
        "sha256": {"confirmation_script": s.file_hash(__file__), "holdout_jsonl": sha256(payload.encode()).hexdigest(),
                   "prior_report": REPORT_HASH, "rules": RULES_HASH, "hybrid_script": prior["script_sha"],
                   "b7": prior["b7_sha"], "b7_selected_train": prior["train_sha"], "e8": prior["e8_sha"]},
        "holdout": {"seed": SEED, "documents": len(rows), "empty_documents": sum(not row["entities"] for row in rows),
                    "language": "ru", "families": len({row["family_id"] for row in rows}),
                    "classes_with_gold": len(gold), "gold_spans": sum(gold.values()),
                    "gold_per_class": {label: gold[label] for label in n.LABELS}, "overlap_audit": overlap},
        "metrics": {"Q": "Q51, macro IoU-weighted F1 at IoU >= 0.5 over all 51 classes",
                    "exact_f1": "Micro F1 of exact typed spans", "FP": "Unmatched exact typed spans",
                    "empty_fp": "Gold-empty documents with at least one predicted span"},
        "cpu": {"machine": platform.machine(), "torch": str(torch.__version__),
                "torch_threads": torch.get_num_threads(), "torch_interop_threads": torch.get_num_interop_threads(),
                "warmup_docs": 8, "timing": "One pass per arm, single-document inference only, no cached predictions"},
        "results": results, "delta_vs_rules": deltas,
    })


if __name__ == "__main__":
    main()
