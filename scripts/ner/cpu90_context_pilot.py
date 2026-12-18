"""Generate a small, isolated training candidate. Never derive values from held-out data."""
from collections import Counter
import json
from pathlib import Path
import random
from string import Formatter

from cpu90_external_overlap import BASE, CONTROLS, ROOT, digest, norm, rows

OUT = BASE / "ml_scraber/cpu90-19"
TRAIN = BASE / "ml_scraber/c200/train.jsonl"
LABELS = {
    "cvv": "КАРТА_CVV", "pin": "КАРТА_PIN", "expiry": "КАРТА_СРОК",
    "gps": "ГЕОЛОКАЦИЯ", "place": "МЕСТОПОЛОЖЕНИЕ", "born": "МЕСТО_РОЖДЕНИЯ",
    "ip": "IP", "mac": "MAC", "cookie": "COOKIE", "personal": "СЧЕТ",
    "business": "РАСЧЕТНЫЙ_СЧЕТ", "corr": "КОРР_СЧЕТ", "job": "ДОЛЖНОСТЬ",
    "wage": "ЗАРПЛАТА", "sector": "ОТРАСЛЬ", "city": "ГОРОД", "street": "УЛИЦА",
    "house": "ДОМ_КВАРТИРА", "zip": "ИНДЕКС",
}
# Contrastive pairs share the exact same token, but the context changes its role.
PAIRS = {"otp": "pin", "batch": "cvv", "best": "expiry", "build": "ip",
         "hex": "mac", "invoice": "business", "parcel": "personal", "serial": "corr",
         "rent": "wage", "fee": "wage", "sku": "zip", "code": "zip"}
WORDS = {
    "born": ("Полуозёрск Лесогорье Ивинки Вертоград Крапивино Морянка Белоусовка Горчично Берестянск Ладушкино Клёновка Талые-Ключи",
             "Copperhurst Hazelfell Rillford Mossbury Fairharbour Turnhill Kingsgrove Kestrelton Waveford Acornleigh Greyhollow Juneford"),
    "place": ("озеро_Ладанное мыс_Змеиный хребет_Каменный озеро_Сойкино гора_Ветряная озеро_Глубинное мыс_Теневой гора_Кедровая озеро_Болотное гора_Хрустальная мыс_Яшмовый озеро_Крылатое",
              "Silverquill Newreed Mayfern Mossfall Rubyside Heronwater Eastwillow Drywater Aldersky Broadsedge Goldenbank Harpleaf"),
    "job": ("обходчик полевой_геолог диспетчер_смены наладчик_станков научный_редактор инженер_по_качеству звукооператор литейщик хранитель_фондов судомеханик переплётчик реставратор_ткани",
            "lighting_technician product_editor field_geologist laboratory_manager freight_dispatcher sound_engineer library_assistant plant_mechanic systems_designer ticket_agent textile_artist quality_inspector"),
    "sector": ("рыболовство литейное_производство ветеринария семеноводство морские_перевозки мелиорация радиосвязь производство_фанеры мостостроение звероводство деревообработка книгоиздание",
               "crop_farming dairy_processing paper_manufacturing marine_transport ceramic_engineering copper_mining glassmaking wood_processing textile_production construction_services urban_planning water_treatment"),
    "city": ("г._Ржанск город_Орешки Берестовец г._Плетнево город_Лукогорск Чащино г._Якорск город_Синегорье Серебрянцы г._Прудки город_Светочинск Снежное",
             "Ashmere Ryehaven Westshore Sandbourne Rosebridge Dewhaven Eastbank Windmillton Barkford Heathcastle Amberpoint Crowfield"),
    "street": ("ул._Шкиперская улица_Трёх_Сосен переулок_Кречета проспект_Проходчиков ул._Трамвайная улица_Клюквенная бульвар_Сирени ул._Смолистая улица_Каменщиков ул._Светляков переулок_Арочный ул._Прудовая",
               "Plum_Road Rain_Avenue Jute_Street Alder_Close Kingfisher_Way Teal_Lane Golden_Avenue Nettle_Road Greenhouse_Street Raven_Avenue Sky_Lane Painter_Road"),
}
VARIANTS = 12


def value_bank(lang, i):
    en = lang == "en"
    rng = random.Random(f"pilot-19-{lang}-{i}")
    values = {k: pair[en].split()[i].replace("_", " ") for k, pair in WORDS.items()}
    lat, lon = rng.uniform(11, 72), rng.uniform(12, 88)
    pair = f"{lat:.5f}, {lon:.5f}"
    wage = f"${3100 + 145*i:,} per month" if en else f"{73 + 7*i} 500 рублей в месяц"
    values.update(
        cvv=f"{(143 + 67*i + 27*en) % 1000:03d}", pin=f"{317 + 761*i + 53*en:04d}",
        expiry=f"{1+i:02d}/{rng.randrange(27, 38)}",
        gps=(pair, f"N {lat:.5f} E {lon:.5f}", f"{lat:.5f}° N, {lon:.5f}° E")[i % 3],
        pair=pair, height=str(171 + 11*i), day=f"2027-{1+i:02d}-{7+i:02d}",
        ip=f"{('192.0.2', '198.51.100', '203.0.113')[i%3]}.{18 + i*11 + en*7}",
        mac="02:" + ":".join(f"{rng.randrange(256):02X}" for _ in range(5)),
        cookie=f"{('sid', 'session_id', 'user_session')[i%3]}=fake_{rng.getrandbits(52):013x}",
        print=f"copies={2+i}", wage=wage, price=f"${570 + i*17}" if en else f"{51+i} 000 рублей",
        house=f"{16+i}, Apt {8+3*i}" if en else f"д. {3+i}, кв. {17+2*i}",
        zip=str(rng.randrange(100000, 999999)), shelf=str(50+i),
    )
    for k, prefix in [("personal", "40817"), ("business", "40702"), ("corr", "30101")]:
        values[k] = prefix + "000" + f"{rng.getrandbits(39):012d}"
    values.update({k: values[other] for k, other in PAIRS.items()})
    return values


def render(template, values, positive):
    text, spans, used = "", [], set()
    for literal, key, spec, conv in Formatter().parse(template):
        text += literal
        if key is None:
            continue
        if spec or conv or key in used or (key in LABELS) != positive:
            raise ValueError(f"Bad slot {key}")
        used.add(key)
        value = values[key]
        if positive:
            spans.append({"start": len(text), "end": len(text)+len(value), "type": LABELS[key]})
        text += value
    if not used or not text.strip():
        raise ValueError("Empty template")
    return text, spans


def generate(templates):
    for topic, patterns in templates.items():
        if len(patterns) != 16:
            raise ValueError(topic)
        for j, template in enumerate(patterns):
            lang = "ru" if j < 5 or 10 <= j < 13 else "en"
            family = f"pilot19-{topic}-{j:02d}"
            for i in range(VARIANTS):
                text, spans = render(template, value_bank(lang, i), j < 10)
                yield dict(id=f"{family}-{i:02d}", family_id=family, language=lang,
                           text=text, entities=spans)


def validate(data):
    unique = {norm(r["text"]) for r in data}
    counts = Counter(e["type"] for r in data for e in r["entities"])
    if len(unique) != len(data) or set(counts) != set(LABELS.values()):
        raise ValueError("Duplicate or uncovered label")
    paths = [TRAIN, *(BASE / f for f in CONTROLS),
             ROOT / "extracted/example_dataset/public/input/text_input.jsonl"]
    overlap = {str(f.relative_to(ROOT)): sum(norm(r["text"]) in unique for r in rows(f)) for f in paths}
    if any(overlap.values()):
        raise ValueError(overlap)
    return dict(rows=len(data), families=len({r["family_id"] for r in data}),
                negatives=sum(not r["entities"] for r in data), spans=counts,
                languages=Counter(r["language"] for r in data), normalized_overlap=overlap)


def panel(data, scratch):
    """Shuffle one randomly selected example from each pattern before opening the answers."""
    rng = random.Random(26121819)
    sample = [rng.choice(data[i:i+VARIANTS]) for i in range(0, len(data), VARIANTS)]
    rng.shuffle(sample)
    index = {}
    for j in range(4):
        docs = {f"{j+21}-{n:02d}": row for n, row in enumerate(sample[j::4])}
        index.update({k: r["id"] for k, r in docs.items()})
        if scratch:
            file = scratch / f"{j+21}.json"
            file.write_text(json.dumps({k: r["text"] for k, r in docs.items()}, ensure_ascii=False, indent=2))
    return index


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--scratch", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    templates = OUT / "templates.json"
    data = list(generate(json.loads(templates.read_text())))
    meta = validate(data)
    file = args.out / "pilot.jsonl"
    with file.open("x", encoding="utf-8") as handle:
        for record in data:
            print(json.dumps(record, ensure_ascii=False), file=handle)
    meta.update(sha256=digest(file), templates_sha256=digest(templates), train_sha256=digest(TRAIN),
                panel_index=panel(data, args.scratch))
    with (args.out / "pilot-manifest.json").open("x", encoding="utf-8") as handle:
        print(json.dumps(meta, ensure_ascii=False, indent=2), file=handle)
