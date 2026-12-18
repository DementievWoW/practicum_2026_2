"""Author synthetic texts only, without generating labels or offsets."""

import hashlib
import json
import random
import re
import unicodedata
from collections import Counter
from pathlib import Path

import dual_label as dl

SEED = 20261216
OUT = dl.BASE / "dual-v3"
PREVIOUS = dl.BASE / "dual-v2"

# Each pair is an original Russian/English micro-scenario. All IDs are fictional.
SCENES = [
    (
        "На бейдже напечатали фамилию {sur}. Имя по заявке: {name}.",
        "Badge correction: surname {sur}, given name {name}.",
    ),
    (
        "При переводе потерялось второе имя: {mid}. Не записывайте его в отчество.",
        "My middle name is {mid}. Please restore it on the badge.",
    ),
    (
        "Заявителю {age} лет. В каком возрасте можно получить абонемент?",
        "The applicant is {age} years old. Is the youth pass still appropriate?",
    ),
    (
        "Дата рождения пассажира: {date}; рейс состоится позже.",
        "The passenger was born on {date}. This is not the departure date.",
    ),
    (
        "Из графы «место рождения» перенесите {city}.",
        "Copy {city} from the place of birth box.",
    ),
    (
        "Справку выписали на имя {name}, фамилия в журнале: {sur}.",
        "Certificate holder: {name} {sur}. Please check the spelling.",
    ),
    (
        "Письмо с подтверждением отправьте на {mail}.",
        "Send the revised invoice to {mail} instead.",
    ),
    (
        "Клиенту присвоен ID {client}. Гарантийный талон остался у него.",
        "The customer identifier is {client}. Keep the warranty open.",
    ),
    (
        "В заявке на переезд: г. {city}, ул. {street}, д. {n}, кв. {unit}.",
        "Forward parcels to {n} {street} Street, Apt {unit}, {city}.",
    ),
    (
        "Адрес в накладной: {zip}, город {city}. Исправьте индекс.",
        "Billing city: {city}. Postal code: {zip}.",
    ),
    (
        "Вакансия закрыта. Должность сотрудника: {job}.",
        "Employee role: {job}. The position is no longer vacant.",
    ),
    (
        "Оклад по новой ставке: {money} рублей в месяц.",
        "Annual salary for the employee: USD {money} per year.",
    ),
    (
        "Организация «{org}» подтвердила отрасль: {industry}.",
        "Company: {org} Ltd. Industry: {industry}.",
    ),
    (
        "В открытом реестре для ООО «{org}» указан КПП {kpp}.",
        "Public registry extract for {org} Ltd: Russian KPP {kpp}.",
    ),
    (
        "Открытая карточка ИП: ОГРНИП {reg}.",
        "Public register of sole traders: OGRNIP {reg}.",
    ),
    (
        "Для визы перепишите номер загранпаспорта РФ {travel}.",
        "Russian international passport number: {travel}. Check the visa file.",
    ),
    (
        "Номер иностранного паспорта гостя: {foreign}.",
        "Foreign passport number of the guest: {foreign}.",
    ),
    (
        "Иностранный налоговый номер физлица: {tax}.",
        "Personal foreign tax identification number: {tax}.",
    ),
    (
        "Прикрепление к поликлинике: полис ОМС № {oms}.",
        "Russian compulsory health insurance policy (OMS): {oms}.",
    ),
    (
        "В заявлении указано свидетельство о рождении: {birth}.",
        "Birth certificate series and number: {birth}.",
    ),
    (
        "У владельца изменился номер СТС: {sts}. Это не ПТС.",
        "Vehicle registration certificate (STS): {sts}. Not the title.",
    ),
    (
        "Врач записал диагноз пациента: {health}.",
        "The patient was diagnosed with {health}.",
    ),
    (
        "Сам заявитель указал свою этническую принадлежность: {ethnic}.",
        "The respondent explicitly reported their ethnicity as {ethnic}.",
    ),
    (
        "Участник анкеты сам указал расовую принадлежность: {race}.",
        "Self-reported race of the respondent: {race}.",
    ),
    (
        "В своей анкете участник указал политические взгляды: {politics}.",
        "The respondent described their political views as {politics}.",
    ),
    (
        "Религиозные убеждения заявителя с его слов: {faith}.",
        "The applicant stated their religion as {faith}.",
    ),
    (
        "Мировоззрение участника, поле «философские убеждения»: {belief}.",
        "The respondent gave {belief} as their personal philosophical belief.",
    ),
    (
        "В конфиденциальной анкете взрослый пациент сообщил: {private}.",
        "The adult patient disclosed in a private questionnaire: {private}.",
    ),
    (
        "Для установления личности пользователя сравнили голосовой шаблон {bio}.",
        "The voice template {bio} was used to verify the identity of the speaker.",
    ),
    (
        "Вход по отпечатку: для идентификации предъявлен шаблон {bio}.",
        "Fingerprint template {bio} was matched to identify the visitor.",
    ),
    (
        "Логин сотрудника: {login}. Для уведомлений указан {mail}.",
        "Account name: {login}. Notification email: {mail}.",
    ),
    (
        "Диагностика терминала: IP {ip}, адрес интерфейса {mac}.",
        "Kiosk diagnostics: IP {ip}, MAC {mac}.",
    ),
    (
        "Страница заказа {url} открывается в новой вкладке.",
        "Open the booking page at {url} in a new tab.",
    ),
    (
        "В журнале указали координаты места встречи: {geo}.",
        "The meeting point is at coordinates {geo}.",
    ),
    (
        "Вопрос о диагнозе оставили пустым. Тема занятия: {health}.",
        "Diagnosis field left blank. The seminar covers {health}.",
    ),
    (
        "Отпечаток файла: {hash}. Биометрические данные не собирают.",
        "File fingerprint: {hash}. No biometric samples are stored.",
    ),
    (
        "Срок годности краски: {expiry}. Площадь покрытия: {n} кв. м.",
        "Paint expiry: {expiry}. Coverage: {n} square metres.",
    ),
    (
        "Стоимость подписки {money} рублей в месяц. Это не оплата труда.",
        "Subscription fee: USD {money} per year, not a salary.",
    ),
    (
        "Срок службы прибора {age} лет. Выпуск партии: {date}.",
        "The device is {age} years old. Manufacturing date: {date}.",
    ),
    (
        "Идентификатор грузового места {client}. Не привязан к человеку.",
        "Crate tracking code {client}. It does not identify a customer.",
    ),
    (
        "Дата выдачи пропуска: {date}. Поле даты рождения отсутствует.",
        "Pass issued on {date}. Date of birth not supplied.",
    ),
    (
        "В расписании на {date} курс «{belief}». Участники не зарегистрированы.",
        "A course on {belief} starts on {date}. No participants registered.",
    ),
]


def norm(text):
    t = unicodedata.normalize("NFKC", text).casefold().replace("ё", "е")
    return " ".join(re.sub(r"train[-_]\d+", "", t).split())


def generate(rng, en):
    def pick(ru, eng):
        return rng.choice((eng if en else ru).split("|"))

    def num(n):
        return "".join(rng.choices("0123456789", k=n))

    def word():
        parts = pick(
            "вел|мир|лаш|тир|сар|ник|руч|вол|кед|нор|зал|люм|тур|дал|пих|мал",
            "vel|mir|lan|tor|sar|nic|rus|wel|ked|nor|zen|lum|tal|del|pin|mal",
        )
        return (
            parts
            + pick(
                "ов|ен|ан|ир|ун|ий|ель|ос|ат|ей|ор|ил",
                "ow|en|an|ir|un|ly|el|os|at|ey|or|ill",
            )
        ).capitalize()

    code = num(6)
    login = "demo_" + rng.choice(["fern", "lake", "maple", "kite", "sun"]) + code
    values = dict(
        name=pick(
            "Лев|София|Марк|Дарья|Антон|Алиса|Тимур|Майя|Вера|Нина",
            "Rae|Mae|Jade|Owen|Liam|Maya|Tom|Noel|Eva|Ivy",
        ),
        sur=word() + pick("ов|ин|ский", "ton|ley|ford"),
        mid=rng.choice(["Reed", "Ash", "Jo", "Quinn", "Mae", "Lane", "Ray", "Blair"]),
        city=word() + pick("град|ск|ово", "bury|bridge|port"),
        street=word() + pick("ская|ная", "wood|hill"),
        job=pick(
            "лаборант|реставратор|оператор склада|ведущий механик|корректор|сметчик",
            "curator|editor|lab technician|librarian|mechanic|clerk",
        ),
        org=word() + " " + word(),
        industry=pick(
            "полиграфия|керамика|робототехника|логистика",
            "printing|ceramics|robotics|logistics",
        ),
        age=rng.randrange(18, 89),
        n=rng.randrange(1, 151),
        unit=rng.randrange(1, 421),
        zip="00" + num(4),
        date=f"{rng.randrange(1, 29):02}.{rng.randrange(1, 13):02}.{rng.randrange(1940, 2007)}",
        money=rng.randrange(200, 1900) * 100,
        mail=login + "@sample.invalid",
        login=login,
        url="https://demo.invalid/reservations/" + code,
        kpp="00" + num(7),
        reg="000" + num(12),
        travel="00 " + num(7),
        foreign="ZZX" + code,
        tax="ZZ-" + num(8),
        oms="0000" + num(12),
        birth="II-ЯЯ " + code,
        sts="00 ХХ " + code,
        health=pick(
            "мигрень|поллиноз|астма|анемия|отит",
            "migraine|hay fever|asthma|anaemia|otitis",
        ),
        ethnic=pick("саам|якут|татарин|карел", "Sami|Sakha|Tatar|Karelian"),
        race=pick("смешанная|европеоидная", "mixed|White"),
        politics=pick(
            "либеральные|социал-демократические|консервативные",
            "liberal|social democratic|conservative",
        ),
        faith=pick(
            "буддизм|иудаизм|ислам|православие",
            "Buddhism|Judaism|Islam|Orthodox Christianity",
        ),
        belief=pick(
            "стоицизм|гуманизм|прагматизм|экзистенциализм",
            "Stoicism|humanism|pragmatism|existentialism",
        ),
        private=pick(
            "интимных отношений нет|есть постоянный интимный партнёр",
            "no intimate relationships|one regular intimate partner",
        ),
        bio="MOCK-BIO-" + num(8),
        ip="192.0.2." + str(rng.randrange(1, 255)),
        mac="02:00:00:" + ":".join(num(2) for _ in range(3)),
        geo=f"0.{num(5)}, -0.{num(5)}",
        expiry=f"{rng.randrange(1, 13):02}/{rng.randrange(27, 39)}",
        hash="deadbeef" + num(8),
        client="CL-DEMO-" + code,
    )
    topics = [
        range(0, 7),
        range(7, 15),
        range(15, 21),
        range(21, 30),
        range(30, 34),
        range(34, 42),
    ]
    domain = rng.choices(range(len(topics)), [18, 20, 15, 12, 15, 20])[0]
    pool = list(topics[domain])
    if domain == 3:
        pool = rng.sample(pool, 1) + [2, 7]
    selection = rng.sample(pool, rng.choice([2, 2, 3]))
    title = pick(
        "Уточнение|Заявление|Заметка|Обращение|Архив|Черновик|Проверка|Сводка",
        "Update|Form|Note|Request|Archive|Draft|Check|Summary",
    )
    lines = [SCENES[j][en].format(**values) for j in selection]
    sep = rng.choice(["\n", " ", "\n\n"])
    return title + ":" + sep + sep.join(lines), selection


def main():
    for sub in ("input", "luna", "sol"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    seen = set()
    old = json.loads((PREVIOUS / "manifest.json").read_text())
    for m in old:
        text = (PREVIOUS / "input" / (m["batch"] + ".jsonl")).read_text()
        if dl.digest(text) != m["sha256"]:
            raise ValueError(m["batch"])
        seen.update(norm(json.loads(line)[1]) for line in text.splitlines())
    prior = len(seen)
    rng = random.Random(SEED)
    langs = [False] * 36000 + [True] * 20000
    rng.shuffle(langs)
    patterns = Counter()
    rows = []
    for i, en in enumerate(langs, 1):
        for _ in range(1000):
            text, selection = generate(rng, en)
            key = norm(re.sub(r"^[^:]+:\s*", "", text))
            if norm(text) not in seen and key not in seen:
                seen.update([key, norm(text)])
                break
        else:
            raise ValueError("Diversity exhausted")
        patterns[en, tuple(selection)] += 1
        rows.append((["syn56", i, "en" if en else "ru"], text))
    manifest = []
    for start in range(0, len(rows), 224):
        part = rows[start : start + 224]
        batch = f"{start // 224:03}"
        body = "".join(dl.encode([i, t]) + "\n" for i, (_, t) in enumerate(part, 1))
        dl.publish(OUT / "input" / f"{batch}.jsonl", body, True)
        manifest.append(
            {
                "batch": batch,
                "refs": [ref for ref, _ in part],
                "sha256": dl.digest(body),
            }
        )
    schema = dl.extended_schema()
    info = dict(
        seed=SEED,
        source="original bilingual synthetic scenarios; no external data",
        sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        previous_keys=prior,
        rows=len(rows),
        patterns=len(patterns),
        max_pattern=max(patterns.values()),
    )
    for name, obj in [
        ("schema", schema),
        ("labels", dict(enumerate(schema, 1))),
        ("manifest", manifest),
        ("provenance", info),
    ]:
        dl.publish(OUT / (name + ".json"), dl.encode(obj), True)
    print(info)


if __name__ == "__main__":
    main()
