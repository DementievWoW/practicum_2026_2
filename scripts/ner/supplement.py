"""Pin additional distinct bilingual synthetic texts and verify unique paired inputs."""

import json
import random
from collections import Counter
from pathlib import Path

import dual_label as dl
from synthetic56 import OUT, PREVIOUS, norm


def prepare():
    rng = random.Random(314159)
    cases = [
        (
            "Курьеру нужен подъезд. Привезите к дому по адресу: ул. {street}, д. {n}, кв. {a}.",
            "Use the side entrance at {n} {street} Street, Apt {a}. Ring twice.",
        ),
        (
            "По поводу замены пропуска обратитесь по адресу {mail}. Подпись не требуется.",
            "Send the lost pass form to {mail}. No signature is required.",
        ),
        (
            "При записи на экскурсию вместо даты рождения посетителя внесли дату печати билета {date}.",
            "The ticket was printed on {date}. The visitor did not supply a date of birth.",
        ),
        (
            "Стаж у сотрудника {n} мес. В графе «ID клиента» стоит {client}.",
            "The employee has worked here for {n} months. Customer ID on file: {client}.",
        ),
        (
            "Для возврата отправления нужен индекс {zip}. Больше данных об отправителе нет.",
            "Use postal code {zip} for the return. The sender left no other address.",
        ),
        (
            "Ошибку на странице {url} уже исправили. Обновите закладку.",
            "Please update your bookmark. The page at {url} has moved.",
        ),
        (
            "Встречу перенесли на {date}. Возраст участника: {age} лет.",
            "The appointment moved to {date}. The participant is {age} years old.",
        ),
        (
            "Уведомления отключены для логина {login}. Подтвердите смену канала.",
            "Notifications are off for username {login}. Confirm the new channel.",
        ),
        (
            "Этот номер относится к партии товара: {serial}, а не к клиенту.",
            "This reference belongs to a shipment, not a person: {serial}.",
        ),
    ]
    seen = set()
    for folder in (PREVIOUS, OUT):
        for m in json.loads((folder / "manifest.json").read_text()):
            data = (folder / "input" / (m["batch"] + ".jsonl")).read_text()
            if dl.digest(data) != m["sha256"]:
                raise ValueError(m["batch"])
            seen.update(norm(json.loads(line)[1]) for line in data.splitlines())
    needed = 100000 - len(seen)
    assert needed == 4422
    rows = []
    while len(rows) < needed:
        en = len(rows) % 2
        code = rng.randrange(100000, 1000000)
        name = rng.choice(
            ("Willow", "Sedge", "Dale", "Meadow")
            if en
            else ("Ветровая", "Речная", "Сосновая", "Озёрная")
        )
        t = rng.choice(cases)[en].format(
            street=name,
            n=rng.randrange(1, 151),
            a=rng.randrange(1, 401),
            mail=f"pass{code}@museum.invalid",
            client=f"DEMO-R-{code}",
            login=f"visitor_{code}",
            zip=f"{code}",
            serial=f"BOX-{code}",
            url=f"https://museum.invalid/hall/{code}",
            date=f"{rng.randrange(1, 29):02}.{rng.randrange(1, 13):02}.{rng.randrange(2027, 2031)}",
            age=rng.randrange(18, 89),
        )
        if norm(t) not in seen:
            seen.add(norm(t))
            rows.append((["extra", len(rows) + 1, "en" if en else "ru"], t))
    rng.shuffle(rows)
    manifest = []
    for start in range(0, len(rows), 224):
        name = str(250 + start // 224)
        chunk = rows[start : start + 224]
        body = "".join(dl.encode([i, t]) + "\n" for i, (_, t) in enumerate(chunk, 1))
        dl.publish(OUT / "input" / f"{name}.jsonl", body, True)
        manifest.append(
            {"batch": name, "sha256": dl.digest(body), "refs": [r for r, _ in chunk]}
        )
    dl.publish(OUT / "supplement.json", dl.encode(manifest), True)
    dl.publish(
        OUT / "supplement-source.json",
        dl.encode(
            {
                "seed": 314159,
                "generator": dl.digest(Path(__file__).read_text()),
                "languages": Counter(r[2] for r, _ in rows),
            }
        ),
        True,
    )
    print(len(seen), len(rows), len(chunk))


if __name__ == "__main__":
    prepare()
