"""Deterministic, wholly fictional payment-context hard contrasts.

No value is sourced from, assigned to, or usable with a real payment card.
Run this module directly to check the corpus contract using only the stdlib.
"""

import re
from collections import Counter
from collections.abc import Iterator

# Each frame applies equally to both sides; no sample identifiers enter texts.
_FRAMES = (
    ("В полностью выдуманной учебной сцене редактор оставил такую реплику: «", "»; любые совпадения значений случайны, действующих платёжных средств здесь нет."),
    ("Это сочинённый с нуля диалог для макета без связи с реальными картами: «", "»; исправлять требуется смысл поля, а не его типографику."),
    ("В синтетическом упражнении, где все значения придуманы и ничему не присвоены, читаем: «", "»; заголовок соседней вкладки не служит доказательством."),
    ("Для вымышленного интерфейса без настоящих реквизитов написали: «", "»; подсказку следует понимать вместе с оговоркой, а не отдельно от неё."),
    ("В придуманной расшифровке репетиции, не связанной ни с одной настоящей картой: «", "»; цитата передаёт окончательное уточнение, а не первую догадку."),
    ("Учебный макет использует только сочинённые значения и никаких реальных платёжных средств: «", "»; перенос строки не меняет назначения записи."),
    ("В целиком выдуманной заметке для проверки контекста сказано: «", "»; это не сведения о клиенте и не действующие реквизиты."),
    ("Автор синтетического диалога, в котором нет реальных карт, уточнил: «", "»; кавычки вокруг реплики не превращают её в название поля."),
    ("В придуманном учебном сценарии без каких-либо действующих реквизитов: «", "»; решающим остаётся пояснение после возражения."),
    ("In a wholly invented training scene with no real card association, the editor writes: '", "'; interpret the correction rather than the nearby heading."),
    ("This hand-written fictional mockup uses made-up, unassigned values only: '", "'; nothing here belongs to a working payment instrument."),
    ("A synthetic rehearsal, unrelated to any actual card, contains this clarification: '", "'; a shared screen does not imply a shared purpose."),
    ("For a fictional interface with no live credentials, the reviewer retained: '", "'; the final clause overrides the initial guess."),
    ("All values in this invented exercise are fabricated and unassigned: '", "'; read the explanation, not merely the shape of the characters."),
    ("The imaginary support rehearsal explicitly excludes real payment details: '", "'; the surrounding quotation is dialogue, not a field label."),
    ("In an authored demo with no connection to real cards, the note says: '", "'; visual alignment alone cannot determine what the entry means."),
    ("An entirely fictional annotation exercise supplies this sentence: '", "'; its values are invented, not credentials for any actual payment card."),
    ("Synthetic scene: все значения выдуманы, привязки к настоящим картам нет. Реплика: «", "»; please follow the semantic correction, not the layout."),
    ("Для invented mockup без реальных реквизитов оставили текст: «", "»; the neighbouring panel is deliberately misleading."),
    ("No live payment data: это полностью сочинённая учебная сцена. В ней сказано: «", "»; название вкладки не отменяет уточнение."),
    ("В fictional rehearsal используются только придуманные неприсвоенные значения: «", "»; no actual card or customer is involved."),
    ("Made-up example, без связи с реальными картами: «", "»; разметка должна учитывать назначение, not character count."),
    ("В синтетической сцене all values are invented and unassigned: «", "»; ни одного действующего платёжного средства за репликой нет."),
    ("Training-only dialogue без настоящих реквизитов: «", "»; это авторская выдумка, and the qualification is intentional."),
    ("Для полностью выдуманной проверки, unrelated to real cards, записано: «", "»; одинаковый шрифт не означает одинаковый смысл."),
)


# family, target class, positive template, contrast class (or None), contrast.
# Braces identify the single shared literal, not a real-world credential.
_FAMILIES = (
    (
        "expiry_food", "КАРТА_СРОК",
        "Не доверяй картинке с упаковкой: {x} — окончание действия банковской карты в макете, а не срок годности еды.",
        None,
        "Не доверяй картинке с банковской картой: {x} — срок годности еды в макете, а не окончание действия карты.",
    ),
    (
        "expiry_cosmetics", "КАРТА_СРОК",
        "The cosmetics panel is only a backdrop; {x} belongs to the dummy bank card's valid-through field, not the cream's shelf life.",
        None,
        "The card panel is only a backdrop; {x} belongs to the dummy cream's best-before field, not the bank card's validity.",
    ),
    (
        "expiry_filter", "КАРТА_СРОК",
        "Хотя рядом нарисован сменный фильтр, valid thru {x} относится именно к выдуманной банковской карте; ресурс фильтра здесь не указан.",
        None,
        "Хотя рядом нарисована банковская карта, replace by {x} относится именно к выдуманному сменному фильтру; срок карты здесь не указан.",
    ),
    (
        "expiry_paint", "КАРТА_СРОК",
        "После слов о краске следует поправка: {x} обозначает месяц и год истечения банковской карты, не хранения банки.",
        None,
        "После слов о банковской карте следует поправка: {x} обозначает месяц и год окончания хранения краски, не действия карты.",
    ),
    (
        "expiry_battery", "КАРТА_СРОК",
        "Do not carry the battery label into the payment field: the fictional bank card expires {x}; battery storage is a separate matter.",
        None,
        "Do not carry the payment label into the battery field: the fictional battery's storage life ends {x}; bank card expiry is a separate matter.",
    ),
    (
        "expiry_glue", "КАРТА_СРОК",
        "В split view строка {x} означает срок действия макетной банковской карты, despite the glue tube preview, а не годность клея.",
        None,
        "В split view строка {x} означает срок годности макетного клея, despite the bank card preview, а не действие банковской карты.",
    ),
    (
        "expiry_seeds", "КАРТА_СРОК",
        "Подпись о семенах зачеркнули словами: читать {x} как окончание действия банковской карты; к всхожести запись отношения не имеет.",
        None,
        "Подпись о банковской карте зачеркнули словами: читать {x} как конец срока годности семян; к действию карты запись отношения не имеет.",
    ),
    (
        "expiry_sealant", "КАРТА_СРОК",
        "Despite the sealant illustration, the corrected caption says bank card valid through {x}, not product usable until.",
        None,
        "Despite the bank card illustration, the corrected caption says sealant usable until {x}, not bank card valid through.",
    ),
    (
        "pin_sms", "КАРТА_PIN",
        "Слово SMS здесь осталось от старой подсказки: {x} — постоянный PIN выдуманной банковской карты, не одноразовое подтверждение.",
        None,
        "Слово PIN здесь осталось от старой подсказки: {x} — одноразовое подтверждение из выдуманного SMS, не PIN банковской карты.",
    ),
    (
        "pin_push", "КАРТА_PIN",
        "The notification mockup is misleading: {x} is the fictional bank card's persistent PIN, not the one-use approval code displayed in a push.",
        None,
        "The card mockup is misleading: {x} is the fictional push notification's one-use approval code, not a persistent bank card PIN.",
    ),
    (
        "pin_locker", "КАРТА_PIN",
        "Не выбирай шкаф по этой записи: {x} — card PIN в выдуманном платёжном макете, whereas the locker number is omitted.",
        None,
        "Не вводи эту запись как card PIN: {x} — номер шкафа в выдуманной раздевалке, whereas the payment field is empty.",
    ),
    (
        "pin_spare_part", "КАРТА_PIN",
        "Редактор отверг версию о детали: {x} следует читать как PIN банковской карты в макете, а не как номер запасного элемента.",
        None,
        "Редактор отверг версию о платеже: {x} следует читать как номер запасного элемента в макете, а не как PIN банковской карты.",
    ),
    (
        "pin_queue", "КАРТА_PIN",
        "Although a queue ticket is pictured, {x} is the dummy bank card PIN; it does not determine anyone's place in line.",
        None,
        "Although a bank card is pictured, {x} is the dummy queue ticket number; it is not the card's PIN.",
    ),
    (
        "pin_cvv", "КАРТА_PIN",
        "В imaginary payment form исправлено назначение: {x} — PIN банковской карты, not its four-digit card verification value.",
        "КАРТА_CVV",
        "В imaginary payment form исправлено назначение: {x} — четырёхзначный card verification value банковской карты, not its PIN.",
    ),
    (
        "cvv_email_otp", "КАРТА_CVV",
        "Упоминание письма не относится к полю: {x} — CVV выдуманной банковской карты, а не одноразовый код из почты.",
        None,
        "Упоминание CVV не относится к полю: {x} — одноразовый код из выдуманного письма, а не проверочный код банковской карты.",
    ),
    (
        "cvv_locker", "КАРТА_CVV",
        "Ignore the changing-room sketch: {x} is the invented bank card's CVC, not the number painted on a locker door.",
        None,
        "Ignore the bank-card sketch: {x} is the invented locker-door number, not the bank card's CVC.",
    ),
    (
        "cvv_product_batch", "КАРТА_CVV",
        "Batch label рядом лишь для сравнения: {x} обозначает CVV банковской карты в макете, не номер партии товара.",
        None,
        "CVV label рядом лишь для сравнения: {x} обозначает номер партии товара в макете, не проверочный код банковской карты.",
    ),
    (
        "cvv_collection_otp", "КАРТА_CVV",
        "Здесь не получают посылку: {x} — CVC выдуманной банковской карты; одноразовый код выдачи в этой реплике отсутствует.",
        None,
        "Здесь не проверяют банковскую карту: {x} — выдуманный одноразовый код выдачи посылки; CVC в этой реплике отсутствует.",
    ),
    (
        "cvv_page", "КАРТА_CVV",
        "The page reference was a false lead: {x} denotes the fictional bank card's CVV, not a page in the assembly booklet.",
        None,
        "The CVV reference was a false lead: {x} denotes a page in the fictional assembly booklet, not a bank card verification value.",
    ),
    (
        "cvv_password", "КАРТА_CVV",
        "Не путать с login form: {x} — CVV выдуманной банковской карты, а не пароль локальной учебной учётной записи.",
        "ПАРОЛЬ",
        "Не путать с payment form: {x} — пароль локальной выдуманной учебной учётной записи, а не CVV банковской карты.",
    ),
)


def pairs() -> Iterator[tuple[str, str, str]]:
    """Yield exactly twenty semantic families of twenty-five paired texts."""
    for family_index, (family, label, positive, other_label, contrast) in enumerate(_FAMILIES):
        for variant, (prefix, suffix) in enumerate(_FRAMES):
            if label == "КАРТА_СРОК":
                # Plausible month/year syntax, invented independently of cards.
                value = f"{variant % 12 + 1:02d}/{41 + family_index * 3 + variant // 12:02d}"
            elif label == "КАРТА_PIN":
                value = str(6100 + (family_index - 8) * 31 + variant)
            else:
                value = str(310 + (family_index - 14) * 31 + variant)
            marked = f"[[{label}|{value}]]"
            other = f"[[{other_label}|{value}]]" if other_label else value
            yield (
                family,
                prefix + positive.format(x=marked) + suffix,
                prefix + contrast.format(x=other) + suffix,
            )


def _check() -> None:
    rows = list(pairs())
    assert rows == list(pairs()), "Generation must be deterministic"
    assert len(rows) == 500
    counts = Counter(family for family, _, _ in rows)
    assert len(counts) == 20 and set(counts.values()) == {25}
    annotations = re.compile(r"\[\[([^|\[\]]+)\|([^\[\]]+)\]\]")
    allowed = {"КАРТА_СРОК", "КАРТА_PIN", "КАРТА_CVV", "ПАРОЛЬ"}
    unique = set()
    for family, positive, contrast in rows:
        assert all(isinstance(item, str) for item in (family, positive, contrast))
        targets = annotations.findall(positive)
        assert len(targets) == 1
        label, value = targets[0]
        assert label in allowed
        assert positive.count(value) == contrast.count(value) == 1
        others = annotations.findall(contrast)
        assert not others or (len(others) == 1 and others[0][0] != label)
        for text in (positive, contrast):
            for entity_label, _ in annotations.findall(text):
                assert entity_label in allowed
            plain = annotations.sub(lambda match: match[2], text)
            assert "[[" not in plain and "]]" not in plain
            # Also check uniqueness after removing the annotation syntax.
            normalized = " ".join(plain.casefold().split())
            assert normalized not in unique, (family, normalized)
            unique.add(normalized)
    assert len(unique) == 1000
    print("500 pairs; 20 families x 25; 1000 unique texts; deterministic; annotations checked")


if __name__ == "__main__":
    _check()
