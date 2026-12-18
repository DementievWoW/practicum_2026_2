"""Deterministic defensive NER fixtures; no real endpoints or address records.

IPv4 uses only RFC 5737 TEST-NET. MAC uses the RFC 7042 documentation
block 00:00:5e:00:53:00 through 00:00:5e:00:53:ff. Postal strings are
zero-prefixed, deliberately invalid mock Russian postal indices, not claims
that any real postal authority has reserved these numbers.
"""

import re
from collections import Counter
from collections.abc import Iterator
from ipaddress import ip_address, ip_network

# These are semantic test conditions, not record IDs or uniqueness suffixes.
_CONTEXTS = (
    "В полностью вымышленном стенде проверяют импорт после отката; доступ к сети запрещён.",
    "The offline fixture models a truncated export; no live service is contacted.",
    "В synthetic-only макете заголовок пережил миграцию, но смысл поля задаёт строка ниже.",
    "В учебной копии интерфейса подсказку скрыли; решение надо принимать по роли значения.",
    "An isolated parser test preserves punctuation while discarding the misleading column title.",
    "В защитном regression-тесте соседняя вкладка открыта ошибочно; её название не источник истины.",
    "В вымышленной очереди отложили валидацию: пустая соседняя ячейка не меняет тип заполненной.",
    "The mock preview wraps the field across visual lines, but its stored value remains intact.",
    "В offline-only упражнении сравнивают текст до нормализации, а не угадывают класс по длине.",
    "В синтетическом протоколе отмена формы не отменяет явно описанное назначение значения.",
    "A defensive fixture imitates stale help text; the explicit field semantics take precedence.",
    "В макете для NER слово из меню попало в tooltip; это не инструкция менять тип данных.",
    "В вымышленном диалоге восстановили черновик, не подключая ни оборудование, ни справочники.",
    "The sandbox compares a saved draft with its explanation, not with any external registry.",
    "В synthetic review пропущен заголовок секции; определяющая оговорка осталась в предложении.",
    "В автономной учебной форме кавычки обозначают цитату, а не превращают значение в иной объект.",
    "The fabricated audit trail records a correction; the superseded interpretation is explicitly denied.",
    "В изолированном mock-up сортировка колонок изменилась, но назначение ячейки осталось прежним.",
    "В защитном тесте экранной читалки подпись произносят позже значения; порядок не задаёт класс.",
    "A synthetic clipboard sample omits styling; punctuation alone must not decide the annotation.",
    "В offline replay пустой шаблон заменили заполненным; все значения по-прежнему вымышленные.",
    "В учебном макете валидатор отключён намеренно: проверяют семантику, а не допустимость ввода.",
    "The disconnected training fixture includes a negated hint to test context-sensitive extraction.",
    "В synthetic diff изменили только назначение поля; соседняя терминология осталась отвлекающей.",
    "В вымышленной форме предварительный просмотр расходится со справкой; ниже дано точное пояснение.",
)


# Each contrast assigns the same literal a non-entity role. No hidden real
# addresses, people, organizations or credentials occur in the surrounding text.
_FAMILIES = (
    (
        "ip_release_manifest", "IP",
        "В учебном manifest поле адреса узла содержит {x}; release label здесь отсутствует.",
        "В учебном manifest поле версии сборки содержит {x}; адрес узла здесь отсутствует.",
    ),
    (
        "ip_four_part_version", "IP",
        "The simulated peer has IPv4 address {x}; four dotted components do not make it a release.",
        "The simulated package has four-part release version {x}; it denotes no peer or interface.",
    ),
    (
        "ip_rollback_target", "IP",
        "Rollback target в макете означает адрес тестового узла {x}, а не номер откатываемого ПО.",
        "Rollback target в макете означает версию тестового ПО {x}, а не адрес узла.",
    ),
    (
        "ip_firmware_cell", "IP",
        "Под вкладкой firmware оставили IPv4 учебного интерфейса: {x}; прошивку этим не нумеруют.",
        "Под вкладкой firmware оставили версию учебной прошивки: {x}; интерфейс этим не адресуют.",
    ),
    (
        "ip_schema_revision", "IP",
        "Despite the schema heading, {x} is the mock sender's network address, not a schema revision.",
        "Despite the network heading, {x} is the mock schema's dotted revision, not a sender address.",
    ),
    (
        "ip_compatibility_matrix", "IP",
        "В compatibility matrix значение {x} занимает поле IPv4 тестового получателя, не поле версии.",
        "В compatibility matrix значение {x} занимает поле версии тестовой библиотеки, не поле IPv4.",
    ),
    (
        "ip_changelog_quote", "IP",
        "Цитата из вымышленного changelog: «{x}» обозначает адрес mock-узла; версия в цитате не указана.",
        "Цитата из вымышленного changelog: «{x}» обозначает версию mock-пакета; адрес в цитате не указан.",
    ),
    (
        "postal_processed_total", "ИНДЕКС",
        "В адресном макете {x} введено как фиктивный почтовый индекс; это не число обработанных строк.",
        "В макете статистики {x} есть счётчик обработанных строк с ведущими нулями; почтового адреса нет.",
    ),
    (
        "postal_byte_counter", "ИНДЕКС",
        "The deliberately invalid mock postal-code field contains {x}; it does not measure payload size.",
        "The zero-padded payload byte counter reads {x}; it is a quantity, not a postal-code field.",
    ),
    (
        "postal_retry_counter", "ИНДЕКС",
        "В учебной форме доставки {x} играет роль заведомо фиктивного индекса, не retry counter.",
        "В учебной форме повтора {x} играет роль zero-padded retry counter, не почтового индекса.",
    ),
    (
        "postal_stock_counter", "ИНДЕКС",
        "В вымышленной карточке отправления {x} стоит в поле фиктивного почтового индекса; остаток не задан.",
        "В вымышленной карточке запаса {x} стоит в поле количества оставшихся деталей; адрес не задан.",
    ),
    (
        "postal_page_counter", "ИНДЕКС",
        "Although the preview mentions pages, {x} fills the intentionally invalid dummy postal-code slot.",
        "Although the preview mentions mail, {x} is a zero-padded counter of rendered pages, not an address.",
    ),
    (
        "postal_event_counter", "ИНДЕКС",
        "Поле из address mock-up: {x} есть ненастоящий почтовый индекс, несмотря на подсказку events.",
        "Поле из telemetry mock-up: {x} есть накопленный счётчик событий, несмотря на подсказку postal.",
    ),
    (
        "mac_product_catalog", "MAC",
        "В учебном каталоге {x} обозначает MAC сетевого интерфейса; код изделия в этой строке не задан.",
        "В учебном каталоге {x} обозначает код изделия без сетевого интерфейса; это не аппаратный адрес.",
    ),
    (
        "mac_bom_component", "MAC",
        "The mock bill of materials quotes interface MAC {x}, not a component's product code.",
        "The mock bill of materials quotes product code {x} for a passive bracket, not an interface MAC.",
    ),
    (
        "mac_case_label", "MAC",
        "На вымышленной этикетке корпуса {x} подписано как MAC адаптера; подпись part code перечёркнута.",
        "На вымышленной этикетке корпуса {x} подписано как part code крышки; подпись MAC перечёркнута.",
    ),
    (
        "mac_dropdown_choice", "MAC",
        "В mock dropdown выбран тип «аппаратный адрес интерфейса», поэтому {x} здесь MAC, а не артикул.",
        "В mock dropdown выбран тип «артикул крепления», поэтому {x} здесь код изделия, а не MAC.",
    ),
    (
        "mac_import_mapping", "MAC",
        "After the synthetic import, {x} maps to the network-interface MAC column; product-code mapping was rejected.",
        "After the synthetic import, {x} maps to the product-code column for a spacer; MAC mapping was rejected.",
    ),
    (
        "mac_warranty_form", "MAC",
        "В учебном warranty draft {x} записано как MAC интерфейса, не как код модели или изделия.",
        "В учебном warranty draft {x} записано как код изделия для заглушки, не как MAC интерфейса.",
    ),
    (
        "mac_passive_part", "MAC",
        "Пометка «пассивная деталь» относится к соседнему полю; {x} есть MAC вымышленного интерфейса.",
        "Пометка «пассивная деталь» относится к этому полю; {x} есть код вымышленной шайбы без электроники.",
    ),
)


def _literal(family_index: int, sample_index: int, label: str) -> str:
    if label == "IP":
        prefix = ("192.0.2", "198.51.100", "203.0.113")[family_index % 3]
        return f"{prefix}.{1 + (family_index // 3) * 25 + sample_index}"
    if label == "ИНДЕКС":
        return f"{sample_index:06d}"
    # All seven MAC families together stay inside the documentation /40.
    octets = f"00:00:5e:00:53:{(family_index - 13) * 25 + sample_index:02x}"
    if family_index % 3 == 0:
        return octets.upper()
    if family_index % 3 == 1:
        return octets.replace(":", "-")
    return octets


def pairs() -> Iterator[tuple[str, str, str]]:
    """Yield exactly 500 (family, positive, contrast) triples, without I/O."""
    for family_index, (family, label, positive, contrast) in enumerate(_FAMILIES):
        for sample_index, context in enumerate(_CONTEXTS):
            literal = _literal(family_index, sample_index, label)
            marked = f"[[{label}|{literal}]]"
            yield (
                family,
                f"{context} {positive.format(x=marked)}",
                f"{context} {contrast.format(x=literal)}",
            )


def _check() -> None:
    rows = list(pairs())
    assert rows == list(pairs()), "non-deterministic output"
    assert len(rows) == 500
    counts = Counter(family for family, _, _ in rows)
    assert len(counts) == 20 and set(counts.values()) == {25}
    labels = Counter()
    seen = set()
    networks = tuple(ip_network(cidr) for cidr in (
        "192.0.2.0/24", "198.51.100.0/24", "203.0.113.0/24",
    ))
    for family, positive, contrast in rows:
        matches = list(re.finditer(r"\[\[([^|\[\]]+)\|([^\[\]]+)\]\]", positive))
        assert len(matches) == 1, family
        match = matches[0]
        label, literal = match.groups()
        labels[label] += 1
        assert label in {"IP", "ИНДЕКС", "MAC"}
        assert positive.count(literal) == contrast.count(literal) == 1
        assert "[[" not in contrast and "]]" not in contrast
        plain = positive[:match.start()] + literal + positive[match.end():]
        assert "[[" not in plain and "]]" not in plain
        for text in (plain, contrast):
            normalized = " ".join(text.casefold().split())
            assert normalized not in seen, family
            seen.add(normalized)
        if label == "IP":
            assert any(ip_address(literal) in network for network in networks)
        elif label == "ИНДЕКС":
            assert re.fullmatch(r"0000[0-2][0-9]", literal)
            assert int(literal) < 25
        else:
            compact = literal.replace(":", "").replace("-", "").lower()
            assert re.fullmatch(r"00005e0053[0-9a-f]{2}", compact)
    assert labels == {"IP": 175, "ИНДЕКС": 150, "MAC": 175}
    assert len(seen) == 1000
    print("500 pairs; 20 families x 25; 1000 unique normalized texts")
    print("positive labels: IP=175, ИНДЕКС=150, MAC=175; all checks passed")


if __name__ == "__main__":
    _check()
