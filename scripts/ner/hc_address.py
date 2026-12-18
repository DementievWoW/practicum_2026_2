"""Synthetic address-city, birthplace and geographic-role hard contrasts."""

import re
from collections import Counter

# Invented names only; spaces, hyphens and script switches belong to the span.
_PLACES = (
    "Тихие Лунолесья",
    "Новый Искросвод",
    "Верхняя Мглозаводь",
    "Малые Янтароключи",
    "Северная Облакозаводь",
    "Большой Листозвон",
    "Старый Снегосвет",
    "Нижние Ветрокупы",
    "Светло-Мшистая Заводь",
    "Заозёрный Шелестоград",
    "Upper Mothglass",
    "Little Emberquay",
    "New Fernwhistle",
    "Old Thistlemere",
    "Lower Cloudspindle",
    "Silver Moss Reach",
    "North Lanternhollow",
    "Quiet Cinder Vale",
    "West Petal-Ferry",
    "Moonweaver's Rest",
    "Новая Fern Заводь",
    "Upper Туманолесье",
    "Малый Cloud Причал",
    "North Искрозвон",
    "Старая Moss Долина",
)

# Each family changes the semantic role, never just the spelling of a name.
# Templates contain full annotation for incidental entities as well.
_FAMILIES = (
    (
        "ru_delivery_vs_birth", "ГОРОД", "МЕСТО_РОЖДЕНИЯ",
        "В учебной анкете адрес доставки: населённый пункт {target}; улицу ещё не выбрали. Это не сведения о рождении.",
        "В учебной анкете место рождения: {target}; адрес доставки ещё не выбрали. Это не адресный населённый пункт.",
    ),
    (
        "en_residence_vs_birth", "ГОРОД", "МЕСТО_РОЖДЕНИЯ",
        "Synthetic intake: current residential address, city = {target}. The birthplace field remains empty, despite the imported heading.",
        "Synthetic intake: birthplace = {target}. The residential address remains empty, despite the imported heading.",
    ),
    (
        "mixed_shipping_vs_birth", "ГОРОД", "МЕСТО_РОЖДЕНИЯ",
        "Не верь старому label 'born in': после исправления {target} стоит в shipping address / город получателя, а рождение не указано.",
        "Не верь старому label 'shipping address': после исправления {target} стоит в born in / место рождения, а доставка не указана.",
    ),
    (
        "ru_registration_vs_route", "ГОРОД", "МЕСТОПОЛОЖЕНИЕ",
        "Макет заявления: {target} вписан как город в адресе регистрации; маршрут поездки в заявлении отсутствует.",
        "Макет заявления: {target} упомянут как город на маршруте поездки; адрес регистрации в заявлении отсутствует.",
    ),
    (
        "en_billing_vs_weather", "ГОРОД", "МЕСТОПОЛОЖЕНИЕ",
        "In this fictional checkout, {target} is the city component of the billing address, not the location of a weather report.",
        "In this fictional bulletin, {target} is the location of a weather report, not a component of any billing address.",
    ),
    (
        "mixed_return_vs_map", "ГОРОД", "МЕСТОПОЛОЖЕНИЕ",
        "Return form, не карта: {target} — населённый пункт в обратном почтовом адресе; никаких координат здесь нет.",
        "Map note, не форма: {target} — населённый пункт, отмеченный на учебной карте; никакого почтового адреса здесь нет.",
    ),
    (
        "ru_city_column_vs_region", "ГОРОД", "МЕСТОПОЛОЖЕНИЕ",
        "В вымышленном адресном справочнике поле «Город» содержит {target}; поле региона оставлено пустым, название берётся целиком.",
        "В вымышленном адресном справочнике поле «Регион» содержит {target}; поле города оставлено пустым, название берётся целиком.",
    ),
    (
        "en_city_vs_country", "ГОРОД", "СТРАНА",
        "Fictional address editor: {target} is the complete value under City; Country is blank. Do not infer the role from the name.",
        "Fictional address editor: {target} is the complete value under Country; City is blank. Do not infer the role from the name.",
    ),
    (
        "mixed_city_vs_street", "ГОРОД", "УЛИЦА",
        "В тестовом address block значение {target} перенесено в поле «Город»; street теперь пустое, старое назначение отменено.",
        "В тестовом address block значение {target} перенесено в поле «Улица»; city теперь пустое, старое назначение отменено.",
    ),
    (
        "ru_address_vs_ui_phrase", "ГОРОД", None,
        "В макете адресной формы {target} — заполненное значение поля города, а не текст кнопки; адрес пока без улицы.",
        "В макете интерфейса «{target}» — произвольная надпись на кнопке, не название места; адресная форма целиком пуста.",
    ),
    (
        "en_city_vs_passphrase", "ГОРОД", "ПАРОЛЬ",
        "Sandbox correction: {target} is now the address city value, not a credential. The password box was cleared before export.",
        "Sandbox correction: {target} is now the exact account password, not a place. The address city box was cleared before export.",
    ),
    (
        "mixed_city_vs_account", "ГОРОД", "ЛОГИН",
        "Учебная migration: {target} сохранено как city в адресе, не как account login; пробелы являются частью названия.",
        "Учебная migration: {target} сохранено как account login, не как city в адресе; система разрешает пробелы в логине.",
    ),
    (
        "ru_birth_vs_residence", "МЕСТО_РОЖДЕНИЯ", "ГОРОД",
        "После сверки учебной карточки {target} означает именно место рождения; город проживания указан отдельно: [[ГОРОД|Дальний Пухосвод]].",
        "После сверки учебной карточки {target} означает именно город в адресе проживания; место рождения указано отдельно: [[МЕСТО_РОЖДЕНИЯ|Дальний Пухосвод]].",
    ),
    (
        "en_birth_vs_conference", "МЕСТО_РОЖДЕНИЯ", "МЕСТОПОЛОЖЕНИЕ",
        "The invented biography says the subject was born in {target}; the conference took place elsewhere. This is a birthplace, not an address.",
        "The invented biography says the subject attended a conference in {target}; the subject was born elsewhere. No address is provided.",
    ),
    (
        "mixed_birth_vs_country", "МЕСТО_РОЖДЕНИЯ", "СТРАНА",
        "В synthetic profile {target} — полное значение place of birth; это вымышленная страна рождения, citizenship не заполнено.",
        "В synthetic profile {target} — полное значение citizenship; это вымышленная страна гражданства, place of birth не заполнено.",
    ),
    (
        "ru_landscape_vs_city", "МЕСТОПОЛОЖЕНИЕ", "ГОРОД",
        "В учебной заметке {target} назван как географическая точка прогулки; это не адрес. Город адресата: [[ГОРОД|Белый Шорохолес]].",
        "В учебной заметке {target} назван как город в адресе получателя; это не маршрут. Место прогулки: [[МЕСТОПОЛОЖЕНИЕ|Белый Шорохолес]].",
    ),
    (
        "en_region_vs_birth", "МЕСТОПОЛОЖЕНИЕ", "МЕСТО_РОЖДЕНИЯ",
        "Fictional record revision: {target} is the region component of the mailing address; no birth information survives this revision.",
        "Fictional record revision: {target} is the region where the subject was born; no mailing address survives this revision.",
    ),
    (
        "mixed_address_vs_organization", "ГОРОД", "ОРГАНИЗАЦИЯ",
        "После ручной правки {target} — city адреса учебного получателя; это топоним, не company name, поле организации пусто.",
        "После ручной правки {target} — полное company name вымышленного юридического лица; это не топоним, поле города пусто.",
    ),
    (
        "ru_birth_vs_editorial_phrase", "МЕСТО_РОЖДЕНИЯ", None,
        "Редактор учебной биографии уточнил: {target} — населённый пункт, где родился персонаж; это не название главы.",
        "Редактор учебного текста уточнил: «{target}» — придуманное название главы о звуках, не место и не биографический факт.",
    ),
    (
        "en_geography_vs_literal", "МЕСТОПОЛОЖЕНИЕ", None,
        "In the invented travel dialogue, {target} denotes a valley seen from afar, not an address city; the entire multiword name denotes one place.",
        "In the tokenizer exercise, '{target}' is an arbitrary string assembled from word tiles; it denotes no place, person, organization or credential.",
    ),
)


def pairs():
    """Yield exactly 500 deterministic (family, positive, contrast) triples."""
    for family, positive_class, contrast_class, positive, contrast in _FAMILIES:
        for literal in _PLACES:
            positive_target = f"[[{positive_class}|{literal}]]"
            contrast_target = (
                f"[[{contrast_class}|{literal}]]" if contrast_class else literal
            )
            yield (
                family,
                positive.format(target=positive_target),
                contrast.format(target=contrast_target),
            )


def _check():
    """Check counts, target role changes, complete markup and uniqueness."""
    rows = list(pairs())
    assert rows == list(pairs()), "Non-deterministic output"
    assert len(rows) == 500
    counts = Counter(family for family, _, _ in rows)
    assert len(counts) == 20 and set(counts.values()) == {25}
    assert len(set(_PLACES)) == 25
    annotation = re.compile(r"\[\[([^|\[\]]+)\|([^\[\]]+)\]\]")
    allowed = {
        "ГОРОД", "МЕСТО_РОЖДЕНИЯ", "МЕСТОПОЛОЖЕНИЕ", "СТРАНА",
        "УЛИЦА", "ПАРОЛЬ", "ЛОГИН", "ОРГАНИЗАЦИЯ",
    }
    seen = set()
    plain_seen = set()
    for row_index, (family, positive, contrast) in enumerate(rows):
        spec = _FAMILIES[row_index // len(_PLACES)]
        literal = _PLACES[row_index % len(_PLACES)]
        assert family == spec[0] and spec[1] != spec[2]
        assert all(isinstance(value, str) for value in (family, positive, contrast))
        for text, expected_class in ((positive, spec[1]), (contrast, spec[2])):
            assert text.count(literal) == 1, (family, literal)
            spans = annotation.findall(text)
            assert all(label in allowed for label, _ in spans)
            target_labels = [label for label, value in spans if value == literal]
            assert target_labels == ([expected_class] if expected_class else [])
            plain = annotation.sub(lambda match: match[2], text)
            assert "[[" not in plain and "]]" not in plain
            for value, collection in ((text, seen), (plain, plain_seen)):
                normalized = " ".join(value.casefold().split())
                assert normalized not in collection, (family, normalized)
                collection.add(normalized)
    assert len(seen) == len(plain_seen) == 1000
    return counts


if __name__ == "__main__":
    _counts = _check()
    print(f"pairs=500 families={len(_counts)} per_family=25 texts=1000 unique=1000")
