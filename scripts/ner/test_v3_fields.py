"""Synthetic unit tests for the standalone field proposal interface."""

import unittest

import pii_rules
from v3_fields import proposals


def rows(text, raw=None):
    raw = pii_rules.scan(text) if raw is None else raw
    return list(proposals(text, raw))


def published(text, raw=None):
    return [(text[c.start:c.end], c.type) for c in rows(text, raw) if c.publish]


class FieldsTest(unittest.TestCase):
    def test_exact_spans_for_every_target(self):
        cases = (
            ('IBAN → «ZZ00 ABC1 DEF2 GHI3 JKL4»', [('ZZ00 ABC1 DEF2 GHI3 JKL4', 'IBAN')]),
            ('ZZZZZZ7X (SWIFT)', [('ZZZZZZ7X', 'SWIFT')]),
            ('«0001-0022-0033-0044» / карта', [('0001-0022-0033-0044', 'КАРТА_PAN')]),
            ('ПИН банковской карты → 0917', [('0917', 'КАРТА_PIN')]),
            ('09/31 — годна до', [('09/31', 'КАРТА_СРОК')]),
            ('Номер паспорта\r\n012349', [('012349', 'ПАСПОРТ_НОМЕР')]),
            ('00 16 как серия паспорта', [('00 16', 'ПАСПОРТ_СЕРИЯ')]),
            ('шифр подразделения → 001-294', [('001-294', 'ПАСПОРТ_КОД_ПОДРАЗДЕЛЕНИЯ')]),
            ('ВУ → «00 ЯЯ/017260»', [('00 ЯЯ', 'ВУ_СЕРИЯ'), ('017260', 'ВУ_НОМЕР')]),
            ('00702 001 2 0345 6789012 в поле р/с', [('00702 001 2 0345 6789012', 'РАСЧЕТНЫЙ_СЧЕТ')]),
            ('00817001203456789012 — счёт физлица', [('00817001203456789012', 'СЧЕТ')]),
            ('000 1234987650 это ЭСП', [('000 1234987650', 'ЭСП')]),
            ('ПАРОЛЬ → «Dummy42!?»', [('Dummy42!?', 'ПАРОЛЬ')]),
            ('ключ сессии → sample-token:a8zj2k3b', [('sample-token:a8zj2k3b', 'ТОКЕН')]),
            ('«cookie браузера — trial_id=zk2d7var».', [('trial_id=zk2d7var', 'COOKIE')]),
        )
        for text, expected in cases:
            with self.subTest(text=text):
                self.assertEqual(published(text), expected)

    def test_weak_hints_do_not_publish_even_if_format_passes(self):
        for text, expected in (
            ('BIC → DEUTDEFF', 'SWIFT'),
            ('PIN → 0717', 'КАРТА_PIN'),
            ('expiry → 13/31', 'КАРТА_СРОК'),
            ('счёт → 00017001203456789012', 'СЧЕТ'),
            ('token → qzN17XaP968D', 'ТОКЕН'),
            ('Cookie: theme=dark', 'COOKIE'),
        ):
            with self.subTest(text=text):
                self.assertEqual([(c.type, c.publish) for c in rows(text)], [(expected, False)])
        self.assertEqual(rows('BIC → DEUTDEFF')[0].checksum, 'pass')

    def test_malformed_contextual_checks_are_not_faked(self):
        text = 'SWIFT → ZZZZZZ7X; 98 / 31 — срок карты; PAN → 0001 0022 0033 0044'
        self.assertEqual([(c.type, c.checksum, c.publish) for c in rows(text)], [
            ('SWIFT', 'fail', True), ('КАРТА_СРОК', 'fail', True), ('КАРТА_PAN', 'fail', True),
        ])
        self.assertEqual(rows('IBAN → ZZ00 ABC1 DEF2 GHI3 JKL4')[0].checksum, 'fail')
        self.assertEqual(rows('SWIFT → DEUTDEFF')[0].checksum, 'pass')

    def test_boundaries_and_negative_layouts(self):
        for text in (
            '123456 — номер палитры; 0031 — номер кассы; 09/31 — дата показа',
            'ПИН карты → 9171234',
            'Номер паспорта → 012349-2',
            '012349/2 как номер паспорта',
            '301 012349 как номер паспорта',
            'Номер паспорта → 012349 32',
            'Номер паспорта → «012349”',
            'номер карты → 00010022003300440055',
            'версия 1.09/31 — годна до',
            'не номер паспорта → 012349',
            'not an IBAN → ZZ00 ABC1 DEF2 GHI3 JKL4',
            'ПАРОЛЬ → changeme!',
            'https://example.invalid/?cookie=sessionid=abcdefgh',
            'блок 0017·012349; ниже код 001-294',
            'номер 012349; серия 0017.\nПаспорт в другом разделе.',
            'паспорт транспортного средства: блок 0017·012349',
            'одноразовый код из SMS: 0917',
        ):
            with self.subTest(text=text):
                self.assertEqual(published(text), [])

    def test_cookie_header_lists_and_set_cookie_attributes(self):
        self.assertEqual(published('Cookie: theme=dark; sessionid=demo0932; id=q8djakt1', []), [
            ('sessionid=demo0932', 'COOKIE'), ('id=q8djakt1', 'COOKIE'),
        ])
        self.assertEqual(published('Set-Cookie: sid=demo0932; Path=/; Max-Age=12345678; Secure', []), [
            ('sid=demo0932', 'COOKIE'),
        ])

    def test_layout_disambiguation(self):
        self.assertEqual(published('01 77, затем 012381. Это серия и номер прав, а не табельный код 027651.'), [
            ('01 77', 'ВУ_СЕРИЯ'), ('012381', 'ВУ_НОМЕР'),
        ])
        self.assertEqual(published('Международный перевод: ZZZZZZ7X в поле BIC; ZZ00 ABC1 DEF2 GHI3 JKL4 (IBAN)'), [
            ('ZZZZZZ7X', 'SWIFT'), ('ZZ00 ABC1 DEF2 GHI3 JKL4', 'IBAN'),
        ])
        self.assertEqual(published('Если платёж электронным средством, укажите его номер 000 1234987650.'), [
            ('000 1234987650', 'ЭСП'),
        ])

    def test_raw_is_not_mutated_or_selected(self):
        text = '00817001203456789012 — счёт физлица'
        raw = pii_rules.scan(text)
        original = list(raw)
        self.assertTrue(any(c.type == 'СЧЕТ' and not c.publish for c in raw))
        extra, = rows(text, raw)
        self.assertIsInstance(extra, pii_rules.Candidate)
        self.assertTrue(extra.publish)
        self.assertEqual(raw, original)
        self.assertEqual(rows(text, raw + [extra]), [])
        self.assertEqual(rows('', []), [])

    def test_conflicting_explicit_labels_stay_unpublished(self):
        text = 'Номер паспорта → 012349 (номер ВУ)'
        self.assertEqual({(c.type, c.publish) for c in rows(text)}, {
            ('ПАСПОРТ_НОМЕР', False), ('ВУ_НОМЕР', False),
        })

    def test_core_overlap_is_left_to_caller(self):
        text = 'Снимок: «пара cookie: sessionid=demo0932».'
        raw = pii_rules.scan(text)
        self.assertTrue(any(c.type == 'COOKIE' and text[c.start:c.end].endswith('».') for c in raw))
        self.assertEqual(published(text, raw), [('sessionid=demo0932', 'COOKIE')])


if __name__ == '__main__':
    unittest.main()
