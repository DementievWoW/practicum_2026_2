import unittest

import torch
import rule_hints
from rule_hints import CHANNELS, encode
from tcn import TCN, collate


class RuleHintsTest(unittest.TestCase):
    def test_technical_spans_and_padding(self):
        text = "🧪 MAC 01-23-45-67-89-ab, IPv6 2001:db8::1, https://192.0.2.1/a"
        hints = encode([text, ""], len(text) + 2)
        for name, value in (("MAC", "01-23-45-67-89-ab"), ("IP", "2001:db8::1"),
                            ("URL", "https://192.0.2.1/a")):
            start = text.index(value)
            self.assertEqual(hints[0, :, CHANNELS.index(name)].nonzero().flatten().tolist(),
                             list(range(start, start + len(value))))
        self.assertFalse(hints[1].any())

    def test_typed_candidates_keep_boundaries_sources_and_overlaps(self):
        text = "🧪 Имя: Ирина\r\nhttps://[2001:db8::5]:8443/p"
        found = rule_hints.detect(text)
        by_class = {item.type: item for item in found}
        for kind, value in (("ИМЯ", "Ирина"), ("IP", "2001:db8::5"),
                            ("URL", "https://[2001:db8::5]:8443/p")):
            item = by_class[kind]
            self.assertEqual(text[item.start:item.end], value)
            self.assertTrue(item.source)
        self.assertEqual(by_class["IP"].evidence, ("valid_ip",))

    def test_typed_candidate_context_and_negatives(self):
        text = ("host: api.example.test\npath: /health\n"
                "Ссылка: api.example.test/help.\n"
                "network=192.0.2.0/24 version=999.1.1.1\n"
                "hostport=192.0.2.7:443")
        found = {(item.type, text[item.start:item.end]) for item in rule_hints.detect(text)}
        self.assertEqual(found, {("URL", "api.example.test/help"),
                                 ("IP", "192.0.2.0"), ("IP", "192.0.2.7")})

    def test_typed_features_include_first_and_last_char_and_drop_full_spans(self):
        texts = ["Имя: Ирина", ""]
        width = len(texts[0]) + 2
        first = texts[0].index("Ирина")
        features = rule_hints.encode_typed(texts, width)
        base = 3 * rule_hints.TYPED_CLASSES.index("ИМЯ")
        self.assertEqual(features[0, :, base].nonzero().flatten().tolist(),
                         list(range(first, first + 5)))
        self.assertEqual(features[0, :, base + 1].nonzero().flatten().tolist(), [first])
        self.assertEqual(features[0, :, base + 2].nonzero().flatten().tolist(), [first + 4])
        self.assertFalse(features[1].any())
        self.assertFalse(rule_hints.encode_typed(texts, width, keep_candidate=lambda _: False).any())
        self.assertEqual(rule_hints.schema_for_channels(len(CHANNELS)), "legacy")
        self.assertEqual(rule_hints.schema_for_channels(features.shape[-1]), "typed")

    def test_inn_evidence_keeps_a_failed_checksum_as_a_hint(self):
        def check(value):
            text = f"ИНН: {value}"
            item, = rule_hints.detect(text)
            self.assertEqual(text[item.start:item.end], value)
            self.assertEqual(item.type, "ИНН_ЮЛ")
            return item.evidence

        self.assertIn("valid_checksum", check("1234567894"))
        self.assertIn("invalid_checksum", check("1234567895"))

    def test_zero_hints_preserve_logits(self):
        model = TCN(48).eval()
        inputs = collate(["Имя: Ирина", ""])
        with torch.no_grad():
            expected = model(*inputs)
        model.enable_rule_hints(len(CHANNELS))
        with torch.no_grad():
            actual = model(*inputs, encode(["Имя: Ирина", ""], inputs[0].shape[1]))
        torch.testing.assert_close(expected, actual)


if __name__ == "__main__":
    unittest.main()
