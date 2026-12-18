import unittest

import rule_hints


class ExtraHintsTest(unittest.TestCase):
    def test_street_context_and_negative_evidence(self):
        texts = ["📍 ул. Мира, д. 12", "улица Мира", "Нет мира. Мира сказала.",
                 "Имя: значение не указано; ИНН: 1234567895"]
        features = rule_hints.encode_evidence(texts, max(map(len, texts)))
        start = 3 * len(rule_hints.TYPED_CLASSES)
        self.assertTrue(features[0, :, start].any())
        self.assertTrue(features[1, :, start].any())
        self.assertFalse(features[2, :, start].any())
        self.assertTrue(features[3, :, start+1].any())
        self.assertTrue(features[3, :, start+2].any())
        for text in texts[:2]:
            address = next(c for c in rule_hints.detect_evidence(text) if c.source == "street.marker")
            self.assertTrue(text[address.start:address.end].endswith("Мира"))
        self.assertEqual(rule_hints.schema_for_channels(features.shape[-1]), "evidence")


if __name__ == "__main__":
    unittest.main()
