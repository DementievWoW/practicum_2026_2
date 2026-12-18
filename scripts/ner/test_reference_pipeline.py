import json
import unittest

from reference_pipeline import ReferencePipeline


class ReferenceTest(unittest.TestCase):
    def test_verifier_filters_by_id_and_preserves_unicode_offsets(self):
        text = "🧪 Имя: Ирина\r\nIP 192.0.2.10"

        def verify(payload):
            request = json.loads(payload)
            self.assertIn("🧪", request["text"])
            name = next(item for item in request["candidates"] if item["type"] == "ИМЯ")
            self.assertEqual(name["value"], "Ирина")
            self.assertEqual(name["source"], "field.alias")
            return json.dumps({"keep": [name["id"]]})

        pipeline = ReferencePipeline({"ИМЯ": "Иные", "IP": "Иные"}, verify)
        result = pipeline.predict(text)
        self.assertEqual([(x["type"], text[x["start"]:x["end"]]) for x in result], [("ИМЯ", "Ирина")])

    def test_invalid_response_falls_back_and_resolves_nested_url(self):
        text = "https://[2001:db8::5]/x"
        pipeline = ReferencePipeline({"IP": "Иные", "URL": "Иные"}, lambda _: '{"keep":[999]}')
        self.assertEqual([x["type"] for x in pipeline.predict(text)], ["URL"])
        self.assertEqual(pipeline.stats["invalid_responses"], 1)

    def test_empty_and_call_budget(self):
        calls = []
        def verify(payload):
            calls.append(payload)
            return '{"keep":[]}'
        pipeline = ReferencePipeline({"IP": "Иные"}, verify, context=8, max_calls_per_doc=1)
        self.assertEqual(pipeline.predict("пусто"), [])
        text = "192.0.2.10" + " x" * 40 + " 192.0.2.20"
        result = pipeline.predict(text)
        self.assertEqual(len(calls), 1)
        self.assertEqual([text[x["start"]:x["end"]] for x in result], ["192.0.2.20"])
        self.assertEqual(pipeline.stats["budget_fallback_groups"], 1)


if __name__ == "__main__":
    unittest.main()
