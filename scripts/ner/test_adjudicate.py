import unittest

from adjudicate import decide, evidence, review_policy


class ArbitrationTest(unittest.TestCase):
    def test_review_blocks_majority(self):
        answer = {'entities': [], 'review': ''}
        row = {'reason': 'disagreement', 'luna': answer, 'sol': {'entities': [1], 'review': ''}}
        self.assertEqual(decide(row, answer), 'luna')
        self.assertIsNone(decide(row, None))
        self.assertIsNone(decide(row, {'review': 'ambiguous', 'entities': []}))
        row['reason'] = 'review'
        self.assertIsNone(decide(row, answer))

    def test_date_is_not_automatically_birth(self):
        spans = [{'type': k, 'confidence': 'unanimous'} for k in ('МЕСТО_РОЖДЕНИЯ', 'ДАТА_РОЖДЕНИЯ')]
        _, subset = review_policy('Дата в анкете: 01.01.2000', spans)
        self.assertEqual(subset, spans[:1])

    def test_code_vs_pin(self):
        text = 'Код с экрана 0000 одноразовый, а PIN самой карты 0000.'
        answer = {'entities': [{'start': i, 'end': i+4, 'type': 'КАРТА_PIN'}
                               for i in [text.index('0000'), text.rindex('0000')]]}
        votes = evidence({'luna': answer, 'sol': answer}, answer)
        self.assertEqual(len(votes), 2)
        self.assertEqual(review_policy(text, votes)[1], votes[1:])
