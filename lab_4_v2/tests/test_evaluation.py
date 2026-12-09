import unittest

from src.encoding import LABEL_IDS, align_labels, decode
from src.evaluation import evaluate, mask, rules


class EvaluationTest(unittest.TestCase):
    def test_strict_metrics(self):
        record = {"entities": [
            {"start": 0, "end": 3, "type": "ИМЯ"},
            {"start": 4, "end": 8, "type": "ИМЯ"},
        ]}
        predicted = [(0, 3, "ИМЯ"), (4, 7, "ИМЯ")]
        micro = evaluate([record], [predicted], ("ИМЯ",), bootstrap=10)["micro"]
        self.assertEqual((micro["tp"], micro["fp"], micro["fn"]), (1, 1, 1))
        self.assertEqual((micro["precision"], micro["recall"], micro["f1"]), (0.5, 0.5, 0.5))

    def test_mask(self):
        text = "Номер: полис 0000 000012, запись закрыта."
        found = rules(text)
        self.assertEqual(mask(text, found), "Номер: [ИДЕНТИФИКАТОР], запись закрыта.")
        self.assertEqual(mask(text, [*found, (13, 24, "ТЕЛЕФОН")]), "Номер: [СУЩНОСТЬ], запись закрыта.")
        with self.assertRaises(ValueError):
            mask(text, [(-1, 5, "ИМЯ")])

    def test_subwords_and_offsets(self):
        labels = ["B-ИМЯ", "I-ИМЯ", "O"]
        self.assertEqual(
            align_labels(labels, [None, 0, 0, 1, 1, 2, None, None]),
            [-100, LABEL_IDS["B-ИМЯ"], -100, LABEL_IDS["I-ИМЯ"], -100, 0, -100, -100],
        )
        self.assertEqual(decode(labels, [(0, 3), (4, 9), (10, 11)]), [(0, 9, "ИМЯ")])
