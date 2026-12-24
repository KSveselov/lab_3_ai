import unittest

from src.encoding import LABEL_IDS, align_labels
from src.evaluation import evaluate, mask, rules


class EvaluationTest(unittest.TestCase):
    def test_strict_metrics(self):
        """Вычислитель метрик правильно считает вручную заданный пример TP, FP и FN.

        Точное совпадение даёт один TP, а ошибка конечной границы даёт
        один FP и один FN. Микро-точность, полнота и F1 должны равняться 0,5.
        """
        record = {"entities": [
            {"start": 0, "end": 3, "type": "ИМЯ"},
            {"start": 4, "end": 8, "type": "ИМЯ"},
        ]}
        predicted = [(0, 3, "ИМЯ"), (4, 7, "ИМЯ")]
        micro = evaluate([record], [predicted], ("ИМЯ",), bootstrap=10)["micro"]
        self.assertEqual((micro["tp"], micro["fp"], micro["fn"]), (1, 1, 1))
        self.assertEqual((micro["precision"], micro["recall"], micro["f1"]), (0.5, 0.5, 0.5))

    def test_mask(self):
        """Маскирование не оставляет исходный синтетический идентификатор и сохраняет остальной текст.

        Перекрытие разных типов требует общего маркера, а недопустимый
        диапазон должен вызвать ValueError.
        """
        text = "Номер: полис 0000 000012, запись закрыта."
        found = rules(text)
        self.assertEqual(mask(text, found), "Номер: [ИДЕНТИФИКАТОР], запись закрыта.")
        self.assertEqual(mask(text, [*found, (13, 24, "ТЕЛЕФОН")]), "Номер: [СУЩНОСТЬ], запись закрыта.")
        with self.assertRaises(ValueError):
            mask(text, [(-1, 5, "ИМЯ")])

    def test_special_tokens_and_padding_are_ignored(self):
        """Метки специальных токенов и дополнения равны −100.

        По заранее заданным word_ids первый подтокен получает метку исходного
        токена, а последующие подтокены тоже получают -100.
        """
        labels = ["B-ИМЯ", "I-ИМЯ", "O"]
        # None соответствует [CLS], [SEP] и [PAD] в последовательности word_ids.
        self.assertEqual(
            align_labels(labels, [None, 0, 0, 1, 1, 2, None, None]),
            [-100, LABEL_IDS["B-ИМЯ"], -100, LABEL_IDS["I-ИМЯ"], -100, 0, -100, -100],
        )
