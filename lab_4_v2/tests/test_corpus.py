import unittest
from collections import Counter

from src.corpus import CLASSES, annotate, generate
from src.encoding import decode


class CorpusTest(unittest.TestCase):
    def test_corpus_requirements_and_label_count(self):
        """Число меток совпадает с числом входных токенов.

        Также проверяются воспроизводимость генерации, минимальное число записей
        и сущностей, отсутствие дубликатов и разбиение по группам.
        """
        corpus = generate()
        self.assertEqual(corpus, generate())
        records = [record for split in corpus.values() for record in split]
        self.assertGreaterEqual(len(records), 120)
        self.assertGreaterEqual(sum(not record["entities"] for record in records), 30)
        counts = Counter(entity["type"] for record in records for entity in record["entities"])
        self.assertTrue(all(counts[kind] >= 25 for kind in CLASSES))
        previous_groups = set()
        for split in corpus.values():
            groups = {record["group"] for record in split}
            self.assertTrue(previous_groups.isdisjoint(groups))
            self.assertEqual(set(CLASSES), {entity["type"] for r in split for entity in r["entities"]})
            previous_groups.update(groups)
        self.assertEqual(len({record["text"] for record in records}), len(records))
        for record in records:
            self.assertEqual(len(record["tokens"]), len(record["labels"]))

    def test_offsets_restore_original_substrings(self):
        """Символьные позиции точно восстанавливают исходную подстроку.

        При декодировании B-ИМЯ и I-ИМЯ должны образовать один диапазон
        от начала первого токена до конца второго.
        """
        for split in generate().values():
            for record in split:
                text = record["text"]
                for token, (start, end) in zip(record["tokens"], record["offsets"], strict=True):
                    self.assertEqual(text[start:end], token)
                for entity in record["entities"]:
                    self.assertEqual(text[entity["start"]:entity["end"]], entity["text"])

        labels = ["B-ИМЯ", "I-ИМЯ", "O"]
        self.assertEqual(decode(labels, [(0, 3), (4, 9), (10, 11)]), [(0, 9, "ИМЯ")])

    def test_invalid_and_overlapping_spans(self):
        """Диапазоны сущностей не выходят за границы и не пересекаются без явного правила.

        Разметчик должен вызвать ValueError для выхода за границы текста,
        несовпадения подстроки и двух сущностей с одинаковым диапазоном.
        """
        for start, end in ((-1, 3), (0, 5), (1, 3)):
            with self.subTest(start=start, end=end), self.assertRaises(ValueError):
                annotate("Ада", [{"start": start, "end": end, "type": "ИМЯ", "text": "Ада"}])
        entity = {"start": 0, "end": 3, "type": "ИМЯ", "text": "Ада"}
        with self.assertRaises(ValueError):
            annotate("Ада", [entity, entity])
