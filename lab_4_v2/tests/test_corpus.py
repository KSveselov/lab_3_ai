import unittest
from collections import Counter

from src.corpus import CLASSES, annotate, generate


class CorpusTest(unittest.TestCase):
    def test_requirements(self):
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
            for surface, (start, end) in zip(record["tokens"], record["offsets"], strict=True):
                self.assertEqual(record["text"][start:end], surface)
            for entity in record["entities"]:
                self.assertEqual(record["text"][entity["start"]:entity["end"]], entity["text"])

    def test_invalid_span(self):
        for start, end in ((-1, 3), (0, 5), (1, 3)):
            with self.subTest(start=start, end=end), self.assertRaises(ValueError):
                annotate("Ада", [{"start": start, "end": end, "type": "ИМЯ", "text": "Ада"}])
        entity = {"start": 0, "end": 3, "type": "ИМЯ", "text": "Ада"}
        with self.assertRaises(ValueError):
            annotate("Ада", [entity, entity])
