"""Строгая оценка сущностей, базовые правила и маскирование."""

import random
import re
from collections import Counter

from src.corpus import CLASSES

RULES = {
    "ПОЧТА": re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+"),
    "ТЕЛЕФОН": re.compile(r"(?<!\d)(?:\+7|8)\s*(?:\(\d{3}\)|\d{3})\s*\d{3}-\d{2}-\d{2}(?!\d)"),
    "ИДЕНТИФИКАТОР": re.compile(r"\bполис\s+\d{4}\s+\d{6}\b", re.IGNORECASE),
}


def rules(text):
    return [
        (match.start(), match.end(), kind)
        for kind, pattern in RULES.items()
        for match in pattern.finditer(text)
    ]


def gold(record):
    return {(span["start"], span["end"], span["type"]) for span in record["entities"]}


def count(record, predicted, classes=CLASSES):
    allowed = set(classes)
    expected = {span for span in gold(record) if span[2] in allowed}
    found = {tuple(span) for span in predicted if span[2] in allowed}
    return Counter(
        (kind, outcome)
        for outcome, spans in (("tp", expected & found), ("fp", found - expected), ("fn", expected - found))
        for _, _, kind in spans
    )


def metrics(tp, fp, fn):
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
    }


def evaluate(records, predictions, classes=CLASSES, bootstrap=0):
    rows = [count(record, prediction, classes) for record, prediction in zip(records, predictions, strict=True)]
    totals = sum(rows, Counter())
    per_class = {
        kind: metrics(*(totals[kind, outcome] for outcome in ("tp", "fp", "fn")))
        for kind in classes
    }
    result = {
        "by_class": per_class,
        "micro": metrics(*(sum(values[outcome] for values in per_class.values()) for outcome in ("tp", "fp", "fn"))),
        "macro": {
            metric: sum(values[metric] for values in per_class.values()) / len(classes)
            for metric in ("precision", "recall", "f1")
        },
    }
    if bootstrap:
        rng = random.Random(4103)
        triples = [
            tuple(sum(row[kind, outcome] for kind in classes) for outcome in ("tp", "fp", "fn"))
            for row in rows
        ]
        scores = []
        for _ in range(bootstrap):
            sample = rng.choices(triples, k=len(triples))
            scores.append(metrics(*(sum(column) for column in zip(*sample)))["f1"])
        scores.sort()
        result["f1_ci95"] = [scores[int((bootstrap - 1) * q)] for q in (0.025, 0.975)]
    return result


def error_pairs(record, predicted):
    """Сопоставить диапазоны один к одному, начиная с наибольшего пересечения."""
    expected = gold(record)
    found = {tuple(span) for span in predicted}
    exact = expected & found
    expected -= exact
    found -= exact
    pairs = [(span, span) for span in sorted(exact)]
    candidates = []
    for left in expected:
        for right in found:
            overlap = min(left[1], right[1]) - max(left[0], right[0])
            if overlap > 0:
                candidates.append((-overlap, left[:2] != right[:2], left[2] != right[2], left, right))
    for _, _, _, left, right in sorted(candidates):
        if left in expected and right in found:
            pairs.append((left, right))
            expected.remove(left)
            found.remove(right)
    pairs.extend((span, None) for span in sorted(expected))
    pairs.extend((None, span) for span in sorted(found))
    return pairs


def mask(text, spans):
    """Заменить объединение пересекающихся диапазонов общим маркером."""
    merged = []
    for start, end, kind in sorted(set(spans)):
        if not 0 <= start < end <= len(text) or kind not in CLASSES:
            raise ValueError(f"Недопустимый диапазон маскирования {start}:{end}")
        if merged and start < merged[-1][1]:
            left, right, previous_kind = merged.pop()
            merged.append((left, max(right, end), kind if kind == previous_kind else "СУЩНОСТЬ"))
        else:
            merged.append((start, end, kind))
    for start, end, kind in reversed(merged):
        text = f"{text[:start]}[{kind}]{text[end:]}"
    return text
