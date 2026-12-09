"""Итоговая оценка на фиксированной тестовой выборке."""

import argparse
import json
from collections import Counter
from pathlib import Path

from src.corpus import CLASSES, generate
from src.evaluation import RULES, error_pairs, evaluate, rules


def summarize(records, predictions, classes):
    result = evaluate(records, predictions, classes, bootstrap=2000)
    matrix = Counter()
    boundary = Counter()
    for record, spans in zip(records, predictions, strict=True):
        for expected, found in error_pairs(record, spans):
            matrix[
                expected[2] if expected else "∅",
                found[2] if found else "∅",
            ] += 1
            if expected and found and expected[:2] != found[:2]:
                boundary["начало" if expected[1] == found[1] else "конец" if expected[0] == found[0] else "обе"] += 1
    result["type_matrix"] = {
        row: {column: matrix[row, column] for column in (*classes, "∅")}
        for row in (*classes, "∅")
    }
    result["boundary_errors"] = dict(boundary)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_directory", type=Path)
    args = parser.parse_args()
    records = generate()["test"]
    baseline = [rules(record["text"]) for record in records]
    result = {
        "rules": summarize(records, baseline, CLASSES),
        "rules_covered": summarize(records, baseline, tuple(RULES)),
    }
    for name in ("scibert", "rubert"):
        run = json.loads((args.result_directory / f"{name}.json").read_text(encoding="utf-8"))
        predictions = [run["predictions"][record["id"]] for record in records]
        result[name] = summarize(records, predictions, CLASSES)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
