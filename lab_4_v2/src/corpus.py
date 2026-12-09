"""Генерация синтетических записей и символьной BIO-разметки."""

import json
import random
import re
from collections import Counter
from pathlib import Path
from string import Formatter

SEED = 4102
CLASSES = (
    "ИМЯ", "ДАТА", "ТЕЛЕФОН", "ПОЧТА", "ИДЕНТИФИКАТОР",
    "МЕСТО", "ОРГАНИЗАЦИЯ", "ВОЗРАСТ",
)
LABELS = ("O", *(f"{prefix}-{kind}" for kind in CLASSES for prefix in ("B", "I")))
TOKEN = re.compile(r"\w+|[^\w\s]")
TEMPLATES = {
    "train": (
        "На осмотр {ДАТА} явился {ИМЯ}, {ВОЗРАСТ}. Адрес: {МЕСТО}. "
        "Направление в {ОРГАНИЗАЦИЯ}. Телефон {ТЕЛЕФОН}, почта {ПОЧТА}. {ИДЕНТИФИКАТОР}.",
        "{ОРГАНИЗАЦИЯ} оформила выписку от {ДАТА}. {ИДЕНТИФИКАТОР}. "
        "Получатель: {ИМЯ}\nВозраст: {ВОЗРАСТ}\nМесто: {МЕСТО}\n"
        "Для связи оставлены {ПОЧТА} и {ТЕЛЕФОН}.",
        "При повторном осмотре сатурация {value} %, дыхание ровное.",
    ),
    "validation": (
        "В {ДАТА} получено обращение от {ИМЯ} ({ВОЗРАСТ}) из {МЕСТО}. "
        "Принимает {ОРГАНИЗАЦИЯ}. Записать {ИДЕНТИФИКАТОР}, телефон {ТЕЛЕФОН} и почту {ПОЧТА}.",
        "По результатам аускультации хрипов нет. Пульс {value} в минуту.",
    ),
    "test": (
        "К выписке приложен {ИДЕНТИФИКАТОР}. Ответ направить по адресу {ПОЧТА}. "
        "На {ДАТА} назначено посещение {ОРГАНИЗАЦИЯ}. "
        "В карточке: {ИМЯ}, {МЕСТО}, {ВОЗРАСТ}; перезвонить на {ТЕЛЕФОН}.",
        "Отметка {value} относится к шкале наблюдения. Шумов и отёков нет.",
    ),
}
SIZES = {"train": (72, 24), "validation": (24, 12), "test": (30, 12)}
NAMES = {
    "train": ("Ветрин Глеб", "Ладова Ада", "Н. Л. Сиверов"),
    "validation": ("Озёрнов П. Ю.", "Елецова Яна", "М. А. Волнухин"),
    "test": ("Лесновой Артемия", "О.\nК. Дуброва", "Мирту Речнову-Ярову"),
}


def render(template, values):
    parts = []
    entities = []
    offset = 0
    for literal, field, _, _ in Formatter().parse(template):
        parts.append(literal)
        offset += len(literal)
        if field is None:
            continue
        value = values[field]
        parts.append(value)
        if field in CLASSES:
            entities.append({"start": offset, "end": offset + len(value), "type": field, "text": value})
        offset += len(value)
    return "".join(parts), entities


def annotate(text, entities):
    """Проверить эталонные диапазоны и назначить BIO по токенам."""
    matches = list(TOKEN.finditer(text))
    starts = {match.start(): index for index, match in enumerate(matches)}
    ends = {match.end(): index for index, match in enumerate(matches)}
    labels = ["O"] * len(matches)
    previous_end = 0
    for entity in sorted(entities, key=lambda span: span["start"]):
        start, end, kind = (entity[key] for key in ("start", "end", "type"))
        if not previous_end <= start < end <= len(text):
            raise ValueError(f"Недопустимый или перекрывающийся диапазон {start}:{end}")
        if kind not in CLASSES or text[start:end] != entity["text"]:
            raise ValueError(f"Неверный тип или подстрока в диапазоне {start}:{end}")
        if start not in starts or end not in ends:
            raise ValueError(f"Граница сущности внутри токена в диапазоне {start}:{end}")
        for index in range(starts[start], ends[end] + 1):
            prefix = "B" if index == starts[start] else "I"
            labels[index] = f"{prefix}-{kind}"
        previous_end = end
    return [match.group() for match in matches], [match.span() for match in matches], labels


def sample(rng, split, number):
    day = rng.randint(1, 28)
    month = rng.randint(1, 12)
    year = 2026
    name = rng.choice(NAMES[split])
    place = rng.choice(("пос. Вымышленный", "г. Учебногорск", "с. Северное-Учебное"))
    age = rng.randint(21, 94)
    suffix = f"{number:02d}"
    return {
        "ИМЯ": name,
        "ДАТА": rng.choice((f"{day:02d}.{month:02d}.{year}", f"{year}-{month:02d}-{day:02d}")),
        "ТЕЛЕФОН": rng.choice((
            f"+7 000 000-00-{suffix}", f"8 (000) 000-00-{suffix}", f"000.000.00.{suffix}",
        )),
        "ПОЧТА": f"case-{split}-{suffix}@example.org",
        "ИДЕНТИФИКАТОР": rng.choice((f"полис 0000 0000{suffix}", f"учётная карта LAB-{suffix}")),
        "МЕСТО": place,
        "ОРГАНИЗАЦИЯ": rng.choice(("ГБУЗ «Учебная больница»", "центр «Мед-Тест»")),
        "ВОЗРАСТ": rng.choice((f"{age} лет", f"возраст {age}")),
    }


def generate():
    rng = random.Random(SEED)
    corpus = {}
    for split, (positive, negative) in SIZES.items():
        templates = TEMPLATES[split]
        records = []
        for number in range(positive + negative):
            if number < positive:
                template_index = number % (len(templates) - 1)
                values = sample(rng, split, number)
            else:
                template_index = len(templates) - 1
                values = {"value": str(60 + number - positive)}
            text, entities = render(templates[template_index], values)
            tokens, offsets, labels = annotate(text, entities)
            records.append({
                "id": f"{split}-{number:03d}",
                "group": f"{split}-{template_index}",
                "text": text,
                "entities": entities,
                "tokens": tokens,
                "offsets": offsets,
                "labels": labels,
            })
        corpus[split] = records
    return corpus


def main():
    directory = Path(__file__).resolve().parents[1] / "data"
    corpus = generate()
    for split, records in corpus.items():
        counts = Counter(entity["type"] for record in records for entity in record["entities"])
        path = directory / f"{split}.jsonl"
        with path.open("w", encoding="utf-8") as output:
            for record in records:
                output.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(split, len(records), sum(not record["entities"] for record in records), dict(counts))


if __name__ == "__main__":
    main()
