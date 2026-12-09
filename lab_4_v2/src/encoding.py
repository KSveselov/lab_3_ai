"""Согласование BIO-меток с первыми подтокенами и восстановление диапазонов."""

from src.corpus import LABELS

LABEL_IDS = {label: index for index, label in enumerate(LABELS)}


def align_labels(labels, word_ids):
    previous = None
    aligned = []
    for word in word_ids:
        aligned.append(-100 if word is None or word == previous else LABEL_IDS[labels[word]])
        previous = word
    return aligned


def encode(tokenizer, record, max_length):
    tokens = tokenizer(
        record["tokens"], is_split_into_words=True, truncation=True, max_length=max_length
    )
    word_ids = tokens.word_ids()
    labels = align_labels(record["labels"], word_ids)
    offsets = [
        record["offsets"][word] for word, label in zip(word_ids, labels, strict=True) if label != -100
    ]
    return dict(tokens, labels=labels), offsets


def decode(labels, offsets):
    spans = []
    for label, (start, end) in zip(labels, offsets, strict=True):
        if label == "O":
            spans.append(None)
            continue
        prefix, kind = label.split("-", 1)
        if prefix == "I" and spans and spans[-1] is not None and spans[-1][2] == kind:
            spans[-1] = (spans[-1][0], end, kind)
        else:
            spans.append((start, end, kind))
    return [span for span in spans if span is not None]
