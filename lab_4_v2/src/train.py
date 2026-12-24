"""Обучение SciBERT и RuBERT в GPU-среде Colab."""

import argparse
import json
import platform
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch
import transformers
from transformers import AutoModelForTokenClassification, AutoTokenizer, DataCollatorForTokenClassification, set_seed

from src.corpus import LABELS, annotate, generate
from src.encoding import LABEL_IDS, decode, encode
from src.evaluation import evaluate


def encoded_records(tokenizer, records, max_length):
    encoded = [encode(tokenizer, record, max_length) for record in records]
    if any(len(offsets) != len(record["tokens"]) for record, (_, offsets) in zip(records, encoded, strict=True)):
        raise ValueError("Короткая запись не помещается в контекстное окно")
    return encoded


def predict(model, collate, encoded, batch_size):
    model.eval()
    predictions = []
    correct = total = 0
    with torch.inference_mode():
        for start in range(0, len(encoded), batch_size):
            group = encoded[start:start + batch_size]
            batch = collate([features for features, _ in group]).to("cuda")
            expected = batch.pop("labels")
            predicted = model(**batch).logits.argmax(dim=-1)
            for tags, target, (_, offsets) in zip(predicted, expected, group, strict=True):
                used = target.ne(-100)
                correct += tags[used].eq(target[used]).sum().item()
                total += used.sum().item()
                labels = [LABELS[int(tag)] for tag in tags[used].tolist()]
                predictions.append(decode(labels, offsets))
    return predictions, correct / total if total else 0.0


def diagnostics(model, tokenizer, collate, record, max_length, batch_size):
    word = "гиперчувствительность"
    prefix = ("Дыхание ровное. " * max_length)
    text = prefix + record["text"]
    spans = [
        dict(span, start=span["start"] + len(prefix), end=span["end"] + len(prefix))
        for span in record["entities"]
    ]
    tokens, offsets, labels = annotate(text, spans)
    encoded = encode(tokenizer, {"tokens": tokens, "offsets": offsets, "labels": labels}, max_length)
    output, _ = predict(model, collate, [encoded], batch_size)
    return {
        "rare_word": word,
        "subwords": tokenizer.tokenize(word),
        "long_record": record["id"],
        "long_length": len(text),
        "last_seen_char": encoded[1][-1][1],
        "first_gold_char": spans[0]["start"],
        "long_predictions": len(output[0]),
    }


def train(config, corpus):
    set_seed(config["seed"])
    name, revision = config["model"], config["revision"]
    max_length, batch_size = config["max_length"], config["batch_size"]
    tokenizer = AutoTokenizer.from_pretrained(name, revision=revision, use_fast=True)
    model = AutoModelForTokenClassification.from_pretrained(
        name, revision=revision, num_labels=len(LABELS),
        id2label=dict(enumerate(LABELS)), label2id=LABEL_IDS,
    ).to("cuda")
    if config["freeze_encoder"]:
        model.base_model.requires_grad_(False)
    collate = DataCollatorForTokenClassification(tokenizer, label_pad_token_id=-100)
    train_rows = encoded_records(tokenizer, corpus["train"], max_length)
    validation_rows = encoded_records(tokenizer, corpus["validation"], max_length)
    loader = torch.utils.data.DataLoader(
        [features for features, _ in train_rows], batch_size=batch_size,
        shuffle=True, generator=torch.Generator().manual_seed(config["seed"]), collate_fn=collate,
    )
    optimizer = torch.optim.AdamW(
        filter(lambda parameter: parameter.requires_grad, model.parameters()),
        lr=config["learning_rate"], weight_decay=config["weight_decay"],
    )
    history = []
    best_f1 = -1.0
    with tempfile.TemporaryDirectory() as temporary:
        checkpoint = Path(temporary) / "best.pt"
        for epoch in range(1, config["epochs"] + 1):
            model.train()
            if config["freeze_encoder"]:
                model.base_model.eval()
            total_loss = 0.0
            for batch in loader:
                optimizer.zero_grad(set_to_none=True)
                loss = model(**batch.to("cuda")).loss
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            predictions, accuracy = predict(model, collate, validation_rows, batch_size)
            f1 = evaluate(corpus["validation"], predictions)["micro"]["f1"]
            row = {
                "epoch": epoch, "train_loss": total_loss / len(loader),
                "validation_f1": f1, "validation_token_accuracy": accuracy,
            }
            history.append(row)
            print(name, row, flush=True)
            if f1 > best_f1:
                best_f1, best_epoch = f1, epoch
                torch.save(model.state_dict(), checkpoint)
        model.load_state_dict(torch.load(checkpoint, weights_only=True))
    test_rows = encoded_records(tokenizer, corpus["test"], max_length)
    predictions, accuracy = predict(model, collate, test_rows, batch_size)
    return {
        "config": config,
        "tokenizer": type(tokenizer).__name__,
        "history": history,
        "best_epoch": best_epoch,
        "test_token_accuracy": accuracy,
        "predictions": dict(zip((record["id"] for record in corpus["test"]), predictions, strict=True)),
        "diagnostics": diagnostics(model, tokenizer, collate, corpus["test"][0], max_length, batch_size),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("configs", nargs="+", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("Нужна среда Colab с GPU")
    corpus = generate()
    environment = {
        "python": platform.python_version(),
        "os": platform.platform(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda": torch.version.cuda,
        "gpu_driver": subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"], text=True
        ).strip(),
    }
    for path in args.configs:
        config = json.loads(path.read_text(encoding="utf-8"))
        result = train(config, corpus)
        output = args.out / f"{path.stem}.json"
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps({"environment": environment, **result}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
