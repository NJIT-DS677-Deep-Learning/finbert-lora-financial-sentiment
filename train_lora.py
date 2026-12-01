"""LoRA fine-tuning of FinBERT on the Twitter Financial News Sentiment dataset.

Usage:
  python train_lora.py --mode baseline                 # evaluate FinBERT as is (no training)
  python train_lora.py --mode lora --seed 42           # train LoRA, then evaluate
  python train_lora.py --mode lora --seed 42 --epochs 1  # quick smoke test

Results are saved to <output_dir>/<run_name>/results.json
"""
import argparse
import json
import os

import numpy as np
import torch
from datasets import load_dataset
from peft import LoraConfig, TaskType, get_peft_model
from sklearn.metrics import accuracy_score, classification_report, f1_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)

MODEL = "ProsusAI/finbert"
DATASET = "zeroshot/twitter-financial-news-sentiment"

# Twitter dataset labels -> sentiment names (0 = Bearish, 1 = Bullish, 2 = Neutral)
TWITTER_LABEL_NAMES = {0: "negative", 1: "positive", 2: "neutral"}

SPLIT_SEED = 42  # fixed, so every run uses the same train/val split


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["baseline", "lora"], required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--max_length", type=int, default=128)
    p.add_argument("--output_dir", default="runs")
    return p.parse_args()


def load_data(tokenizer, label2id, max_length):
    ds = load_dataset(DATASET)

    # Remap Twitter label ids to FinBERT's own label ids, matched by name.
    remap = {tw_id: label2id[name] for tw_id, name in TWITTER_LABEL_NAMES.items()}
    ds = ds.map(lambda b: {"label": [remap[l] for l in b["label"]]}, batched=True)

    # The dataset ships only train + validation. We use its validation split as
    # our untouched TEST set, and carve a validation set out of train for tuning.
    split = ds["train"].train_test_split(test_size=0.1, seed=SPLIT_SEED)
    data = {"train": split["train"], "val": split["test"], "test": ds["validation"]}

    def tokenize(batch):
        return tokenizer(batch["text"], truncation=True, max_length=max_length)

    for name in data:
        data[name] = data[name].map(tokenize, batched=True, remove_columns=["text"])
        print(f"{name}: {len(data[name])} examples")
    return data


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "macro_f1": f1_score(labels, preds, average="macro"),
    }


def count_trainable(model):
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def main():
    a = parse_args()
    set_seed(a.seed)

    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL)

    id2label = {int(k): v.lower() for k, v in model.config.id2label.items()}
    label2id = {v: k for k, v in id2label.items()}
    print("FinBERT label ids:", id2label)  # expect positive / negative / neutral

    data = load_data(tokenizer, label2id, a.max_length)

    run_name = "baseline" if a.mode == "baseline" else f"lora_r{a.rank}_seed{a.seed}"
    out_dir = os.path.join(a.output_dir, run_name)

    if a.mode == "lora":
        lora_cfg = LoraConfig(
            task_type=TaskType.SEQ_CLS,  # also trains FinBERT's classifier head in full
            r=a.rank,
            lora_alpha=2 * a.rank,
            lora_dropout=0.1,
            target_modules=["query", "value"],
        )
        model = get_peft_model(model, lora_cfg)
        model.print_trainable_parameters()

    trainable, total = count_trainable(model)

    args = TrainingArguments(
        output_dir=out_dir,
        learning_rate=a.lr,
        per_device_train_batch_size=a.batch_size,
        per_device_eval_batch_size=64,
        num_train_epochs=a.epochs,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        save_total_limit=1,
        logging_steps=50,
        fp16=torch.cuda.is_available(),
        seed=a.seed,
        label_names=["labels"],
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=data["train"],
        eval_dataset=data["val"],
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
    )

    if a.mode == "lora":
        trainer.train()
        model.save_pretrained(os.path.join(out_dir, "adapter"))  # small LoRA weights only

    # Final evaluation on the untouched test set
    pred = trainer.predict(data["test"])
    preds = np.argmax(pred.predictions, axis=-1)
    labels = pred.label_ids
    target_names = [id2label[i] for i in range(len(id2label))]

    results = {
        "run": run_name,
        "mode": a.mode,
        "seed": a.seed,
        "rank": a.rank if a.mode == "lora" else None,
        "trainable_params": trainable,
        "total_params": total,
        "test_accuracy": accuracy_score(labels, preds),
        "test_macro_f1": f1_score(labels, preds, average="macro"),
        "per_class": classification_report(
            labels, preds, target_names=target_names, output_dict=True
        ),
    }

    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2)

    print(classification_report(labels, preds, target_names=target_names, digits=4))
    print(f"Test macro-F1: {results['test_macro_f1']:.4f}")
    print(f"Saved to {out_dir}/results.json")


if __name__ == "__main__":
    main()