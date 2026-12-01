"""Full fine-tuning of FinBERT on the Twitter Financial News Sentiment dataset.

All of FinBERT's parameters are updated. Uses the same data, label mapping,
splits, and evaluation as train_lora.py, so the results are directly comparable.

Usage:
  python full_fine_tuning.py --seed 42              # full fine-tuning, then evaluate
  python full_fine_tuning.py --seed 42 --epochs 1   # quick smoke test

Results are saved to <output_dir>/full_seed<seed>/results.json
"""
import argparse
import glob
import json
import os
import shutil
import time

import numpy as np
import torch
from datasets import load_dataset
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

SPLIT_SEED = 42  # same fixed split as train_lora.py


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--lr", type=float, default=2e-5)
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

    # Official validation split = untouched TEST set; 10% of train = validation.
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


def main():
    a = parse_args()
    set_seed(a.seed)

    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL)

    id2label = {int(k): v.lower() for k, v in model.config.id2label.items()}
    label2id = {v: k for k, v in id2label.items()}
    print("FinBERT label ids:", id2label)

    data = load_data(tokenizer, label2id, a.max_length)

    run_name = f"full_seed{a.seed}"
    out_dir = os.path.join(a.output_dir, run_name)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"trainable params: {trainable:,} || all params: {total:,} || "
          f"trainable%: {100 * trainable / total:.4f}")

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

    # Train, measuring time and peak GPU memory
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    start = time.time()
    trainer.train()
    train_seconds = round(time.time() - start, 1)
    peak_gpu_gb = (round(torch.cuda.max_memory_allocated() / 1024**3, 2)
                   if torch.cuda.is_available() else None)

    # Save the best full model (~440 MB) for later evaluation on other datasets
    trainer.save_model(os.path.join(out_dir, "model"))
    tokenizer.save_pretrained(os.path.join(out_dir, "model"))

    # Remove intermediate checkpoints (the best model is already loaded and saved)
    for ckpt in glob.glob(os.path.join(out_dir, "checkpoint-*")):
        shutil.rmtree(ckpt, ignore_errors=True)

    # Final evaluation on the untouched test set
    pred = trainer.predict(data["test"])
    preds = np.argmax(pred.predictions, axis=-1)
    labels = pred.label_ids
    target_names = [id2label[i] for i in range(len(id2label))]

    results = {
        "run": run_name,
        "mode": "full",
        "seed": a.seed,
        "learning_rate": a.lr,
        "epochs": a.epochs,
        "trainable_params": trainable,
        "total_params": total,
        "trainable_pct": round(100 * trainable / total, 4),
        "train_seconds": train_seconds,
        "peak_gpu_gb": peak_gpu_gb,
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
    print(f"Trainable params: {trainable:,} ({results['trainable_pct']}%)")
    print(f"Training time: {train_seconds} s | Peak GPU memory: {peak_gpu_gb} GB")
    print(f"Saved to {out_dir}/results.json")


if __name__ == "__main__":
    main()