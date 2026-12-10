"""External cross-dataset evaluation comparing Sahaj's zero-shot FinBERT baseline
against Ariana's LoRA (r=4, 8, 12) and Full Fine-Tuning models across:
  1. FiQA-2018 (pauri32/fiqa-2018, 1,213 financial posts & headlines)
  2. Retail Stock Tweets (TimKoornstra/financial-tweets-sentiment, moritzwilksch subset, 8,662 tweets)
  3. Financial PhraseBank (ChanceFocus/en-fpb test split, 970 formal news sentences — forgetting audit)
  4. Live Yahoo Finance News via yfinance (20 major tickers)
"""
import csv
import json
import os
import statistics
import time
from collections import Counter

import numpy as np
import torch
import yfinance as yf
from datasets import load_dataset
from peft import PeftModel
from sklearn.metrics import accuracy_score, classification_report, f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
_runs_in_repo = os.path.abspath(os.path.join(BASE_DIR, "..", "runs"))
_runs_parent = os.path.abspath(os.path.join(BASE_DIR, "..", "repo", "runs"))
REPO_RUNS = _runs_in_repo if os.path.isdir(_runs_in_repo) else _runs_parent

BASE_MODEL = "ProsusAI/finbert"
MAX_LENGTH = 128
BATCH_SIZE = 64

TICKERS = [
    "AAPL", "MSFT", "NVDA", "TSLA", "AMZN",
    "GOOGL", "META", "JPM", "GS", "BAC",
    "SPY", "QQQ", "AMD", "NFLX", "BA",
    "DIS", "XOM", "WMT", "INTC", "PLTR",
]


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def fetch_yfinance_news():
    seen = set()
    articles = []
    for sym in TICKERS:
        try:
            items = yf.Ticker(sym).news or []
        except Exception as e:
            print(f"yfinance warning for {sym}: {e}")
            continue
        for item in items:
            content = item.get("content", item) if isinstance(item, dict) else {}
            if not isinstance(content, dict):
                continue
            title = (content.get("title") or "").strip()
            summary = (content.get("summary") or "").strip()
            pub = content.get("pubDate") or ""
            uid = content.get("id") or title
            if not title or uid in seen or title in seen:
                continue
            seen.add(uid)
            seen.add(title)
            articles.append({
                "ticker": sym,
                "id": str(uid),
                "pubDate": pub,
                "title": title,
                "summary": summary,
            })
    snap_path = os.path.join(BASE_DIR, "yfinance_news_snapshot.json")
    with open(snap_path, "w") as f:
        json.dump({"tickers": TICKERS, "count": len(articles), "articles": articles}, f, indent=2)
    print(f"Fetched {len(articles)} unique yfinance articles across {len(TICKERS)} tickers.")
    return articles


def load_external_benchmarks(label2id):
    # 1. FiQA-2018: label 0=positive, 1=neutral, 2=negative
    fiqa = load_dataset("pauri32/fiqa-2018")
    fiqa_map = {0: label2id["positive"], 1: label2id["neutral"], 2: label2id["negative"]}
    fiqa_texts, fiqa_labels, fiqa_formats = [], [], []
    for sp in ["train", "validation", "test"]:
        for r in fiqa[sp]:
            fiqa_texts.append(r["sentence"])
            fiqa_labels.append(fiqa_map[int(r["label"])])
            fiqa_formats.append(r["format"])

    # 2. Financial PhraseBank (test split): gold 0=positive, 1=neutral, 2=negative
    fpb = load_dataset("ChanceFocus/en-fpb", split="test")
    fpb_map = {0: label2id["positive"], 1: label2id["neutral"], 2: label2id["negative"]}
    fpb_texts = list(fpb["text"])
    fpb_labels = [fpb_map[int(g)] for g in fpb["gold"]]

    # 3. StockTwits / Retail Financial Tweets (moritzwilksch subset): 0=neutral, 1=bullish, 2=bearish
    tk = load_dataset("TimKoornstra/financial-tweets-sentiment", split="train")
    mw = tk.filter(lambda x: x["url"] == "https://github.com/moritzwilksch/MasterThesis/tree/main")
    mw_map = {0: label2id["neutral"], 1: label2id["positive"], 2: label2id["negative"]}
    mw_texts = list(mw["tweet"])
    mw_labels = [mw_map[int(s)] for s in mw["sentiment"]]

    return {
        "fiqa_2018": {"texts": fiqa_texts, "labels": fiqa_labels, "formats": fiqa_formats},
        "financial_phrasebank_test": {"texts": fpb_texts, "labels": fpb_labels},
        "stocktwits_retail": {"texts": mw_texts, "labels": mw_labels},
    }


@torch.no_grad()
def predict_texts(model, tokenizer, texts, device):
    model.eval()
    all_probs = []
    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i : i + BATCH_SIZE]
        enc = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt",
        ).to(device)
        logits = model(**enc).logits
        probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()
        all_probs.append(probs)
    probs = np.vstack(all_probs)
    preds = np.argmax(probs, axis=-1)
    confs = np.max(probs, axis=-1)
    return preds, confs


def eval_predictions(y_true, y_pred, id2label):
    target_names = [id2label[i] for i in range(len(id2label))]
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "per_class": classification_report(
            y_true, y_pred, target_names=target_names, output_dict=True, zero_division=0
        ),
    }


def main():
    device = get_device()
    print("Using device:", device)

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    base_probe = AutoModelForSequenceClassification.from_pretrained(BASE_MODEL)
    id2label = {int(k): v.lower() for k, v in base_probe.config.id2label.items()}
    label2id = {v: k for k, v in id2label.items()}
    print("FinBERT id2label:", id2label)
    del base_probe

    benchmarks = load_external_benchmarks(label2id)
    yf_articles = fetch_yfinance_news()
    yf_titles = [a["title"] for a in yf_articles]

    model_specs = [("baseline_zeroshot", "baseline", None)]
    for r in [4, 8, 12]:
        for s in [42, 43, 44]:
            model_specs.append((f"lora_r{r}_seed{s}", f"lora_r{r}", os.path.join(REPO_RUNS, f"lora_r{r}_seed{s}", "adapter")))
    for s in [42, 43, 44]:
        model_specs.append((f"full_seed{s}", "full", f"ari-daka/finbert-full-ft-seed{s}"))

    results = {"device": str(device), "id2label": id2label, "runs": {}, "summary": {}, "yfinance": {}}
    yf_preds_by_run = {}

    for run_name, group, path in model_specs:
        t0 = time.time()
        print(f"\nEvaluating {run_name} ({group})...")
        if group == "baseline":
            model = AutoModelForSequenceClassification.from_pretrained(BASE_MODEL).to(device)
        elif group.startswith("lora_"):
            base = AutoModelForSequenceClassification.from_pretrained(BASE_MODEL)
            model = PeftModel.from_pretrained(base, path).to(device)
        else:
            model = AutoModelForSequenceClassification.from_pretrained(path).to(device)

        run_out = {"group": group}
        for bname, bdata in benchmarks.items():
            preds, _ = predict_texts(model, tokenizer, bdata["texts"], device)
            metrics = eval_predictions(bdata["labels"], preds, id2label)
            if bname == "fiqa_2018":
                # Also split headline vs post
                fmts = np.array(bdata["formats"])
                y_t = np.array(bdata["labels"])
                for fmt in ["headline", "post"]:
                    mask = fmts == fmt
                    metrics[f"subset_{fmt}"] = eval_predictions(y_t[mask], preds[mask], id2label)
            run_out[bname] = metrics
            print(f"  {bname:26s}: acc={metrics['accuracy']:.4f}, macro_f1={metrics['macro_f1']:.4f}")

        yf_preds, yf_confs = predict_texts(model, tokenizer, yf_titles, device)
        yf_preds_by_run[run_name] = (yf_preds, yf_confs)
        yf_dist = Counter(id2label[int(p)] for p in yf_preds)
        run_out["yfinance_dist"] = dict(yf_dist)
        print(f"  yfinance_news ({len(yf_titles)}): {dict(yf_dist)} ({time.time()-t0:.1f}s)")

        results["runs"][run_name] = run_out
        del model
        if device.type == "mps":
            torch.mps.empty_cache()

    # Aggregate 3-seed summaries per group
    groups = ["baseline", "lora_r4", "lora_r8", "lora_r12", "full"]
    for g in groups:
        g_runs = [v for v in results["runs"].values() if v["group"] == g]
        g_sum = {"n": len(g_runs)}
        for bname in benchmarks:
            accs = [r[bname]["accuracy"] for r in g_runs]
            f1s = [r[bname]["macro_f1"] for r in g_runs]
            g_sum[bname] = {
                "acc_mean": statistics.mean(accs),
                "acc_sd": statistics.stdev(accs) if len(accs) > 1 else 0.0,
                "f1_mean": statistics.mean(f1s),
                "f1_sd": statistics.stdev(f1s) if len(f1s) > 1 else 0.0,
            }
            for cls in ["positive", "negative", "neutral"]:
                cf1 = [r[bname]["per_class"][cls]["f1-score"] for r in g_runs]
                cp = [r[bname]["per_class"][cls]["precision"] for r in g_runs]
                cr = [r[bname]["per_class"][cls]["recall"] for r in g_runs]
                g_sum[bname][cls] = {
                    "p_mean": statistics.mean(cp),
                    "r_mean": statistics.mean(cr),
                    "f1_mean": statistics.mean(cf1),
                }
            if bname == "fiqa_2018":
                for fmt in ["headline", "post"]:
                    s_accs = [r[bname][f"subset_{fmt}"]["accuracy"] for r in g_runs]
                    s_f1s = [r[bname][f"subset_{fmt}"]["macro_f1"] for r in g_runs]
                    g_sum[bname][f"subset_{fmt}"] = {
                        "acc_mean": statistics.mean(s_accs),
                        "f1_mean": statistics.mean(s_f1s),
                    }
        results["summary"][g] = g_sum

    # yfinance agreement vs Sahaj Zero-Shot baseline (using seed 42 representatives + all-seed average)
    zs_preds, _ = yf_preds_by_run["baseline_zeroshot"]
    agreements = {}
    for g_rep in ["lora_r4_seed42", "lora_r8_seed42", "lora_r12_seed42", "full_seed42"]:
        p, _ = yf_preds_by_run[g_rep]
        agreements[f"{g_rep}_vs_zeroshot"] = float(np.mean(p == zs_preds))
    p_r12, _ = yf_preds_by_run["lora_r12_seed42"]
    p_full, _ = yf_preds_by_run["full_seed42"]
    agreements["lora_r12_seed42_vs_full_seed42"] = float(np.mean(p_r12 == p_full))
    results["yfinance"] = {
        "n_articles": len(yf_titles),
        "agreements": agreements,
    }

    # Save CSV of yfinance predictions for representative runs
    csv_path = os.path.join(BASE_DIR, "yfinance_predictions.csv")
    reps = ["baseline_zeroshot", "lora_r4_seed42", "lora_r8_seed42", "lora_r12_seed42", "full_seed42"]
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ticker", "pubDate", "title"] + reps)
        for idx, art in enumerate(yf_articles):
            row = [art["ticker"], art["pubDate"], art["title"]]
            for rn in reps:
                row.append(id2label[int(yf_preds_by_run[rn][0][idx])])
            w.writerow(row)

    out_json = os.path.join(BASE_DIR, "external_eval_results.json")
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print("\nSaved external evaluation results to", out_json)


if __name__ == "__main__":
    main()
