# FinBERT Fine-Tuning: Financial Sentiment Analysis

## Claim Statement

We claim that parameter-efficient fine-tuning using LoRA can improve FinBERT's financial sentiment classification performance while requiring fewer trainable parameters than full fine-tuning. We will test this by comparing zero-shot FinBERT, fully fine-tuned FinBERT, and FinBERT with LoRA adapters of different ranks (4, 8, and 12) on the Twitter Financial News Sentiment dataset and evaluating their ability to generalize to other financial sentiment datasets.

## Project Overview

**Track:** Model and Demo Review

**Research Question:** How do different fine-tuning approaches affect FinBERT's financial sentiment classification performance, and how well do the resulting models generalize to other financial sentiment datasets?

[FinBERT](https://huggingface.co/ProsusAI/finbert) is a BERT model further trained on financial news and fine-tuned for sentiment on Financial PhraseBank. We test whether extra training on financial tweets improves it, and whether LoRA can get close to full fine-tuning while updating far fewer parameters.

## Datasets

- **Primary:** [Twitter Financial News Sentiment](https://huggingface.co/datasets/zeroshot/twitter-financial-news-sentiment), financial tweets labeled Bearish, Bullish, or Neutral. Used for training and testing.
- **External evaluation:** other financial sentiment datasets, to test generalization. Financial PhraseBank is one candidate; since FinBERT was trained on it, zero-shot scores there will be inflated.

## Experimental Setups

| # | Setup | Status |
|---|---|---|
| 1 | FinBERT zero-shot (baseline) | ✅ Done |
| 2 | FinBERT full fine-tuning | ⏳ Planned |
| 3 | FinBERT + LoRA, rank 4 | ✅ Done |
| 4 | FinBERT + LoRA, rank 8 | ✅ Done |
| 5 | FinBERT + LoRA, rank 12 | ✅ Done |
| — | AdaLoRA (optional) | Optional |

## Evaluation Metrics

- **Macro-F1** (primary), which weighs bearish, bullish, and neutral equally.
- Per-class precision and recall.
- Number and percentage of trainable parameters.
- Training time and computational requirements.
- Performance on external financial sentiment datasets.

## Results So Far

All results are on the held-out Twitter test set (2,388 tweets). LoRA results are the mean ± standard deviation over 3 random seeds (42, 43, 44).

| Setup | Trainable params | % of model | Macro-F1 | Accuracy | Gain over baseline |
|---|---|---|---|---|---|
| FinBERT zero-shot | 0 | 0% | 0.668 | 0.725 | — |
| LoRA rank 4 | 149,763 | 0.14% | 0.806 ± 0.006 | 0.853 | +13.8 pts |
| LoRA rank 8 | 297,219 | 0.27% | 0.818 ± 0.002 | 0.860 | +15.0 pts |
| LoRA rank 12 | 444,675 | 0.40% | 0.825 ± 0.008 | 0.868 | +15.7 pts |

**Key findings:**

- **LoRA substantially improves FinBERT on tweets.** All ranks gain about 14 to 16 macro-F1 points while training under 0.5% of the parameters.
- **Training is cheap.** Each run takes under a minute on an RTX 3080 and uses about 1.7 GB of GPU memory.
- **Higher rank helps, with diminishing returns.** Rank 4 to 8 adds 1.2 points; rank 8 to 12 adds 0.7. The rank 8 vs. 12 difference is within seed-to-seed variation, so it is not conclusive.
- **The zero-shot baseline matches published work.** The Instruct-FinGPT paper ([Zhang et al., 2023](https://arxiv.org/abs/2306.12659)) reports FinBERT at 0.725 accuracy and 0.668 F1 on the same test set, which supports our pipeline and label mapping.

### Screenshots

**Zero-shot FinBERT baseline (macro-F1 0.668):**

![Baseline results](screenshots/01_baseline_results.png)

**LoRA rank 4 trains 0.14% of parameters:**

![LoRA rank 4 trainable parameters](screenshots/04_lora_r4_trainable_params.png)

**Example full LoRA result (rank 4, seed 44), and rank 8 training 0.27% of parameters:**

![LoRA rank 4 results and rank 8 trainable parameters](screenshots/07_lora_r4_seed44_results_r8_trainable_params.png)

**LoRA rank 12 trains 0.40% of parameters:**

![LoRA rank 12 trainable parameters](screenshots/08_lora_r8_seed44_results_r12_trainable_params.png)

**GPU memory during LoRA training (about 1.7 GB of 10 GB):**

![GPU memory during LoRA training](screenshots/03_lora_gpu_memory_nvidia_smi.png)

**Summary of all runs:**

![Summary of all runs](screenshots/09_lora_results_summary.png)

## How to Run

```bash
pip install torch transformers datasets peft scikit-learn accelerate

# Zero-shot baseline
python train_lora.py --mode baseline

# LoRA, all ranks and seeds
for r in 4 8 12; do for s in 42 43 44; do python train_lora.py --mode lora --rank $r --seed $s; done; done
```

Each run saves its metrics to `runs/<run_name>/results.json`. LoRA runs also save the adapter weights in `runs/<run_name>/adapter`.

**Setup details:**

- **Splits:** 90% / 10% of the official train split for training (8,588) and validation (955); the official validation split (2,388) is the untouched test set. The split is identical across runs.
- **Labels:** Bearish → negative, Bullish → positive, Neutral → neutral, mapped to FinBERT's own label IDs so its existing classifier head is reused.
- **LoRA:** applied to the attention query and value layers, alpha = 2 × rank, dropout 0.1; the classifier head is also trained.
- **Training:** 5 epochs, learning rate 2e-4, batch size 32, max length 128, mixed precision; the epoch with the best validation macro-F1 is kept.
- **Hardware:** NVIDIA GeForce RTX 3080 (10 GB).

## Technologies

Python, PyTorch, Hugging Face Transformers, Hugging Face PEFT (LoRA), Scikit-learn, Pandas, Google Colab, NJIT Wulver HPC.

## Team Members

- Ariana Daka
- Paridhi Bhardwaj
- Sahaj Singh

## Project Status

In progress. Zero-shot and LoRA (ranks 4, 8, 12) experiments are complete. Next: full fine-tuning, evaluation on external financial sentiment datasets, and optionally AdaLoRA.
