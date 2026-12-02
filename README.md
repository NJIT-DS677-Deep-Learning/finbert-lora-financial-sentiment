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

1. **FinBERT zero-shot (baseline):** the original FinBERT, evaluated without additional training.
2. **FinBERT full fine-tuning:** all parameters updated on the Twitter training set.
3. **FinBERT + LoRA, rank 4**
4. **FinBERT + LoRA, rank 8**
5. **FinBERT + LoRA, rank 12**

All setups are evaluated on the Twitter test set and on external financial sentiment datasets. **Optional:** AdaLoRA, an adaptive version of LoRA that allocates its parameter budget across layers.

## Evaluation Metrics

- **Macro-F1** (primary), which weighs bearish, bullish, and neutral equally.
- Per-class precision and recall.
- Number and percentage of trainable parameters.
- Training time and computational requirements.
- Performance on external financial sentiment datasets.

## Results on the Twitter Dataset

All results are on the held-out Twitter test set (2,388 tweets). Trained setups show the mean ± standard deviation over 3 random seeds (42, 43, 44).

| Setup | Trainable params | % of model | Macro-F1 | Accuracy | Gain over zero-shot | Share of full fine-tuning's gain |
|---|---|---|---|---|---|---|
| FinBERT zero-shot | 0 | 0% | 0.668 | 0.725 | — | — |
| LoRA rank 4 | 149,763 | 0.14% | 0.806 ± 0.006 | 0.853 | +13.8 pts | 75% |
| LoRA rank 8 | 297,219 | 0.27% | 0.818 ± 0.002 | 0.860 | +15.0 pts | 81% |
| LoRA rank 12 | 444,675 | 0.40% | 0.825 ± 0.008 | 0.868 | +15.7 pts | 85% |
| Full fine-tuning | 109,484,547 | 100% | 0.853 ± 0.007 | 0.885 | +18.5 pts | 100% |

**Training cost per run** (NVIDIA RTX 3080, 5 epochs):

| | LoRA | Full fine-tuning |
|---|---|---|
| Training time | ~55 s | ~77 s |
| GPU memory (`nvidia-smi`, training process) | ~1.7 GB | ~3.0 GB |
| Saved weights | a few MB (adapter) | ~440 MB (full model) |

**Key findings:**

- **LoRA substantially improves FinBERT on tweets.** All ranks gain 14 to 16 macro-F1 points over zero-shot FinBERT.
- **LoRA trains 246 to 731 times fewer parameters than full fine-tuning** and still recovers 75 to 85% of full fine-tuning's improvement.
- **Full fine-tuning scores highest,** about 2.8 points above the best LoRA rank, but at the cost of training all 109 million parameters, using more memory and time, and saving a full model copy per task.
- **Full fine-tuning overfits.** By epoch 5 its training loss drops to about 0.05 while validation loss rises; keeping the best validation epoch protects the final score. LoRA showed no such sign.
- **Higher LoRA rank helps, with diminishing returns.** Rank 4 to 8 adds 1.2 points; rank 8 to 12 adds 0.7, which is within seed-to-seed variation.
- **The zero-shot baseline matches published work.** The Instruct-FinGPT paper ([Zhang et al., 2023](https://arxiv.org/abs/2306.12659)) reports FinBERT at 0.725 accuracy and 0.668 F1 on the same test set, which supports our pipeline and label mapping.
- **Cost savings are modest here because FinBERT is small** (110M parameters); LoRA's time and memory advantage grows with larger models.

These results support the claim on the Twitter dataset.

### Screenshots

**Zero-shot FinBERT baseline (macro-F1 0.668):**

![Baseline results](screenshots/01_baseline_results.png)

**LoRA rank 4 trains 0.14% of parameters:**

![LoRA rank 4 trainable parameters](screenshots/04_lora_r4_trainable_params.png)

**Example full LoRA result (rank 4, seed 44), and rank 8 training 0.27% of parameters:**

![LoRA rank 4 results and rank 8 trainable parameters](screenshots/07_lora_r4_seed44_results_r8_trainable_params.png)

**LoRA rank 12 trains 0.40% of parameters:**

![LoRA rank 12 trainable parameters](screenshots/08_lora_r8_seed44_results_r12_trainable_params.png)

**Summary after the LoRA runs (zero-shot baseline and all LoRA ranks):**

![Summary after the LoRA runs](screenshots/09_lora_results_summary.png)

**Full fine-tuning (seed 42): 100% of parameters trained, results, training time, and peak memory:**

![Full fine-tuning results](screenshots/11_full_ft_seed42_results.png)

**GPU memory during LoRA training (~1.7 GB):**

![GPU memory during LoRA training](screenshots/03_lora_gpu_memory_nvidia_smi.png)

**GPU memory during full fine-tuning (~3.0 GB for the training process; the second process listed is unrelated):**

![GPU memory during full fine-tuning](screenshots/10_full_ft_gpu_memory_nvidia_smi.png)

**Final summary of all runs (adds full fine-tuning):**

![Summary of all runs](screenshots/12_all_results_summary.png)

## How to Run

```bash
pip install torch transformers datasets peft scikit-learn accelerate

# Zero-shot baseline
python train_lora.py --mode baseline

# LoRA, all ranks and seeds
for r in 4 8 12; do for s in 42 43 44; do python train_lora.py --mode lora --rank $r --seed $s; done; done

# Full fine-tuning, all seeds
for s in 42 43 44; do python full_fine_tuning.py --seed $s; done
```

Each run saves its metrics to `runs/<run_name>/results.json`. LoRA runs save adapter weights in `runs/<run_name>/adapter`; full fine-tuning runs save the model in `runs/<run_name>/model`.

**Setup details:**

- **Splits:** 90% / 10% of the official train split for training (8,588) and validation (955); the official validation split (2,388) is the untouched test set. The split is identical across all runs.
- **Labels:** Bearish → negative, Bullish → positive, Neutral → neutral, mapped to FinBERT's own label IDs so its existing classifier head is reused.
- **LoRA:** applied to the attention query and value layers, alpha = 2 × rank, dropout 0.1; the classifier head is also trained. Learning rate 2e-4.
- **Full fine-tuning:** all parameters updated. Learning rate 2e-5.
- **Both:** 5 epochs, batch size 32, max length 128, mixed precision; the epoch with the best validation macro-F1 is kept.
- **Hardware:** NVIDIA GeForce RTX 3080 (10 GB).

## Trained Models

| Model | Where | Size |
|---|---|---|
| Zero-shot FinBERT | [ProsusAI/finbert](https://huggingface.co/ProsusAI/finbert) on Hugging Face | ~440 MB |
| LoRA adapters (ranks 4, 8, 12; seeds 42, 43, 44) | This repo, in `runs/lora_r<rank>_seed<seed>/adapter/` | 0.6 to 1.8 MB each |
| Full fine-tuning, seed 42 | [ari-daka/finbert-full-ft-seed42](https://huggingface.co/ari-daka/finbert-full-ft-seed42) on Hugging Face | ~419 MB |
| Full fine-tuning, seed 43 | [ari-daka/finbert-full-ft-seed43](https://huggingface.co/ari-daka/finbert-full-ft-seed43) on Hugging Face | ~419 MB |
| Full fine-tuning, seed 44 | [ari-daka/finbert-full-ft-seed44](https://huggingface.co/ari-daka/finbert-full-ft-seed44) on Hugging Face | ~419 MB |

Each LoRA adapter also includes its trained classifier head. Every run's metrics are in `runs/<run_name>/results.json`.

**Label ids for all models follow FinBERT's own scheme: 0 = positive, 1 = negative, 2 = neutral.** Map any external dataset's labels to these ids before scoring, so results stay comparable.

### Loading the models

```python
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from peft import PeftModel

tokenizer = AutoTokenizer.from_pretrained("ProsusAI/finbert")  # same tokenizer for all models

# Zero-shot FinBERT
zero_shot = AutoModelForSequenceClassification.from_pretrained("ProsusAI/finbert")

# LoRA adapter (run from the repo folder; pick any rank and seed)
base = AutoModelForSequenceClassification.from_pretrained("ProsusAI/finbert")
lora = PeftModel.from_pretrained(base, "runs/lora_r8_seed42/adapter")

# Full fine-tuning (downloads from Hugging Face; pick seed 42, 43, or 44)
full = AutoModelForSequenceClassification.from_pretrained("ari-daka/finbert-full-ft-seed42")

for m in (zero_shot, lora, full):
    m.eval()
```

### How the full fine-tuning models were uploaded

The full fine-tuning models are too large for GitHub (over the 100 MB file limit), so they were uploaded to the Hugging Face Hub from the training server with `upload_full_models.py`:

```bash
hf auth login                   # paste a Hugging Face access token with Write permission
python upload_full_models.py    # uploads runs/full_seed{42,43,44}/model as public model repos
hf auth logout
```

## Technologies

Python, PyTorch, Hugging Face Transformers, Hugging Face PEFT (LoRA), Scikit-learn, Pandas, Google Colab, NJIT Wulver HPC.

## Team Members

- Ariana Daka
- Paridhi Bhardwaj
- Sahaj Singh