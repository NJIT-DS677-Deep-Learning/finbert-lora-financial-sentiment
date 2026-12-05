# Dataset preparation and baseline evaluation

Run `dataset_baseline_evaluation.ipynb` from top to bottom in Google Colab (GPU recommended). The final cell downloads local results.

Dataset: `zeroshot/twitter-financial-news-sentiment`. Split original training data with `test_size=0.1`, seed 42; preserve original validation as test. Sizes: 8588 / 955 / 2388. Twitter IDs 0/1/2 correspond to negative/positive/neutral; FinBERT IDs 0/1/2 correspond to positive/negative/neutral.

Baseline: `ProsusAI/finbert`, no additional training, maximum length 128. Accuracy 0.725293; macro-F1 0.668173. Neutral is the majority class. No missing values or duplicate rows within individual splits were observed; cross-split overlap was not checked.

Aggregate metrics and figures are in `results/`. Raw tweets, saved Arrow datasets and per-tweet predictions are omitted from this package; the notebook regenerates them locally. Package versions are recorded in notebook outputs, but installation is not version-pinned. Cross-dataset generalization is not covered here.
