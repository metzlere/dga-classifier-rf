# DGA Classifier — Random Forest

A Random Forest classifier for detecting Domain Generation Algorithm (DGA) domains, with particular focus on **dictionary-concatenation DGAs** (suppobox, matsnu, gozi, nymaim, etc.) that evade simple entropy-based detectors.

## Why Dictionary-Concatenation DGAs?

Most DGA classifiers perform well on random-character DGAs — domains like `xkrj3hq9d.com` are easy to distinguish from legitimate traffic. Dictionary-concatenation DGAs are harder: they combine real English words (e.g., `heavyfriendship.net`, `quicksilvermotion.com`) to produce domains with natural character distributions, reasonable entropy, and valid bigram frequencies.

This project targets that gap with features engineered specifically for word-boundary and segmentation analysis alongside standard lexical features.

## Features

The feature engineering pipeline (`src/features.py`) extracts 15 features in three categories:

**Character-level statistics** — length, Shannon entropy, digit ratio, unique character ratio, consonant-vowel ratio, hyphen presence

**N-gram / transition features** — mean and std-dev of English bigram frequency scores, longest consonant run, repeated character ratio

**Dictionary / segmentation features** (the key differentiator) — word count from segmentation, mean and max word length, dictionary coverage ratio, subdomain depth. These features exploit the fact that concat-DGA domains have *unusually high* dictionary coverage with *unusually many* short words — a pattern that separates them from both benign domains (one or two meaningful words) and random DGAs (no meaningful words).

## Project Structure

```
├── config/config.yaml         # Model parameters, paths, thresholds
├── data/                      # Domain lists (not committed — see Data section)
├── models/                    # Trained model and metrics (generated)
├── notebooks/
│   └── evaluation.ipynb       # EDA, per-family eval, error analysis
├── scripts/
│   ├── train.py               # End-to-end training pipeline
│   └── predict.py             # Classify new domains
├── src/
│   ├── config.py              # Configuration loader
│   ├── data.py                # Data loading and preparation
│   ├── features.py            # Feature engineering
│   └── model.py               # Model training and evaluation
└── requirements.txt
```

## Setup

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Data

This repo expects two CSV files in `data/`:

| File | Columns | Description |
|------|---------|-------------|
| `benign_domains.csv` | `domain` | Benign domains (e.g., from [Tranco](https://tranco-list.eu/) or Majestic Million) |
| `dga_domains.csv` | `domain`, `family` | DGA domains with family labels (e.g., from [DGArchive](https://dgarchive.caad.fkie.fraunhofer.de/) or [Bambenek](https://osint.bambenekconsulting.com/feeds/)) |

Optionally place an `english_words.txt` file in `data/` for the dictionary coverage feature. If absent, the pipeline falls back to [wordsegment](https://github.com/grantjenks/python-wordsegment)'s built-in vocabulary.

> Data files are not included in this repository. See the sources above for publicly available DGA feeds.

## Usage

### Train

```bash
python -m scripts.train
```

Outputs a trained model to `models/rf_dga_classifier.joblib` and metrics to `models/metrics.json`.

### Predict

```bash
# Classify individual domains
python -m scripts.predict google.com heavyfriendship.net xkrj3hq9d.com

# Classify from file
python -m scripts.predict --file domains.txt --threshold 0.5
```

### Evaluate

Open `notebooks/evaluation.ipynb` for detailed analysis including:
- Confusion matrix and ROC curve
- Per-DGA-family detection rates
- Feature importance ranking
- Feature distributions across benign, concat-DGA, and random-DGA categories
- Error analysis on misclassified concat-DGA domains

## Configuration

All parameters are in `config/config.yaml`:

```yaml
model:
  n_estimators: 500
  max_depth: 20
  min_samples_split: 5
  min_samples_leaf: 2
  class_weight: "balanced"
```

## Key Design Decisions

- **Random Forest over deep learning** — Interpretable feature importances, fast training, no GPU requirement, and competitive accuracy with well-engineered features. For a production system handling billions of queries, a gradient-boosted model or neural approach might edge ahead, but RF is a strong baseline that's easy to inspect and debug.
- **wordsegment for segmentation** — Uses dynamic programming against a unigram language model to split concatenated words. This is the backbone of the dictionary-coverage feature that separates concat-DGAs from benign domains.
- **Per-family evaluation** — Aggregate metrics hide the problem. A model with 99% accuracy can still miss 40% of suppobox domains. The per-family breakdown in `evaluate_by_family()` is the real scorecard.
- **Balanced class weights** — DGA datasets are often imbalanced. The `balanced` setting adjusts weights inversely proportional to class frequency.
