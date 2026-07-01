# DGA Classifier

Detects Domain Generation Algorithm (DGA) domains, with particular focus on **dictionary-concatenation DGAs** (suppobox, matsnu, gozi, nymaim, etc.) that evade simple entropy-based detectors.

Ships two models. A **Random Forest** on hand-engineered lexical features (interpretable, fast, CPU-only, no torch), and a stronger **character-level neural net** (CNN + BiLSTM) that reads the raw domain and does a lot better on the hard dictionary families. Plus a self-serve pipeline to retrain the neural model on your own traffic, and deployment bundles for both.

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
├── config/config.yaml         # RF + neural params, paths, thresholds
├── data/                      # Domain lists (not committed, see Data section)
│   └── custom/                # Your own labeled traffic for self-serve retrain (gitignored)
├── models/                    # Trained models (generated): rf_dga_classifier.joblib, char_dga.pt
├── notebooks/
│   └── evaluation.ipynb       # EDA, per-family eval, error analysis
├── scripts/
│   ├── train.py               # Train the random forest
│   ├── train_neural.py        # Train the char CNN+BiLSTM
│   ├── predict.py             # Classify domains (add --neural for the neural model)
│   ├── mine.py                # Surface DGA candidates from your traffic to label
│   ├── retrain_custom.py      # Retrain the neural model on your labeled domains
│   ├── build_bundle.py        # Package the RF for deployment
│   └── build_bundle_neural.py # Package the neural model for deployment
├── src/
│   ├── config.py              # Configuration loader
│   ├── data.py                # Data loading and preparation
│   ├── features.py            # Feature engineering (for the RF)
│   ├── model.py               # Random forest train/eval
│   └── neural.py              # Char CNN+BiLSTM train/eval/save/load
├── bundle/                    # Self-contained RF inference bundle (source)
├── bundle_neural/             # Self-contained neural inference bundle (source)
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

## Neural classifier (char CNN + BiLSTM)

The random forest reads hand-engineered lexical features. There's also a
character-level neural model (`src/neural.py`) that reads the raw domain string
and does a lot better on the hard dictionary-concat families, because it picks
up on the concatenation structure directly instead of through summary stats.

Same data and same train/test split as the RF, so the numbers are comparable:

| Family | RF | Neural |
|--------|-----|--------|
| suppobox | 0.39 | 0.98 |
| nymaim | 0.60 | 0.83 |
| gozi | 0.71 | 0.91 |
| matsnu | 0.95 | 0.96 |
| benign FPR | ~5.8% | ~1.6% |
| overall acc | ~0.92 | 0.98 |

Every family lands above 0.82 recall and the false-positive rate drops to about
a third of the RF's. Needs torch (`pip install torch`, it's marked optional in
`requirements.txt`). Uses Apple MPS / CUDA automatically if present.

```bash
# train the neural model -> models/char_dga.pt
python -m scripts.train_neural

# classify with it
python -m scripts.predict --neural heavyfriendship.net google.com
```

Hyperparameters live under the `neural:` section of `config/config.yaml`.

## Retrain on your own traffic (self-serve)

The neural model is a big step up, but it can still miss a dictionary family it
was never trained on, and it calibrates false positives against public benign
(Alexa), not your network. The fix for both is to train on your own labeled
data. These scripts do that entirely on your machine, so nothing sensitive
leaves your environment. Drop your files in `data/custom/` (gitignored).

The loop is: mine candidates -> label them -> retrain -> repeat.

```bash
# 1. score your raw traffic, get the most DGA-like domains as a CSV to label.
#    --fingerprint keeps only domains shaped like dict-concat DGAs (3+ real words).
python -m scripts.mine data/custom/traffic.txt --fingerprint --top 500 \
    --out data/custom/to_label.csv

# 2. open to_label.csv, put 1 (DGA) or 0 (benign) in the 'label' column, save.

# 3. retrain on your labels (+ optionally a sample of your real benign).
#    Adds your family to training, saves to models/char_dga_custom.pt,
#    and reports recall on your family + your benign false-positive rate.
python -m scripts.retrain_custom --dga data/custom/to_label.csv \
    --benign data/custom/benign.txt

# 4. classify / mine again with your retrained model
python -m scripts.predict --neural --custom-model somedomain.com
python -m scripts.mine data/custom/more_traffic.txt --custom-model --fingerprint
```

Input files accept `.txt` (one domain per line) or `.csv` (with a `domain`
column). A labeled CSV from `mine.py` feeds straight into `retrain_custom.py`,
its `label` and `family` columns are read automatically. See
`data/custom/README.md` for the format details.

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

- **Two models, RF and neural** — The Random Forest gives interpretable feature importances, fast CPU training, and no torch dependency, so it's a solid, easy-to-debug baseline. But it tops out on the hard dictionary-concat families (suppobox ~0.39 recall), which is why there's also a character-level CNN+BiLSTM (`src/neural.py`) that reads the raw domain and does much better (suppobox ~0.98, benign FPR cut to roughly a third). Rule of thumb: reach for the RF when you want interpretability or can't add torch, reach for the neural model when you want the accuracy.
- **wordsegment for segmentation** — Uses dynamic programming against a unigram language model to split concatenated words. This is the backbone of the dictionary-coverage feature that separates concat-DGAs from benign domains.
- **Per-family evaluation** — Aggregate metrics hide the problem. A model with 99% accuracy can still miss 40% of suppobox domains. The per-family breakdown in `evaluate_by_family()` is the real scorecard.
- **Balanced class weights** — DGA datasets are often imbalanced. The `balanced` setting adjusts weights inversely proportional to class frequency.
