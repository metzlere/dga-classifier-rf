# DGA Classifier — Inference Bundle

Self-contained bundle for running the trained DGA (Domain Generation Algorithm)
classifier in another environment. It detects DGA domains, including the harder
dictionary-concatenation families (suppobox, matsnu, gozi, nymaim).

## What's in here

| File | What it is |
|------|------------|
| `dga_predict.py` | Everything: feature engineering + model loading + CLI/API. One file, no other local imports. |
| `rf_dga_classifier.joblib` | The trained Random Forest. |
| `vendor/wordsegment/` | wordsegment, shipped in-bundle (pure Python, zero deps). Loaded automatically; no install needed. |
| `requirements-inference.txt` | Pinned Python deps (inference only). |
| `README.md` | This file. |

The model is JUST the Random Forest. The 17 features it needs are computed at
predict time inside `dga_predict.py`. That's why the script ships with it. The
two travel together or predictions are meaningless.

## Setup

```bash
python -m venv venv && source venv/bin/activate     # Python 3.13 recommended
pip install -r requirements-inference.txt
```

Air-gapped / no PyPI? On a connected machine run
`pip download -r requirements-inference.txt -d wheels/`, copy the `wheels/`
folder over, then
`pip install --no-index --find-links wheels/ -r requirements-inference.txt`.
Nothing in here phones home at runtime.

## Use it

CLI:

```bash
python dga_predict.py heavyfriendship.net google.com xkrj3hq9d.com
python dga_predict.py --file domains.txt --threshold 0.5
```

As a library:

```python
from dga_predict import classify
classify(["heavyfriendship.net", "google.com"])
# [{'domain': 'heavyfriendship.net', 'label': 'DGA',    'dga_prob': 0.81},
#  {'domain': 'google.com',          'label': 'Benign', 'dga_prob': 0.04}]
```

## Things that will silently break it (read this)

1. **Pass a bare domain, not a URL.** `https://foo.com/path?x=1` must be reduced
   to `foo.com` first (e.g. `urllib.parse.urlparse(u).hostname`). The features
   run on whatever string you pass, so a full URL produces garbage.

2. **Don't change the feature functions** in `dga_predict.py` without
   retraining. The model expects those exact 17 features in that exact order.

3. **Keep scikit-learn pinned** to the version in `requirements-inference.txt`
   (the model is pickled with that exact version; a different one may fail to
   unpickle). wordsegment is
   already handled: it's vendored in `./vendor` (its built-in word list is the
   feature dictionary), so don't pip install a different version alongside it.
   If you delete `./vendor`, install `wordsegment==1.3.1` instead.

4. **Model path.** Defaults to `rf_dga_classifier.joblib` next to the script.
   Moving it? Set the `DGA_MODEL_PATH` env var.

## Model performance (held-out test set)

Overall: accuracy 0.92, ROC AUC 0.98. Strong on random-character DGA families
(near-perfect). Dictionary families are harder: matsnu ~0.95 recall, nymaim
~0.61, suppobox ~0.39 (suppobox is two common dictionary words and is the
known-hardest case). Tune `threshold` to trade recall vs. false positives for
your use case.
