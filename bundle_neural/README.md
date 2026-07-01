# DGA Classifier — Neural Inference Bundle

Self-contained bundle for running the trained **neural** DGA classifier (a
char-level CNN + BiLSTM) in another environment. It's a lot stronger than the
random-forest bundle on the hard dictionary-concatenation families (suppobox,
matsnu, gozi, nymaim).

## What's in here

| File | What it is |
|------|------------|
| `dga_predict_neural.py` | Everything: model architecture + weight loading + CLI/API. One file, no other local imports. |
| `char_dga_weights.npz` | The trained weights, as plain numpy arrays. |
| `char_dga_meta.json` | Architecture params, char vocab, max length, threshold. |
| `requirements-inference.txt` | Pinned Python deps (inference only). |
| `README.md` | This file. |

The weights are shipped as **numpy, not a torch pickle**. The script rebuilds the
model architecture and loads the arrays into it. That's why this works on any
torch 2.x, no matter which version trained the weights (no pickle version
mismatch to worry about).

## Setup

The one dependency that isn't tiny is **torch**, and it is NOT vendored (it's a
large compiled library). The target env must have it. If you already run
PyTorch there, you're done, nothing new to install.

```bash
python -m venv venv && source venv/bin/activate     # Python 3.9+ fine
pip install -r requirements-inference.txt           # torch (any 2.x) + numpy
```

Already have torch? Then just `pip install numpy` if it's somehow missing, and go.

Air-gapped / no PyPI? On a connected machine run
`pip download -r requirements-inference.txt -d wheels/`, copy the `wheels/`
folder over, then
`pip install --no-index --find-links wheels/ -r requirements-inference.txt`.
Nothing here phones home at runtime. The model runs on CPU.

## Use it

CLI:

```bash
python dga_predict_neural.py heavyfriendship.net google.com xkrj3hq9d.com
python dga_predict_neural.py --file domains.txt --threshold 0.5
```

As a library:

```python
from dga_predict_neural import classify
classify(["heavyfriendship.net", "google.com"])
# [{'domain': 'heavyfriendship.net', 'label': 'DGA',    'dga_prob': 0.81},
#  {'domain': 'google.com',          'label': 'Benign', 'dga_prob': 0.02}]
```

## Things that will silently break it (read this)

1. **Pass a bare domain, not a URL.** `https://foo.com/path?x=1` must be reduced
   to `foo.com` first (e.g. `urllib.parse.urlparse(u).hostname`). The model runs
   on whatever string you pass.

2. **Keep the three model files together.** `dga_predict_neural.py`,
   `char_dga_weights.npz`, and `char_dga_meta.json` must sit in the same folder
   (or point `DGA_MODEL_DIR` at wherever they live). The weights and the char
   vocab in the meta file travel together or predictions are meaningless.

3. **Don't edit the `CharDGANet` class or `encode()`** in the script. They have
   to match the architecture the weights were trained with. If you retrain with
   different hyperparameters, rebuild the bundle (`python -m scripts.build_bundle_neural`)
   rather than hand-editing.

4. **torch version.** Any 2.x works because weights load from numpy, not a
   pickle. It runs CPU-only; no GPU needed.

## Model performance (held-out test set)

Overall: accuracy 0.98, ROC AUC 0.997, benign false-positive rate ~1.6%.
Per-family recall on the hard dictionary families: suppobox ~0.98, gozi ~0.91,
nymaim ~0.83, matsnu ~0.96. Every family lands above 0.82. Tune `threshold` to
trade recall vs. false positives for your use case.

Note: this catches dictionary families it was *trained on*. For a family unique
to your network, retrain on your own labeled data first (see the repo's
self-serve pipeline: `scripts/mine.py` + `scripts/retrain_custom.py`), then
rebuild this bundle from the resulting model.
