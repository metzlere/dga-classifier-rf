"""
Self-contained neural DGA classifier inference (char CNN + BiLSTM).

One file. It rebuilds the exact model architecture used at training time,
loads the weights from the numpy files shipped alongside it, and classifies
domains. No local imports, no src/ needed.

Weights are shipped as plain numpy (char_dga_weights.npz + char_dga_meta.json),
NOT a torch pickle, so this loads cleanly on any torch 2.x regardless of which
version produced them. The model runs on CPU.

Two ways to use it:

    # CLI
    python dga_predict_neural.py heavyfriendship.net google.com xkrj3hq9d.com
    python dga_predict_neural.py --file domains.txt --threshold 0.5

    # As a library
    from dga_predict_neural import classify
    classify(["heavyfriendship.net", "google.com"])
    # -> [{"domain": ..., "label": "DGA"/"Benign", "dga_prob": float}, ...]

Notes for whoever wires this into prod:
  * Pass a bare domain, NOT a full URL. Strip scheme/path first
    (e.g. urllib.parse.urlparse(u).hostname) before calling.
  * Weights default to the files next to this script. Override the directory
    with the DGA_MODEL_DIR env var if you relocate them.
  * Needs torch (any 2.x) and numpy. See requirements-inference.txt.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

# --- weight/metadata location --------------------------------------------

_DIR = Path(os.environ.get("DGA_MODEL_DIR", Path(__file__).parent))
_WEIGHTS = _DIR / "char_dga_weights.npz"
_META = _DIR / "char_dga_meta.json"

# --- char encoding (must match training) ---------------------------------

_META_D = json.loads(_META.read_text())
CHARS = _META_D["chars"]
MAX_LEN = _META_D["max_len"]
THRESHOLD = _META_D["threshold"]
STOI = {c: i + 2 for i, c in enumerate(CHARS)}   # 0 = pad, 1 = unknown


def encode(domain: str) -> np.ndarray:
    d = str(domain).lower()[:MAX_LEN]
    arr = np.zeros(MAX_LEN, dtype=np.int64)
    for i, c in enumerate(d):
        arr[i] = STOI.get(c, 1)
    return arr


# --- model (architecture must match src/neural.py CharDGANet) ------------

class CharDGANet(nn.Module):
    def __init__(self, vocab, emb=64, nfilters=192,
                 kernels=(2, 3, 4, 5), lstm_hidden=128, dropout=0.4):
        super().__init__()
        self.emb = nn.Embedding(vocab, emb, padding_idx=0)
        self.convs = nn.ModuleList(
            [nn.Conv1d(emb, nfilters, k, padding=k // 2) for k in kernels])
        self.lstm = nn.LSTM(emb, lstm_hidden, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(dropout)
        feat_dim = nfilters * len(kernels) + lstm_hidden * 2
        self.fc1 = nn.Linear(feat_dim, 128)
        self.fc2 = nn.Linear(128, 1)

    def forward(self, x):
        e = self.emb(x)
        ec = e.transpose(1, 2)
        conv = [torch.relu(c(ec)).max(dim=2).values for c in self.convs]
        lstm_out, _ = self.lstm(e)
        lstm_feat = lstm_out.max(dim=1).values
        h = torch.cat(conv + [lstm_feat], dim=1)
        h = self.drop(torch.relu(self.fc1(self.drop(h))))
        return self.fc2(h).squeeze(1)


def _load_model() -> CharDGANet:
    arch = _META_D["arch"]
    vocab = len(CHARS) + 2
    model = CharDGANet(
        vocab=vocab,
        emb=arch["emb"], nfilters=arch["nfilters"],
        kernels=tuple(arch["kernels"]), lstm_hidden=arch["lstm_hidden"],
        dropout=arch["dropout"],
    )
    data = np.load(_WEIGHTS)
    keys = _META_D["state_keys"]
    state = {k: torch.from_numpy(data[f"arr_{i}"]) for i, k in enumerate(keys)}
    model.load_state_dict(state)
    model.eval()
    return model


_MODEL = None


def _model() -> CharDGANet:
    global _MODEL
    if _MODEL is None:
        _MODEL = _load_model()
    return _MODEL


# --- public API ----------------------------------------------------------

def predict_proba(domains) -> np.ndarray:
    """P(DGA) for each domain (CPU, batched)."""
    model = _model()
    X = torch.from_numpy(np.stack([encode(d) for d in domains]))
    out = []
    with torch.no_grad():
        for i in range(0, len(X), 2048):
            out.append(torch.sigmoid(model(X[i:i + 2048])).numpy())
    return np.concatenate(out) if out else np.array([])


def classify(domains, threshold: float = None) -> list:
    """Return [{'domain', 'label', 'dga_prob'}, ...]."""
    thr = THRESHOLD if threshold is None else threshold
    probs = predict_proba(domains)
    return [
        {"domain": d, "label": "DGA" if p >= thr else "Benign",
         "dga_prob": round(float(p), 4)}
        for d, p in zip(domains, probs)
    ]


def main():
    ap = argparse.ArgumentParser(description="Classify domains as benign or DGA (neural).")
    ap.add_argument("domains", nargs="*", help="Domains to classify.")
    ap.add_argument("--file", "-f", help="File with one domain per line.")
    ap.add_argument("--threshold", "-t", type=float, default=THRESHOLD,
                    help=f"P(DGA) threshold for the DGA label (default: {THRESHOLD}).")
    args = ap.parse_args()

    domains = list(args.domains)
    if args.file:
        with open(args.file) as fh:
            domains.extend(line.strip() for line in fh if line.strip())
    if not domains:
        ap.error("Provide domains as arguments or via --file.")

    results = classify(domains, args.threshold)
    print(f"{'Domain':40s} {'Label':8s} {'DGA Prob':>8s}")
    print("-" * 58)
    for r in results:
        print(f"{r['domain']:40s} {r['label']:8s} {r['dga_prob']:8.4f}")


if __name__ == "__main__":
    main()
