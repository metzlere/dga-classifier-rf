"""
Character-level neural DGA classifier (CNN + BiLSTM hybrid).

This is an alternative to the random forest in `model.py`. It reads the raw
domain string character-by-character instead of hand-engineered lexical
features, which turns out to work a lot better on the dictionary-concat
families (suppobox/nymaim/gozi) that chain real English words. Those families
look benign to the RF's per-domain stats, but the char model picks up on the
concatenation structure directly.

Public API mirrors `model.py`: build_model, train, evaluate,
evaluate_by_family, save_model, load_model.

Needs torch (not in the base requirements). Install with:
    pip install torch
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.config import PROJECT_ROOT, load_config

# Char vocab: index 0 = pad, 1 = unknown, then these chars.
CHARS = "abcdefghijklmnopqrstuvwxyz0123456789-._"
STOI = {c: i + 2 for i, c in enumerate(CHARS)}
VOCAB_SIZE = len(CHARS) + 2


def _nconf(config: dict) -> dict:
    return (config or load_config()).get("neural", {})


def get_device() -> torch.device:
    """Pick the best available device (Apple MPS > CUDA > CPU)."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def encode(domain: str, max_len: int) -> np.ndarray:
    """Map a domain string to a fixed-length array of char indices."""
    d = str(domain).lower()[:max_len]
    arr = np.zeros(max_len, dtype=np.int64)
    for i, c in enumerate(d):
        arr[i] = STOI.get(c, 1)
    return arr


def encode_batch(domains, max_len: int) -> np.ndarray:
    """Encode an iterable of domains into an (N, max_len) int array."""
    return np.stack([encode(d, max_len) for d in domains])


class CharDGANet(nn.Module):
    """CNN (multi-kernel) + BiLSTM hybrid over character embeddings."""

    def __init__(self, vocab=VOCAB_SIZE, emb=64, nfilters=192,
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
        e = self.emb(x)                                   # (B, L, emb)
        ec = e.transpose(1, 2)                            # (B, emb, L)
        conv = [torch.relu(c(ec)).max(dim=2).values for c in self.convs]
        lstm_out, _ = self.lstm(e)                        # (B, L, 2H)
        lstm_feat = lstm_out.max(dim=1).values            # global max pool over time
        h = torch.cat(conv + [lstm_feat], dim=1)
        h = self.drop(torch.relu(self.fc1(self.drop(h))))
        return self.fc2(h).squeeze(1)                     # raw logits


def build_model(config: dict | None = None) -> CharDGANet:
    """Create a CharDGANet from the `neural` config section."""
    nc = _nconf(config)
    return CharDGANet(
        emb=nc.get("embedding_dim", 64),
        nfilters=nc.get("conv_filters", 192),
        kernels=tuple(nc.get("kernel_sizes", [2, 3, 4, 5])),
        lstm_hidden=nc.get("lstm_hidden", 128),
        dropout=nc.get("dropout", 0.4),
    )


def train(model: CharDGANet, domains, labels,
          config: dict | None = None, verbose: bool = True) -> CharDGANet:
    """
    Fit the char model.

    Parameters
    ----------
    model : CharDGANet
    domains : iterable of str
    labels : iterable of {0, 1}
    config : dict, optional
    verbose : bool
        Print per-epoch loss.
    """
    nc = _nconf(config)
    max_len = nc.get("max_len", 63)
    epochs = nc.get("epochs", 10)
    bs = nc.get("batch_size", 512)
    lr = nc.get("learning_rate", 1e-3)
    wd = nc.get("weight_decay", 1e-5)

    torch.manual_seed(nc.get("random_state", 42))
    dev = get_device()
    model = model.to(dev)

    X = torch.from_numpy(encode_batch(domains, max_len))
    y = torch.from_numpy(np.asarray(labels, dtype=np.float32))

    # Handle class imbalance via pos_weight (generalizes past the 50/50 split).
    n_pos = float((y == 1).sum()); n_neg = float((y == 0).sum())
    pos_w = torch.tensor([n_neg / max(n_pos, 1.0)], dtype=torch.float32, device=dev)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=5, gamma=0.5)

    n = len(X)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n)
        total = 0.0
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            xb = X[idx].to(dev); yb = y[idx].to(dev)
            opt.zero_grad()
            loss = lossf(model(xb), yb)
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        sched.step()
        if verbose:
            print(f"  epoch {ep + 1:2d}/{epochs}  loss={total / n:.4f}", flush=True)

    return model


def predict_proba(model: CharDGANet, domains, config: dict | None = None) -> np.ndarray:
    """Return P(DGA) for each domain."""
    nc = _nconf(config)
    max_len = nc.get("max_len", 63)
    dev = next(model.parameters()).device
    X = torch.from_numpy(encode_batch(domains, max_len))
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), 2048):
            out.append(torch.sigmoid(model(X[i:i + 2048].to(dev))).cpu().numpy())
    return np.concatenate(out)


def predict(model: CharDGANet, domains, config: dict | None = None) -> np.ndarray:
    """Return 0/1 predictions using the config threshold."""
    thr = _nconf(config).get("threshold", 0.5)
    return (predict_proba(model, domains, config) >= thr).astype(int)


def evaluate(model: CharDGANet, domains, labels, config: dict | None = None) -> dict:
    """Overall metrics + benign false-positive rate."""
    from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                                 f1_score, roc_auc_score, confusion_matrix)
    proba = predict_proba(model, domains, config)
    thr = _nconf(config).get("threshold", 0.5)
    pred = (proba >= thr).astype(int)
    y = np.asarray(labels, dtype=int)
    cm = confusion_matrix(y, pred)  # [[tn, fp], [fn, tp]]
    tn, fp = int(cm[0][0]), int(cm[0][1])
    return {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "roc_auc": roc_auc_score(y, proba),
        "benign_fpr": fp / max(tn + fp, 1),
        "confusion_matrix": cm.tolist(),
    }


def evaluate_by_family(model: CharDGANet, domains, labels, families,
                       config: dict | None = None) -> pd.DataFrame:
    """Per-family recall breakdown (the key view for concat-DGA work)."""
    from sklearn.metrics import recall_score, precision_score, f1_score
    thr = _nconf(config).get("threshold", 0.5)
    pred = (predict_proba(model, domains, config) >= thr).astype(int)
    y = np.asarray(labels, dtype=int)
    fam = np.asarray(families)
    rows = []
    for f in sorted(set(fam)):
        m = fam == f
        pos = 0 if f == "benign" else 1
        rows.append({
            "family": f,
            "count": int(m.sum()),
            "recall": recall_score(y[m], pred[m], pos_label=pos, zero_division=0),
            "precision": precision_score(y[m], pred[m], pos_label=pos, zero_division=0),
            "f1": f1_score(y[m], pred[m], pos_label=pos, zero_division=0),
        })
    return pd.DataFrame(rows).sort_values("f1", ascending=True)


def save_model(model: CharDGANet, config: dict | None = None):
    """Save weights + arch/vocab metadata so load_model can reconstruct."""
    config = config or load_config()
    nc = _nconf(config)
    path = PROJECT_ROOT / nc.get("model_path", "models/char_dga.pt")
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": model.state_dict(),
        "arch": {
            "emb": nc.get("embedding_dim", 64),
            "nfilters": nc.get("conv_filters", 192),
            "kernels": tuple(nc.get("kernel_sizes", [2, 3, 4, 5])),
            "lstm_hidden": nc.get("lstm_hidden", 128),
            "dropout": nc.get("dropout", 0.4),
        },
        "max_len": nc.get("max_len", 63),
        "threshold": nc.get("threshold", 0.5),
        "chars": CHARS,
    }, path)
    return path


def load_model(config: dict | None = None) -> CharDGANet:
    """Load a saved char model onto the best available device."""
    config = config or load_config()
    nc = _nconf(config)
    path = PROJECT_ROOT / nc.get("model_path", "models/char_dga.pt")
    ckpt = torch.load(path, map_location="cpu")
    if ckpt.get("chars", CHARS) != CHARS:
        raise ValueError("Saved char vocab differs from current CHARS")
    model = CharDGANet(**ckpt["arch"])
    model.load_state_dict(ckpt["state_dict"])
    return model.to(get_device())
