"""
Train the character-level neural DGA classifier (CNN + BiLSTM).

This is the neural alternative to `scripts/train.py`. It reads raw domain
strings instead of hand features and does markedly better on the dict-concat
families. Same train/test split as the RF pipeline, so the numbers are
directly comparable.

Usage
-----
    python -m scripts.train_neural

Needs torch:  pip install torch
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from sklearn.model_selection import train_test_split

from src.config import load_config
from src.data import load_raw_domains
from src import neural


def main():
    config = load_config()

    print("Loading domains...")
    df = load_raw_domains(config).reset_index(drop=True)
    print(f"  {len(df):,} domains")

    domains = df["domain"].values
    labels = df["label"].values
    meta = df[["domain", "family"]]

    d_tr, d_te, y_tr, y_te, _, meta_te = train_test_split(
        domains, labels, meta,
        test_size=config["data"]["test_size"],
        random_state=config["data"]["random_state"],
        stratify=labels,
    )
    print(f"  Train: {len(d_tr):,}   Test: {len(d_te):,}")
    print(f"  Device: {neural.get_device()}")

    print("\nTraining char CNN+BiLSTM...")
    model = neural.build_model(config)
    model = neural.train(model, d_tr, y_tr, config)

    print("\nEvaluating...")
    metrics = neural.evaluate(model, d_te, y_te, config)
    print(f"  Accuracy:   {metrics['accuracy']:.4f}")
    print(f"  Precision:  {metrics['precision']:.4f}")
    print(f"  Recall:     {metrics['recall']:.4f}")
    print(f"  F1:         {metrics['f1']:.4f}")
    print(f"  ROC AUC:    {metrics['roc_auc']:.4f}")
    print(f"  Benign FPR: {metrics['benign_fpr']:.2%}")

    print("\nPer-family breakdown:")
    family_df = neural.evaluate_by_family(
        model, d_te, y_te, meta_te["family"].values, config)
    print(family_df.to_string(index=False))

    path = neural.save_model(model, config)
    print(f"\nModel saved to {path}")


if __name__ == "__main__":
    main()
