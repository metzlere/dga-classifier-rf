"""
Retrain the neural DGA model on YOUR labeled domains.

Drop in your confirmed DGA domains (e.g. the labeled CSV from scripts/mine.py)
and, ideally, a sample of your real benign traffic. This adds your family to
the training set and retrains, then reports recall on your family and your
benign false-positive rate. The base model is left untouched — the custom
model is saved separately (models/char_dga_custom.pt).

This is the real fix for a family the public data doesn't cover: the model
can only reliably catch your family once your family is in training, and it
can only calibrate false positives against your real benign.

Input formats (both accept .txt one-per-line, or .csv):
  --dga     Your DGA domains. A CSV may carry:
              * a 'label' column (1=DGA, 0=benign)  -> a mine.py CSV works as-is,
                its benign rows are used as benign automatically
              * a 'family' column                    -> names the family per row
            With no label column, every row is treated as DGA.
  --benign  Your benign domains (all treated as benign). Optional but strongly
            recommended — it's what calibrates false positives to your network.

Usage
-----
    python -m scripts.retrain_custom --dga data/custom/to_label.csv
    python -m scripts.retrain_custom --dga data/custom/dga.csv --benign data/custom/benign.txt
    python -m scripts.retrain_custom --dga ... --benign ... --replace-benign --epochs 12

Needs torch:  pip install torch
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import load_config
from src.data import load_raw_domains, read_domains
from src import neural


def _load_custom(args, default_family):
    """Turn the --dga / --benign files into a (domain, label, family) frame."""
    rows = []

    if args.dga:
        d = read_domains(args.dga)
        if "label" in d.columns:
            d["label"] = pd.to_numeric(d["label"], errors="coerce")
            labeled = d.dropna(subset=["label"])
            skipped = len(d) - len(labeled)
            if skipped:
                print(f"  note: skipped {skipped} unlabeled rows in {args.dga}", flush=True)
            d = labeled
            d["label"] = d["label"].astype(int)
        else:
            d["label"] = 1  # no label column -> all DGA
        if "family" not in d.columns:
            d["family"] = ""
        d["family"] = d["family"].fillna("").astype(str).str.strip()
        d.loc[(d["label"] == 1) & (d["family"] == ""), "family"] = default_family
        d.loc[d["label"] == 0, "family"] = "benign"
        rows.append(d[["domain", "label", "family"]])

    if args.benign:
        b = read_domains(args.benign)
        b["label"] = 0
        b["family"] = "benign"
        rows.append(b[["domain", "label", "family"]])

    if not rows:
        raise SystemExit("Provide --dga and/or --benign.")
    return pd.concat(rows, ignore_index=True).drop_duplicates(subset="domain")


def _split(df, test_size, seed):
    """Stratified split by label; falls back to unstratified for tiny inputs."""
    strat = df["label"] if df["label"].value_counts().min() >= 2 else None
    return train_test_split(df, test_size=test_size, random_state=seed, stratify=strat)


def main():
    p = argparse.ArgumentParser(description="Retrain the neural model on your labeled domains.")
    p.add_argument("--dga", type=str, help="Your DGA (or labeled) domains file.")
    p.add_argument("--benign", type=str, help="Your benign domains file.")
    p.add_argument("--family-name", type=str, default="custom_dga",
                   help="Family name for DGA rows that don't carry their own (default: custom_dga).")
    p.add_argument("--replace-benign", action="store_true",
                   help="Drop the built-in Alexa benign and use ONLY your benign (best if you have enough).")
    p.add_argument("--epochs", type=int, default=None, help="Override training epochs.")
    args = p.parse_args()

    config = load_config()
    if args.epochs:
        config["neural"]["epochs"] = args.epochs
    seed = config["data"]["random_state"]
    test_size = config["data"]["test_size"]

    print("Loading base dataset...")
    base = load_raw_domains(config)[["domain", "label", "family"]]

    print("Loading your labeled domains...")
    custom = _load_custom(args, args.family_name)
    # Your rows win on any domain collision with the base set.
    base = base[~base["domain"].isin(set(custom["domain"]))]
    if args.replace_benign:
        base = base[base["family"] != "benign"]
        print("  --replace-benign: dropped built-in Alexa benign")

    n_cust_dga = int((custom["label"] == 1).sum())
    n_cust_ben = int((custom["label"] == 0).sum())
    fams = sorted(custom.loc[custom["label"] == 1, "family"].unique())
    print(f"  added {n_cust_dga:,} DGA ({', '.join(fams) or 'none'}) + {n_cust_ben:,} benign of yours")

    # Split base and custom separately so your family is guaranteed in the test set.
    base_tr, base_te = _split(base, test_size, seed)
    parts_tr, parts_te = [base_tr], [base_te]
    if len(custom) >= 5:
        cust_tr, cust_te = _split(custom, test_size, seed)
        parts_tr.append(cust_tr); parts_te.append(cust_te)
    else:  # too few to hold out — train on all of them, they just won't appear in the test report
        parts_tr.append(custom)
        print("  (too few custom rows to hold out a test slice; training on all of them)")

    train_df = pd.concat(parts_tr, ignore_index=True).drop_duplicates(subset="domain")
    test_df = pd.concat(parts_te, ignore_index=True).drop_duplicates(subset="domain")
    print(f"  Train: {len(train_df):,}   Test: {len(test_df):,}")

    print(f"\nRetraining char CNN+BiLSTM ({neural.get_device()})...")
    model = neural.build_model(config)
    model = neural.train(model, train_df["domain"].values, train_df["label"].values, config)

    print("\nEvaluating...")
    metrics = neural.evaluate(model, test_df["domain"].values, test_df["label"].values, config)
    print(f"  Accuracy:   {metrics['accuracy']:.4f}")
    print(f"  Recall:     {metrics['recall']:.4f}")
    print(f"  Benign FPR: {metrics['benign_fpr']:.2%}   <- calibrated to your benign if you supplied it")

    fam_df = neural.evaluate_by_family(
        model, test_df["domain"].values, test_df["label"].values,
        test_df["family"].values, config)
    print("\nPer-family breakdown (your families first):")
    yours = set(fams) | ({"benign"} if n_cust_ben else set())
    mine_rows = fam_df[fam_df["family"].isin(yours)]
    rest = fam_df[~fam_df["family"].isin(yours)]
    print(pd.concat([mine_rows, rest]).to_string(index=False))

    # Save to the CUSTOM path so the base model is preserved.
    config["neural"]["model_path"] = config["neural"]["custom_model_path"]
    path = neural.save_model(model, config)
    print(f"\nCustom model saved to {path}")
    print("Use it with:  python -m scripts.predict --neural --custom-model <domain>")
    print("Mine more with: python -m scripts.mine <traffic> --custom-model")


if __name__ == "__main__":
    main()
