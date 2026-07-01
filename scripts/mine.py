"""
Mine your own (unlabeled) traffic for dictionary-DGA candidates.

Point this at a dump of domains from your network. It scores every one with
the neural model and hands back the most DGA-like ones as a CSV for you to
eyeball and label. That labeled CSV feeds straight into scripts/retrain_custom.py.

This is how you get from a handful of examples to enough labeled data to
retrain on, without ever sending your traffic anywhere.

Usage
-----
    # score raw traffic, get the 500 most suspicious as a CSV to label
    python -m scripts.mine data/custom/traffic.txt --top 500 --out data/custom/to_label.csv

    # only surface things shaped like dict-concat DGAs (3+ real words, high coverage)
    python -m scripts.mine data/custom/traffic.txt --fingerprint --top 500

    # use your already-retrained custom model instead of the base one
    python -m scripts.mine data/custom/traffic.txt --custom-model

Then: open the CSV, put 1 (DGA) or 0 (benign) in the 'label' column, save,
and hand it to retrain_custom.py.

Needs torch:  pip install torch
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd

from src.config import load_config
from src.data import read_domains
from src import neural


def _fingerprint(domains, config):
    """Cheap dict-concat shape signals per domain: word_count + coverage.

    Reuses the same word segmentation the RF features use, so 'shaped like a
    dictionary DGA' means the same thing across the codebase.
    """
    from src.features import _segment_domain  # word list per SLD
    min_len = config["features"]["min_word_length"]
    counts, covs = [], []
    for d in domains:
        sld = str(d).split(".")[0]
        words = [w for w in _segment_domain(sld) if len(w) >= min_len]
        counts.append(len(words))
        covs.append(sum(len(w) for w in words) / max(len(sld), 1))
    return counts, covs


def main():
    p = argparse.ArgumentParser(description="Score your traffic and surface DGA candidates.")
    p.add_argument("input", help="File of domains to score (.txt one-per-line, or .csv with a 'domain' column).")
    p.add_argument("--top", type=int, default=500, help="How many top-scoring domains to output (default: 500).")
    p.add_argument("--min-prob", type=float, default=0.0, help="Only keep domains with P(DGA) >= this (default: 0).")
    p.add_argument("--fingerprint", action="store_true",
                   help="Also compute word_count/coverage and keep only dict-concat-shaped domains (3+ words, coverage >= 0.9).")
    p.add_argument("--custom-model", action="store_true",
                   help="Use models/char_dga_custom.pt (your retrained model) instead of the base model.")
    p.add_argument("--out", "-o", type=str, default=None, help="Where to write the CSV (default: <input>.candidates.csv).")
    args = p.parse_args()

    config = load_config()
    if args.custom_model:
        config["neural"]["model_path"] = config["neural"]["custom_model_path"]

    df = read_domains(args.input)
    print(f"Loaded {len(df):,} domains from {args.input}", flush=True)

    print(f"Scoring with {'custom' if args.custom_model else 'base'} neural model "
          f"({neural.get_device()})...", flush=True)
    model = neural.load_model(config)
    df["dga_prob"] = neural.predict_proba(model, df["domain"].values, config)

    if args.fingerprint:
        counts, covs = _fingerprint(df["domain"].values, config)
        df["word_count"] = counts
        df["coverage"] = [round(c, 3) for c in covs]
        keep = (df["word_count"] >= 3) & (df["coverage"] >= 0.9)
        print(f"  fingerprint filter: {int(keep.sum()):,}/{len(df):,} look dict-concat shaped", flush=True)
        df = df[keep]

    df = df[df["dga_prob"] >= args.min_prob].sort_values("dga_prob", ascending=False)
    out_df = df.head(args.top).copy()
    out_df["label"] = ""       # you fill this in: 1 = DGA, 0 = benign
    out_df["family"] = ""      # optional: name the family for your DGA rows

    cols = ["domain", "dga_prob"] + (["word_count", "coverage"] if args.fingerprint else []) + ["label", "family"]
    out_path = Path(args.out) if args.out else Path(str(args.input) + ".candidates.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df[cols].to_csv(out_path, index=False)

    print(f"\nTop {len(out_df)} candidates written to {out_path}", flush=True)
    print("Label them (1=DGA, 0=benign) in the 'label' column, then:", flush=True)
    print(f"  python -m scripts.retrain_custom --dga {out_path}", flush=True)
    print("\nPreview (highest P(DGA) first):", flush=True)
    print(out_df[cols[:-1]].head(15).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
