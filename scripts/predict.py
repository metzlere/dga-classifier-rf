"""
Classify a list of domains using a trained DGA model.

Usage
-----
    python -m scripts.predict domain1.com domain2.net domain3.org
    python -m scripts.predict --file domains.txt
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd

from src.config import load_config
from src.features import extract_features
from src.model import load_model


def main():
    parser = argparse.ArgumentParser(description="Classify domains as benign or DGA.")
    parser.add_argument("domains", nargs="*", help="Domains to classify.")
    parser.add_argument("--file", "-f", type=str, help="File with one domain per line.")
    parser.add_argument("--threshold", "-t", type=float, default=0.5,
                        help="Probability threshold for DGA label (default: 0.5).")
    parser.add_argument("--neural", "-n", action="store_true",
                        help="Use the char CNN+BiLSTM (src/neural.py) instead of the RF.")
    parser.add_argument("--custom-model", action="store_true",
                        help="With --neural, load your retrained model (neural.custom_model_path).")
    args = parser.parse_args()

    domains = list(args.domains)
    if args.file:
        with open(args.file) as f:
            domains.extend(line.strip() for line in f if line.strip())

    if not domains:
        parser.error("Provide domains as arguments or via --file.")

    config = load_config()

    if args.neural:
        from src import neural
        if args.custom_model:
            config["neural"]["model_path"] = config["neural"]["custom_model_path"]
        model = neural.load_model(config)
        probas = neural.predict_proba(model, domains, config)
    else:
        model = load_model(config)
        features = extract_features(pd.Series(domains), config)
        probas = model.predict_proba(features)[:, 1]

    labels = (probas >= args.threshold).astype(int)

    print(f"{'Domain':40s} {'Label':8s} {'DGA Prob':>8s}")
    print("-" * 58)
    for domain, label, prob in zip(domains, labels, probas):
        tag = "DGA" if label == 1 else "Benign"
        print(f"{domain:40s} {tag:8s} {prob:8.4f}")


if __name__ == "__main__":
    main()
