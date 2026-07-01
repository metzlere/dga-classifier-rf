"""
Download training data and write the two CSVs the pipeline expects.

Source
------
chrmor/DGA_domains_dataset (https://github.com/chrmor/DGA_domains_dataset):
a single CSV of 675k domains, 50% benign (Alexa) and 50% DGA, with the
malicious half split evenly across 25 DGA families. Includes the
dictionary-concatenation families this project targets (suppobox, matsnu,
gozi, nymaim). Free for research use; cite Cucchiarelli et al. (2021).

The source file has no header and three columns: label,family,domain
where label is "legit" or "dga".

Usage
-----
    python -m scripts.fetch_data            # full dataset (~20 MB)
    python -m scripts.fetch_data --sample   # smaller sample (~300 KB), faster
"""

import argparse
import csv
import sys
import urllib.request
from pathlib import Path

DATA_DIR = Path(__file__).parent.parent / "data"

FULL_URL = "https://raw.githubusercontent.com/chrmor/DGA_domains_dataset/master/dga_domains_full.csv"
SAMPLE_URL = "https://raw.githubusercontent.com/chrmor/DGA_domains_dataset/master/dga_domains_sample.csv"


def main():
    parser = argparse.ArgumentParser(description="Download and prepare DGA training data.")
    parser.add_argument("--sample", action="store_true",
                        help="Use the smaller sample file instead of the full dataset.")
    args = parser.parse_args()

    url = SAMPLE_URL if args.sample else FULL_URL
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Downloading {url} ...")
    with urllib.request.urlopen(url) as resp:
        raw = resp.read().decode("utf-8")

    benign_path = DATA_DIR / "benign_domains.csv"
    dga_path = DATA_DIR / "dga_domains.csv"

    n_benign = 0
    n_dga = 0
    with open(benign_path, "w", newline="") as bf, open(dga_path, "w", newline="") as df:
        bw = csv.writer(bf)
        dw = csv.writer(df)
        bw.writerow(["domain"])
        dw.writerow(["domain", "family"])

        for row in csv.reader(raw.splitlines()):
            if len(row) != 3:
                continue
            label, family, domain = row
            domain = domain.strip().lower()
            if not domain:
                continue
            if label == "legit":
                bw.writerow([domain])
                n_benign += 1
            elif label == "dga":
                dw.writerow([domain, family])
                n_dga += 1

    if n_benign == 0 or n_dga == 0:
        print("ERROR: parsed 0 rows for one of the classes — source format may have changed.",
              file=sys.stderr)
        sys.exit(1)

    print(f"Wrote {n_benign:,} benign domains -> {benign_path}")
    print(f"Wrote {n_dga:,} DGA domains     -> {dga_path}")
    print("\nDone. Train with:\n    python -m scripts.train")


if __name__ == "__main__":
    main()
