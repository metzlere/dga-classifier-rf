"""
Build training CSVs from public data sources.

Fetches:
  - Tranco top 1M (benign domains)
  - Bambenek DGA feed (random-char DGA families)
  - baderj/domain_generation_algorithms (suppobox, gozi word lists + DGA logic)

Generates:
  - data/benign_domains.csv
  - data/dga_domains.csv

Usage
-----
    python -m scripts.build_dataset
"""

import csv
import io
import re
import sys
import time
import zipfile
from ctypes import c_uint
from datetime import datetime, timedelta
from pathlib import Path
from urllib.request import urlopen

PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
DATA_DIR.mkdir(exist_ok=True)
RAW_DIR.mkdir(exist_ok=True)

BENIGN_SAMPLE_SIZE = 50_000
MAX_PER_FAMILY = 5_000

GITHUB_RAW = "https://raw.githubusercontent.com/baderj/domain_generation_algorithms/master"


# ── Helpers ─────────────────────────────────────────────────────────────────

def fetch(url: str, dest: Path) -> Path:
    """Download a URL to a local file if it doesn't already exist."""
    if dest.exists():
        print(f"  [cached] {dest.name}")
        return dest
    print(f"  Downloading {url}")
    data = urlopen(url).read()
    dest.write_bytes(data)
    return dest


# ── 1. Benign domains from Tranco ──────────────────────────────────────────

def fetch_benign() -> list[str]:
    """Fetch the Tranco top-1M list and return the top N domains."""
    print("\n[1/3] Fetching Tranco top-1M list...")
    zip_path = fetch("https://tranco-list.eu/top-1m.csv.zip", RAW_DIR / "tranco.zip")

    domains = []
    with zipfile.ZipFile(zip_path) as zf:
        with zf.open("top-1m.csv") as f:
            reader = csv.reader(io.TextIOWrapper(f, encoding="utf-8"))
            for i, row in enumerate(reader):
                if i >= BENIGN_SAMPLE_SIZE:
                    break
                domain = row[1].strip().lower()
                if domain:
                    domains.append(domain)

    print(f"  Benign domains: {len(domains):,}")
    return domains


# ── 2. Bambenek DGA feed ───────────────────────────────────────────────────

FAMILY_PATTERN = re.compile(
    r"Domain used by (.+?)(?:\s+DGA|\s+\(|\s*-\s*Flashback|\s*,)"
)


def fetch_bambenek() -> list[tuple[str, str]]:
    """Fetch the Bambenek DGA feed and return (domain, family) tuples."""
    print("\n[2/3] Fetching Bambenek DGA feed...")
    feed_path = fetch(
        "https://faf.bambenekconsulting.com/feeds/dga-feed.txt",
        RAW_DIR / "dga_feed.txt",
    )

    family_counts: dict[str, int] = {}
    rows = []

    with open(feed_path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split(",")
            if len(parts) < 2:
                continue

            domain = parts[0].strip().lower()
            description = parts[1].strip()

            match = FAMILY_PATTERN.search(description)
            if not match:
                continue
            family = match.group(1).strip().lower().replace(" ", "_")

            count = family_counts.get(family, 0)
            if count >= MAX_PER_FAMILY:
                continue
            family_counts[family] = count + 1
            rows.append((domain, family))

    print(f"  Bambenek families: {len(family_counts)}")
    for fam, cnt in sorted(family_counts.items(), key=lambda x: -x[1])[:10]:
        print(f"    {fam:30s} {cnt:,}")

    return rows


# ── 3. Dictionary-concatenation DGA generation ─────────────────────────────

def generate_suppobox() -> list[tuple[str, str]]:
    """
    Generate suppobox domains using the published DGA algorithm.

    Suppobox concatenates two English words from a fixed word list.
    Source: baderj/domain_generation_algorithms/suppobox
    """
    print("\n[3/3] Generating dictionary-concatenation DGA domains...")
    print("  Suppobox...")

    all_domains = set()
    for wl_num in [1, 2, 3]:
        wl_path = fetch(
            f"{GITHUB_RAW}/suppobox/words{wl_num}.txt",
            RAW_DIR / f"suppobox_words{wl_num}.txt",
        )
        with open(wl_path) as f:
            words = [w.strip() for w in f.readlines()]

        base = datetime(2020, 1, 1)
        for day_offset in range(0, 2200):
            t = time.mktime((base + timedelta(days=day_offset)).timetuple())
            seed = int(t) >> 9
            for _ in range(85):
                nr = seed
                res = 16 * [0]
                shuffle = [3, 9, 13, 6, 2, 4, 11, 7, 14, 1, 10, 5, 8, 12, 0]
                for i in range(15):
                    res[shuffle[i]] = nr % 2
                    nr = nr >> 1

                first_idx = 0
                for i in range(7):
                    first_idx = (first_idx << 1) ^ res[i]

                second_idx = 0
                for i in range(7, 15):
                    second_idx = (second_idx << 1) ^ res[i]
                second_idx += 0x80

                domain = words[first_idx] + words[second_idx] + ".net"
                all_domains.add(domain)
                seed += 1

    rows = [(d, "suppobox") for d in sorted(all_domains)]
    print(f"    Generated {len(rows):,} unique domains")
    return rows


def generate_gozi() -> list[tuple[str, str]]:
    """
    Generate gozi domains using the published DGA algorithm.

    Gozi concatenates fragments from word lists (Latin text, RFC text, etc.).
    Source: baderj/domain_generation_algorithms/gozi
    """
    print("  Gozi...")

    seeds_config = {
        "luther": {"div": 4, "tld": ".com", "nr": 12},
        "rfc4343": {"div": 3, "tld": ".com", "nr": 10},
        "nasa": {"div": 5, "tld": ".com", "nr": 12},
        "gpl": {"div": 5, "tld": ".ru", "nr": 10},
    }

    class Rand:
        def __init__(self, seed):
            self.r = c_uint(seed)

        def rand(self):
            self.r.value = 1664525 * self.r.value + 1013904223
            return self.r.value

    all_domains = set()
    for wl_name, cfg in seeds_config.items():
        wl_path = fetch(
            f"{GITHUB_RAW}/gozi/{wl_name}",
            RAW_DIR / f"gozi_{wl_name}.txt",
        )
        with open(wl_path) as f:
            words = [w.strip() for w in f if w.strip()]

        base = datetime(2020, 1, 1)
        for day_offset in range(0, 2200):
            d = base + timedelta(days=day_offset)
            diff = d - datetime.strptime("2015-01-01", "%Y-%m-%d")
            days_passed = diff.days // cfg["div"]
            seed = (1 << 16) + days_passed - 306607824
            r = Rand(seed)

            for _ in range(cfg["nr"]):
                r.rand()
                v = r.rand()
                length = v % 12 + 12
                domain = ""
                while len(domain) < length:
                    v = r.rand() % len(words)
                    word = words[v]
                    l = len(word)
                    if not r.rand() % 3:
                        l >>= 1
                    if len(domain) + l <= 24:
                        domain += word[:l]
                domain += cfg["tld"]
                all_domains.add(domain)

    rows = [(d, "gozi") for d in sorted(all_domains)]
    print(f"    Generated {len(rows):,} unique domains")
    return rows


# ── Main ────────────────────────────────────────────────────────────────────

def main():
    # Benign
    benign = fetch_benign()
    with open(DATA_DIR / "benign_domains.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["domain"])
        for d in benign:
            writer.writerow([d])

    # DGA: Bambenek (random-char families) + generated concat DGAs
    dga_rows = fetch_bambenek()
    dga_rows.extend(generate_suppobox())
    dga_rows.extend(generate_gozi())

    # Deduplicate
    seen = set()
    unique_rows = []
    for domain, family in dga_rows:
        if domain not in seen:
            seen.add(domain)
            unique_rows.append((domain, family))

    with open(DATA_DIR / "dga_domains.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["domain", "family"])
        for domain, family in unique_rows:
            writer.writerow([domain, family])

    # Summary
    from collections import Counter
    fam_counts = Counter(f for _, f in unique_rows)
    print(f"\n{'='*50}")
    print(f"Total benign: {len(benign):,}")
    print(f"Total DGA:    {len(unique_rows):,} ({len(fam_counts)} families)")
    print(f"\nFamily breakdown:")
    for fam, cnt in fam_counts.most_common():
        print(f"  {fam:30s} {cnt:,}")
    print(f"\nFiles written to {DATA_DIR}/")


if __name__ == "__main__":
    main()
