"""
Self-contained DGA classifier inference.

This single file reproduces the EXACT feature engineering used to train the
bundled model (models/features parity is required: the model is just a Random
Forest, the 17 features are computed here at predict time). Do not "improve" the
feature functions below without retraining, or predictions will silently drift.

Two ways to use it:

    # CLI
    python dga_predict.py heavyfriendship.net google.com xkrj3hq9d.com
    python dga_predict.py --file domains.txt --threshold 0.5

    # As a library
    from dga_predict import classify
    classify(["heavyfriendship.net", "google.com"])
    # -> [{"domain": ..., "label": "DGA"/"Benign", "dga_prob": float}, ...]

Notes for whoever wires this into prod:
  * Pass a bare domain, NOT a full URL. Strip scheme/path first
    (e.g. urllib.parse.urlparse(u).hostname) before calling.
  * The model file path defaults to rf_dga_classifier.joblib next to this
    script. Override with the DGA_MODEL_PATH env var if you relocate it.
  * Requires the pinned packages in requirements-inference.txt. The two that
    MUST match the training env are scikit-learn (joblib unpickling) and
    wordsegment (its built-in vocabulary IS the dictionary used for features).
"""

import argparse
import math
import os
import string
import sys
from collections import Counter
from pathlib import Path

# wordsegment is pure Python with zero dependencies and is shipped vendored in
# ./vendor so this bundle works on a host that doesn't have it installed. If a
# real wordsegment is pip-installed it must be 1.3.1 (the vendored copy is too).
_VENDOR = Path(__file__).parent / "vendor"
if _VENDOR.is_dir():
    sys.path.insert(0, str(_VENDOR))

import numpy as np
import pandas as pd
import joblib
import wordsegment

# --- model location -------------------------------------------------------

MODEL_PATH = Path(os.environ.get(
    "DGA_MODEL_PATH",
    Path(__file__).parent / "rf_dga_classifier.joblib",
))

# The model was trained with min_word_length=3 and wordsegment's built-in
# vocabulary (no external english_words.txt). These are baked in here so the
# bundle needs no config file. Changing them breaks feature parity.
MIN_WORD_LEN = 3

# ===========================================================================
# Feature engineering -- copied VERBATIM from training (src/features.py).
# Keep byte-identical to the trained pipeline.
# ===========================================================================

_ALPHABET = string.ascii_lowercase
_BIGRAM_FREQS: dict[str, float] | None = None
_WORDSEGMENT_LOADED = False
_DICTIONARY: set[str] | None = None


def _ensure_wordsegment_loaded() -> None:
    global _WORDSEGMENT_LOADED
    if not _WORDSEGMENT_LOADED:
        wordsegment.load()
        _WORDSEGMENT_LOADED = True


def _dictionary() -> set[str]:
    """Training used wordsegment's built-in vocabulary as the dictionary."""
    global _DICTIONARY
    if _DICTIONARY is None:
        _ensure_wordsegment_loaded()
        _DICTIONARY = set(wordsegment.UNIGRAMS.keys())
    return _DICTIONARY


def _load_bigram_freqs() -> dict[str, float]:
    global _BIGRAM_FREQS
    if _BIGRAM_FREQS is not None:
        return _BIGRAM_FREQS

    _raw = {
        "th": 3.56, "he": 3.07, "in": 2.43, "er": 2.05, "an": 1.99,
        "re": 1.85, "on": 1.76, "at": 1.49, "en": 1.45, "nd": 1.35,
        "ti": 1.34, "es": 1.34, "or": 1.28, "te": 1.20, "of": 1.17,
        "ed": 1.17, "is": 1.13, "it": 1.12, "al": 1.09, "ar": 1.07,
        "st": 1.05, "to": 1.04, "nt": 1.04, "ng": 0.95, "se": 0.93,
        "ha": 0.93, "as": 0.87, "ou": 0.87, "io": 0.83, "le": 0.83,
        "ve": 0.83, "co": 0.79, "me": 0.79, "de": 0.76, "hi": 0.76,
        "ri": 0.73, "ro": 0.73, "ic": 0.70, "ne": 0.69, "ea": 0.69,
        "ra": 0.69, "ce": 0.65, "li": 0.62, "ch": 0.60, "ll": 0.58,
        "be": 0.58, "ma": 0.57, "si": 0.55, "om": 0.55, "ur": 0.54,
    }
    floor = 0.01
    _BIGRAM_FREQS = {}
    for a in _ALPHABET:
        for b in _ALPHABET:
            _BIGRAM_FREQS[a + b] = _raw.get(a + b, floor)
    return _BIGRAM_FREQS


def _shannon_entropy(domain: str) -> float:
    length = len(domain)
    if length == 0:
        return 0.0
    counts = Counter(domain)
    return -sum((c / length) * math.log2(c / length) for c in counts.values())


def _consonant_vowel_ratio(domain: str) -> float:
    vowels = set("aeiou")
    v_count = sum(1 for ch in domain if ch in vowels)
    c_count = sum(1 for ch in domain if ch.isalpha() and ch not in vowels)
    return c_count / v_count if v_count > 0 else float(c_count)


def _digit_ratio(domain: str) -> float:
    if len(domain) == 0:
        return 0.0
    return sum(1 for ch in domain if ch.isdigit()) / len(domain)


def _unique_char_ratio(domain: str) -> float:
    if len(domain) == 0:
        return 0.0
    return len(set(domain)) / len(domain)


def _bigram_avg_freq(domain: str) -> float:
    freqs = _load_bigram_freqs()
    alpha = "".join(ch for ch in domain if ch.isalpha())
    if len(alpha) < 2:
        return 0.0
    scores = [freqs.get(alpha[i:i+2], 0.01) for i in range(len(alpha) - 1)]
    return np.mean(scores)


def _bigram_std_freq(domain: str) -> float:
    freqs = _load_bigram_freqs()
    alpha = "".join(ch for ch in domain if ch.isalpha())
    if len(alpha) < 3:
        return 0.0
    scores = [freqs.get(alpha[i:i+2], 0.01) for i in range(len(alpha) - 1)]
    return np.std(scores)


def _longest_consonant_run(domain: str) -> int:
    vowels = set("aeiou")
    max_run = 0
    current = 0
    for ch in domain:
        if ch.isalpha() and ch not in vowels:
            current += 1
            max_run = max(max_run, current)
        else:
            current = 0
    return max_run


def _repeated_char_ratio(domain: str) -> float:
    if len(domain) < 2:
        return 0.0
    repeats = sum(1 for i in range(1, len(domain)) if domain[i] == domain[i-1])
    return repeats / (len(domain) - 1)


def _segment_domain(domain: str) -> list[str]:
    alpha = "".join(ch for ch in domain if ch.isalpha())
    _ensure_wordsegment_loaded()
    return wordsegment.segment(alpha)


def _word_count(segments: list[str], min_len: int = 3) -> int:
    return sum(1 for w in segments if len(w) >= min_len)


def _mean_word_length(segments: list[str]) -> float:
    if not segments:
        return 0.0
    return np.mean([len(w) for w in segments])


def _max_word_length(segments: list[str]) -> int:
    if not segments:
        return 0
    return max(len(w) for w in segments)


def _word_frequency_stats(segments: list[str], min_len: int = 3) -> tuple[float, float]:
    _ensure_wordsegment_loaded()
    words = [w for w in segments if len(w) >= min_len]
    if not words:
        return 0.0, 0.0
    freqs = [math.log10(wordsegment.UNIGRAMS.get(w, 1.0)) for w in words]
    return float(np.mean(freqs)), float(min(freqs))


def _dictionary_coverage(domain: str, segments: list[str], dictionary: set[str]) -> float:
    alpha_len = sum(1 for ch in domain if ch.isalpha())
    if alpha_len == 0:
        return 0.0
    covered = sum(len(w) for w in segments if w in dictionary)
    return covered / alpha_len


def _has_hyphen(domain: str) -> int:
    return int("-" in domain)


def _subdomain_depth(full_domain: str) -> int:
    return full_domain.count(".")


def extract_features(domains: pd.Series) -> pd.DataFrame:
    """Extract the 17 model features. Column order matches training exactly."""
    dictionary = _dictionary()
    min_word_len = MIN_WORD_LEN

    slds = domains.apply(lambda d: d.split(".")[0].lower())
    segments_list = slds.apply(_segment_domain)
    word_freq_stats = segments_list.apply(lambda s: _word_frequency_stats(s, min_word_len))

    return pd.DataFrame({
        "length": slds.str.len(),
        "entropy": slds.apply(_shannon_entropy),
        "digit_ratio": slds.apply(_digit_ratio),
        "unique_char_ratio": slds.apply(_unique_char_ratio),
        "consonant_vowel_ratio": slds.apply(_consonant_vowel_ratio),
        "has_hyphen": domains.apply(_has_hyphen),
        "bigram_avg_freq": slds.apply(_bigram_avg_freq),
        "bigram_std_freq": slds.apply(_bigram_std_freq),
        "longest_consonant_run": slds.apply(_longest_consonant_run),
        "repeated_char_ratio": slds.apply(_repeated_char_ratio),
        "word_count": segments_list.apply(lambda s: _word_count(s, min_word_len)),
        "mean_word_length": segments_list.apply(_mean_word_length),
        "max_word_length": segments_list.apply(_max_word_length),
        "dictionary_coverage": [
            _dictionary_coverage(sld, segs, dictionary)
            for sld, segs in zip(slds, segments_list)
        ],
        "mean_word_freq": word_freq_stats.apply(lambda t: t[0]),
        "min_word_freq": word_freq_stats.apply(lambda t: t[1]),
        "subdomain_depth": domains.apply(_subdomain_depth),
    })


# ===========================================================================
# Inference API
# ===========================================================================

_MODEL = None


def _model():
    global _MODEL
    if _MODEL is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Model file not found at {MODEL_PATH}. "
                f"Set DGA_MODEL_PATH or place rf_dga_classifier.joblib next to this script."
            )
        _MODEL = joblib.load(MODEL_PATH)
    return _MODEL


def predict_proba(domains) -> np.ndarray:
    """Return the DGA probability (class 1) for each domain."""
    series = pd.Series(list(domains), dtype="object")
    features = extract_features(series)
    return _model().predict_proba(features)[:, 1]


def classify(domains, threshold: float = 0.5) -> list[dict]:
    """
    Classify domains. Returns a list of
    {"domain": str, "label": "DGA"/"Benign", "dga_prob": float}.
    """
    domains = list(domains)
    probas = predict_proba(domains)
    out = []
    for domain, prob in zip(domains, probas):
        out.append({
            "domain": domain,
            "label": "DGA" if prob >= threshold else "Benign",
            "dga_prob": float(prob),
        })
    return out


def main():
    parser = argparse.ArgumentParser(description="Classify domains as benign or DGA.")
    parser.add_argument("domains", nargs="*", help="Domains to classify.")
    parser.add_argument("--file", "-f", help="File with one domain per line.")
    parser.add_argument("--threshold", "-t", type=float, default=0.5,
                        help="Probability threshold for the DGA label (default 0.5).")
    args = parser.parse_args()

    domains = list(args.domains)
    if args.file:
        with open(args.file) as f:
            domains.extend(line.strip() for line in f if line.strip())
    if not domains:
        parser.error("Provide domains as arguments or via --file.")

    print(f"{'Domain':40s} {'Label':8s} {'DGA Prob':>8s}")
    print("-" * 58)
    for r in classify(domains, args.threshold):
        print(f"{r['domain']:40s} {r['label']:8s} {r['dga_prob']:8.4f}")


if __name__ == "__main__":
    main()
