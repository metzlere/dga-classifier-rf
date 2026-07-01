"""
Feature engineering for DGA classification.

Emphasizes features that distinguish dictionary-concatenation DGAs
(e.g., suppobox, matsnu, gozi) from both benign domains and random-char DGAs.
"""

import math
import os
import string
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import wordsegment

from src.config import PROJECT_ROOT, load_config

# ---------------------------------------------------------------------------
# Precomputed lookup tables
# ---------------------------------------------------------------------------

# English bigram frequencies (log-probability style).  Built from a large
# corpus; we only need the *relative* ranking so a simplified table works.
# Letters that never appear together get a floor value.
_ALPHABET = string.ascii_lowercase
_BIGRAM_FREQS: dict[str, float] | None = None

# wordsegment.load() re-reads and re-parses its ~600k-line data files on every
# call (it does not short-circuit when already loaded). Calling it per domain
# dominates feature extraction, so we guard it and load exactly once per process.
_WORDSEGMENT_LOADED = False


def _ensure_wordsegment_loaded() -> None:
    """Load wordsegment's data files once per process."""
    global _WORDSEGMENT_LOADED
    if not _WORDSEGMENT_LOADED:
        wordsegment.load()
        _WORDSEGMENT_LOADED = True


def _load_bigram_freqs() -> dict[str, float]:
    """
    Return a dict mapping bigram -> log-frequency score.

    Computed once from a static English letter-pair frequency table.
    """
    global _BIGRAM_FREQS
    if _BIGRAM_FREQS is not None:
        return _BIGRAM_FREQS

    # Approximate English bigram relative frequencies (per-thousand).
    # Source: condensed from Peter Norvig's English letter-pair counts.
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

    # Assign a small floor to every possible bigram
    floor = 0.01
    _BIGRAM_FREQS = {}
    for a in _ALPHABET:
        for b in _ALPHABET:
            _BIGRAM_FREQS[a + b] = _raw.get(a + b, floor)

    return _BIGRAM_FREQS


def _load_dictionary(config: dict) -> set[str]:
    """
    Load a set of lowercase English words for segmentation features.

    Falls back to wordsegment's built-in vocabulary if the file doesn't exist.
    """
    dict_path = PROJECT_ROOT / config["features"]["dictionary_path"]
    if dict_path.exists():
        words = set()
        with open(dict_path) as f:
            for line in f:
                w = line.strip().lower()
                if len(w) >= config["features"]["min_word_length"]:
                    words.add(w)
        return words

    # Fallback: use wordsegment's internal word list
    _ensure_wordsegment_loaded()
    return set(wordsegment.UNIGRAMS.keys())


# ---------------------------------------------------------------------------
# Individual feature functions
# ---------------------------------------------------------------------------

def _shannon_entropy(domain: str) -> float:
    """Character-level Shannon entropy of the domain string."""
    length = len(domain)
    if length == 0:
        return 0.0
    counts = Counter(domain)
    return -sum(
        (c / length) * math.log2(c / length) for c in counts.values()
    )


def _consonant_vowel_ratio(domain: str) -> float:
    """Ratio of consonants to vowels.  Returns 0 if no vowels."""
    vowels = set("aeiou")
    v_count = sum(1 for ch in domain if ch in vowels)
    c_count = sum(1 for ch in domain if ch.isalpha() and ch not in vowels)
    return c_count / v_count if v_count > 0 else float(c_count)


def _digit_ratio(domain: str) -> float:
    """Fraction of characters that are digits."""
    if len(domain) == 0:
        return 0.0
    return sum(1 for ch in domain if ch.isdigit()) / len(domain)


def _unique_char_ratio(domain: str) -> float:
    """Ratio of unique characters to total length."""
    if len(domain) == 0:
        return 0.0
    return len(set(domain)) / len(domain)


def _bigram_avg_freq(domain: str) -> float:
    """Mean English bigram frequency score across the domain."""
    freqs = _load_bigram_freqs()
    alpha = "".join(ch for ch in domain if ch.isalpha())
    if len(alpha) < 2:
        return 0.0
    scores = [freqs.get(alpha[i:i+2], 0.01) for i in range(len(alpha) - 1)]
    return np.mean(scores)


def _bigram_std_freq(domain: str) -> float:
    """Std-dev of English bigram frequency scores — captures irregular transitions."""
    freqs = _load_bigram_freqs()
    alpha = "".join(ch for ch in domain if ch.isalpha())
    if len(alpha) < 3:
        return 0.0
    scores = [freqs.get(alpha[i:i+2], 0.01) for i in range(len(alpha) - 1)]
    return np.std(scores)


def _longest_consonant_run(domain: str) -> int:
    """Length of the longest consecutive consonant sequence."""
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
    """Fraction of characters that are the same as the previous character."""
    if len(domain) < 2:
        return 0.0
    repeats = sum(1 for i in range(1, len(domain)) if domain[i] == domain[i-1])
    return repeats / (len(domain) - 1)


# ---------------------------------------------------------------------------
# Dictionary / word-segmentation features (key for concat-DGA detection)
# ---------------------------------------------------------------------------

def _segment_domain(domain: str) -> list[str]:
    """Split a domain into plausible English words using wordsegment."""
    alpha = "".join(ch for ch in domain if ch.isalpha())
    _ensure_wordsegment_loaded()
    return wordsegment.segment(alpha)


def _word_count(segments: list[str], min_len: int = 3) -> int:
    """Number of segments that meet the minimum word length."""
    return sum(1 for w in segments if len(w) >= min_len)


def _mean_word_length(segments: list[str]) -> float:
    """Average length of segmented words."""
    if not segments:
        return 0.0
    return np.mean([len(w) for w in segments])


def _max_word_length(segments: list[str]) -> int:
    """Length of the longest segmented word."""
    if not segments:
        return 0
    return max(len(w) for w in segments)


def _word_frequency_stats(segments: list[str], min_len: int = 3) -> tuple[float, float]:
    """
    Mean and min log10 unigram frequency of the segmented words.

    The key signal for two-word dictionary DGAs (suppobox, nymaim): these draw
    both words uniformly from a fixed wordlist, so every token is a common
    dictionary word. Benign two-word domains, by contrast, usually contain at
    least one rare or brandable token (e.g. "mzl", "satoshi"), which drags the
    minimum word frequency down. word_count / coverage can't see this because
    both look like "two known words"; word frequency can.

    Returns (mean_freq, min_freq). Unknown words score 0 (log10 of 1).
    """
    _ensure_wordsegment_loaded()
    words = [w for w in segments if len(w) >= min_len]
    if not words:
        return 0.0, 0.0
    freqs = [math.log10(wordsegment.UNIGRAMS.get(w, 1.0)) for w in words]
    return float(np.mean(freqs)), float(min(freqs))


def _dictionary_coverage(domain: str, segments: list[str], dictionary: set[str]) -> float:
    """
    Fraction of the domain's alpha characters covered by known dictionary words.

    High coverage + multiple short words is a strong concat-DGA signal: benign
    domains are usually one or two meaningful words, while concat DGAs chain
    three to five together.
    """
    alpha_len = sum(1 for ch in domain if ch.isalpha())
    if alpha_len == 0:
        return 0.0
    covered = sum(len(w) for w in segments if w in dictionary)
    return covered / alpha_len


def _has_hyphen(domain: str) -> int:
    """
    Whether the domain contains a hyphen.

    Note: hyphens are NOT a clean benign signal. nymaim in particular uses
    hyphens in ~50% of its domains (e.g. "searched-cookie"), well above the
    benign rate, so the model should treat this as ambiguous rather than
    benign-leaning. The discrimination for those families comes from the
    word-frequency features, not this bit.
    """
    return int("-" in domain)


def _subdomain_depth(full_domain: str) -> int:
    """Number of dots — proxy for subdomain depth."""
    return full_domain.count(".")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def extract_features(domains: pd.Series, config: dict | None = None) -> pd.DataFrame:
    """
    Extract all features from a Series of domain strings.

    Parameters
    ----------
    domains : pd.Series
        Raw domain names (e.g., "google.com", "fhrke8sjd.net").
    config : dict, optional
        Project configuration.  Loaded from config.yaml if not provided.

    Returns
    -------
    pd.DataFrame
        One row per domain, one column per feature.
    """
    if config is None:
        config = load_config()

    dictionary = _load_dictionary(config)
    min_word_len = config["features"]["min_word_length"]

    # Work with the second-level domain only (strip TLD)
    slds = domains.apply(lambda d: d.split(".")[0].lower())

    # Pre-compute word segmentation (most expensive step)
    segments_list = slds.apply(_segment_domain)

    # Word-frequency stats reuse the segmentation; compute once and split.
    word_freq_stats = segments_list.apply(lambda s: _word_frequency_stats(s, min_word_len))

    features = pd.DataFrame({
        # --- basic character stats ---
        "length": slds.str.len(),
        "entropy": slds.apply(_shannon_entropy),
        "digit_ratio": slds.apply(_digit_ratio),
        "unique_char_ratio": slds.apply(_unique_char_ratio),
        "consonant_vowel_ratio": slds.apply(_consonant_vowel_ratio),
        "has_hyphen": domains.apply(_has_hyphen),

        # --- n-gram / transition features ---
        "bigram_avg_freq": slds.apply(_bigram_avg_freq),
        "bigram_std_freq": slds.apply(_bigram_std_freq),
        "longest_consonant_run": slds.apply(_longest_consonant_run),
        "repeated_char_ratio": slds.apply(_repeated_char_ratio),

        # --- dictionary / segmentation features (concat-DGA focused) ---
        "word_count": segments_list.apply(lambda s: _word_count(s, min_word_len)),
        "mean_word_length": segments_list.apply(_mean_word_length),
        "max_word_length": segments_list.apply(_max_word_length),
        "dictionary_coverage": [
            _dictionary_coverage(sld, segs, dictionary)
            for sld, segs in zip(slds, segments_list)
        ],
        # Common-word-only domains (suppobox/nymaim) score high here; benign
        # two-word domains usually carry a rarer token that lowers min_word_freq.
        "mean_word_freq": word_freq_stats.apply(lambda t: t[0]),
        "min_word_freq": word_freq_stats.apply(lambda t: t[1]),

        # --- structural ---
        "subdomain_depth": domains.apply(_subdomain_depth),
    })

    return features


def _extract_features_chunk(args: tuple) -> pd.DataFrame:
    """Worker entry point: featurize one chunk of domains (preserves index)."""
    chunk, config = args
    return extract_features(chunk, config)


def extract_features_parallel(
    domains: pd.Series,
    config: dict | None = None,
    n_workers: int | None = None,
) -> pd.DataFrame:
    """
    Same output as extract_features, but splits the work across processes.

    Feature extraction is single-threaded per call and embarrassingly parallel
    across domains, so for large inputs we chunk the Series and featurize the
    chunks in a process pool. The result preserves the original row order and
    index, so it's a drop-in replacement for extract_features.

    Parameters
    ----------
    domains : pd.Series
        Raw domain names.
    config : dict, optional
        Project configuration. Loaded from config.yaml if not provided.
    n_workers : int, optional
        Number of worker processes. Defaults to min(cpu_count, 8).

    Returns
    -------
    pd.DataFrame
        One row per domain, one column per feature.
    """
    if config is None:
        config = load_config()

    if n_workers is None:
        n_workers = min(os.cpu_count() or 1, 8)

    # For small inputs the process-pool overhead isn't worth it.
    if n_workers <= 1 or len(domains) < 2000:
        return extract_features(domains, config)

    chunks = [c for c in np.array_split(domains, n_workers) if len(c) > 0]
    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        results = list(executor.map(_extract_features_chunk,
                                    [(chunk, config) for chunk in chunks]))

    # concat without ignore_index keeps each chunk's original index, so the
    # output aligns positionally with the input just like extract_features.
    return pd.concat(results)
