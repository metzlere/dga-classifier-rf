"""
Data loading and preparation for DGA classification.

Expected CSV formats
--------------------
benign_domains.csv : domain
dga_domains.csv    : domain, family
"""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import PROJECT_ROOT, load_config
from src.features import extract_features_parallel


def load_raw_domains(config: dict | None = None) -> pd.DataFrame:
    """
    Load benign and DGA domain lists and return a combined DataFrame.

    Parameters
    ----------
    config : dict, optional
        Project configuration.

    Returns
    -------
    pd.DataFrame
        Columns: domain, label (0 = benign, 1 = dga), family.
    """
    if config is None:
        config = load_config()

    benign = pd.read_csv(PROJECT_ROOT / config["data"]["benign_path"])
    benign["label"] = 0
    benign["family"] = "benign"

    dga = pd.read_csv(PROJECT_ROOT / config["data"]["dga_path"])
    dga["label"] = 1
    if "family" not in dga.columns:
        dga["family"] = "unknown"

    # Standardize column names
    for df in (benign, dga):
        if "domain" not in df.columns:
            df.rename(columns={df.columns[0]: "domain"}, inplace=True)

    combined = pd.concat(
        [benign[["domain", "label", "family"]],
         dga[["domain", "label", "family"]]],
        ignore_index=True,
    )

    # Drop duplicates and missing
    combined.drop_duplicates(subset="domain", inplace=True)
    combined.dropna(subset="domain", inplace=True)

    return combined


def read_domains(path: str | Path) -> pd.DataFrame:
    """
    Read a domain file for the custom (self-serve) pipeline.

    Accepts either:
      - a plain text file (.txt): one domain per line, no header.
      - a CSV (.csv): must have a 'domain' column; may also carry 'label'
        and/or 'family' columns (passed through untouched).

    Returns
    -------
    pd.DataFrame
        Always has a 'domain' column; keeps 'label'/'family' if present.
    """
    path = Path(path)
    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path)
        if "domain" not in df.columns:
            df.rename(columns={df.columns[0]: "domain"}, inplace=True)
    else:
        df = pd.read_csv(path, header=None, names=["domain"])
    df["domain"] = df["domain"].astype(str).str.strip().str.lower()
    df = df[df["domain"].str.len() > 0].drop_duplicates(subset="domain")
    return df.reset_index(drop=True)


def prepare_dataset(config: dict | None = None) -> dict:
    """
    Load domains, extract features, and split into train/test sets.

    Parameters
    ----------
    config : dict, optional
        Project configuration.

    Returns
    -------
    dict
        Keys: X_train, X_test, y_train, y_test, feature_names, families_test.
    """
    if config is None:
        config = load_config()

    domains_df = load_raw_domains(config)

    features = extract_features_parallel(domains_df["domain"], config)

    X_train, X_test, y_train, y_test, _, meta_test = train_test_split(
        features,
        domains_df["label"],
        domains_df[["domain", "family"]],
        test_size=config["data"]["test_size"],
        random_state=config["data"]["random_state"],
        stratify=domains_df["label"],
    )

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "feature_names": list(features.columns),
        "meta_test": meta_test,
    }
