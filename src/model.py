"""
Model training and evaluation for DGA classification.
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.config import PROJECT_ROOT, load_config


def build_model(config: dict | None = None) -> RandomForestClassifier:
    """
    Create a RandomForestClassifier from config parameters.

    Parameters
    ----------
    config : dict, optional
        Project configuration.

    Returns
    -------
    RandomForestClassifier
    """
    if config is None:
        config = load_config()

    mc = config["model"]
    return RandomForestClassifier(
        n_estimators=mc["n_estimators"],
        max_depth=mc["max_depth"],
        min_samples_split=mc["min_samples_split"],
        min_samples_leaf=mc["min_samples_leaf"],
        class_weight=mc["class_weight"],
        random_state=mc["random_state"],
        n_jobs=-1,
    )


def train(model: RandomForestClassifier, X_train: pd.DataFrame,
          y_train: pd.Series) -> RandomForestClassifier:
    """Fit the model on training data."""
    model.fit(X_train, y_train)
    return model


def evaluate(model: RandomForestClassifier, X_test: pd.DataFrame,
             y_test: pd.Series) -> dict:
    """
    Evaluate the model and return a metrics dictionary.

    Parameters
    ----------
    model : RandomForestClassifier
        Trained classifier.
    X_test : pd.DataFrame
        Test features.
    y_test : pd.Series
        True labels.

    Returns
    -------
    dict
        accuracy, precision, recall, f1, roc_auc, confusion_matrix,
        classification_report.
    """
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_proba),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "classification_report": classification_report(y_test, y_pred),
    }


def evaluate_by_family(model: RandomForestClassifier, X_test: pd.DataFrame,
                       y_test: pd.Series, meta_test: pd.DataFrame) -> pd.DataFrame:
    """
    Per-DGA-family recall breakdown.

    This is the key evaluation for concat-DGA work — overall accuracy
    can hide poor recall on specific families like suppobox or matsnu.

    Parameters
    ----------
    model : RandomForestClassifier
        Trained classifier.
    X_test : pd.DataFrame
        Test features.
    y_test : pd.Series
        True labels.
    meta_test : pd.DataFrame
        Must contain 'family' column aligned with X_test.

    Returns
    -------
    pd.DataFrame
        Columns: family, count, recall, precision, f1.
    """
    y_pred = model.predict(X_test)

    results = []
    families = meta_test["family"].values
    for fam in sorted(set(families)):
        mask = families == fam
        if mask.sum() == 0:
            continue
        yt = y_test.values[mask]
        yp = y_pred[mask]
        # For benign, positive class is 0; for DGA families it's 1
        pos = 0 if fam == "benign" else 1
        results.append({
            "family": fam,
            "count": int(mask.sum()),
            "recall": recall_score(yt, yp, pos_label=pos, zero_division=0),
            "precision": precision_score(yt, yp, pos_label=pos, zero_division=0),
            "f1": f1_score(yt, yp, pos_label=pos, zero_division=0),
        })

    return pd.DataFrame(results).sort_values("f1", ascending=True)


def save_model(model: RandomForestClassifier, config: dict | None = None) -> Path:
    """Save the trained model to disk."""
    if config is None:
        config = load_config()
    path = PROJECT_ROOT / config["output"]["model_path"]
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    return path


def load_model(config: dict | None = None) -> RandomForestClassifier:
    """Load a trained model from disk."""
    if config is None:
        config = load_config()
    path = PROJECT_ROOT / config["output"]["model_path"]
    return joblib.load(path)


def save_metrics(metrics: dict, config: dict | None = None) -> Path:
    """Save evaluation metrics as JSON."""
    if config is None:
        config = load_config()
    path = PROJECT_ROOT / config["output"]["metrics_path"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(
            {k: v for k, v in metrics.items() if k != "classification_report"},
            f, indent=2,
        )
    return path
