"""
End-to-end training pipeline for the DGA classifier.

Usage
-----
    python -m scripts.train
"""

import sys
from pathlib import Path

# Ensure project root is on sys.path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import load_config
from src.data import prepare_dataset
from src.model import (
    build_model,
    evaluate,
    evaluate_by_family,
    save_metrics,
    save_model,
    train,
)


def main():
    config = load_config()

    print("Loading and featurizing domains...")
    dataset = prepare_dataset(config)
    print(f"  Train: {len(dataset['X_train']):,} samples")
    print(f"  Test:  {len(dataset['X_test']):,} samples")
    print(f"  Features: {len(dataset['feature_names'])}")

    print("\nTraining random forest...")
    model = build_model(config)
    model = train(model, dataset["X_train"], dataset["y_train"])

    print("\nEvaluating...")
    metrics = evaluate(model, dataset["X_test"], dataset["y_test"])
    print(f"  Accuracy:  {metrics['accuracy']:.4f}")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall:    {metrics['recall']:.4f}")
    print(f"  F1:        {metrics['f1']:.4f}")
    print(f"  ROC AUC:   {metrics['roc_auc']:.4f}")

    print("\nPer-family breakdown:")
    family_df = evaluate_by_family(
        model, dataset["X_test"], dataset["y_test"], dataset["meta_test"]
    )
    print(family_df.to_string(index=False))

    # Feature importance
    importances = sorted(
        zip(dataset["feature_names"], model.feature_importances_),
        key=lambda x: x[1], reverse=True,
    )
    print("\nFeature importance (top 10):")
    for name, imp in importances[:10]:
        print(f"  {name:30s} {imp:.4f}")

    model_path = save_model(model, config)
    metrics_path = save_metrics(metrics, config)
    print(f"\nModel saved to {model_path}")
    print(f"Metrics saved to {metrics_path}")


if __name__ == "__main__":
    main()
