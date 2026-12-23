
"""Tune refund-risk model and evaluate classification thresholds."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd

from src.train import (
    train_models,
    save_models,
    evaluate_group_fairness,
)

def main():
    data_path = ROOT / "data" / "processed" / "orders_features.csv"
    model_dir = ROOT / "models" / "trained"
    report_path = ROOT / "docs" / "modelling_report.md"

    data = pd.read_csv(data_path)

    print("Dataset shape:", data.shape)

    results, trained_models, thresholds, best_params = train_models(data)
    fairness_results = evaluate_group_fairness(
        data,
        trained_models["tuned_logistic_regression"],
        threshold=0.5,
    )

    fairness_path = ROOT / "docs" / "fairness_report.md"
    fairness_path.write_text(
        "# Group Fairness Evaluation\n\n"
        "Performance comparisons across customer groups.\n\n"
        + fairness_results.round(4).to_markdown(index=False),
        encoding="utf-8",
    )

    print("\nFairness evaluation:")
    print(fairness_results.round(3).to_string(index=False))

    save_models(trained_models, str(model_dir))

    print("\nThreshold comparison:")
    for threshold, metrics in thresholds.items():
        print(
            f"Threshold {threshold:.1f}: "
            f"Precision={metrics['precision']:.3f}, "
            f"Recall={metrics['recall']:.3f}, "
            f"F1={metrics['f1']:.3f}"
        )

    threshold_table = pd.DataFrame.from_dict(
        thresholds, orient="index"
    )

    report = f"""# Refund Risk Modelling Report

## Dataset

- Total orders: {len(data)}
- Refund cases: {int(data['refund_requested'].sum())}
- Refund rate: {data['refund_requested'].mean():.2%}

## Tuned model

- Model: Tuned Logistic Regression
- Best parameters: `{best_params}`

## Model metrics

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
"""

    for name, metrics in results.items():
        report += (
            f"| {name} | {metrics['accuracy']:.4f} | "
            f"{metrics['precision']:.4f} | "
            f"{metrics['recall']:.4f} | "
            f"{metrics['f1']:.4f} | "
            f"{metrics['roc_auc']:.4f} |\\n"
        )

    report += "\n## Classification threshold comparison\n\n"
    report += threshold_table.round(4).to_markdown()

    report += """

## Saved models

Models are stored in `models/trained/`.

## Evaluation note

Metrics are calculated on a held-out stratified test set.
Hyperparameter tuning uses cross-validation on the training set.
"""

    report_path.write_text(report, encoding="utf-8")

    print("\nBest parameters:", best_params)
    print("\nReport created:", report_path)


if __name__ == "__main__":
    main()
