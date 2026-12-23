
"""Run refund-risk model training and evaluation."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd

from src.train import train_models, save_models


def main():
    data_path = ROOT / "data" / "processed" / "orders_features.csv"
    model_dir = ROOT / "models" / "trained"
    report_path = ROOT / "docs" / "modelling_report.md"

    data = pd.read_csv(data_path)

    print("Dataset shape:", data.shape)
    print("Refund distribution:")
    print(data["refund_requested"].value_counts())

    results, trained_models = train_models(data)

    save_models(trained_models, str(model_dir))

    report = [
        "# Refund Risk Modelling Report",
        "",
        "## Dataset",
        f"- Total orders: {len(data)}",
        f"- Refund cases: {int(data['refund_requested'].sum())}",
        "",
        "## Model comparison",
        "",
        "| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |",
        "|---|---:|---:|---:|---:|---:|",
    ]

    for name, metrics in results.items():
        report.append(
            f"| {name} | "
            f"{metrics['accuracy']:.4f} | "
            f"{metrics['precision']:.4f} | "
            f"{metrics['recall']:.4f} | "
            f"{metrics['f1']:.4f} | "
            f"{metrics['roc_auc']:.4f} |"
        )

    report.extend([
        "",
        "## Saved models",
        "",
        "Models are stored in `models/trained/`.",
        "",
        "## Evaluation note",
        "",
        "Metrics are calculated on a held-out stratified test set.",
    ])

    report_path.write_text("\n".join(report), encoding="utf-8")

    print("\nSaved models in:", model_dir)
    print("Created report:", report_path)


if __name__ == "__main__":
    main()
