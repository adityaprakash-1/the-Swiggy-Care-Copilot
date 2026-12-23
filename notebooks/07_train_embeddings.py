
from pathlib import Path
import sys
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.text import train_embedding_classifier


data_path = ROOT / "data" / "processed" / "tickets_cleaned.csv"
model_path = ROOT / "models" / "trained" / "ticket_embedding_model.joblib"
report_path = ROOT / "docs" / "text_embedding_report.md"

tickets = pd.read_csv(data_path)

print("Dataset shape:", tickets.shape)
print("\nTraining SVD-based text embedding model...")

results = train_embedding_classifier(tickets)

print("\nEmbedding model accuracy:")
print(round(results["accuracy"], 4))

print("\nClassification report:")
print(results["report"])

print("\nConfusion matrix:")
print(results["confusion_matrix"])

print("\nNumber of misclassified tickets:", len(results["errors"]))

if not results["errors"].empty:
    print("\nMisclassified ticket examples:")
    print(results["errors"].head(10).to_string(index=False))

model_path.parent.mkdir(parents=True, exist_ok=True)
joblib.dump(results["model"], model_path)

error_path = ROOT / "data" / "processed" / "ticket_classification_errors.csv"
results["errors"].to_csv(error_path, index=False)

tfidf_report_path = ROOT / "docs" / "text_report.md"

if tfidf_report_path.exists():
    tfidf_report = tfidf_report_path.read_text(encoding="utf-8")
else:
    tfidf_report = "# TF-IDF Report\n\nReport not found.\n"

report = f"""# Ticket Classification: Embedding Model

## SVD-based Text Embeddings

- Dataset size: {len(tickets)}
- Categories: {tickets['category'].nunique()}
- Train/test split: 80% / 20%
- Random state: 42
- Accuracy: {results['accuracy']:.4f}
- Misclassified tickets: {len(results['errors'])}

## Classification Metrics

{results['report']}

## Confusion Matrix

```text
{results['confusion_matrix']}
```

## Method

TF-IDF features are transformed into dense 100-dimensional vectors
using Truncated SVD, followed by normalization and Logistic Regression.

This is a lightweight SVD-based embedding approach, not a
pretrained transformer sentence embedding model.

## Error Analysis

See `data/processed/ticket_classification_errors.csv`
for individual misclassified tickets.

## Comparison

The TF-IDF model achieved 0.9611 accuracy on the same
train/test split.

The embedding model achieved {results['accuracy']:.4f} accuracy.

## Limitations

The dataset is synthetic. Results require validation on real tickets.
SVD embeddings may lose useful information during dimensionality reduction.
"""

report_path.write_text(report, encoding="utf-8")

print("\nModel saved to:", model_path)
print("Error analysis saved to:", error_path)
print("Report saved to:", report_path)
