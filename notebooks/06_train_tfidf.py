
from pathlib import Path
import sys
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.text import train_tfidf_classifier


data_path = ROOT / "data" / "processed" / "tickets_cleaned.csv"
model_path = ROOT / "models" / "trained" / "ticket_tfidf_model.joblib"
report_path = ROOT / "docs" / "text_report.md"

tickets = pd.read_csv(data_path)

print("Dataset shape:", tickets.shape)

results = train_tfidf_classifier(tickets)

print("\nTF-IDF model accuracy:")
print(round(results["accuracy"], 4))

print("\nClassification report:")
print(results["report"])

print("\nConfusion matrix:")
print(results["confusion_matrix"])

model_path.parent.mkdir(parents=True, exist_ok=True)

joblib.dump(results["model"], model_path)

report = f"""# Ticket Classification Report

## TF-IDF Logistic Regression

- Dataset size: {len(tickets)}
- Number of categories: {tickets['category'].nunique()}
- Train/test split: 80% / 20%
- Random state: 42
- Accuracy: {results['accuracy']:.4f}

## Classification Metrics

{results['report']}

## Confusion Matrix

```text
{results['confusion_matrix']}
```

## Model Details

- Text representation: TF-IDF
- N-gram range: unigram and bigram
- Classifier: Logistic Regression
- Class weights: balanced

## Limitations

The model is trained on synthetic customer-support tickets.
Its performance should be validated on representative real-world
tickets before deployment.
"""

report_path.write_text(report, encoding="utf-8")

print("\nModel saved to:", model_path)
print("Report saved to:", report_path)
