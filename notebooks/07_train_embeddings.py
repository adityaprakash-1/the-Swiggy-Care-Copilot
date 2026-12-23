
from pathlib import Path
import sys
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.text import train_tfidf_classifier
from src.minilm_classifier import train_minilm_classifier

# File paths
data_path = ROOT / "data" / "processed" / "tickets_cleaned.csv"
model_path = ROOT / "models" / "trained" / "ticket_minilm_mlp.pt"
error_path = ROOT / "data" / "processed" / "ticket_classification_errors.csv"
report_path = ROOT / "docs" / "text_embedding_report.md"

# Load data
tickets = pd.read_csv(data_path)

print("Dataset:", tickets.shape)
print("Categories:", tickets["category"].nunique())

# Train TF-IDF baseline
print("\n1. Training TF-IDF baseline...")
tfidf = train_tfidf_classifier(tickets)

print("TF-IDF accuracy:", round(tfidf["accuracy"], 4))

# Train MiniLM + PyTorch MLP
print("\n2. Training MiniLM + PyTorch MLP...")
print("The first run may download the pretrained model.")

minilm = train_minilm_classifier(tickets, epochs=40)

print("\nMiniLM accuracy:", round(minilm["accuracy"], 4))
print("\nClassification report:")
print(minilm["report"])

print("\nConfusion matrix:")
print(minilm["confusion_matrix"])

# Save model and errors
model_path.parent.mkdir(parents=True, exist_ok=True)
error_path.parent.mkdir(parents=True, exist_ok=True)
report_path.parent.mkdir(parents=True, exist_ok=True)

torch.save(minilm["model"], model_path)
minilm["errors"].to_csv(error_path, index=False)

# Generate report
report = f"""# Part C: Text Classification

## Dataset
- Total tickets: {len(tickets)}
- Categories: {tickets['category'].nunique()}
- Train/test split: 80/20
- Random state: 42
- Training examples: {minilm['train_size']}
- Testing examples: {minilm['test_size']}

## TF-IDF Baseline
- Model: TF-IDF + Logistic Regression
- Accuracy: {tfidf['accuracy']:.4f}

### Classification Report
{tfidf['report']}

## MiniLM + PyTorch
- Pretrained model: {minilm['model']['model_name']}
- Embedding dimension: {minilm['embedding_dimension']}
- Classifier: PyTorch MLP
- Hidden layers: 128 and 64 neurons
- Optimizer: Adam
- Epochs: 40
- Accuracy: {minilm['accuracy']:.4f}

### Classification Report
{minilm['report']}

### Confusion Matrix
```text
{minilm['confusion_matrix']}
```

## Model Comparison

| Model | Accuracy |
|---|---:|
| TF-IDF + Logistic Regression | {tfidf['accuracy']:.4f} |
| MiniLM + PyTorch MLP | {minilm['accuracy']:.4f} |

## Error Analysis
- Misclassified tickets: {len(minilm['errors'])}
- Detailed errors: `data/processed/ticket_classification_errors.csv`

## Limitations
The dataset is synthetic and balanced. Results require validation
on real customer-support tickets before production use.
MiniLM embeddings are pretrained; the MLP classifier is trained
on this project's ticket dataset.
"""

report_path.write_text(report, encoding="utf-8")

print("\nSaved model:", model_path)
print("Saved errors:", error_path)
print("Saved report:", report_path)
print("\nPart C training completed.")
