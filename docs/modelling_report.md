# Refund Risk Modelling Report

## Dataset
- Total orders: 4000
- Refund cases: 427

## Model comparison

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| dummy_baseline | 0.8938 | 0.0000 | 0.0000 | 0.0000 | 0.5000 |
| logistic_regression | 0.6075 | 0.1498 | 0.5765 | 0.2379 | 0.6591 |
| random_forest | 0.8275 | 0.1646 | 0.1529 | 0.1585 | 0.6166 |

## Saved models

Models are stored in `models/trained/`.

## Evaluation note

Metrics are calculated on a held-out stratified test set.