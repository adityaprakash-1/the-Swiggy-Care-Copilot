# Refund Risk Modelling Report

## Dataset

- Total orders: 4000
- Refund cases: 427
- Refund rate: 10.67%

## Tuned model

- Model: Tuned Logistic Regression
- Best parameters: `{'classifier__alpha': 10.0}`

## Model metrics

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| tuned_logistic_regression | 0.6150 | 0.1526 | 0.5765 | 0.2414 | 0.6642 |\n
## Classification threshold comparison

|     |   threshold |   accuracy |   precision |   recall |     f1 |   roc_auc |
|----:|------------:|-----------:|------------:|---------:|-------:|----------:|
| 0.2 |         0.2 |     0.13   |      0.1088 |   1      | 0.1963 |    0.6642 |
| 0.3 |         0.3 |     0.2312 |      0.1193 |   0.9765 | 0.2125 |    0.6642 |
| 0.4 |         0.4 |     0.4212 |      0.1379 |   0.8471 | 0.2372 |    0.6642 |
| 0.5 |         0.5 |     0.615  |      0.1526 |   0.5765 | 0.2414 |    0.6642 |
| 0.6 |         0.6 |     0.7625 |      0.1893 |   0.3765 | 0.252  |    0.6642 |
| 0.7 |         0.7 |     0.8575 |      0.2456 |   0.1647 | 0.1972 |    0.6642 |
| 0.8 |         0.8 |     0.8862 |      0.25   |   0.0353 | 0.0619 |    0.6642 |

## Saved models

Models are stored in `models/trained/`.

## Evaluation note

Metrics are calculated on a held-out stratified test set.
Hyperparameter tuning uses cross-validation on the training set.
