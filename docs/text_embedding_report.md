# Ticket Classification: Embedding Model

## SVD-based Text Embeddings

- Dataset size: 900
- Categories: 6
- Train/test split: 80% / 20%
- Random state: 42
- Accuracy: 0.9556
- Misclassified tickets: 8

## Classification Metrics

                       precision    recall  f1-score   support

       app_or_account       0.93      0.93      0.93        30
         food_quality       1.00      0.97      0.98        30
        late_delivery       0.94      0.97      0.95        30
      payment_failure       0.97      1.00      0.98        30
        refund_status       0.93      0.93      0.93        30
wrong_or_missing_item       0.97      0.93      0.95        30

             accuracy                           0.96       180
            macro avg       0.96      0.96      0.96       180
         weighted avg       0.96      0.96      0.96       180


## Confusion Matrix

```text
[[28  0  1  1  0  0]
 [ 0 29  0  0  1  0]
 [ 1  0 29  0  0  0]
 [ 0  0  0 30  0  0]
 [ 1  0  0  0 28  1]
 [ 0  0  1  0  1 28]]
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

The embedding model achieved 0.9556 accuracy.

## Limitations

The dataset is synthetic. Results require validation on real tickets.
SVD embeddings may lose useful information during dimensionality reduction.
