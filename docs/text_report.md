# Ticket Classification Report

## TF-IDF Logistic Regression

- Dataset size: 900
- Number of categories: 6
- Train/test split: 80% / 20%
- Random state: 42
- Accuracy: 0.9611

## Classification Metrics

                       precision    recall  f1-score   support

       app_or_account       0.97      0.93      0.95        30
         food_quality       1.00      0.97      0.98        30
        late_delivery       0.94      0.97      0.95        30
      payment_failure       0.97      1.00      0.98        30
        refund_status       0.94      0.97      0.95        30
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
 [ 0  0  0  0 29  1]
 [ 0  0  1  0  1 28]]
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
