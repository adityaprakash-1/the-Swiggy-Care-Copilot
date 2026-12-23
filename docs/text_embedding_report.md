# Part C: Text Classification

## Dataset
- Total tickets: 900
- Categories: 6
- Train/test split: 80/20
- Random state: 42
- Training examples: 720
- Testing examples: 180

## TF-IDF Baseline
- Model: TF-IDF + Logistic Regression
- Accuracy: 0.9611

### Classification Report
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


## MiniLM + PyTorch
- Pretrained model: sentence-transformers/all-MiniLM-L6-v2
- Embedding dimension: 384
- Classifier: PyTorch MLP
- Hidden layers: 128 and 64 neurons
- Optimizer: Adam
- Epochs: 40
- Accuracy: 0.9722

### Classification Report
                       precision    recall  f1-score   support

       app_or_account       0.94      0.97      0.95        30
         food_quality       1.00      0.97      0.98        30
        late_delivery       1.00      0.97      0.98        30
      payment_failure       0.97      0.97      0.97        30
        refund_status       0.94      0.97      0.95        30
wrong_or_missing_item       1.00      1.00      1.00        30

             accuracy                           0.97       180
            macro avg       0.97      0.97      0.97       180
         weighted avg       0.97      0.97      0.97       180


### Confusion Matrix
```text
[[29  0  0  1  0  0]
 [ 0 29  0  0  1  0]
 [ 1  0 29  0  0  0]
 [ 0  0  0 29  1  0]
 [ 1  0  0  0 29  0]
 [ 0  0  0  0  0 30]]
```

## Model Comparison

| Model | Accuracy |
|---|---:|
| TF-IDF + Logistic Regression | 0.9611 |
| MiniLM + PyTorch MLP | 0.9722 |

## Error Analysis
- Misclassified tickets: 5
- Detailed errors: `data/processed/ticket_classification_errors.csv`

## Limitations
The dataset is synthetic and balanced. Results require validation
on real customer-support tickets before production use.
MiniLM embeddings are pretrained; the MLP classifier is trained
on this project's ticket dataset.
