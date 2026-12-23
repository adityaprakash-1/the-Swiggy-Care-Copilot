
# Model Registry

## Current champion model

| Field | Value |
|---|---|
| Model name | Tuned Logistic Regression |
| Model type | Binary classification |
| Target | refund_requested |
| Dataset | 4,000 cleaned orders |
| Training/test split | 80% / 20% |
| Random state | 42 |
| Best alpha | 10.0 |
| Cross-validation ROC-AUC | 0.6172 |
| Test precision at 0.5 | 0.153 |
| Test recall at 0.5 | 0.576 |
| Test F1 at 0.5 | 0.241 |
| Model file | models/trained/tuned_logistic_regression.joblib |

## Threshold selection

The threshold comparison shows:

- 0.4 provides recall of 0.847 and precision of 0.138.
- 0.5 provides recall of 0.576 and precision of 0.153.
- 0.6 provides recall of 0.376 and precision of 0.189.

A threshold of 0.5 is retained as the current default for evaluation. A lower threshold may be appropriate when missing potential refund cases is more costly.

## Fairness monitoring

Group-level precision, recall, and actual refund rates are evaluated across:

- City
- City tier
- Membership level
- Customer age group

See `docs/fairness_report.md` for the measured results.

Differences between groups require further investigation. These results alone do not establish whether the model is fair or unfair.

## Limitations

- The dataset is synthetic.
- Model performance is moderate and requires improvement.
- Group-level metrics can be unstable for small groups.
- Predictions should support human customer-support decisions, not automatically reject refunds.
- Performance should be monitored on real, representative data before deployment.

## Model status

Development-stage champion candidate. Not approved for production deployment.
