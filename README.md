# Swiggy Care Copilot

**Author:** Aditya Prakash

**GitHub:** https://github.com/adityaprakash-1

## Project Overview

Swiggy Care Copilot is an end-to-end customer support analytics and AI-assisted support prototype built using Python.

It combines order and customer data analysis, customer segmentation, refund-risk prediction, support-ticket classification, policy retrieval, and a FastAPI application.

The project uses synthetic data for demonstration. It does not connect to Swiggy's production systems or process real customer information.

## Technology Stack

- Python 3.14.3
- Pandas and NumPy
- Scikit-learn
- PyTorch
- Sentence Transformers (MiniLM)
- Joblib
- FastAPI and Uvicorn
- TF-IDF and cosine similarity
- Matplotlib and Seaborn

## Project Structure

```text
swiggy-care-copilot/
│
├── data/
│   ├── raw/
│   └── processed/
│       ├── tickets_cleaned.csv
│       └── ticket_classification_errors.csv
│
├── docs/
│   ├── api_log.md
│   ├── eda_findings.md
│   ├── model_card.md
│   ├── text_report.md
│   ├── text_embedding_report.md
│   └── bow_tfidf_statistics.md
│
├── models/
│   └── trained/
│       ├── ticket_tfidf_model.joblib
│       └── ticket_minilm_mlp.pt
│
├── notebooks/
│   ├── 01_data_audit.py
│   ├── 02_order_analysis.py
│   ├── 03_customer_segmentation.py
│   ├── 04_refund_risk.py
│   ├── 05_ticket_classification.py
│   ├── 06_policy_retrieval.py
│   ├── 07_train_embeddings.py
│   └── 08_bow_tfidf_statistics.py
│
├── src/
│   ├── __init__.py
│   ├── agent.py
│   ├── data_processing.py
│   ├── features.py
│   ├── minilm_classifier.py
│   ├── predict.py
│   ├── segments.py
│   ├── text.py
│   └── train.py
│
├── app.py
├── requirements.txt
└── README.md
```

## Setup Instructions

### 1. Clone the repository

```powershell
git clone https://github.com/adityaprakash-1/swiggy-care-copilot.git
cd swiggy-care-copilot
```

### 2. Create and activate a virtual environment

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```powershell
pip install -r requirements.txt
```

## Running the Project

Run all commands from the repository root directory.

Start the API:

```powershell
uvicorn app:app --reload
```

The API will be available at:

`http://127.0.0.1:8000`

Interactive API documentation:

`http://127.0.0.1:8000/docs`

The scripts in the `notebooks/` directory contain individual project stages, including data auditing, analysis, segmentation, refund-risk modelling, ticket classification, policy retrieval, and text embedding experiments.

### Running Part C experiments

Train the TF-IDF classifier:

```powershell
python .\notebooks\06_train_tfidf.py
```

Train and evaluate MiniLM with a PyTorch MLP:

```powershell
python .\notebooks\07_train_embeddings.py
```

Generate Bag-of-Words and manual TF-IDF statistics:

```powershell
python .\notebooks\08_bow_tfidf_statistics.py
```

The MiniLM experiment downloads the pretrained model on its first run. Internet access is required for that initial download.

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Returns the welcome response |
| GET | `/health` | Returns service health and model version |
| POST | `/predict-risk` | Predicts refund risk using order features |
| POST | `/triage` | Classifies a customer support ticket |
| POST | `/ask` | Processes a customer-support question |

### Example: Ticket Classification

POST `/triage`

Request:

```json
{
  "ticket_text": "My order is delayed and has not arrived yet."
}
```

The endpoint returns the predicted ticket category and confidence.

### Example: Customer Support Question

POST `/ask`

Request:

```json
{
  "session_id": "CUSTOMER_001",
  "message": "What is the refund policy?",
  "order_id": null
}
```

The agent retrieves relevant support policies and generates a response.

### Example: Order-related Question

POST `/ask`

Request:

```json
{
  "session_id": "CUSTOMER_002",
  "message": "Please check my order status and refund risk.",
  "order_id": "ORD001627"
}
```

The agent performs order-related lookups and returns the response, tool results, and action trace.

### Example: Refund-risk Prediction

POST `/predict-risk`

The endpoint accepts a customer ID and the required order features used by the prediction pipeline.

Refer to the FastAPI interactive documentation at `/docs` for the complete request schema.

## Implementation Details

### Part A — Data Processing and Analysis

- Audited the source datasets.
- Inspected missing values, duplicates, and data distributions.
- Cleaned order data and engineered features.
- Performed exploratory data analysis.
- Documented findings in `docs/eda_findings.md`.

### Part B — Customer Analytics and Refund-risk Modelling

- Implemented a customer segmentation pipeline.
- Trained refund-risk prediction models.
- Compared model performance and prediction thresholds.
- Saved trained model artefacts for inference.
- Implemented individual and batch prediction functionality.

Further model comparisons, five-fold cross-validation, hyperparameter search, cost-based threshold selection, fairness evaluation, and model versioning require additional verification against the assignment rubric.

### Part C — Text Classification

- Cleaned and preprocessed customer-support ticket text.
- Implemented Bag-of-Words statistics using Python token counters.
- Calculated document frequency and manual TF-IDF values.
- Trained a TF-IDF + Logistic Regression baseline classifier.
- Generated pretrained MiniLM embeddings using `sentence-transformers/all-MiniLM-L6-v2`.
- Trained a PyTorch MLP classifier using 384-dimensional MiniLM embeddings.
- Evaluated both classifiers using an 80/20 stratified train/test split.
- Generated classification reports and confusion matrices.
- Saved misclassified ticket examples for error analysis.

#### Classification Results

The dataset contains 900 synthetic support tickets across six categories.

| Model | Accuracy |
|---|---:|
| TF-IDF + Logistic Regression | 96.11% |
| MiniLM + PyTorch MLP | 97.22% |

MiniLM achieved 1.11 percentage points higher accuracy than the TF-IDF baseline on the held-out test set.

The MiniLM model was evaluated on 180 test examples, with five misclassified tickets.

#### Part C Reports and Artifacts

- `docs/text_report.md`
- `docs/text_embedding_report.md`
- `docs/bow_tfidf_statistics.md`
- `data/processed/ticket_classification_errors.csv`
- `models/trained/ticket_tfidf_model.joblib`
- `models/trained/ticket_minilm_mlp.pt`

The dataset is synthetic and balanced. These results should not be interpreted as production performance.

### Part D — Policy Retrieval

- Prepared support policy documents.
- Implemented TF-IDF-based policy retrieval.
- Used cosine similarity to identify relevant policies.
- Connected retrieved policies to the customer-support workflow.

This is a lightweight retrieval implementation rather than a complete transformer-embedding-based RAG system.

### Part E — Customer Support Agent

- Implemented a customer-support agent workflow.
- Connected policy retrieval with order-related tools.
- Added basic conversation memory.
- Recorded action traces for policy retrieval and order-related tool execution.
- Implemented order lookup, customer lookup, and refund-information checks.

Advanced memory management, all required tools, and the complete scenario-testing requirements need further verification.

### Part F — API and Integration

- Developed a FastAPI application.
- Implemented health, risk-prediction, ticket-triage, and agent-query endpoints.
- Added request validation.
- Tested the main API workflows.
- Recorded example tests and benchmark results in `docs/api_log.md`.

## Results Summary

The following are observed example results from local tests. They are not aggregate model evaluation scores.

| Experiment | Observed result |
|---|---|
| Health endpoint | Returned healthy status |
| Ticket triage | Predicted `late_delivery` for a sample delayed-order ticket |
| Ticket confidence | Approximately 0.6403 |
| Refund-risk prediction | Approximately 0.6727 for one tested order |
| Tested prediction threshold | 0.5 |
| Policy retrieval | Retrieved relevant refund-policy documents |
| Agent workflow | Executed order lookup and related tool actions |
| Invalid ticket input | Returned HTTP 422 |
| Individual prediction benchmark | Approximately 42.61 ms average |
| Batch prediction benchmark | 4,000 rows in approximately 0.101 seconds |
| TF-IDF ticket classification | 96.11% accuracy |
| MiniLM ticket classification | 97.22% accuracy |

The individual and batch benchmark figures are local prediction-function measurements, not production API latency measurements.

Aggregate macro-F1, five-fold cross-validation results, retrieval Hit@1/Hit@3, and fairness metrics should only be reported after the corresponding experiments have been completed and verified.

Detailed examples and test observations are documented in `docs/api_log.md`.

## Model Card

### Intended Use

The refund-risk model is intended as a demonstration of how order and customer features could help prioritise customer-support cases.

The ticket classifier is intended to demonstrate automated categorisation of customer-support messages.

Neither model is intended to make final customer refund decisions without human review.

### Data

- Uses synthetic order, customer, and support-ticket data.
- Does not use real Swiggy customer records.
- Predictions depend on the quality and representativeness of the available synthetic dataset.

### Model Output

The refund-risk prediction pipeline returns:

- Refund-risk probability.
- Decision threshold.
- High-risk classification.

The ticket classification pipeline predicts one of the available support-ticket categories.

### Evaluation

The TF-IDF and MiniLM ticket classifiers were evaluated using a stratified 80/20 train/test split.

The MiniLM + PyTorch MLP achieved 97.22% accuracy, compared with 96.11% for the TF-IDF baseline.

Complete comparative refund-risk model metrics and fairness results require further verification.

### Limitations

- Synthetic data may not represent real customer behaviour.
- Model predictions may contain false positives and false negatives.
- Model performance may change with different data distributions.
- The current implementation is a demonstration prototype.

### Human Oversight

Refund-risk predictions should be treated as decision-support information only. A human support representative should review important refund decisions.

## Monitoring and Retraining

A production deployment would require continuous monitoring of the following signals:

1. **Model performance:** Monitor precision, recall, F1-score, and false-positive rates using newly labelled data.
2. **Data quality and drift:** Monitor missing values, unexpected feature distributions, and changes in customer or order patterns.
3. **API performance:** Monitor response latency, error rates, and service availability.

Retraining should be considered when model performance deteriorates, significant data drift is detected, or sufficient new labelled data becomes available.

These are proposed monitoring practices and are not currently an automated production monitoring system.

## Model Versioning

Trained model artefacts are stored in the `models/trained/` directory.

The current project uses saved model files for inference and experimentation.

A production-ready implementation should maintain explicit model versions, record training configurations, preserve evaluation results, and support rollback to a previously validated model.

## Responsible AI Checklist

| Responsible AI requirement | Current status |
|---|---|
| Use of synthetic demonstration data | Implemented |
| Avoid using real customer personal information | Followed in the demonstration |
| Human oversight for refund decisions | Documented |
| Acknowledge model limitations | Documented |
| Monitor model performance | Proposed |
| Evaluate fairness across customer groups | Requires further verification |
| Protect API access with authentication | Not implemented |
| Monitor data drift and retraining triggers | Proposed |

## Limitations

- The datasets are synthetic and are not connected to live Swiggy systems.
- The support agent uses a mock response-generation workflow rather than a production LLM.
- Policy retrieval uses TF-IDF rather than a production semantic-search service.
- Conversation memory is basic and limited.
- Refund-risk predictions depend on the available training data and model quality.
- The system is a demonstration prototype and should not independently approve or reject customer refunds.
- Production deployment would require additional security, monitoring, validation, and scalability work.

## Future Improvements

- Implement and evaluate additional refund-risk machine-learning models.
- Improve semantic policy retrieval using transformer-based embeddings.
- Implement complete short-term and long-term agent memory.
- Expand automated scenario and API testing.
- Introduce explicit model versioning and rollback.
- Add authentication and production-grade API security.
- Evaluate API latency under realistic workloads.
- Integrate with authorised live order and customer-support systems.

## Conclusion

Swiggy Care Copilot demonstrates an integrated customer-support analytics workflow combining data processing, machine learning, text classification, policy retrieval, an AI-assisted agent, and API development.

The project includes both traditional TF-IDF classification and a pretrained MiniLM embedding model with a PyTorch classifier.

It provides a foundation for further experimentation in intelligent customer-support automation while highlighting the importance of model evaluation, responsible AI, and human oversight.
