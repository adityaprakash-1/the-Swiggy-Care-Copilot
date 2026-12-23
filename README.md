# Swiggy Care Copilot

## Author

**Aditya Prakash**

GitHub: https://github.com/adityaprakash-1

An end-to-end customer support analytics and AI-assisted support project built using Python. The project analyses order and customer data, predicts refund risk, classifies support tickets, retrieves relevant support policies, and exposes the functionality through a FastAPI application.

The project uses synthetic data for demonstration. It does not connect to Swiggy's production systems or process real customer information.

## Project Overview

Swiggy Care Copilot combines data analytics, machine learning, natural language processing, and a customer support agent workflow.

The project includes:

- Order data cleaning and exploratory data analysis.
- Customer segmentation.
- Refund-risk prediction.
- Model training and evaluation.
- Support-ticket classification.
- Policy retrieval using TF-IDF.
- A conversational support agent with basic conversation memory.
- FastAPI endpoints for accessing the system.

## Technology Stack

- Python 3.14.3
- Pandas and NumPy
- Scikit-learn
- Joblib
- FastAPI
- Uvicorn
- TF-IDF and cosine similarity
- Matplotlib and Seaborn

## Project Structure

```text
swiggy-care-copilot/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── docs/
│   ├── api_log.md
│   ├── eda_findings.md
│   └── model_card.md
│
├── models/
│   └── trained/
│
├── notebooks/
│   ├── 01_data_audit.py
│   ├── 02_order_analysis.py
│   ├── 03_customer_segmentation.py
│   ├── 04_refund_risk.py
│   ├── 05_ticket_classification.py
│   ├── 06_policy_retrieval.py
│   └── 07_train_embeddings.py
│
├── src/
│   ├── __init__.py
│   ├── agent.py
│   ├── data_processing.py
│   ├── features.py
│   ├── predict.py
│   ├── segments.py
│   └── train.py
│
├── app.py
├── requirements.txt
└── README.md
```

## Setup Instructions

### 1. Clone the repository

```bash
git clone https://github.com/adityaprakash-1/swiggy-care-copilot.git
cd swiggy-care-copilot
```

### 2. Create and activate a virtual environment

Windows PowerShell:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```powershell
pip install -r requirements.txt
```

## Running the Project

Run the project scripts from the repository root directory.

The `notebooks` directory contains the individual project stages, including data auditing, analysis, segmentation, refund-risk modelling, ticket classification, policy retrieval, and text-model experiments.

To start the API:

```powershell
uvicorn app:app --reload
```

The API will be available at:

`http://127.0.0.1:8000`

Interactive API documentation:

`http://127.0.0.1:8000/docs`

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Welcome message |
| GET | `/health` | API health and model version |
| POST | `/predict-risk` | Predict refund risk for an order |
| POST | `/triage` | Classify a customer support ticket |
| POST | `/ask` | Ask the customer support agent a question |

### Example: Refund-risk prediction

Send a POST request to `/predict-risk` with the required order features and customer ID.

### Example: Ticket classification

Send a POST request to `/triage`:

```json
{
  "ticket_text": "My order is delayed and has not arrived yet."
}
```

### Example: Ask the support agent

Send a POST request to `/ask`:

```json
{
  "session_id": "CUSTOMER_001",
  "message": "What is the refund policy?",
  "order_id": null
}
```

For an order-related query, provide an order ID:

```json
{
  "session_id": "CUSTOMER_002",
  "message": "Please check my order status and refund risk.",
  "order_id": "ORD001627"
}
```

## Implementation Details

### Part A — Data Processing and Analysis

- Audited the source datasets.
- Inspected missing values, duplicates, and data distributions.
- Cleaned order data and engineered features.
- Documented exploratory data analysis findings.

### Part B — Customer Analytics and Refund-risk Modelling

- Built a customer segmentation pipeline.
- Trained refund-risk prediction models.
- Compared model performance and prediction thresholds.
- Saved trained model artefacts for inference.

### Part C — Text Classification

- Prepared support-ticket text for classification.
- Built a TF-IDF-based ticket classification pipeline.
- Evaluated text-classification predictions.

### Part D — Policy Retrieval

- Prepared support policy documents for retrieval.
- Implemented TF-IDF-based policy retrieval.
- Used cosine similarity to identify relevant policies.

### Part E — Customer Support Agent

- Implemented customer support tools and basic conversation memory.
- Connected policy retrieval and tools through an agent workflow.
- Added action traces for policy retrieval and order-related tool execution.
- Included order lookup, customer lookup, and refund-information checks.

### Part F — API and Integration

- Built a FastAPI application.
- Added health, risk-prediction, ticket-triage, and agent-query endpoints.
- Added request validation.
- Tested the API endpoints.
- Recorded API tests and benchmark results in `docs/api_log.md`.

## Testing and Results

The following API functionality was tested:

- `/health` returned the service health status and model version.
- `/triage` successfully classified a sample delayed-order ticket.
- `/predict-risk` returned a risk probability and high-risk prediction.
- `/ask` retrieved relevant refund policies.
- `/ask` also executed order-related tools and returned an action trace.
- An empty ticket-text request was rejected with HTTP 422 validation.

A local prediction benchmark was also performed for individual and batch predictions. The recorded results and testing details are available in `docs/api_log.md`.

## Limitations

- The datasets are synthetic and are not connected to live Swiggy systems.
- The support agent uses a mock response-generation workflow rather than a production LLM.
- Policy retrieval uses TF-IDF rather than a production semantic-search service.
- Conversation memory is basic and limited to recent messages.
- Refund-risk predictions depend on the available training data and model quality.
- The system is a demonstration prototype and should not independently approve or reject customer refunds.

## Responsible AI Considerations

- Synthetic data is used for demonstration.
- Predictions should support human decision-making rather than replace it.
- High-risk cases should be reviewed by a human support representative.
- Model performance and prediction errors should be monitored.
- Customer data should be protected before any real-world deployment.

## Future Improvements

- Integrate a production-grade language model.
- Improve semantic retrieval using transformer-based embeddings.
- Introduce persistent conversation memory.
- Improve model validation and monitoring.
- Add authentication and production-grade API security.
- Evaluate API latency under realistic workloads.
- Integrate with authorised live order and customer-support systems.
