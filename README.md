# Swiggy Care Copilot

**Author:** Aditya Prakash

## Overview

Swiggy Care Copilot is a Python-based customer support assistant prototype. It combines order data analysis, customer segmentation, refund-risk modelling, ticket classification, policy retrieval, conversation memory, and a FastAPI interface.

The project uses synthetic data and a deterministic mock response generator. It does not connect to Swiggy's production systems or use an external LLM API.

## Setup

### Requirements

- Python 3.14.3
- Git
- VS Code (recommended)

### Installation

Clone the repository:

```bash
git clone https://github.com/adityaprakash-1/swiggy-care-copilot.git
cd swiggy-care-copilot
```

Create and activate a virtual environment:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

## How to reproduce

Run the scripts from the project root, in the following order:

```powershell
python src\generate_data.py
python notebooks\01_data_audit.py
python notebooks\02_clean_and_features.py
python notebooks\03_customer_segmentation.py
python notebooks\04_train_models.py
python notebooks\05_text_preprocessing.py
python notebooks\06_train_tfidf.py
python notebooks\07_train_embeddings.py
python notebooks\08_policy_retrieval.py
python notebooks\09_evaluate_retrieval.py
python notebooks\10_test_mock_llm.py
python notebooks\11_test_agent.py
python notebooks\12_test_api.py
```

### Run the API

Start the development server:

```powershell
uvicorn app:app --reload
```

Open the interactive API documentation:

http://127.0.0.1:8000/docs

### API endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | Welcome message |
| GET | `/health` | API health check |
| POST | `/chat` | Process a customer message |
| GET | `/conversation/{conversation_id}` | Retrieve conversation history |

Example request for `POST /chat`:

```json
{
  "conversation_id": "CUSTOMER_001",
  "message": "My food arrived 40 minutes late. What compensation can I get?",
  "order_id": null
}
```

The `order_id` field is optional.

## Repository layout

```text
swiggy-care-copilot/
├── app.py
├── requirements.txt
├── data/
│   ├── raw/
│   └── processed/
├── notebooks/
│   ├── 01_data_audit.py
│   ├── 02_clean_and_features.py
│   ├── 03_customer_segmentation.py
│   ├── 04_train_models.py
│   ├── 05_text_preprocessing.py
│   ├── 06_train_tfidf.py
│   ├── 07_train_embeddings.py
│   ├── 08_policy_retrieval.py
│   ├── 09_evaluate_retrieval.py
│   ├── 10_test_mock_llm.py
│   ├── 11_test_agent.py
│   └── 12_test_api.py
├── src/
│   ├── generate_data.py
│   ├── data.py
│   ├── segments.py
│   ├── train.py
│   ├── text.py
│   ├── rag.py
│   ├── llm.py
│   ├── tools.py
│   ├── memory.py
│   └── agent.py
├── models/
├── prompts/
└── docs/
```

## Versions used

Developed using Python 3.14.3.

| Package | Version |
|---|---:|
| NumPy | 2.5.5 |
| pandas | 3.1.2 |
| scikit-learn | 1.10.0 |
| joblib | 1.6.0 |
| Matplotlib | 3.11.2 |
| seaborn | 0.13.2 |
| tabulate | 0.10.0 |
| FastAPI | 0.168.4 |
| Pydantic | 2.14.4 |
| Uvicorn | 0.58.0 |

## Results summary

### Data analysis and preparation

- Generated 4,080 synthetic order records.
- Removed 80 duplicate records, leaving 4,000 unique orders.
- Analysed missing values, distributions, and outliers.
- Created cleaned order data and engineered features.
- Identified 1,048 customers for segmentation.

### Customer segmentation and refund-risk modelling

- Created four customer segments using K-Means clustering.
- Built classification models to estimate refund risk.
- Evaluated model performance and prediction thresholds.
- Recorded a best cross-validation ROC-AUC of approximately 0.6172 during model tuning.
- Examined subgroup performance across customer attributes.

### Ticket classification

- Used 900 synthetic support tickets across six categories.
- Built a TF-IDF text classification model.
- Achieved approximately 0.9611 accuracy with the TF-IDF classifier.
- Evaluated a second classifier using dense SVD-transformed TF-IDF features, achieving approximately 0.9556 accuracy.

### Policy retrieval and response generation

- Implemented policy chunking and TF-IDF-based retrieval.
- Evaluated unigram and unigram-bigram retrieval approaches using 12 test queries.
- Both approaches achieved 100% top-1 and top-3 accuracy on this test set.
- Implemented a deterministic mock response generator grounded in retrieved policy text.

### Agent and API

- Implemented customer support tools and conversation memory.
- Connected policy retrieval and tools through an agent workflow.
- Built a FastAPI application with request validation.
- Successfully tested the welcome, health, chat, conversation-history, and missing-conversation endpoints.

*These results are based on synthetic datasets and evaluation cases. They are not guarantees of real-world performance.*

## Model card

### Intended use

This project is an educational prototype demonstrating data analysis, machine learning, information retrieval, and customer support automation.

### Models and methods

- Customer segmentation: K-Means clustering.
- Refund-risk prediction: Logistic Regression and Random Forest.
- Ticket classification: TF-IDF and Logistic Regression, with a comparison using SVD-transformed TF-IDF features.
- Policy retrieval: TF-IDF vectorization and cosine similarity.
- Response generation: deterministic mock response generation using retrieved policy content.

### Limitations

- All datasets are synthetic and may not represent real customer behaviour.
- Evaluation datasets are limited in size.
- Retrieval evaluation uses a small set of manually prepared test queries.
- Model performance may change on real or unseen data.
- Subgroup metrics may be unstable where sample sizes are small.
- The mock response generator is not a production generative AI model.

### Human oversight

Refund decisions and other sensitive customer-support actions should be reviewed by a human care executive. Predictions must not be treated as automatic approval or rejection decisions.

## Monitoring and retraining

A production implementation would require:

- Monitoring prediction quality and classification errors.
- Tracking changes in customer and order data.
- Reviewing subgroup performance and potential bias.
- Evaluating retrieval quality against updated policy documents.
- Retraining models when data distributions or business requirements change.
- Maintaining versioned datasets, models, and evaluation reports.
- Keeping human review for sensitive decisions.

## Versioning

Git is used for source control. The project is organised into Parts A–F, with descriptive commits documenting the development stages.

The `main` branch contains the completed project. Generated datasets, processed outputs, models, and reports should remain consistent with the scripts that produce them.

## Responsible AI checklist

- [x] Uses synthetic data rather than real customer records.
- [x] Documents intended use and limitations.
- [x] Evaluates model performance.
- [x] Includes subgroup performance checks.
- [x] Uses retrieved policy content to ground mock responses.
- [x] Includes human oversight for sensitive refund decisions.
- [x] Avoids requiring external LLM API keys.
- [ ] Requires further validation before any real-world deployment.