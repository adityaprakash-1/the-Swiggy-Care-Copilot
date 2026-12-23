# Swiggy Care Copilot - API Testing Log

## 1. API Startup

**Command:**

```powershell
python -m uvicorn app:app --reload
```

**Base URL:** `http://127.0.0.1:8000`

**Interactive API documentation:** `http://127.0.0.1:8000/docs`

## 2. Health Check

**Endpoint:** `GET /health`

**Result:** PASSED

The API returned a healthy status.

- Service: Swiggy Care Copilot
- Model version: `tuned_logistic_regression`

## 3. Ticket Classification Tests

**Endpoint:** `POST /triage`

### Test 1: Late delivery complaint

**Request:**

```json
{
  "ticket_text": "My order has not arrived and it is late"
}
```

**Response:**

```json
{
  "category": "late_delivery",
  "confidence": 0.6403128008562329
}
```

**Result:** PASSED

### Test 2: Food delivery complaint

**Request:**

```json
{
  "ticket_text": "My food was delivered very late"
}
```

**Response:**

```json
{
  "category": "food_quality",
  "confidence": 0.2791739801180637
}
```

**Result:** API returned a valid prediction.

**Observation:** The predicted category may be incorrect because the complaint refers to late delivery. This is a potential classification error and should be considered during model evaluation.

### Test 3: Duplicate payment complaint

**Request:**

```json
{
  "ticket_text": "I was charged twice for the same order"
}
```

**Response:**

```json
{
  "category": "payment_failure",
  "confidence": 0.5920114740837513
}
```

**Result:** PASSED

The API returned a payment-related category for the duplicate-charge complaint.

## 4. Refund Risk Prediction Tests

**Endpoint:** `POST /predict-risk`

The tests used rows from `data/processed/orders_features.csv`.

### Test 1

**Response:**

```json
{
  "customer_id": "C0878",
  "risk_probability": 0.6726729996171716,
  "threshold": 0.5,
  "high_risk": true
}
```

**Result:** PASSED

### Test 2

**Response:**

```json
{
  "customer_id": "C0788",
  "risk_probability": 0.3672711405466288,
  "threshold": 0.5,
  "high_risk": false
}
```

**HTTP status:** 200

**Result:** PASSED

### Test 3

**Response:**

```json
{
  "customer_id": "C0361",
  "risk_probability": 0.3109211997278762,
  "threshold": 0.5,
  "high_risk": false
}
```

**HTTP status:** 200

**Result:** PASSED

## 5. Policy Retrieval and Agent Tests

**Endpoint:** `POST /ask`

### Test 1: General refund policy

**Request:**

```json
{
  "session_id": "test-session-2",
  "message": "What is the refund policy?"
}
```

**Result:** PASSED

The agent retrieved policy `P02 - Refund Timelines`.

The retrieved policy contained these timelines:

- Wallet: Instant.
- UPI: 2–3 business days.
- Card: 5–7 business days.

The execution trace included `search_policy`.

### Test 2: Order lookup and refund-risk query

**Request:**

```json
{
  "session_id": "order-test-1",
  "message": "Please check my order status and refund risk.",
  "order_id": "ORD001627"
}
```

**Result:** PASSED

The order and associated customer were found successfully.

The agent execution trace included:

1. `lookup_order`
2. `lookup_customer`
3. `check_refund_risk`
4. `search_policy`

**Limitation:** The current agent uses recorded refund information for its refund-risk lookup. It does not generate a fresh prediction using the trained risk model in this workflow.

### Test 3: UPI refund timeline

**Request:**

```json
{
  "session_id": "test-session-3",
  "message": "How long does a UPI refund usually take?"
}
```

**Result:** PASSED

The agent retrieved `P02 - Refund Timelines` and returned the correct UPI refund timeline of 2–3 business days.

The execution trace included `search_policy`.

## 6. Invalid Input Validation

### Test 1: Empty ticket text

**Endpoint:** `POST /triage`

**Request:**

```json
{
  "ticket_text": ""
}
```

**HTTP status:** 422

**Result:** PASSED

The API rejected the empty ticket text with a minimum-length validation error.

### Test 2: Empty agent message

**Endpoint:** `POST /ask`

**Request:**

```json
{
  "session_id": "invalid-test-1",
  "message": ""
}
```

**HTTP status:** 422

**Response:**

```json
{
  "detail": [
    {
      "type": "string_too_short",
      "loc": ["body", "message"],
      "msg": "String should have at least 1 character",
      "input": "",
      "ctx": {
        "min_length": 1
      }
    }
  ]
}
```

**Result:** PASSED

The API rejected the empty message.

### Test 3: Missing customer ID

**Endpoint:** `POST /predict-risk`

**Request:**

```json
{}
```

**HTTP status:** 422

**Response:**

```json
{
  "detail": "customer_id is required."
}
```

**Result:** PASSED

The API rejected the request because the required customer ID was missing.

## 7. Prediction Performance Benchmark

**Dataset:** 4,000 processed orders.

| Metric | Observed result |
|---|---:|
| Average individual prediction time | 42.61 ms |
| Batch prediction total time | 0.101 seconds |
| Batch prediction time per order | Approximately 0.03 ms |
| Number of batch records | 4,000 |

Batch prediction is faster per order because the model is loaded once for the complete dataset. The individual prediction function currently loads the model for each call.

**Benchmark interpretation:**

- Individual prediction is suitable for assessing one order at a time.
- Batch prediction is suitable for processing larger datasets.
- These are model-function benchmark results, not HTTP API response-time measurements.

## 8. Endpoint Test Coverage Summary

| Endpoint | Successful examples | Invalid-input examples |
|---|---:|---:|
| `GET /health` | 1 | Not applicable |
| `POST /triage` | 3 | 1 |
| `POST /predict-risk` | 3 | 1 |
| `POST /ask` | 3 | 1 |

All three POST endpoints have three recorded successful examples and one recorded invalid-input example.

## 9. Known Limitations

- One ticket-classification example produced a potentially incorrect category.
- The agent's refund-risk lookup uses recorded refund information rather than a fresh model prediction.
- Advanced key-fact and vector-memory retrieval are not fully implemented.
- HTTP response-time benchmarking has not yet been performed.
- Batch-versus-single API consistency has not yet been independently verified.
- The project uses synthetic data and is an educational prototype.
- Human review is required for sensitive refund decisions.

## 10. Conclusion

The FastAPI application was tested for health checks, ticket classification, refund-risk prediction, policy retrieval, and order lookup.

Three successful examples and one invalid-input example have been recorded for each POST endpoint. Input validation was verified using HTTP 422 responses.

The tests demonstrate that the main API workflows are operational. Some model predictions may still be incorrect, and further improvements to model evaluation, agent memory, and HTTP performance measurement remain necessary.