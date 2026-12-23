# Swiggy Care Copilot - API Testing Log

## 1. API Startup

Command:

```powershell
python -m uvicorn app:app --reload
```

Base URL: `http://127.0.0.1:8000`

API documentation: `http://127.0.0.1:8000/docs`

## 2. Health Check

**Endpoint:** `GET /health`

**Result:** PASSED

The API returned a healthy status and model version `tuned_logistic_regression`.

## 3. Ticket Classification

**Endpoint:** `POST /triage`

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

**Result:** PASSED.

## 4. Refund Risk Prediction

**Endpoint:** `POST /predict-risk`

**Input:** First row from `data/processed/orders_features.csv`.

**Response:**

```json
{
  "customer_id": "C0878",
  "risk_probability": 0.6726729996171716,
  "threshold": 0.5,
  "high_risk": true
}
```

**Result:** PASSED.

## 5. Policy Question

**Endpoint:** `POST /ask`

**Request:**

```json
{
  "session_id": "test-session-2",
  "message": "What is the refund policy?"
}
```

**Result:** PASSED.

The agent retrieved policy P02 - Refund Timelines:
- Wallet: Instant.
- UPI: 2–3 business days.
- Card: 5–7 business days.

The trace included `search_policy`.

## 6. Order Lookup and Agent Trace

**Endpoint:** `POST /ask`

**Request:**

```json
{
  "session_id": "order-test-1",
  "message": "Please check my order status and refund risk.",
  "order_id": "ORD001627"
}
```

**Result:** PASSED.

The agent executed:
1. `lookup_order`
2. `lookup_customer`
3. `check_refund_risk`
4. `search_policy`

The order and customer were found successfully.

## 7. Invalid Input Validation

**Endpoint:** `POST /triage`

**Request:**

```json
{
  "ticket_text": ""
}
```

**Result:** PASSED.

The API returned HTTP 422 and rejected the empty ticket text.

## 8. Prediction Performance Benchmark

Dataset: 4,000 processed orders.

| Metric | Result |
|---|---:|
| Average individual prediction | 42.61 ms |
| Batch prediction total time | 0.101 seconds |
| Batch prediction per order | 0.03 ms |
| Number of batch records | 4,000 |

Batch prediction is faster per order because the model is loaded once for the complete dataset. Individual prediction currently loads the model for every call.

### Use cases

- Individual prediction: Real-time assessment of one order.
- Batch prediction: Periodic risk scoring of large datasets.

## 9. Limitations

- Agent refund-risk lookup uses recorded refund information rather than a fresh model prediction.
- Advanced key-fact and vector-memory retrieval is not implemented.
- Only the empty-ticket invalid-input scenario has been tested.
- HTTP response-time benchmarking is not yet performed.
- The project uses synthetic data and is an educational prototype.
- Human review is required for sensitive refund decisions.