# Swiggy Care Copilot - API Testing Log

## 1. API Startup

**Command:**

```powershell
python -m uvicorn app:app --reload
```

**Base URL:** `http://127.0.0.1:8000`

**Interactive API documentation:** `http://127.0.0.1:8000/docs`

The FastAPI application was started locally using Uvicorn.

## 2. Health Check

**Endpoint:** `GET /health`

**Result:** PASSED

The API returned a healthy status.

- Service: Swiggy Care Copilot
- Model version: `tuned_logistic_regression`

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

**Result:** PASSED

The API successfully classified the ticket as `late_delivery` and returned a confidence score.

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

**Result:** PASSED

The API successfully returned a refund-risk probability, decision threshold, and high-risk classification.

## 5. Policy Question and Retrieval

**Endpoint:** `POST /ask`

**Request:**

```json
{
  "session_id": "test-session-2",
  "message": "What is the refund policy?"
}
```

**Result:** PASSED

The agent retrieved policy `P02 - Refund Timelines`.

The retrieved policy contained the following refund timelines:

- Wallet: Instant.
- UPI: 2–3 business days.
- Card: 5–7 business days.

The execution trace included `search_policy`.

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

**Result:** PASSED

The order and associated customer were found successfully.

The agent execution trace included:

1. `lookup_order`
2. `lookup_customer`
3. `check_refund_risk`
4. `search_policy`

This test verified that the agent could perform an order lookup, retrieve customer information, check recorded refund information, and retrieve relevant policies.

**Important limitation:** The current agent uses recorded refund information for its refund-risk lookup. It does not generate a fresh prediction using the trained risk model in this workflow.

## 7. Invalid Input Validation

**Endpoint:** `POST /triage`

**Request:**

```json
{
  "ticket_text": ""
}
```

**Result:** PASSED

The API returned HTTP `422 Unprocessable Entity` and rejected the empty ticket text.

This confirms that the endpoint validates the minimum ticket-text length.

## 8. Prediction Performance Benchmark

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
- These measurements are model-function benchmark results, not HTTP API response-time measurements.

## 9. Endpoint Test Coverage

| Endpoint | Successful test | Invalid-input test | Additional test coverage |
|---|---|---|---|
| `GET /health` | Recorded | Not applicable | Not recorded |
| `POST /triage` | Recorded | Empty ticket: HTTP 422 | More examples needed |
| `POST /predict-risk` | Recorded | Not recorded | More examples needed |
| `POST /ask` | Policy and order queries recorded | Not recorded | More examples needed |

The assignment asks for at least three request/response examples for each POST endpoint. The examples currently recorded above do not yet satisfy that full requirement.

Additional successful and invalid-input requests should be executed and documented before claiming complete API test coverage.

## 10. Known Limitations

- The agent's refund-risk lookup uses recorded refund information rather than a fresh model prediction.
- Advanced key-fact and vector-memory retrieval are not fully implemented.
- Only the empty-ticket invalid-input scenario has been tested and recorded.
- Additional request/response examples are required for complete endpoint test coverage.
- HTTP response-time benchmarking has not yet been performed.
- The project uses synthetic data and is an educational prototype.
- Human review is required for sensitive refund decisions.

## 11. Conclusion

The FastAPI application was successfully tested for health checks, ticket classification, refund-risk prediction, policy retrieval, and order lookup.

The recorded tests demonstrate that the main API workflows are operational. However, additional endpoint examples, invalid-input tests, and HTTP performance measurements are still required to meet the complete assignment testing requirements.