
"""FastAPI application for Swiggy Care Copilot."""

from pathlib import Path

import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.agent import create_agent
from src.predict import predict_one
from src.text import clean_text


PROJECT_ROOT = Path(__file__).resolve().parent
TICKET_MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "trained"
    / "ticket_tfidf_model.joblib"
)

MODEL_VERSION = "tuned_logistic_regression"

app = FastAPI(
    title="Swiggy Care Copilot API",
    description="Policy-grounded customer support assistant.",
    version="1.0.0",
)

# One agent instance maintains memory across requests.
agent = create_agent()


class AskRequest(BaseModel):
    """Request schema for the customer support agent."""

    session_id: str = Field(min_length=1, max_length=100)
    message: str = Field(min_length=1, max_length=2000)
    order_id: str | None = None


class TriageRequest(BaseModel):
    """Request schema for ticket classification."""

    ticket_text: str = Field(min_length=1, max_length=5000)


@app.get("/")
def root():
    """Welcome endpoint."""
    return {
        "message": "Welcome to Swiggy Care Copilot API",
        "docs": "/docs",
    }


@app.get("/health")
def health_check():
    """Return API health and current risk model version."""
    return {
        "status": "healthy",
        "service": "Swiggy Care Copilot",
        "model_version": MODEL_VERSION,
    }


@app.post("/predict-risk")
def predict_risk(payload: dict):
    """Predict refund risk using the saved champion model."""

    customer_id = payload.get("customer_id")

    if not customer_id or not str(customer_id).strip():
        raise HTTPException(
            status_code=422,
            detail="customer_id is required.",
        )

    try:
        result = predict_one(payload)
        return {
            "customer_id": str(customer_id),
            **result,
        }

    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error))

    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error))

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Risk prediction failed.",
        )


@app.post("/triage")
def triage_ticket(request: TriageRequest):
    """Classify a customer support ticket."""

    try:
        if not TICKET_MODEL_PATH.exists():
            raise HTTPException(
                status_code=503,
                detail="Ticket classification model is unavailable.",
            )

        model = joblib.load(TICKET_MODEL_PATH)
        cleaned_text = clean_text(request.ticket_text)

        if not cleaned_text:
            raise HTTPException(
                status_code=422,
                detail="Ticket text is empty after cleaning.",
            )

        probabilities = model.predict_proba([cleaned_text])[0]
        predicted_index = probabilities.argmax()
        category = str(model.classes_[predicted_index])
        confidence = float(probabilities[predicted_index])

        return {
            "category": category,
            "confidence": confidence,
        }

    except HTTPException:
        raise

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Ticket classification failed.",
        )


@app.post("/ask")
def ask_agent(request: AskRequest):
    """Send a message to the customer support agent."""

    try:
        result = agent.process_message(
            conversation_id=request.session_id,
            message=request.message,
            order_id=request.order_id,
        )

        return {
            "session_id": request.session_id,
            "answer": result["response"],
            "trace": result.get("trace", []),
            "retrieved_policies": result.get("retrieved_policies", []),
            "tool_results": result.get("tool_results", {}),
        }

    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="An internal error occurred while processing the request.",
        )
