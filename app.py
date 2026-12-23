
"""FastAPI application for the Swiggy Care Copilot."""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.agent import create_agent


app = FastAPI(
    title="Swiggy Care Copilot API",
    description="Policy-grounded customer support assistant.",
    version="1.0.0"
)

# Create one agent instance for the running application.
agent = create_agent()


class ChatRequest(BaseModel):
    """Request schema for customer chat."""

    conversation_id: str = Field(
        min_length=1,
        max_length=100
    )
    message: str = Field(
        min_length=1,
        max_length=2000
    )
    order_id: str | None = None


@app.get("/")
def root():
    """Welcome endpoint."""
    return {
        "message": "Welcome to Swiggy Care Copilot API",
        "docs": "/docs"
    }


@app.get("/health")
def health_check():
    """Check API health."""
    return {
        "status": "healthy",
        "service": "Swiggy Care Copilot"
    }


@app.post("/chat")
def chat(request: ChatRequest):
    """Process a customer message through the care agent."""

    try:
        result = agent.process_message(
            conversation_id=request.conversation_id,
            message=request.message,
            order_id=request.order_id
        )

        return result

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="An internal error occurred while processing the request."
        )


@app.get("/conversation/{conversation_id}")
def get_conversation(conversation_id: str):
    """Retrieve the stored conversation history."""

    history = agent.memory.get_history(conversation_id)

    if not history:
        raise HTTPException(
            status_code=404,
            detail="Conversation not found."
        )

    return {
        "conversation_id": conversation_id,
        "history": history
    }
