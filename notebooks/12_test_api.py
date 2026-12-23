
"""API tests for the Swiggy Care Copilot."""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from fastapi.testclient import TestClient
from app import app


client = TestClient(app)


def test_root_endpoint():
    response = client.get("/")

    assert response.status_code == 200
    assert "Swiggy Care Copilot" in response.json()["message"]

    print("PASS: Root endpoint")


def test_health_endpoint():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"

    print("PASS: Health endpoint")


def test_chat_endpoint():
    payload = {
        "conversation_id": "API_TEST_001",
        "message": "My food arrived 40 minutes late. What compensation can I get?"
    }

    response = client.post("/chat", json=payload)

    assert response.status_code == 200

    result = response.json()

    assert result["conversation_id"] == "API_TEST_001"
    assert result["response"]
    assert len(result["retrieved_policies"]) > 0

    print("PASS: Chat endpoint")


def test_conversation_endpoint():
    response = client.get("/conversation/API_TEST_001")

    assert response.status_code == 200

    history = response.json()["history"]

    assert len(history) == 2
    assert history[0]["role"] == "user"
    assert history[1]["role"] == "assistant"

    print("PASS: Conversation endpoint")


def test_missing_conversation():
    response = client.get("/conversation/UNKNOWN_CONVERSATION")

    assert response.status_code == 404

    print("PASS: Missing conversation returns 404")


def main():
    print("SWIGGY CARE COPILOT - API TESTS")
    print("=" * 50)

    test_root_endpoint()
    test_health_endpoint()
    test_chat_endpoint()
    test_conversation_endpoint()
    test_missing_conversation()

    print("\nAll API tests passed successfully.")


if __name__ == "__main__":
    main()
