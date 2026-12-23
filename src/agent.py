
"""Swiggy Care Copilot agent workflow."""

from src.rag import create_policy_retriever, retrieve_policies
from src.llm import generate_mock_response
from src.memory import ConversationMemory
from src.tools import (
    lookup_order,
    lookup_customer,
    check_refund_risk
)


class SwiggyCareAgent:
    """Coordinate policy retrieval, tools and conversation memory."""

    def __init__(self):
        self.chunks, self.policy_index = create_policy_retriever()
        self.memory = ConversationMemory(max_messages=10)

    def process_message(self, conversation_id, message, order_id=None):
        """Process a customer message and return an agent response."""

        if not message or not message.strip():
            raise ValueError("Customer message cannot be empty.")

        self.memory.add_message(
            conversation_id,
            "user",
            message
        )

        tool_results = {}

        if order_id:
            order_result = lookup_order(order_id)
            tool_results["order"] = order_result

            if order_result.get("success"):
                customer_id = order_result.get("customer_id")
                tool_results["customer"] = lookup_customer(customer_id)
                tool_results["refund_risk"] = check_refund_risk(order_id)

        retrieved = retrieve_policies(
            message,
            self.policy_index,
            top_k=3
        )

        response = generate_mock_response(
            message,
            retrieved
        )

        if tool_results:
            response += "\n\nOrder lookup information:\n"
            for tool_name, result in tool_results.items():
                response += (
                    f"- {tool_name}: "
                    f"{result.get('message', 'No information available.')}\n"
                )

        response += (
            "\nPlease note: order and refund decisions requiring "
            "judgment must be reviewed by a human care executive."
        )

        self.memory.add_message(
            conversation_id,
            "assistant",
            response
        )

        return {
            "conversation_id": str(conversation_id),
            "response": response,
            "retrieved_policies": [
                {
                    "policy_id": item["policy_id"],
                    "title": item["title"],
                    "score": item["score"]
                }
                for item in retrieved
            ],
            "tool_results": tool_results,
            "history": self.memory.get_history(conversation_id)
        }


def create_agent():
    """Create and return a care agent instance."""
    return SwiggyCareAgent()
