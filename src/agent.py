
"""Swiggy Care Copilot agent workflow with action tracing."""

from src.rag import create_policy_retriever, retrieve_policies
from src.llm import generate_mock_response
from src.memory import ConversationMemory
from src.tools import (
    lookup_order,
    lookup_customer,
    check_refund_risk,
)


class SwiggyCareAgent:
    def __init__(self):
        self.chunks, self.policy_index = create_policy_retriever()
        self.memory = ConversationMemory(max_messages=10)

    def process_message(self, conversation_id, message, order_id=None):
        if not message or not message.strip():
            raise ValueError("Customer message cannot be empty.")

        trace = []
        tool_results = {}

        self.memory.add_message(conversation_id, "user", message)

        if order_id:
            order_result = lookup_order(order_id)
            tool_results["order"] = order_result

            trace.append({
                "thought": "The customer supplied an order ID, so I should look up the order.",
                "action": "lookup_order",
                "action_input": {"order_id": order_id},
                "observation": order_result,
            })

            if order_result.get("success"):
                customer_id = order_result.get("customer_id")
                customer_result = lookup_customer(customer_id)
                tool_results["customer"] = customer_result

                trace.append({
                    "thought": "The order was found, so I should retrieve its customer details.",
                    "action": "lookup_customer",
                    "action_input": {"customer_id": customer_id},
                    "observation": customer_result,
                })

                risk_result = check_refund_risk(order_id)
                tool_results["refund_risk"] = risk_result

                trace.append({
                    "thought": "I should check the available refund-risk information for this order.",
                    "action": "check_refund_risk",
                    "action_input": {"order_id": order_id},
                    "observation": risk_result,
                })

        retrieved = retrieve_policies(
            message,
            self.policy_index,
            top_k=3
        )

        trace.append({
            "thought": "I should retrieve relevant care policies before answering.",
            "action": "search_policy",
            "action_input": {"query": message, "top_k": 3},
            "observation": [
                {
                    "policy_id": item["policy_id"],
                    "title": item["title"],
                    "score": item["score"],
                }
                for item in retrieved
            ],
        })

        response = generate_mock_response(message, retrieved)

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
            "trace": trace,
            "retrieved_policies": [
                {
                    "policy_id": item["policy_id"],
                    "title": item["title"],
                    "score": item["score"],
                }
                for item in retrieved
            ],
            "tool_results": tool_results,
            "history": self.memory.get_history(conversation_id),
        }


def create_agent():
    return SwiggyCareAgent()
