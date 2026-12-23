
"""Test the complete Swiggy Care Copilot agent workflow."""

from pathlib import Path
import sys
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.agent import create_agent


def main():
    agent = create_agent()

    orders_path = PROJECT_ROOT / "data" / "processed" / "orders_features.csv"
    orders = pd.read_csv(orders_path)

    sample_order_id = str(orders.iloc[0]["order_id"])

    print("SWIGGY CARE COPILOT - AGENT TEST")
    print("=" * 60)

    result = agent.process_message(
        conversation_id="TEST001",
        message="My order arrived 40 minutes late. What compensation can I receive?",
        order_id=sample_order_id
    )

    print("\nCUSTOMER QUERY:")
    print("My order arrived 40 minutes late. What compensation can I receive?")

    print("\nAGENT RESPONSE:")
    print(result["response"])

    print("\nRETRIEVED POLICIES:")
    for policy in result["retrieved_policies"]:
        print(
            f"- {policy['policy_id']}: {policy['title']} "
            f"(score: {policy['score']:.4f})"
        )

    print("\nTOOL RESULTS:")
    for name, tool_result in result["tool_results"].items():
        print(f"- {name}: {tool_result['message']}")

    print("\nCONVERSATION MEMORY:")
    for message in result["history"]:
        print(f"{message['role']}: {message['content'][:100]}")

    print("\nAGENT TEST COMPLETED.")


if __name__ == "__main__":
    main()
