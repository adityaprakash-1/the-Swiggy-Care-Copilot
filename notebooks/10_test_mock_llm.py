
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.rag import create_policy_retriever, retrieve_policies
from src.llm import generate_mock_response, get_system_prompt


def main():
    chunks, index = create_policy_retriever()

    test_queries = [
        "My food arrived 40 minutes late. What compensation do I get?",
        "How long does a UPI refund take?",
        "I received the wrong item. Can I get a replacement?",
        "Money was deducted but my order was not confirmed."
    ]

    print("SWIGGY CARE COPILOT - MOCK LLM TEST")
    print("=" * 60)
    print("System prompt loaded:", bool(get_system_prompt()))
    print("Policy chunks available:", len(chunks))

    for query in test_queries:
        retrieved = retrieve_policies(query, index, top_k=3)
        response = generate_mock_response(query, retrieved)

        print("\nCUSTOMER QUERY:")
        print(query)

        print("\nMOCK LLM RESPONSE:")
        print(response)
        print("-" * 60)


if __name__ == "__main__":
    main()
