
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.rag import create_policy_retriever, retrieve_policies


def main():
    chunks, index = create_policy_retriever()

    print("Total policy chunks:", len(chunks))
    print("\nPolicy IDs:")

    for chunk in chunks:
        print(chunk["policy_id"], "-", chunk["title"])

    queries = [
        "My food arrived 40 minutes late. What compensation do I get?",
        "How long does a UPI refund take?",
        "I received the wrong item. Can I get a replacement?",
        "Money was deducted but my order was not confirmed."
    ]

    for query in queries:
        print("\n" + "=" * 70)
        print("Query:", query)
        print("\nRetrieved policies:")

        results = retrieve_policies(query, index, top_k=3)

        for result in results:
            print(
                f"\n{result['policy_id']} - {result['title']}"
                f"\nRelevance score: {result['score']:.4f}"
            )
            print(result["text"])


if __name__ == "__main__":
    main()
