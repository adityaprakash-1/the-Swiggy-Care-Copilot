
"""Grounded mock LLM for policy-based customer care responses."""

SYSTEM_PROMPT = """
You are a polite and reliable customer support assistant.

Rules:
1. Answer only using the supplied policy context.
2. Never invent refunds, compensation or timelines.
3. If no relevant policy is found, say so clearly.
4. Mention the relevant policy ID.
5. Do not claim an action has been completed without confirmation.
"""


def generate_mock_response(query, retrieved_policies):
    """Generate a deterministic response from retrieved policy text."""

    if not query or not query.strip():
        raise ValueError("Customer query cannot be empty.")

    if not retrieved_policies:
        return (
            "I could not find a relevant policy in the Care Policy "
            "Handbook. Please contact a care executive for assistance."
        )

    best_policy = retrieved_policies[0]

    if best_policy["score"] <= 0:
        return (
            "I could not find a relevant policy in the Care Policy "
            "Handbook. Please contact a care executive for assistance."
        )

    policy_id = best_policy["policy_id"]
    policy_title = best_policy["title"]
    policy_text = best_policy["text"]

    return (
        f"Based on policy {policy_id} - {policy_title}, "
        f"here is the relevant information:\n\n"
        f"{policy_text}\n\n"
        "This response is based on the Care Policy Handbook. "
        "For help with your specific order, please contact a "
        "care executive."
    )


def get_system_prompt():
    """Return the system instructions."""
    return SYSTEM_PROMPT.strip()
