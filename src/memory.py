
"""Simple in-session conversation memory for the care agent."""


class ConversationMemory:
    """Store and retrieve recent messages during a conversation."""

    def __init__(self, max_messages=10):
        if max_messages < 1:
            raise ValueError("max_messages must be at least 1.")

        self.max_messages = max_messages
        self.conversations = {}

    def add_message(self, conversation_id, role, content):
        """Add a customer or assistant message."""

        if not conversation_id or not str(conversation_id).strip():
            raise ValueError("Conversation ID cannot be empty.")

        if role not in {"user", "assistant"}:
            raise ValueError("Role must be 'user' or 'assistant'.")

        if not content or not str(content).strip():
            raise ValueError("Message content cannot be empty.")

        conversation_id = str(conversation_id)

        if conversation_id not in self.conversations:
            self.conversations[conversation_id] = []

        self.conversations[conversation_id].append({
            "role": role,
            "content": str(content).strip()
        })

        self.conversations[conversation_id] = (
            self.conversations[conversation_id][-self.max_messages:]
        )

    def get_history(self, conversation_id):
        """Return the conversation history."""

        return self.conversations.get(str(conversation_id), []).copy()

    def clear_history(self, conversation_id):
        """Clear one conversation's history."""

        self.conversations.pop(str(conversation_id), None)

    def conversation_count(self):
        """Return the number of active conversations."""

        return len(self.conversations)
