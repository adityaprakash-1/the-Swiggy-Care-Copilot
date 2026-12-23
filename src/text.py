
import re
import pandas as pd


def clean_text(text):
    """
    Normalize a customer-support ticket.

    Steps:
    1. Convert text to lowercase.
    2. Remove URLs.
    3. Remove email addresses.
    4. Remove punctuation and special characters.
    5. Normalize extra whitespace.
    """
    if pd.isna(text):
        return ""

    text = str(text).lower()

    # Remove URLs
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)

    # Remove email addresses
    text = re.sub(r"\b[\w.-]+@[\w.-]+\.\w+\b", " ", text)

    # Keep letters, numbers, and spaces
    text = re.sub(r"[^a-z0-9\s]", " ", text)

    # Normalize whitespace
    text = re.sub(r"\s+", " ", text).strip()

    return text


def preprocess_tickets(tickets):
    """
    Clean ticket text and prepare the dataset for classification.
    """
    required_columns = {"ticket_id", "ticket_text", "category"}

    missing_columns = required_columns - set(tickets.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    result = tickets.copy()

    result["ticket_text_clean"] = result["ticket_text"].apply(clean_text)

    # Remove rows with empty text or missing category
    result = result.dropna(subset=["category"])
    result = result[result["ticket_text_clean"].str.len() > 0]

    return result.reset_index(drop=True)


def save_processed_tickets(tickets, output_path):
    """
    Save preprocessed tickets to a CSV file.
    """
    tickets.to_csv(output_path, index=False)
