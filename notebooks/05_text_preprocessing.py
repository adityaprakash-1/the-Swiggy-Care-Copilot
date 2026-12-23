
from pathlib import Path
import sys
import pandas as pd

# Add the project root to Python's import path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.text import preprocess_tickets, save_processed_tickets


input_path = ROOT / "data" / "raw" / "tickets.csv"
output_path = ROOT / "data" / "processed" / "tickets_cleaned.csv"

tickets = pd.read_csv(input_path)

print("Original dataset shape:", tickets.shape)

cleaned_tickets = preprocess_tickets(tickets)

save_processed_tickets(cleaned_tickets, output_path)

print("Cleaned dataset shape:", cleaned_tickets.shape)

print("\nCategory counts:")
print(cleaned_tickets["category"].value_counts())

print("\nOriginal ticket:")
print(tickets["ticket_text"].iloc[0])

print("\nCleaned ticket:")
print(cleaned_tickets["ticket_text_clean"].iloc[0])

print("\nSaved to:", output_path)
