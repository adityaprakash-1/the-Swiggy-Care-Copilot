from pathlib import Path
import sys
import re
import math
from collections import Counter

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.text import clean_text

data_path = ROOT / "data" / "processed" / "tickets_cleaned.csv"
report_path = ROOT / "docs" / "bow_tfidf_statistics.md"

df = pd.read_csv(data_path)
documents = df["ticket_text"].fillna("").apply(clean_text).tolist()

# Bag-of-Words: count every term occurrence.
tokenized = [doc.split() for doc in documents]
term_counts = Counter()
document_frequency = Counter()

for tokens in tokenized:
    term_counts.update(tokens)
    document_frequency.update(set(tokens))

total_documents = len(documents)
vocabulary = sorted(term_counts.keys())

# Manual TF-IDF:
# IDF = log((N + 1) / (document frequency + 1)) + 1
idf = {
    term: math.log((total_documents + 1) / (document_frequency[term] + 1)) + 1
    for term in vocabulary
}

# Calculate normalized TF-IDF values for the first document.
first_counts = Counter(tokenized[0])
raw_tfidf = {
    term: first_counts[term] * idf[term]
    for term in vocabulary
}
norm = math.sqrt(sum(value ** 2 for value in raw_tfidf.values()))

sample_rows = []
for term in sorted(first_counts, key=first_counts.get, reverse=True)[:10]:
    sample_rows.append(
        f"| {term} | {first_counts[term]} | "
        f"{document_frequency[term]} | {idf[term]:.4f} | "
        f"{raw_tfidf[term] / norm:.4f} |"
    )

top_terms = term_counts.most_common(15)

report = f"""# Bag-of-Words and Manual TF-IDF Statistics

## Dataset statistics
- Documents: {total_documents}
- Vocabulary size: {len(vocabulary)}
- Total token occurrences: {sum(term_counts.values())}
- Average document length: {sum(map(len, tokenized)) / total_documents:.2f} tokens

## Top 15 Bag-of-Words terms

| Term | Total frequency |
|---|---:|
""" + "\n".join(
    f"| {term} | {count} |" for term, count in top_terms
) + """

## Manual TF-IDF calculation

Term frequency (TF) is the number of occurrences of a term in a document.

The smoothed inverse document frequency is:

IDF = log((N + 1) / (DF + 1)) + 1

TF-IDF = TF * IDF

The resulting document vector is L2-normalized.

### Example: first document

| Term | TF | Document frequency | IDF | Normalized TF-IDF |
|---|---:|---:|---:|---:|
""" + "\n".join(sample_rows) + """

## Implementation notes

- Bag-of-Words counts were calculated using Python token counters.
- Document frequency counts the number of documents containing each term.
- IDF and TF-IDF values were calculated manually using the formulas above.
- These statistics describe the ticket corpus; model evaluation uses a separate stratified train/test split.
"""

report_path.parent.mkdir(parents=True, exist_ok=True)
report_path.write_text(report, encoding="utf-8")

print("Documents:", total_documents)
print("Vocabulary size:", len(vocabulary))
print("Report saved to:", report_path)
