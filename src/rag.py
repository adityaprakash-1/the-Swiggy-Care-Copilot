
"""Policy document chunking and retrieval for the Care Copilot."""

from pathlib import Path
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


PROJECT_ROOT = Path(__file__).resolve().parent.parent
POLICY_PATH = PROJECT_ROOT / "data" / "raw" / "policies.md"


def load_policy_document(path=POLICY_PATH):
    """Load the original policy handbook."""
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Policy document not found: {path}")

    return path.read_text(encoding="utf-8")


def chunk_policy_text(policy_text):
    """Split the handbook into individual policy sections."""
    sections = re.split(
        r"(?=^## P\d+\s*-)",
        policy_text,
        flags=re.MULTILINE
    )

    chunks = []

    for section in sections:
        section = section.strip()

        if not section.startswith("## P"):
            continue

        match = re.match(r"## (P\d+)\s*-\s*(.+)", section)

        if not match:
            continue

        chunks.append({
            "policy_id": match.group(1),
            "title": match.group(2).strip(),
            "text": section
        })

    return chunks


def build_policy_index(chunks):
    """Create a TF-IDF search index from policy chunks."""
    if not chunks:
        raise ValueError("No policy chunks were provided.")

    documents = [
        f"{chunk['title']} {chunk['text']}"
        for chunk in chunks
    ]

    vectorizer = TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        stop_words="english"
    )

    policy_matrix = vectorizer.fit_transform(documents)

    return {
        "chunks": chunks,
        "vectorizer": vectorizer,
        "matrix": policy_matrix
    }


def retrieve_policies(query, index, top_k=3):
    """Retrieve the most relevant policy chunks for a query."""
    if not query or not query.strip():
        raise ValueError("Search query cannot be empty.")

    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    query_vector = index["vectorizer"].transform([query])

    scores = cosine_similarity(
        query_vector,
        index["matrix"]
    ).flatten()

    ranked_indices = scores.argsort()[::-1][:top_k]

    results = []

    for position in ranked_indices:
        chunk = index["chunks"][position]

        results.append({
            "policy_id": chunk["policy_id"],
            "title": chunk["title"],
            "text": chunk["text"],
            "score": float(scores[position])
        })

    return results


def create_policy_retriever(path=POLICY_PATH):
    """Load policies, create chunks and build the retrieval index."""
    policy_text = load_policy_document(path)
    chunks = chunk_policy_text(policy_text)
    index = build_policy_index(chunks)

    return chunks, index
