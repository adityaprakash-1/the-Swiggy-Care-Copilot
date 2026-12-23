
import re
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)


def clean_text(text):
    """Normalize a customer-support ticket."""
    if pd.isna(text):
        return ""

    text = str(text).lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"\b[\w.-]+@[\w.-]+\.\w+\b", " ", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    return text


def preprocess_tickets(tickets):
    """Clean ticket text and prepare the dataset."""
    required_columns = {"ticket_id", "ticket_text", "category"}
    missing_columns = required_columns - set(tickets.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    result = tickets.copy()
    result["ticket_text_clean"] = result["ticket_text"].apply(clean_text)

    result = result.dropna(subset=["category"])
    result = result[result["ticket_text_clean"].str.len() > 0]

    return result.reset_index(drop=True)


def save_processed_tickets(tickets, output_path):
    """Save preprocessed tickets."""
    tickets.to_csv(output_path, index=False)


def build_tfidf_model():
    """Build a TF-IDF and Logistic Regression classification pipeline."""
    model = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                ngram_range=(1, 2),
                max_features=10000,
                sublinear_tf=True,
                min_df=1,
            ),
        ),
        (
            "classifier",
            LogisticRegression(
                max_iter=2000,
                class_weight="balanced",
                random_state=42,
            ),
        ),
    ])

    return model


def train_tfidf_classifier(tickets):
    """Train and evaluate the ticket classification model."""
    X = tickets["ticket_text_clean"]
    y = tickets["category"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    model = build_tfidf_model()
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    report = classification_report(
        y_test,
        predictions,
        zero_division=0,
    )

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=model.classes_,
    )

    return {
        "model": model,
        "accuracy": accuracy,
        "report": report,
        "confusion_matrix": matrix,
        "y_test": y_test,
        "predictions": predictions,
    }


from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import Normalizer
from sklearn.pipeline import make_pipeline


def build_embedding_model():
    """
    Build an SVD-based dense text embedding classifier.
    TF-IDF features are reduced to dense vectors using SVD.
    """
    embedding_pipeline = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                ngram_range=(1, 2),
                max_features=10000,
                sublinear_tf=True,
                min_df=1,
            ),
        ),
        (
            "svd",
            TruncatedSVD(
                n_components=100,
                random_state=42,
            ),
        ),
        ("normalizer", Normalizer()),
        (
            "classifier",
            LogisticRegression(
                max_iter=2000,
                class_weight="balanced",
                random_state=42,
            ),
        ),
    ])

    return embedding_pipeline


def train_embedding_classifier(tickets):
    """Train and evaluate the SVD-based text embedding classifier."""
    X = tickets["ticket_text_clean"]
    y = tickets["category"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    model = build_embedding_model()
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    report = classification_report(
        y_test,
        predictions,
        zero_division=0,
    )

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=model.classes_,
    )

    errors = pd.DataFrame({
        "ticket_text": X_test.reset_index(drop=True),
        "actual_category": y_test.reset_index(drop=True),
        "predicted_category": predictions,
    })

    errors = errors[
        errors["actual_category"] != errors["predicted_category"]
    ]

    return {
        "model": model,
        "accuracy": accuracy,
        "report": report,
        "confusion_matrix": matrix,
        "errors": errors,
    }

