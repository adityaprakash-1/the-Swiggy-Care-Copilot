
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sentence_transformers import SentenceTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


class TicketMLP(nn.Module):
    """PyTorch MLP classifier for MiniLM sentence embeddings."""

    def __init__(self, input_dim, num_classes):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        return self.network(x)


def train_minilm_classifier(tickets, epochs=40, batch_size=32):
    """Generate MiniLM embeddings and train a PyTorch MLP."""

    required = {"ticket_text_clean", "category"}
    missing = required - set(tickets.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    data = tickets.dropna(subset=["category"]).copy()
    data["ticket_text_clean"] = (
        data["ticket_text_clean"].fillna("").astype(str)
    )
    data = data[data["ticket_text_clean"].str.strip() != ""]

    texts = data["ticket_text_clean"].tolist()
    labels = data["category"].astype(str).tolist()

    encoder = LabelEncoder()
    y = encoder.fit_transform(labels)

    train_idx, test_idx = train_test_split(
        np.arange(len(texts)),
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    print("Loading pretrained MiniLM model:", MODEL_NAME)
    sentence_model = SentenceTransformer(MODEL_NAME)

    print("Generating sentence embeddings...")
    embeddings = sentence_model.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    X_train = torch.tensor(
        embeddings[train_idx], dtype=torch.float32
    )
    X_test = torch.tensor(
        embeddings[test_idx], dtype=torch.float32
    )
    y_train = torch.tensor(y[train_idx], dtype=torch.long)
    y_test = torch.tensor(y[test_idx], dtype=torch.long)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Training device:", device)

    model = TicketMLP(
        input_dim=embeddings.shape[1],
        num_classes=len(encoder.classes_),
    ).to(device)

    X_train = X_train.to(device)
    X_test = X_test.to(device)
    y_train = y_train.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()

    model.train()

    for epoch in range(epochs):
        permutation = torch.randperm(len(X_train), device=device)
        total_loss = 0.0

        for start in range(0, len(X_train), batch_size):
            indices = permutation[start:start + batch_size]
            batch_x = X_train[indices]
            batch_y = y_train[indices]

            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        if (epoch + 1) % 10 == 0:
            print(
                f"Epoch {epoch + 1}/{epochs}, "
                f"loss={total_loss:.4f}"
            )

    model.eval()
    with torch.no_grad():
        logits = model(X_test)
        predictions = torch.argmax(logits, dim=1).cpu().numpy()

    actual = y_test.cpu().numpy()

    accuracy = accuracy_score(actual, predictions)
    report = classification_report(
        actual,
        predictions,
        labels=np.arange(len(encoder.classes_)),
        target_names=encoder.classes_,
        zero_division=0,
    )
    matrix = confusion_matrix(
        actual,
        predictions,
        labels=np.arange(len(encoder.classes_)),
    )

    errors = pd.DataFrame({
        "ticket_text": [texts[i] for i in test_idx],
        "actual_category": encoder.inverse_transform(actual),
        "predicted_category": encoder.inverse_transform(predictions),
    })
    errors = errors[
        errors["actual_category"] != errors["predicted_category"]
    ].reset_index(drop=True)

    model_bundle = {
        "model_name": MODEL_NAME,
        "state_dict": model.cpu().state_dict(),
        "input_dim": int(embeddings.shape[1]),
        "num_classes": int(len(encoder.classes_)),
        "classes": encoder.classes_.tolist(),
    }

    return {
        "model": model_bundle,
        "accuracy": accuracy,
        "report": report,
        "confusion_matrix": matrix,
        "errors": errors,
        "classes": encoder.classes_.tolist(),
        "embedding_dimension": int(embeddings.shape[1]),
        "train_size": len(train_idx),
        "test_size": len(test_idx),
    }
