
"""Train baseline and refund-risk classification models."""

from pathlib import Path

import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_preprocessor(numeric_features, categorical_features):
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    return ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features),
    ])


def train_models(data: pd.DataFrame):
    target = "refund_requested"

    excluded = [
        "refund_requested",
        "order_id",
        "customer_id",
        "order_date",
        "actual_delivery_min",
        "delivery_delay_min",
        "is_late",
    ]

    X = data.drop(columns=excluded, errors="ignore")
    y = data[target].astype(int)

    numeric_features = X.select_dtypes(include="number").columns.tolist()
    categorical_features = X.select_dtypes(
        include=["object", "category"]
    ).columns.tolist()

    preprocessor = build_preprocessor(
        numeric_features,
        categorical_features
    )

    models = {
        "dummy_baseline": DummyClassifier(strategy="prior"),
        "logistic_regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            min_samples_split=5,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
    }

    results = {}
    trained_models = {}

    from sklearn.model_selection import train_test_split

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    for name, classifier in models.items():
        pipeline = Pipeline([
            ("preprocessor", build_preprocessor(
                numeric_features, categorical_features
            )),
            ("classifier", classifier),
        ])

        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)

        metrics = {
            "accuracy": accuracy_score(y_test, predictions),
            "precision": precision_score(
                y_test, predictions, zero_division=0
            ),
            "recall": recall_score(
                y_test, predictions, zero_division=0
            ),
            "f1": f1_score(
                y_test, predictions, zero_division=0
            ),
        }

        if hasattr(pipeline, "predict_proba"):
            probabilities = pipeline.predict_proba(X_test)[:, 1]
            metrics["roc_auc"] = roc_auc_score(y_test, probabilities)
        else:
            metrics["roc_auc"] = float("nan")

        results[name] = metrics
        trained_models[name] = pipeline

        print(f"\n{name}")
        print(classification_report(
            y_test, predictions, zero_division=0
        ))
        print("Metrics:", metrics)

    return results, trained_models


def save_models(trained_models, output_dir):
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    for name, model in trained_models.items():
        joblib.dump(model, output / f"{name}.joblib")
