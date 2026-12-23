
"""Train and tune refund-risk classification models."""

from pathlib import Path

import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_preprocessor(numeric_features, categorical_features):
    """Build preprocessing pipelines for numeric and categorical data."""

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


def evaluate_predictions(y_true, probabilities, threshold=0.5):
    """Calculate classification metrics at a chosen threshold."""

    predictions = (probabilities >= threshold).astype(int)

    return {
        "threshold": threshold,
        "accuracy": accuracy_score(y_true, predictions),
        "precision": precision_score(
            y_true, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_true, predictions, zero_division=0
        ),
        "f1": f1_score(
            y_true, predictions, zero_division=0
        ),
        "roc_auc": roc_auc_score(y_true, probabilities),
    }


def train_models(data: pd.DataFrame):
    """Tune and evaluate the refund-risk prediction model."""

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

    numeric_features = X.select_dtypes(
        include="number"
    ).columns.tolist()

    categorical_features = X.select_dtypes(
        include=["object", "category"]
    ).columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    preprocessor = build_preprocessor(
        numeric_features,
        categorical_features,
    )

    logistic_pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(
            alpha=1.0,
            max_iter=1500,
            class_weight="balanced",
            random_state=42,
        )),
    ])

    # alpha = 1 / C
    parameter_grid = {
        "classifier__alpha": [10.0, 1.0, 0.2],
    }

    cv = StratifiedKFold(
        n_splits=3,
        shuffle=True,
        random_state=42,
    )

    search = GridSearchCV(
        logistic_pipeline,
        parameter_grid,
        scoring="roc_auc",
        cv=cv,
        n_jobs=-1,
    )

    print("Tuning logistic regression...")
    search.fit(X_train, y_train)

    best_model = search.best_estimator_

    probabilities = best_model.predict_proba(X_test)[:, 1]

    results = {}

    results["tuned_logistic_regression"] = evaluate_predictions(
        y_test,
        probabilities,
        threshold=0.5,
    )

    thresholds = {}

    for threshold in [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
        thresholds[threshold] = evaluate_predictions(
            y_test,
            probabilities,
            threshold,
        )

    trained_models = {
        "tuned_logistic_regression": best_model
    }

    print("Best parameters:", search.best_params_)
    print(
        "Best cross-validation ROC-AUC:",
        search.best_score_,
    )

    return results, trained_models, thresholds, search.best_params_


def save_models(trained_models, output_dir):
    """Save trained models to disk."""

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    for name, model in trained_models.items():
        joblib.dump(model, output / f"{name}.joblib")


def evaluate_group_fairness(data, model, threshold=0.5):
    """Compare refund prediction performance across customer groups."""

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

    _, X_test, _, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= threshold).astype(int)

    group_columns = [
        column
        for column in [
            "city",
            "city_tier",
            "membership_level",
            "customer_age_group",
        ]
        if column in X_test.columns
    ]

    results = []

    for column in group_columns:
        groups = X_test[column].reset_index(drop=True)
        actual_values = y_test.reset_index(drop=True)

        for group in groups.dropna().unique():
            mask = (groups == group).to_numpy()

            actual = actual_values[mask]
            predicted = predictions[mask]

            results.append({
                "group_column": column,
                "group": group,
                "customers_or_orders": int(mask.sum()),
                "actual_refund_rate": float(actual.mean()),
                "precision": float(
                    precision_score(
                        actual,
                        predicted,
                        zero_division=0,
                    )
                ),
                "recall": float(
                    recall_score(
                        actual,
                        predicted,
                        zero_division=0,
                    )
                ),
            })

    return pd.DataFrame(results)
