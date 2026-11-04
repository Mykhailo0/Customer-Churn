import argparse
import json
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from data_preparation import load_data, prepare_features

DATA_PATH = "data/processed/churn_v1.csv"
DATA_VERSION = "v1"
EXPERIMENT_NAME = "customer-churn-baseline"

# Рівно 9 ознак, які приймає API (/predict)
CAT_COLS = ["gender", "Partner", "Dependents", "PhoneService", "Contract"]
NUM_COLS = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
FEATURES = CAT_COLS + NUM_COLS

# Типи, які skops вважає недовіреними, але які ми створили самі
SKOPS_TRUSTED_TYPES = ["sklearn.tree._tree.Tree"]


def build_model(model_type: str) -> Pipeline:
    preprocessor = ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
            ("num", StandardScaler(), NUM_COLS),
        ]
    )

    if model_type == "random_forest":
        clf = RandomForestClassifier(n_estimators=100, random_state=42)
    else:
        clf = LogisticRegression(max_iter=1000)

    return Pipeline([("preprocessor", preprocessor), ("clf", clf)])


def main(model_type: str = "logistic_regression", test_size: float = 0.2):
    mlflow.set_experiment(EXPERIMENT_NAME)

    df = load_data(DATA_PATH)
    X, y = prepare_features(df)

    # Лишаємо тільки 9 ознак і приводимо TotalCharges до числа
    X = X[FEATURES].copy()
    X["TotalCharges"] = pd.to_numeric(X["TotalCharges"], errors="coerce")
    mask = X["TotalCharges"].notna()
    X, y = X[mask], y[mask]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )

    model = build_model(model_type)

    with mlflow.start_run(run_name=f"{model_type}_{DATA_VERSION}"):
        mlflow.log_param("model_type", model_type)
        mlflow.log_param("data_version", DATA_VERSION)
        mlflow.log_param("test_size", test_size)
        mlflow.log_param("random_state", 42)
        mlflow.log_param("features", ",".join(FEATURES))

        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        probabilities = model.predict_proba(X_test)[:, 1]

        metrics = {
            "accuracy": accuracy_score(y_test, predictions),
            "precision": precision_score(y_test, predictions, zero_division=0),
            "recall": recall_score(y_test, predictions, zero_division=0),
            "f1": f1_score(y_test, predictions, zero_division=0),
            "roc_auc": roc_auc_score(y_test, probabilities),
        }

        for name, value in metrics.items():
            mlflow.log_metric(name, value)

        Path("models").mkdir(exist_ok=True)
        Path("reports").mkdir(exist_ok=True)
        joblib.dump(model, "models/latest_model.joblib")

        report_path = "reports/latest_metrics.json"
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(
                {"data_version": DATA_VERSION, "model_type": model_type, **metrics},
                f,
                indent=2,
            )

        mlflow.log_artifact(report_path)

        # float64 для цілих колонок прибирає попередження MLflow про схему
        input_example = X_train.head(3).astype(
            {"SeniorCitizen": "float64", "tenure": "float64"}
        )

        mlflow.sklearn.log_model(
            sk_model=model,
            name="model",
            registered_model_name="CustomerChurnClassifier",
            input_example=input_example,
            skops_trusted_types=SKOPS_TRUSTED_TYPES,
        )

        print({k: round(v, 4) for k, v in metrics.items()})


def parse_args():
    parser = argparse.ArgumentParser(description="Train churn model")
    parser.add_argument(
        "--model-type",
        choices=["logistic_regression", "random_forest"],
        default="logistic_regression",
    )
    parser.add_argument("--test-size", type=float, default=0.2)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(model_type=args.model_type, test_size=args.test_size)