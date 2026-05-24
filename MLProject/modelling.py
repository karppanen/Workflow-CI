from pathlib import Path
import sys

import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split


DATA_PATH = Path("CustomerSegmentation_preprocessing/customer_segmentation_preprocessed.csv")
FEATURE_COLUMNS = [
    "age_scaled",
    "total_salary_idr_scaled",
    "total_spending_idr_scaled",
    "frequency_yearly_scaled",
]
TARGET_COLUMN = "membership_status_label"

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def main() -> None:
    mlflow.sklearn.autolog()

    df = pd.read_csv(DATA_PATH)
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    with mlflow.start_run(run_name="ci_random_forest"):
        model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight="balanced")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        mlflow.log_metric("accuracy", accuracy_score(y_test, y_pred))
        mlflow.log_metric("precision_weighted", precision_score(y_test, y_pred, average="weighted", zero_division=0))
        mlflow.log_metric("recall_weighted", recall_score(y_test, y_pred, average="weighted", zero_division=0))
        mlflow.log_metric("f1_weighted", f1_score(y_test, y_pred, average="weighted", zero_division=0))


if __name__ == "__main__":
    main()
