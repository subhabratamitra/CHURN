from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)

def build_preprocessor(X: pd.DataFrame):
    numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = [c for c in X.columns if c not in numeric_features]

    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])
    transformer = ColumnTransformer([
        ("numeric", numeric_pipe, numeric_features),
        ("categorical", categorical_pipe, categorical_features)
    ])
    return transformer

def evaluate_model(model, X_test, y_test, threshold=0.5):
    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1": float(f1_score(y_test, predictions, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
        "classification_report": classification_report(
            y_test, predictions, output_dict=True, zero_division=0
        )
    }

def train_and_save(X, y, artifact_dir="artifacts", report_dir="reports"):
    artifact_path = Path(artifact_dir)
    report_path = Path(report_dir)
    artifact_path.mkdir(parents=True, exist_ok=True)
    report_path.mkdir(parents=True, exist_ok=True)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    candidates = {
        "Logistic Regression": LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=400, min_samples_leaf=2,
            class_weight="balanced", random_state=42, n_jobs=-1
        )
    }

    # Optional XGBoost model; the project still runs if XGBoost is unavailable.
    try:
        from xgboost import XGBClassifier
        scale_pos_weight = (y_train == 0).sum() / max((y_train == 1).sum(), 1)
        candidates["XGBoost"] = XGBClassifier(
            n_estimators=350,
            max_depth=4,
            learning_rate=0.04,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=2.0,
            eval_metric="logloss",
            scale_pos_weight=scale_pos_weight,
            random_state=42,
            n_jobs=-1
        )
    except Exception as exc:
        print(f"XGBoost unavailable; skipping it. Reason: {exc}")

    results = {}
    fitted = {}
    for name, estimator in candidates.items():
        pipeline = Pipeline([
            ("preprocessor", build_preprocessor(X_train)),
            ("model", estimator)
        ])
        pipeline.fit(X_train, y_train)
        metrics = evaluate_model(pipeline, X_test, y_test)
        results[name] = metrics
        fitted[name] = pipeline
        print(f"{name}: ROC-AUC={metrics['roc_auc']:.4f}, "
              f"F1={metrics['f1']:.4f}, Recall={metrics['recall']:.4f}")

    best_name = max(results, key=lambda name: results[name]["roc_auc"])
    best_model = fitted[best_name]
    best_metrics = results[best_name]

    bundle = {
        "model": best_model,
        "feature_columns": X.columns.tolist(),
        "model_name": best_name,
        "threshold": 0.50
    }
    joblib.dump(bundle, artifact_path / "customer_churn_pipeline.joblib")

    comparison = pd.DataFrame([
        {"model": name, **{
            k: v for k, v in metrics.items()
            if k not in ("confusion_matrix", "classification_report")
        }}
        for name, metrics in results.items()
    ]).sort_values("roc_auc", ascending=False)
    comparison.to_csv(report_path / "model_comparison.csv", index=False)

    summary = {
        "selected_model": best_name,
        "threshold": 0.50,
        "metrics": best_metrics,
        "feature_columns": X.columns.tolist(),
        "note": "Holdout metrics; not a guarantee of future business performance."
    }
    with open(report_path / "training_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    return best_name, best_metrics, comparison
