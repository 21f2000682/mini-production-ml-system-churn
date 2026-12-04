"""Train, evaluate, and serialize a leak-safe customer churn model."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             f1_score, precision_recall_curve,
                             precision_score, recall_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data_pipeline import ID_COLUMN, TARGET, load_customers, make_xy, split_customers

PRECISION_FLOOR = 0.70


def make_pipeline(X):
    numeric = X.select_dtypes(include="number").columns.tolist()
    categorical = [column for column in X.columns if column not in numeric]
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scale", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    prep = ColumnTransformer([
        ("numeric", numeric_pipe, numeric),
        ("categorical", categorical_pipe, categorical),
    ])
    return Pipeline([
        ("preprocess", prep),
        ("model", LogisticRegression(class_weight="balanced", max_iter=2000,
                                      solver="liblinear", random_state=42)),
    ])


def choose_threshold(y_true, probabilities, precision_floor=PRECISION_FLOOR):
    """Maximize recall among validation thresholds meeting a precision floor."""
    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    eligible = np.flatnonzero(precision[:-1] >= precision_floor)
    if len(eligible):
        best = eligible[np.argmax(recall[eligible])]
        return float(thresholds[best]), "max validation recall at precision floor"

    candidates = np.unique(np.r_[0.0, probabilities, 1.0])
    scores = []
    for threshold in candidates:
        pred = probabilities >= threshold
        scores.append(f1_score(y_true, pred, average="macro", zero_division=0))
    return float(candidates[int(np.argmax(scores))]), "fallback: max validation macro-F1"


def metrics_at(y_true, probabilities, threshold):
    pred = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "average_precision": float(average_precision_score(y_true, probabilities)),
        "threshold": float(threshold),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1_macro": float(f1_score(y_true, pred, average="macro", zero_division=0)),
        "confusion_matrix_tn_fp_fn_tp": [int(tn), int(fp), int(fn), int(tp)],
    }


def make_reference_profile(X_train):
    profile = {}
    for name in X_train.columns:
        series = X_train[name]
        if not pd.api.types.is_numeric_dtype(series):
            counts = series.fillna("<MISSING>").astype(str).value_counts(normalize=True)
            profile[name] = {"type": "categorical", "proportions": counts.to_dict()}
        else:
            values = series.dropna().to_numpy(dtype=float)
            edges = np.unique(np.quantile(values, np.linspace(0, 1, 11))).tolist()
            if len(edges) < 2:
                edges = [float(values.min()) - 1e-9, float(values.max()) + 1e-9]
            counts, _ = np.histogram(values, bins=edges)
            profile[name] = {"type": "numeric", "edges": edges,
                             "proportions": (counts / max(counts.sum(), 1)).tolist()}
    return profile


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/raw/dataset.csv")
    parser.add_argument("--artifact", default="artifacts/model_pipeline.joblib")
    parser.add_argument("--metrics-out", default="outputs/evaluation.json")
    parser.add_argument("--precision-floor", type=float, default=PRECISION_FLOOR)
    args = parser.parse_args()

    data = load_customers(args.input)
    train, valid, test, split_note = split_customers(data)
    X_train, y_train = make_xy(train)
    X_valid, y_valid = make_xy(valid)
    X_test, y_test = make_xy(test)

    baseline = DummyClassifier(strategy="prior").fit(X_train, y_train)
    baseline_ap = average_precision_score(y_valid, baseline.predict_proba(X_valid)[:, 1])
    pipeline = make_pipeline(X_train)
    pipeline.fit(X_train, y_train)
    valid_probability = pipeline.predict_proba(X_valid)[:, 1]
    threshold, threshold_rule = choose_threshold(
        y_valid.to_numpy(), valid_probability, args.precision_floor
    )
    test_probability = pipeline.predict_proba(X_test)[:, 1]
    result = {
        "dataset_rows": len(data), "dataset_columns": len(data.columns),
        "split_strategy": split_note,
        "split_sizes_train_valid_test": [len(train), len(valid), len(test)],
        "churn_rate_train_valid_test": [float(train[TARGET].mean()),
                                        float(valid[TARGET].mean()),
                                        float(test[TARGET].mean())],
        "baseline_validation_average_precision": float(baseline_ap),
        "model_validation_average_precision": float(average_precision_score(y_valid, valid_probability)),
        "precision_floor": args.precision_floor,
        "threshold_rule": threshold_rule,
        "validation_metrics": metrics_at(y_valid.to_numpy(), valid_probability, threshold),
        "test_metrics": metrics_at(y_test.to_numpy(), test_probability, threshold),
    }
    metrics_path = Path(args.metrics_out)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    feature_columns = X_train.columns.tolist()
    feature_types = {
        c: ("numeric" if pd.api.types.is_numeric_dtype(X_train[c]) else "categorical")
    for c in feature_columns
}
    artifact_path = Path(args.artifact)
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": pipeline, "feature_columns": feature_columns,
                 "feature_types": feature_types, "threshold": threshold,
                 "target": TARGET, "id_column": ID_COLUMN}, artifact_path)
    profile_path = artifact_path.parent / "reference_profile.json"
    profile_path.write_text(json.dumps(make_reference_profile(X_train), indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"Saved model: {artifact_path}\nSaved train-only profile: {profile_path}")


if __name__ == "__main__":
    main()
