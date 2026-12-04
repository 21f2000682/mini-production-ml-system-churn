"""Data loading, feature engineering, and leak-safe cross-sectional splits."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

TARGET = "Churn"
ID_COLUMN = "customerID"
SERVICE_COLUMNS = [
    "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
    "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
    "StreamingMovies",
]


def load_customers(path: str | Path) -> pd.DataFrame:
    """Read and validate the IBM Telco snapshot; do not fit any transforms here."""
    frame = pd.read_csv(path)
    required = {TARGET, ID_COLUMN, "tenure", "MonthlyCharges", "TotalCharges"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
    labels = set(frame[TARGET].dropna().unique())
    if not labels.issubset({"Yes", "No"}):
        raise ValueError(f"{TARGET} must contain only Yes/No labels; found {labels}")

    frame = frame.dropna(subset=[TARGET]).copy()
    frame = prepare_customer_features(frame)
    frame["Churn"] = frame["Churn"].map({"No": 0, "Yes": 1}).astype("int8")
    return frame


def prepare_customer_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalize known fields and derive features without learning dataset statistics."""
    frame = frame.copy()
    if "TotalCharges" in frame:
        frame["TotalCharges"] = pd.to_numeric(frame["TotalCharges"], errors="coerce")
    active_service_columns = [c for c in SERVICE_COLUMNS if c in frame.columns]
    if active_service_columns and "service_count" not in frame:
        frame["service_count"] = frame[active_service_columns].eq("Yes").sum(axis=1)
    if {"tenure", "TotalCharges"}.issubset(frame.columns) and "charges_per_tenure" not in frame:
        tenure_denominator = frame["tenure"].replace(0, np.nan)
        frame["charges_per_tenure"] = frame["TotalCharges"] / tenure_denominator
    return frame


def split_customers(frame: pd.DataFrame, seed: int = 42):
    """Stratify 70/15/15 because this single-snapshot dataset has no event date."""
    train, remainder = train_test_split(
        frame, test_size=0.30, random_state=seed, stratify=frame[TARGET]
    )
    valid, test = train_test_split(
        remainder, test_size=0.50, random_state=seed,
        stratify=remainder[TARGET],
    )
    return (train.copy(), valid.copy(), test.copy(),
            "stratified 70/15/15; dataset has no observation timestamp")


def make_xy(frame: pd.DataFrame):
    y = frame[TARGET].astype(int)
    X = frame.drop(columns=[TARGET, ID_COLUMN], errors="ignore")
    return X, y
