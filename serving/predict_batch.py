"""Vectorized churn scoring for new customer snapshots."""
import argparse
import json
import time
from pathlib import Path

import joblib
import pandas as pd

from src.data_pipeline import ID_COLUMN, prepare_customer_features


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/raw/dataset.csv")
    parser.add_argument("--output", default="outputs/scored.csv")
    parser.add_argument("--artifact", default="artifacts/model_pipeline.joblib")
    parser.add_argument("--metrics-out", default="outputs/batch_benchmark.json")
    args = parser.parse_args()
    started = time.perf_counter()
    model = joblib.load(args.artifact)
    frame = prepare_customer_features(pd.read_csv(args.input))
    absent = set(model["feature_columns"]) - set(frame.columns)
    if absent:
        raise ValueError(f"Input is missing feature columns: {sorted(absent)}")
    X = frame[model["feature_columns"]]
    probability = model["pipeline"].predict_proba(X)[:, 1]
    identifiers = (frame[ID_COLUMN].astype(str) if ID_COLUMN in frame
                   else pd.Series([f"customer-{i}" for i in range(len(frame))]))
    output = pd.DataFrame({
        "customerID": identifiers,
        "churn_probability": probability,
        "decision": ["RETENTION_OUTREACH" if p >= model["threshold"]
                     else "STANDARD_MONITORING" for p in probability],
    })
    dest = Path(args.output)
    dest.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(dest, index=False)
    elapsed = time.perf_counter() - started
    summary = {"rows": len(output), "elapsed_seconds": elapsed,
               "records_per_second": len(output) / max(elapsed, 1e-9)}
    metrics_path = Path(args.metrics_out)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Scored {len(output):,} customers -> {dest} in {elapsed:.3f}s "
          f"({summary['records_per_second']:,.1f} records/s)")


if __name__ == "__main__":
    main()
