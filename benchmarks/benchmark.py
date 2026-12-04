"""Measure end-to-end latency for repeated local API requests."""
import argparse
import json
import platform
import sys
import time
from pathlib import Path

import pandas as pd
import requests

from src.data_pipeline import ID_COLUMN, TARGET, load_customers, make_xy


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--requests", type=int, default=1000)
    parser.add_argument("--url", default="http://127.0.0.1:8000/predict")
    parser.add_argument("--output", default="outputs/api_benchmark.json")
    args = parser.parse_args()
    frame = load_customers(args.input)
    X, _ = make_xy(frame)
    latencies, errors = [], 0
    session = requests.Session()
    for i in range(args.requests):
        row = X.iloc[i % len(X)].where(pd.notna(X.iloc[i % len(X)]), None).to_dict()
        row = {key: (None if pd.isna(value) else
                     value.item() if hasattr(value, "item") else value)
               for key, value in row.items()}
        payload = {"customer_id": f"bench-{i}", "features": row}
        started = time.perf_counter()
        try:
            response = session.post(args.url, json=payload, timeout=5)
            errors += int(response.status_code != 200)
        except requests.RequestException:
            errors += 1
        latencies.append((time.perf_counter() - started) * 1000)
    values = pd.Series(latencies)
    result = {
        "requests": args.requests, "errors": errors,
        "p50_ms": float(values.quantile(.50)),
        "p95_ms": float(values.quantile(.95)),
        "p99_ms": float(values.quantile(.99)),
        "throughput_requests_per_second": float(args.requests / (values.sum() / 1000)),
        "host": platform.platform(), "python": sys.version.split()[0],
        "workers": 1,
        "measurement": "Sequential local HTTP requests; single Uvicorn worker",
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
