"""Monitor numeric and categorical feature drift against training-only profiles."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_pipeline import ID_COLUMN, TARGET, prepare_customer_features


def psi(reference, current, epsilon=1e-6):
    ref = np.clip(np.asarray(reference, dtype=float), epsilon, None)
    cur = np.clip(np.asarray(current, dtype=float), epsilon, None)
    ref, cur = ref / ref.sum(), cur / cur.sum()
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", required=True)
    parser.add_argument("--current", required=True)
    parser.add_argument("--threshold", type=float, default=0.20)
    parser.add_argument("--output", default="outputs/drift_report.json")
    args = parser.parse_args()
    reference = json.loads(Path(args.reference).read_text(encoding="utf-8"))
    current = prepare_customer_features(pd.read_csv(args.current))
    current = current.drop(columns=[ID_COLUMN, TARGET], errors="ignore")
    metrics = {}
    for name, spec in reference.items():
        if name not in current:
            metrics[name] = {"error": "missing feature"}
            continue
        series = current[name]
        if spec["type"] == "numeric":
            values = pd.to_numeric(series, errors="coerce").dropna().to_numpy(dtype=float)
            edges = np.asarray(spec["edges"], dtype=float)
            counts, _ = np.histogram(np.clip(values, edges[0], edges[-1]), bins=edges)
            rates = counts / max(int(counts.sum()), 1)
        else:
            labels = series.fillna("<MISSING>").astype(str)
            categories = list(spec["proportions"])
            counts = labels.value_counts()
            rates = np.array([counts.get(category, 0) for category in categories] +
                             [int((~labels.isin(categories)).sum())], dtype=float)
            ref = np.array([spec["proportions"][category] for category in categories] + [1e-6])
            metrics[name] = {"psi": psi(ref, rates), "missing_rate": float(series.isna().mean())}
            continue
        metrics[name] = {"psi": psi(spec["proportions"], rates),
                         "missing_rate": float(series.isna().mean())}
    flagged = {name: result["psi"] for name, result in metrics.items()
               if "psi" in result and result["psi"] >= args.threshold}
    result = {"threshold": args.threshold, "flagged_features": flagged,
              "feature_metrics": metrics}
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    if flagged:
        print(f"WARNING: PSI >= {args.threshold:.2f}; investigate feature changes and outcome quality.")


if __name__ == "__main__":
    main()
