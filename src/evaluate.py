"""Display the holdout evaluation written by the training run."""
import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, default=Path("outputs/evaluation.json"))
    args = parser.parse_args()
    if not args.metrics.exists():
        raise FileNotFoundError("Run `python -m src.train` first to create evaluation.json")
    result = json.loads(args.metrics.read_text(encoding="utf-8"))
    print(json.dumps({
        "dataset_rows": result["dataset_rows"],
        "split_strategy": result["split_strategy"],
        "baseline_validation_average_precision": result["baseline_validation_average_precision"],
        "model_validation_average_precision": result["model_validation_average_precision"],
        "test_metrics": result["test_metrics"],
    }, indent=2))


if __name__ == "__main__":
    main()
