"""Compare two regressors on a local aqueous-solubility example."""

import argparse
import csv
import json
from math import isfinite, sqrt
from pathlib import Path
import random

import numpy as np
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from descriptors import physicochemical_descriptors


def load_solubility(path: Path) -> tuple[np.ndarray, np.ndarray]:
    features, labels = [], []
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source, strict=True)
        if reader.fieldnames != ["smiles", "log_solubility"]:
            raise ValueError("Expected the CSV columns smiles,log_solubility")
        for row in reader:
            try:
                if None in row or None in row.values():
                    raise ValueError("expected two columns")
                value = float(row["log_solubility"])
                if not isfinite(value):
                    raise ValueError("log_solubility must be finite")
                vector = physicochemical_descriptors(row["smiles"])
            except ValueError as exc:
                raise ValueError(f"Line {reader.line_num}: {exc}") from None
            features.append(vector)
            labels.append(value)
    if len(labels) < 8:
        raise ValueError("Provide at least eight rows for the train/test example")
    return np.stack(features), np.array(labels)


def regression_metrics(targets: np.ndarray, predictions: np.ndarray) -> dict[str, float]:
    return {
        "mae": float(mean_absolute_error(targets, predictions)),
        "rmse": sqrt(mean_squared_error(targets, predictions)),
        "r2": float(r2_score(targets, predictions)),
    }


def run_benchmark(features: np.ndarray, values: np.ndarray, seed: int = 42) -> dict:
    indices = list(range(len(values)))
    random.Random(seed).shuffle(indices)
    split = int(len(indices) * 0.75)
    train, test = indices[:split], indices[split:]
    models = {
        "training_mean": DummyRegressor(strategy="mean"),
        "random_forest": RandomForestRegressor(n_estimators=100, random_state=seed),
    }
    scores = {}
    for name, model in models.items():
        model.fit(features[train], values[train])
        scores[name] = regression_metrics(values[test], model.predict(features[test]))
    return {"train_rows": len(train), "test_rows": len(test), "scores": scores}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, nargs="?", default=Path(__file__).with_name("examples") / "solubility.csv")
    args = parser.parse_args()
    try:
        features, labels = load_solubility(args.input)
        report = run_benchmark(features, labels)
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(1, f"{exc}\n")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
