"""Treina, avalia e registra um classificador Iris reproduzivel."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import joblib
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
FEATURES = [
    "sepal_length_cm",
    "sepal_width_cm",
    "petal_length_cm",
    "petal_width_cm",
]
TARGET = "species"
SEED = 42


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def train(data_path: Path, model_path: Path, metrics_path: Path) -> dict:
    import csv

    with data_path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if not rows or any(not row.get(TARGET) for row in rows):
        raise ValueError(f"Dataset vazio ou sem a coluna {TARGET}: {data_path}")

    x = [[float(row[name]) for name in FEATURES] for row in rows]
    y = [row[TARGET] for row in rows]
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=SEED, stratify=y
    )

    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=1000, random_state=SEED)),
        ]
    )
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)

    model_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    metrics = {
        "model": "StandardScaler + LogisticRegression",
        "project_version": "1.0.0",
        "sklearn_version": sklearn.__version__,
        "dataset": str(data_path.relative_to(ROOT)) if data_path.is_relative_to(ROOT) else data_path.name,
        "dataset_sha256": sha256(data_path),
        "rows": len(rows),
        "train_rows": len(y_train),
        "test_rows": len(y_test),
        "seed": SEED,
        "accuracy": accuracy_score(y_test, predictions),
        "labels": list(model.classes_),
        "confusion_matrix": confusion_matrix(y_test, predictions, labels=model.classes_).tolist(),
        "classification_report": classification_report(
            y_test, predictions, labels=model.classes_, output_dict=True, zero_division=0
        ),
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "iris.csv")
    parser.add_argument("--model", type=Path, default=ROOT / "models" / "iris_model.joblib")
    parser.add_argument("--metrics", type=Path, default=ROOT / "reports" / "metrics.json")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    metrics = train(args.data, args.model, args.metrics)
    logging.info("Acuracia: %.3f | modelo: %s | metricas: %s", metrics["accuracy"], args.model, args.metrics)


if __name__ == "__main__":
    main()
