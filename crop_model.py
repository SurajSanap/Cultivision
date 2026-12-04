"""Train the crop classifier and record its benchmark on the historical holdout."""

import argparse
import csv
import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
import sklearn
from sklearn.metrics import accuracy_score, f1_score, top_k_accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.naive_bayes import GaussianNB

from utils.crop_evidence import DATASET, FEATURES

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "Crop_Recommendation.pkl"
BENCHMARK_PATH = ROOT / "Data" / "crop_model_benchmark.json"


def measure(model, x_test, y_test):
    scores = model.predict_proba(x_test)
    scores /= scores.sum(axis=1, keepdims=True)
    predictions = model.classes_[scores.argmax(axis=1)]
    true_scores = scores[np.arange(len(y_test)), np.searchsorted(model.classes_, y_test)]
    clipped_scores = np.clip(true_scores, np.finfo(scores.dtype).eps, 1)
    return {
        "correct": int((predictions == y_test).sum()),
        "accuracy": accuracy_score(y_test, predictions),
        "macro_f1": f1_score(y_test, predictions, average="macro"),
        "top_three_accuracy": top_k_accuracy_score(y_test, scores, k=3, labels=model.classes_),
        "log_loss": float(-np.log(clipped_scores).mean()),
    }


def train(baseline=None):
    with DATASET.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    inputs = np.array([[float(row[key]) for key, _, _ in FEATURES] for row in rows])
    labels = np.array([row["label"] for row in rows])
    x_train, x_test, y_train, y_test = train_test_split(inputs, labels, random_state=42, test_size=.15)
    model = GaussianNB()
    validation = cross_validate(
        model, x_train, y_train,
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=17),
        scoring=("accuracy", "f1_macro"),
    )
    model.fit(x_train, y_train)
    benchmark = {
        "model": "Gaussian Naive Bayes",
        "scikit_learn": sklearn.__version__,
        "dataset": DATASET.name,
        "dataset_sha256": hashlib.sha256(DATASET.read_text(encoding="utf-8").encode("utf-8")).hexdigest(),
        "training_rows": len(x_train),
        "holdout_rows": len(x_test),
        "holdout_seed": 42,
        "classes": len(model.classes_),
        "training_cv": {
            "folds": 5,
            "accuracy": float(validation["test_accuracy"].mean()),
            "macro_f1": float(validation["test_f1_macro"].mean()),
        },
        "holdout": measure(model, x_test, y_test),
    }
    if baseline:
        with baseline.open("rb") as file:
            previous = pickle.load(file)
        legacy_inputs = previous.named_estimators_["knn1"]._fit_X
        if legacy_inputs.shape != x_train.shape or not np.allclose(legacy_inputs, x_train, rtol=1e-12, atol=1e-12):
            raise ValueError("The legacy model training rows do not match the historical split.")
        benchmark["legacy_holdout"] = measure(previous, x_test, y_test)

    with MODEL_PATH.open("wb") as file:
        pickle.dump(model, file)
    BENCHMARK_PATH.write_text(json.dumps(benchmark, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(benchmark, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, help="Optional trusted legacy model artifact to compare")
    train(parser.parse_args().baseline)
