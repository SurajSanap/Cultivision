import csv
from collections import defaultdict
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from statistics import quantiles

DATASET = Path(__file__).resolve().parents[1] / "Data/crop_recommendation.csv"
FEATURES = (
    ("N", "Nitrogen", ""),
    ("P", "Phosphorus", ""),
    ("K", "Potassium", ""),
    ("temperature", "Temperature", "°C"),
    ("humidity", "Relative humidity", "%"),
    ("ph", "Soil pH", ""),
    ("rainfall", "Rainfall", "mm"),
)
CROP_NAMES = {
    "blackgram": "Black gram",
    "kidneybeans": "Kidney beans",
    "mothbeans": "Moth beans",
    "mungbean": "Mung bean",
    "pigeonpeas": "Pigeon peas",
}


@dataclass(frozen=True)
class Comparison:
    label: str
    unit: str
    field_value: float
    lower: float
    upper: float

    @property
    def match(self):
        if self.field_value < self.lower:
            return "Below range"
        if self.field_value > self.upper:
            return "Above range"
        return "Within range"


@dataclass(frozen=True)
class Candidate:
    key: str
    name: str
    score: float
    row_count: int
    comparisons: tuple[Comparison, ...]


@cache
def dataset_evidence():
    groups = defaultdict(list)
    with DATASET.open(encoding="utf-8", newline="") as data_file:
        for row in csv.DictReader(data_file):
            groups[row["label"]].append(tuple(float(row[key]) for key, _, _ in FEATURES))

    profiles = {}
    for crop, rows in groups.items():
        ranges = []
        for column in zip(*rows, strict=True):
            lower, _, upper = quantiles(column, n=4, method="inclusive")
            ranges.append((lower, upper))
        profiles[crop] = (len(rows), ranges)

    all_rows = (row for rows in groups.values() for row in rows)
    observed_ranges = [(min(column), max(column)) for column in zip(*all_rows, strict=True)]
    return profiles, observed_ranges


def assess_crops(model, field_values):
    values = [field_values[key] for key, _, _ in FEATURES]
    scores = model.predict_proba([values])[0]
    ranked = sorted(zip(model.classes_, scores, strict=True), key=lambda item: -item[1])
    profiles, observed_ranges = dataset_evidence()

    candidates = []
    for crop, score in ranked[:3]:
        row_count, ranges = profiles[crop]
        comparisons = tuple(
            Comparison(label, unit, value, lower, upper)
            for (_, label, unit), value, (lower, upper) in zip(FEATURES, values, ranges, strict=True)
        )
        candidates.append(Candidate(crop, CROP_NAMES.get(crop, crop.title()), score, row_count, comparisons))

    outside_dataset = [
        Comparison(label, unit, value, lower, upper)
        for (_, label, unit), value, (lower, upper) in zip(FEATURES, values, observed_ranges, strict=True)
        if not lower <= value <= upper
    ]
    return candidates, outside_dataset
