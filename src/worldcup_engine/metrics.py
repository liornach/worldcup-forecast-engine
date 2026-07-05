from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass


OUTCOMES = ("home_win", "draw", "away_win")


@dataclass(frozen=True)
class PredictionRecord:
    probabilities: dict[str, float]
    actual: str


def predicted_outcome(probabilities: dict[str, float]) -> str:
    return max(OUTCOMES, key=lambda outcome: probabilities[outcome])


def accuracy(records: list[PredictionRecord]) -> float:
    if not records:
        return 0.0
    correct = sum(
        1 for record in records if predicted_outcome(record.probabilities) == record.actual
    )
    return correct / len(records)


def log_loss(records: list[PredictionRecord], epsilon: float = 1e-15) -> float:
    if not records:
        return 0.0
    total = 0.0
    for record in records:
        probability = min(max(record.probabilities[record.actual], epsilon), 1.0)
        total += -math.log(probability)
    return total / len(records)


def brier_score(records: list[PredictionRecord]) -> float:
    if not records:
        return 0.0
    total = 0.0
    for record in records:
        for outcome in OUTCOMES:
            expected = 1.0 if outcome == record.actual else 0.0
            total += (record.probabilities[outcome] - expected) ** 2
    return total / len(records)


def calibration_buckets(
    records: list[PredictionRecord],
    bucket_size: float = 0.1,
) -> dict[str, dict[str, float]]:
    buckets: dict[str, list[bool]] = defaultdict(list)
    for record in records:
        outcome = predicted_outcome(record.probabilities)
        confidence = record.probabilities[outcome]
        bucket_index = int((confidence + 1e-12) / bucket_size)
        lower = min(bucket_index * bucket_size, 1.0 - bucket_size)
        upper = lower + bucket_size
        label = f"{lower:.1f}-{upper:.1f}"
        buckets[label].append(outcome == record.actual)

    output: dict[str, dict[str, float]] = {}
    for i in range(int(1 / bucket_size)):
        lower = i * bucket_size
        upper = lower + bucket_size
        label = f"{lower:.1f}-{upper:.1f}"
        values = buckets.get(label, [])
        output[label] = {
            "count": float(len(values)),
            "accuracy": sum(values) / len(values) if values else 0.0,
        }
    return output
