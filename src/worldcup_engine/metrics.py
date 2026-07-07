from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass

import numpy as np


OUTCOMES = ("home_win", "draw", "away_win")


@dataclass(frozen=True)
class PredictionRecord:
    probabilities: dict[str, float]
    actual: str


@dataclass(frozen=True)
class ScorelineRecord:
    matrix: np.ndarray
    expected_home_goals: float
    expected_away_goals: float
    actual_home_goals: int
    actual_away_goals: int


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


def exact_score_accuracy(records: list[ScorelineRecord]) -> float:
    if not records:
        return 0.0
    correct = 0
    for record in records:
        home_goals, away_goals = np.unravel_index(
            np.argmax(record.matrix), record.matrix.shape
        )
        if home_goals == record.actual_home_goals and away_goals == record.actual_away_goals:
            correct += 1
    return correct / len(records)


def top_scoreline_hit_rate(records: list[ScorelineRecord], top_n: int = 3) -> float:
    if not records:
        return 0.0
    hits = 0
    for record in records:
        flat_indices = np.argsort(record.matrix, axis=None)[::-1][:top_n]
        top_scores = {
            np.unravel_index(index, record.matrix.shape)
            for index in flat_indices
        }
        if (record.actual_home_goals, record.actual_away_goals) in top_scores:
            hits += 1
    return hits / len(records)


def home_goals_mae(records: list[ScorelineRecord]) -> float:
    if not records:
        return 0.0
    return sum(
        abs(record.expected_home_goals - record.actual_home_goals)
        for record in records
    ) / len(records)


def away_goals_mae(records: list[ScorelineRecord]) -> float:
    if not records:
        return 0.0
    return sum(
        abs(record.expected_away_goals - record.actual_away_goals)
        for record in records
    ) / len(records)


def total_goals_mae(records: list[ScorelineRecord]) -> float:
    if not records:
        return 0.0
    return sum(
        abs(
            (record.expected_home_goals + record.expected_away_goals)
            - (record.actual_home_goals + record.actual_away_goals)
        )
        for record in records
    ) / len(records)


def scoreline_log_loss(records: list[ScorelineRecord], epsilon: float = 1e-15) -> float:
    if not records:
        return 0.0
    total = 0.0
    for record in records:
        if (
            record.actual_home_goals >= record.matrix.shape[0]
            or record.actual_away_goals >= record.matrix.shape[1]
        ):
            probability = epsilon
        else:
            probability = float(
                record.matrix[record.actual_home_goals, record.actual_away_goals]
            )
        total += -math.log(min(max(probability, epsilon), 1.0))
    return total / len(records)
