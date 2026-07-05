from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import poisson


@dataclass(frozen=True)
class ScorelineProbability:
    home_goals: int
    away_goals: int
    probability: float


@dataclass(frozen=True)
class PoissonResult:
    matrix: np.ndarray
    home_win: float
    draw: float
    away_win: float
    top_scorelines: list[ScorelineProbability]


def score_matrix(
    expected_home_goals: float,
    expected_away_goals: float,
    max_goals: int = 5,
) -> np.ndarray:
    if expected_home_goals <= 0 or expected_away_goals <= 0:
        raise ValueError("Expected goals must be positive")
    goals = np.arange(max_goals + 1)
    home_probs = poisson.pmf(goals, expected_home_goals)
    away_probs = poisson.pmf(goals, expected_away_goals)
    return np.outer(home_probs, away_probs)


def result_probabilities(matrix: np.ndarray) -> tuple[float, float, float]:
    home_win = float(np.tril(matrix, k=-1).sum())
    draw = float(np.trace(matrix))
    away_win = float(np.triu(matrix, k=1).sum())
    total = home_win + draw + away_win
    if total <= 0:
        raise ValueError("Score matrix has no probability mass")
    return home_win / total, draw / total, away_win / total


def top_scorelines(matrix: np.ndarray, limit: int = 5) -> list[ScorelineProbability]:
    rows, cols = matrix.shape
    scores = [
        ScorelineProbability(home, away, float(matrix[home, away]))
        for home in range(rows)
        for away in range(cols)
    ]
    return sorted(scores, key=lambda item: item.probability, reverse=True)[:limit]


def model_scorelines(
    expected_home_goals: float,
    expected_away_goals: float,
    max_goals: int = 5,
    top_n: int = 5,
) -> PoissonResult:
    matrix = score_matrix(expected_home_goals, expected_away_goals, max_goals)
    home_win, draw, away_win = result_probabilities(matrix)
    return PoissonResult(
        matrix=matrix,
        home_win=home_win,
        draw=draw,
        away_win=away_win,
        top_scorelines=top_scorelines(matrix, top_n),
    )
