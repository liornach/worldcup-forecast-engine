from worldcup_engine.metrics import (
    PredictionRecord,
    ScorelineRecord,
    accuracy,
    away_goals_mae,
    brier_score,
    calibration_buckets,
    exact_score_accuracy,
    home_goals_mae,
    log_loss,
    scoreline_log_loss,
    top_scoreline_hit_rate,
    total_goals_mae,
)
import numpy as np


def test_metric_calculations() -> None:
    records = [
        PredictionRecord({"home_win": 0.7, "draw": 0.2, "away_win": 0.1}, "home_win"),
        PredictionRecord({"home_win": 0.2, "draw": 0.3, "away_win": 0.5}, "draw"),
    ]

    assert accuracy(records) == 0.5
    assert log_loss(records) > 0
    assert brier_score(records) > 0
    buckets = calibration_buckets(records)
    assert buckets["0.7-0.8"]["count"] == 1
    assert buckets["0.5-0.6"]["count"] == 1


def test_scoreline_metric_calculations() -> None:
    matrix = np.array(
        [
            [0.10, 0.05, 0.02],
            [0.20, 0.30, 0.04],
            [0.08, 0.12, 0.09],
        ]
    )
    records = [
        ScorelineRecord(
            matrix=matrix,
            expected_home_goals=1.4,
            expected_away_goals=0.8,
            actual_home_goals=1,
            actual_away_goals=1,
        )
    ]

    assert exact_score_accuracy(records) == 1.0
    assert top_scoreline_hit_rate(records, top_n=3) == 1.0
    assert home_goals_mae(records) == 0.3999999999999999
    assert away_goals_mae(records) == 0.19999999999999996
    assert total_goals_mae(records) == 0.20000000000000018
    assert scoreline_log_loss(records) > 0
