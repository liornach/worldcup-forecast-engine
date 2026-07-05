from worldcup_engine.metrics import (
    PredictionRecord,
    accuracy,
    brier_score,
    calibration_buckets,
    log_loss,
)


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
