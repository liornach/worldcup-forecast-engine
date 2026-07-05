from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from sqlalchemy import select
from sqlalchemy.orm import Session

from worldcup_engine.config import EngineConfig
from worldcup_engine.metrics import (
    PredictionRecord,
    accuracy,
    brier_score,
    calibration_buckets,
    log_loss,
    predicted_outcome,
)
from worldcup_engine.models import BacktestResult, BacktestRun, Match
from worldcup_engine.poisson import model_scorelines
from worldcup_engine.predict import expected_goals_from_ratings
from worldcup_engine.ratings import EloRatingEngine, RatingState


@dataclass(frozen=True)
class BacktestSummary:
    run_id: int | None
    competition: str | None
    from_date: date | None
    to_date: date | None
    matches_tested: int
    accuracy: float
    log_loss: float
    brier_score: float
    calibration: dict[str, dict[str, float]]


def actual_outcome(home_goals: int, away_goals: int) -> str:
    if home_goals > away_goals:
        return "home_win"
    if home_goals == away_goals:
        return "draw"
    return "away_win"


def run_backtest(
    session: Session,
    config: EngineConfig,
    competition: str | None = None,
    from_date: date | None = None,
    to_date: date | None = None,
    persist: bool = True,
) -> BacktestSummary:
    all_matches = session.scalars(select(Match).order_by(Match.date, Match.id)).all()
    state = RatingState({}, config.default_rating)
    rating_engine = EloRatingEngine(config)
    records: list[PredictionRecord] = []
    staged_results: list[tuple[Match, dict[str, float], str, str]] = []

    for match in all_matches:
        in_scope = True
        if competition and match.competition != competition:
            in_scope = False
        if from_date and match.date < from_date:
            in_scope = False
        if to_date and match.date > to_date:
            in_scope = False

        if in_scope:
            home_rating = state.get(match.home_team.name)
            away_rating = state.get(match.away_team.name)
            expected_home, expected_away = expected_goals_from_ratings(
                home_rating,
                away_rating,
                match.neutral_site,
                config,
                home_recent=(1.0, 1.0),
                away_recent=(1.0, 1.0),
            )
            poisson_result = model_scorelines(
                expected_home, expected_away, config.max_goals, top_n=5
            )
            probabilities = {
                "home_win": poisson_result.home_win,
                "draw": poisson_result.draw,
                "away_win": poisson_result.away_win,
            }
            actual = actual_outcome(match.home_goals, match.away_goals)
            predicted = predicted_outcome(probabilities)
            records.append(PredictionRecord(probabilities, actual))
            staged_results.append((match, probabilities, actual, predicted))

        rating_engine.rate_match(
            match.home_team.name,
            match.away_team.name,
            match.home_goals,
            match.away_goals,
            match.neutral_site,
            state,
        )

    acc = accuracy(records)
    loss = log_loss(records)
    brier = brier_score(records)
    calibration = calibration_buckets(records)
    run_id: int | None = None

    if persist:
        run = BacktestRun(
            competition=competition,
            from_date=from_date,
            to_date=to_date,
            matches_tested=len(records),
            accuracy=acc,
            log_loss=loss,
            brier_score=brier,
        )
        session.add(run)
        session.flush()
        run_id = run.id
        for match, probabilities, actual, predicted in staged_results:
            session.add(
                BacktestResult(
                    run_id=run.id,
                    match_id=match.id,
                    actual_outcome=actual,
                    predicted_outcome=predicted,
                    home_win_prob=probabilities["home_win"],
                    draw_prob=probabilities["draw"],
                    away_win_prob=probabilities["away_win"],
                    correct=actual == predicted,
                )
            )
        session.commit()

    return BacktestSummary(
        run_id=run_id,
        competition=competition,
        from_date=from_date,
        to_date=to_date,
        matches_tested=len(records),
        accuracy=acc,
        log_loss=loss,
        brier_score=brier,
        calibration=calibration,
    )
