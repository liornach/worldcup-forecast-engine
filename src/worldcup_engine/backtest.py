from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from sqlalchemy import select
from sqlalchemy.orm import Session

from worldcup_engine.config import EngineConfig
from worldcup_engine.metrics import (
    PredictionRecord,
    ScorelineRecord,
    accuracy,
    brier_score,
    calibration_buckets,
    away_goals_mae,
    exact_score_accuracy,
    home_goals_mae,
    log_loss,
    predicted_outcome,
    scoreline_log_loss,
    top_scoreline_hit_rate,
    total_goals_mae,
)
from worldcup_engine.models import BacktestResult, BacktestRun, Match
from worldcup_engine.poisson import model_scorelines
from worldcup_engine.predict import expected_goals_from_ratings
from worldcup_engine.ratings import EloRatingEngine, RatingState
from worldcup_engine.team_strength import GoalModelState, TeamGoalProfile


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
    exact_score_accuracy: float
    top_3_scoreline_hit_rate: float
    home_goals_mae: float
    away_goals_mae: float
    total_goals_mae: float
    scoreline_log_loss: float
    calibration: dict[str, dict[str, float]]


def actual_outcome(home_goals: int, away_goals: int) -> str:
    if home_goals > away_goals:
        return "home_win"
    if home_goals == away_goals:
        return "draw"
    return "away_win"


def competition_matches(match_competition: str, requested_competition: str | None) -> bool:
    if not requested_competition:
        return True
    requested = requested_competition.strip().lower()
    actual = match_competition.strip().lower()
    if requested == "world cup":
        return actual in {"world cup", "fifa world cup"}
    return actual == requested


def recent_profile_from_history(
    history: list[tuple[int, int]],
    config: EngineConfig,
) -> TeamGoalProfile:
    recent = history[-config.recent_match_count :]
    if not recent:
        return TeamGoalProfile(1.0, 1.0, 1.0, 0)
    scored = [item[0] for item in recent]
    conceded = [item[1] for item in recent]
    totals = [item[0] + item[1] for item in recent]
    shrink = len(recent) / (len(recent) + config.goal_shrinkage_matches)
    attack = (1.0 - shrink) + shrink * (sum(scored) / len(scored) / config.base_goals)
    defense = (
        (1.0 - shrink) + shrink * (sum(conceded) / len(conceded) / config.base_goals)
    )
    tempo = (
        (1.0 - shrink)
        + shrink * (sum(totals) / len(totals) / (config.base_goals * 2.0))
    )
    return TeamGoalProfile(
        attack_rate=max(float(attack), 0.2),
        defense_rate=max(float(defense), 0.2),
        tempo_multiplier=max(float(tempo), 0.5),
        sample_size=len(recent),
    )


def blend_profiles(
    long_profile: TeamGoalProfile,
    recent_profile: TeamGoalProfile,
) -> TeamGoalProfile:
    return TeamGoalProfile(
        attack_rate=(long_profile.attack_rate + recent_profile.attack_rate) / 2.0,
        defense_rate=(long_profile.defense_rate + recent_profile.defense_rate) / 2.0,
        tempo_multiplier=(
            long_profile.tempo_multiplier + recent_profile.tempo_multiplier
        )
        / 2.0,
        sample_size=long_profile.sample_size + recent_profile.sample_size,
    )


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
    goal_state = GoalModelState()
    recent_history: dict[str, list[tuple[int, int]]] = {}
    rating_engine = EloRatingEngine(config)
    records: list[PredictionRecord] = []
    scoreline_records: list[ScorelineRecord] = []
    staged_results: list[tuple[Match, dict[str, float], str, str]] = []

    for match in all_matches:
        in_scope = True
        if not competition_matches(match.competition, competition):
            in_scope = False
        if from_date and match.date < from_date:
            in_scope = False
        if to_date and match.date > to_date:
            in_scope = False

        if in_scope:
            home_rating = state.get(match.home_team.name)
            away_rating = state.get(match.away_team.name)
            home_recent_profile = recent_profile_from_history(
                recent_history.get(match.home_team.name, []),
                config,
            )
            away_recent_profile = recent_profile_from_history(
                recent_history.get(match.away_team.name, []),
                config,
            )
            home_profile = blend_profiles(
                goal_state.profile(match.home_team.name, config),
                home_recent_profile,
            )
            away_profile = blend_profiles(
                goal_state.profile(match.away_team.name, config),
                away_recent_profile,
            )
            expected_home, expected_away = expected_goals_from_ratings(
                home_rating,
                away_rating,
                match.neutral_site,
                config,
                home_recent=(
                    home_recent_profile.attack_rate * config.base_goals,
                    home_recent_profile.defense_rate * config.base_goals,
                ),
                away_recent=(
                    away_recent_profile.attack_rate * config.base_goals,
                    away_recent_profile.defense_rate * config.base_goals,
                ),
                home_profile=home_profile,
                away_profile=away_profile,
                competition_baseline=goal_state.baseline_goals(
                    match.competition,
                    config,
                ),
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
            scoreline_records.append(
                ScorelineRecord(
                    matrix=poisson_result.matrix,
                    expected_home_goals=expected_home,
                    expected_away_goals=expected_away,
                    actual_home_goals=match.home_goals,
                    actual_away_goals=match.away_goals,
                )
            )
            staged_results.append((match, probabilities, actual, predicted))

        rating_engine.rate_match(
            match.home_team.name,
            match.away_team.name,
            match.home_goals,
            match.away_goals,
            match.neutral_site,
            state,
        )
        goal_state.update_match(
            match.home_team.name,
            match.away_team.name,
            match.home_goals,
            match.away_goals,
            match.competition,
        )
        recent_history.setdefault(match.home_team.name, []).append(
            (match.home_goals, match.away_goals)
        )
        recent_history.setdefault(match.away_team.name, []).append(
            (match.away_goals, match.home_goals)
        )

    acc = accuracy(records)
    loss = log_loss(records)
    brier = brier_score(records)
    exact = exact_score_accuracy(scoreline_records)
    top_3 = top_scoreline_hit_rate(scoreline_records, top_n=3)
    home_mae = home_goals_mae(scoreline_records)
    away_mae = away_goals_mae(scoreline_records)
    total_mae = total_goals_mae(scoreline_records)
    score_loss = scoreline_log_loss(scoreline_records)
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
        exact_score_accuracy=exact,
        top_3_scoreline_hit_rate=top_3,
        home_goals_mae=home_mae,
        away_goals_mae=away_mae,
        total_goals_mae=total_mae,
        scoreline_log_loss=score_loss,
        calibration=calibration,
    )
