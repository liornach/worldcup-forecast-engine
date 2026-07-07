from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from worldcup_engine.config import EngineConfig
from worldcup_engine.ingest import normalize_team_name
from worldcup_engine.models import Match, Prediction, Team, TeamRating
from worldcup_engine.poisson import ScorelineProbability, model_scorelines
from worldcup_engine.team_strength import (
    TeamGoalProfile,
    build_goal_model_state,
    recent_goal_profile,
)


@dataclass(frozen=True)
class MatchPrediction:
    home_team: str
    away_team: str
    competition: str
    neutral_site: bool
    home_win: float
    draw: float
    away_win: float
    expected_home_goals: float
    expected_away_goals: float
    top_scorelines: list[ScorelineProbability]

    @property
    def probabilities(self) -> dict[str, float]:
        return {
            "home_win": self.home_win,
            "draw": self.draw,
            "away_win": self.away_win,
        }


def latest_rating(session: Session, team_name: str, config: EngineConfig) -> float:
    team = session.scalar(select(Team).where(Team.name == normalize_team_name(team_name)))
    if not team:
        return config.default_rating
    rating = session.scalar(
        select(TeamRating.rating_after)
        .where(TeamRating.team_id == team.id)
        .order_by(TeamRating.id.desc())
        .limit(1)
    )
    return float(rating) if rating is not None else config.default_rating


def recent_goal_strength(
    session: Session,
    team_name: str,
    config: EngineConfig,
    before_match_id: int | None = None,
) -> tuple[float, float]:
    team = session.scalar(select(Team).where(Team.name == normalize_team_name(team_name)))
    if not team:
        return 1.0, 1.0
    stmt = (
        select(Match)
        .where(or_(Match.home_team_id == team.id, Match.away_team_id == team.id))
        .order_by(Match.date.desc(), Match.id.desc())
        .limit(config.recent_match_count)
    )
    if before_match_id is not None:
        stmt = stmt.where(Match.id < before_match_id)
    matches = session.scalars(stmt).all()
    if not matches:
        return 1.0, 1.0
    scored: list[int] = []
    conceded: list[int] = []
    for match in matches:
        if match.home_team_id == team.id:
            scored.append(match.home_goals)
            conceded.append(match.away_goals)
        else:
            scored.append(match.away_goals)
            conceded.append(match.home_goals)
    return max(float(np.mean(scored)), 0.2), max(float(np.mean(conceded)), 0.2)


def expected_goals_from_ratings(
    home_rating: float,
    away_rating: float,
    neutral_site: bool,
    config: EngineConfig,
    home_recent: tuple[float, float] = (1.0, 1.0),
    away_recent: tuple[float, float] = (1.0, 1.0),
    home_profile: TeamGoalProfile | None = None,
    away_profile: TeamGoalProfile | None = None,
    competition_baseline: float | None = None,
) -> tuple[float, float]:
    advantage = 0.0 if neutral_site else config.home_advantage
    home_diff = home_rating + advantage - away_rating
    away_diff = -home_diff
    baseline = competition_baseline or config.base_goals
    home_xg = baseline * np.exp(config.elo_goal_scale * home_diff)
    away_xg = baseline * np.exp(config.elo_goal_scale * away_diff)

    home_attack, home_defense_allowed = home_recent
    away_attack, away_defense_allowed = away_recent
    recent_home = (home_attack + away_defense_allowed) / 2.0
    recent_away = (away_attack + home_defense_allowed) / 2.0
    home_xg = (1 - config.recent_goal_weight) * home_xg + config.recent_goal_weight * recent_home
    away_xg = (1 - config.recent_goal_weight) * away_xg + config.recent_goal_weight * recent_away

    if home_profile and away_profile:
        tempo = (home_profile.tempo_multiplier + away_profile.tempo_multiplier) / 2.0
        attack_defense_home = (
            baseline
            * home_profile.attack_rate
            * away_profile.defense_rate
            * (
                (1.0 - config.tempo_weight)
                + config.tempo_weight * tempo
            )
        )
        attack_defense_away = (
            baseline
            * away_profile.attack_rate
            * home_profile.defense_rate
            * (
                (1.0 - config.tempo_weight)
                + config.tempo_weight * tempo
            )
        )
        home_xg = (
            (1.0 - config.attack_defense_weight) * home_xg
            + config.attack_defense_weight * attack_defense_home
        )
        away_xg = (
            (1.0 - config.attack_defense_weight) * away_xg
            + config.attack_defense_weight * attack_defense_away
        )
    return max(float(home_xg), 0.1), max(float(away_xg), 0.1)


def predict_match(
    session: Session,
    home: str,
    away: str,
    competition: str,
    neutral_site: bool,
    config: EngineConfig,
    persist: bool = False,
) -> MatchPrediction:
    home_name = normalize_team_name(home)
    away_name = normalize_team_name(away)
    if not home_name or not away_name:
        raise ValueError("home and away teams are required")
    if home_name == away_name:
        raise ValueError("home and away teams must differ")

    home_rating = latest_rating(session, home_name, config)
    away_rating = latest_rating(session, away_name, config)
    goal_state = build_goal_model_state(session)
    competition_baseline = goal_state.baseline_goals(competition, config)
    long_home_profile = goal_state.profile(home_name, config)
    long_away_profile = goal_state.profile(away_name, config)
    recent_home_profile = recent_goal_profile(session, home_name, config)
    recent_away_profile = recent_goal_profile(session, away_name, config)
    home_profile = TeamGoalProfile(
        attack_rate=(long_home_profile.attack_rate + recent_home_profile.attack_rate) / 2.0,
        defense_rate=(long_home_profile.defense_rate + recent_home_profile.defense_rate) / 2.0,
        tempo_multiplier=(
            long_home_profile.tempo_multiplier + recent_home_profile.tempo_multiplier
        )
        / 2.0,
        sample_size=long_home_profile.sample_size + recent_home_profile.sample_size,
    )
    away_profile = TeamGoalProfile(
        attack_rate=(long_away_profile.attack_rate + recent_away_profile.attack_rate) / 2.0,
        defense_rate=(long_away_profile.defense_rate + recent_away_profile.defense_rate) / 2.0,
        tempo_multiplier=(
            long_away_profile.tempo_multiplier + recent_away_profile.tempo_multiplier
        )
        / 2.0,
        sample_size=long_away_profile.sample_size + recent_away_profile.sample_size,
    )
    expected_home, expected_away = expected_goals_from_ratings(
        home_rating,
        away_rating,
        neutral_site,
        config,
        recent_goal_strength(session, home_name, config),
        recent_goal_strength(session, away_name, config),
        home_profile=home_profile,
        away_profile=away_profile,
        competition_baseline=competition_baseline,
    )
    poisson_result = model_scorelines(
        expected_home,
        expected_away,
        max_goals=config.max_goals,
        top_n=5,
    )
    prediction = MatchPrediction(
        home_team=home_name,
        away_team=away_name,
        competition=competition,
        neutral_site=neutral_site,
        home_win=poisson_result.home_win,
        draw=poisson_result.draw,
        away_win=poisson_result.away_win,
        expected_home_goals=expected_home,
        expected_away_goals=expected_away,
        top_scorelines=poisson_result.top_scorelines,
    )
    if persist:
        session.add(
            Prediction(
                home_team=prediction.home_team,
                away_team=prediction.away_team,
                competition=competition,
                neutral_site=neutral_site,
                home_win_prob=prediction.home_win,
                draw_prob=prediction.draw,
                away_win_prob=prediction.away_win,
                expected_home_goals=prediction.expected_home_goals,
                expected_away_goals=prediction.expected_away_goals,
            )
        )
        session.commit()
    return prediction
