from __future__ import annotations

from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.orm import Session

from worldcup_engine.config import EngineConfig
from worldcup_engine.models import Match, TeamRating


def expected_score(
    team_rating: float,
    opponent_rating: float,
    home_advantage: float = 0.0,
) -> float:
    adjusted = team_rating + home_advantage
    return 1.0 / (1.0 + 10.0 ** ((opponent_rating - adjusted) / 400.0))


def actual_score(goals_for: int, goals_against: int) -> float:
    if goals_for > goals_against:
        return 1.0
    if goals_for == goals_against:
        return 0.5
    return 0.0


def update_elo(
    rating: float,
    expected: float,
    actual: float,
    k_factor: float,
) -> float:
    return rating + k_factor * (actual - expected)


@dataclass
class RatingState:
    ratings: dict[str, float]
    default_rating: float = 1500.0

    def get(self, team: str) -> float:
        return self.ratings.get(team, self.default_rating)

    def set(self, team: str, rating: float) -> None:
        self.ratings[team] = rating


class EloRatingEngine:
    def __init__(self, config: EngineConfig) -> None:
        self.config = config

    def rate_match(
        self,
        home_team: str,
        away_team: str,
        home_goals: int,
        away_goals: int,
        neutral_site: bool,
        state: RatingState,
    ) -> tuple[float, float, float, float]:
        home_before = state.get(home_team)
        away_before = state.get(away_team)
        advantage = 0.0 if neutral_site else self.config.home_advantage
        home_expected = expected_score(home_before, away_before, advantage)
        away_expected = 1.0 - home_expected
        home_actual = actual_score(home_goals, away_goals)
        away_actual = 1.0 - home_actual
        home_after = update_elo(
            home_before, home_expected, home_actual, self.config.k_factor
        )
        away_after = update_elo(
            away_before, away_expected, away_actual, self.config.k_factor
        )
        state.set(home_team, home_after)
        state.set(away_team, away_after)
        return home_before, home_after, away_before, away_after


def rebuild_ratings(session: Session, config: EngineConfig) -> RatingState:
    session.query(TeamRating).delete()
    state = RatingState({}, config.default_rating)
    engine = EloRatingEngine(config)
    matches = session.scalars(
        select(Match).order_by(Match.date, Match.id)
    ).all()
    for match in matches:
        home_before, home_after, away_before, away_after = engine.rate_match(
            match.home_team.name,
            match.away_team.name,
            match.home_goals,
            match.away_goals,
            match.neutral_site,
            state,
        )
        session.add(
            TeamRating(
                team_id=match.home_team_id,
                match_id=match.id,
                rating_before=home_before,
                rating_after=home_after,
            )
        )
        session.add(
            TeamRating(
                team_id=match.away_team_id,
                match_id=match.id,
                rating_before=away_before,
                rating_after=away_after,
            )
        )
    session.commit()
    return state
