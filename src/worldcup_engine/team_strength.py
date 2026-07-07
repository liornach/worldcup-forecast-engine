from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from worldcup_engine.config import EngineConfig
from worldcup_engine.ingest import normalize_team_name
from worldcup_engine.models import Match, Team


@dataclass
class GoalAggregate:
    matches: int = 0
    goals_for: int = 0
    goals_against: int = 0
    total_goals: int = 0

    def update(self, goals_for: int, goals_against: int) -> None:
        self.matches += 1
        self.goals_for += goals_for
        self.goals_against += goals_against
        self.total_goals += goals_for + goals_against

    @property
    def attack_rate(self) -> float:
        return self.goals_for / self.matches if self.matches else 1.0

    @property
    def defense_rate(self) -> float:
        return self.goals_against / self.matches if self.matches else 1.0

    @property
    def tempo_rate(self) -> float:
        return self.total_goals / self.matches if self.matches else 2.0


@dataclass(frozen=True)
class TeamGoalProfile:
    attack_rate: float
    defense_rate: float
    tempo_multiplier: float
    sample_size: int


@dataclass
class GoalModelState:
    team_stats: dict[str, GoalAggregate] = field(default_factory=dict)
    competition_totals: dict[str, GoalAggregate] = field(default_factory=dict)
    global_total: GoalAggregate = field(default_factory=GoalAggregate)

    def update_match(
        self,
        home_team: str,
        away_team: str,
        home_goals: int,
        away_goals: int,
        competition: str,
    ) -> None:
        self.team_stats.setdefault(home_team, GoalAggregate()).update(
            home_goals, away_goals
        )
        self.team_stats.setdefault(away_team, GoalAggregate()).update(
            away_goals, home_goals
        )
        self.competition_totals.setdefault(competition, GoalAggregate()).update(
            home_goals, away_goals
        )
        self.global_total.update(home_goals, away_goals)

    def baseline_goals(self, competition: str, config: EngineConfig) -> float:
        aggregate = self.competition_totals.get(competition)
        if aggregate and aggregate.matches >= config.goal_shrinkage_matches:
            return max(aggregate.tempo_rate / 2.0, 0.2)
        if self.global_total.matches:
            return max(self.global_total.tempo_rate / 2.0, 0.2)
        return config.base_goals

    def profile(self, team_name: str, config: EngineConfig) -> TeamGoalProfile:
        aggregate = self.team_stats.get(team_name)
        if not aggregate or not self.global_total.matches:
            return TeamGoalProfile(1.0, 1.0, 1.0, 0)

        global_team_goals = max(self.global_total.tempo_rate / 2.0, 0.2)
        global_tempo = max(self.global_total.tempo_rate, 0.4)
        shrink = aggregate.matches / (aggregate.matches + config.goal_shrinkage_matches)

        attack = (1.0 - shrink) * 1.0 + shrink * (
            aggregate.attack_rate / global_team_goals
        )
        defense = (1.0 - shrink) * 1.0 + shrink * (
            aggregate.defense_rate / global_team_goals
        )
        tempo = (1.0 - shrink) * 1.0 + shrink * (aggregate.tempo_rate / global_tempo)
        return TeamGoalProfile(
            attack_rate=max(float(attack), 0.2),
            defense_rate=max(float(defense), 0.2),
            tempo_multiplier=max(float(tempo), 0.5),
            sample_size=aggregate.matches,
        )


def build_goal_model_state(session: Session) -> GoalModelState:
    state = GoalModelState()
    matches = session.scalars(select(Match).order_by(Match.date, Match.id)).all()
    for match in matches:
        state.update_match(
            match.home_team.name,
            match.away_team.name,
            match.home_goals,
            match.away_goals,
            match.competition,
        )
    return state


def recent_goal_profile(
    session: Session,
    team_name: str,
    config: EngineConfig,
    before_match_id: int | None = None,
) -> TeamGoalProfile:
    team = session.scalar(select(Team).where(Team.name == normalize_team_name(team_name)))
    if not team:
        return TeamGoalProfile(1.0, 1.0, 1.0, 0)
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
        return TeamGoalProfile(1.0, 1.0, 1.0, 0)

    scored: list[int] = []
    conceded: list[int] = []
    totals: list[int] = []
    for match in matches:
        if match.home_team_id == team.id:
            scored.append(match.home_goals)
            conceded.append(match.away_goals)
        else:
            scored.append(match.away_goals)
            conceded.append(match.home_goals)
        totals.append(match.home_goals + match.away_goals)

    baseline_team_goals = 1.25
    baseline_total_goals = 2.5
    shrink = len(matches) / (len(matches) + config.goal_shrinkage_matches)
    attack = (1.0 - shrink) * 1.0 + shrink * (
        float(np.mean(scored)) / baseline_team_goals
    )
    defense = (1.0 - shrink) * 1.0 + shrink * (
        float(np.mean(conceded)) / baseline_team_goals
    )
    tempo = (1.0 - shrink) * 1.0 + shrink * (
        float(np.mean(totals)) / baseline_total_goals
    )
    return TeamGoalProfile(
        attack_rate=max(float(attack), 0.2),
        defense_rate=max(float(defense), 0.2),
        tempo_multiplier=max(float(tempo), 0.5),
        sample_size=len(matches),
    )
