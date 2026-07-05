from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pandas as pd
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from worldcup_engine.config import EngineConfig
from worldcup_engine.models import Match, Team
from worldcup_engine.ratings import rebuild_ratings


REQUIRED_COLUMNS = {
    "date",
    "competition",
    "season",
    "home_team",
    "away_team",
    "home_goals",
    "away_goals",
    "neutral_site",
}


@dataclass(frozen=True)
class IngestSummary:
    rows_read: int
    matches_inserted: int
    duplicates_skipped: int
    validation_errors: list[str]


def normalize_team_name(value: object) -> str:
    if value is None or pd.isna(value):
        return ""
    return " ".join(str(value).strip().split()).title()


def parse_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    normalized = str(value).strip().lower()
    if normalized in {"true", "1", "yes", "y"}:
        return True
    if normalized in {"false", "0", "no", "n"}:
        return False
    raise ValueError(f"Invalid boolean value: {value!r}")


def get_or_create_team(session: Session, name: str) -> Team:
    team = session.scalar(select(Team).where(Team.name == name))
    if team:
        return team
    team = Team(name=name)
    session.add(team)
    session.flush()
    return team


def _match_exists(
    session: Session,
    match_date: date,
    competition: str,
    season: str,
    home_team_id: int,
    away_team_id: int,
    home_goals: int,
    away_goals: int,
    neutral_site: bool,
) -> bool:
    stmt = select(Match.id).where(
        Match.date == match_date,
        Match.competition == competition,
        Match.season == season,
        Match.home_team_id == home_team_id,
        Match.away_team_id == away_team_id,
        Match.home_goals == home_goals,
        Match.away_goals == away_goals,
        Match.neutral_site == neutral_site,
    )
    return session.scalar(stmt) is not None


def ingest_csv(
    session: Session,
    csv_path: Path,
    config: EngineConfig,
    rebuild_rating_history: bool = True,
) -> IngestSummary:
    df = pd.read_csv(csv_path)
    missing_columns = REQUIRED_COLUMNS - set(df.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing_columns))}")

    rows_read = len(df)
    inserted = 0
    duplicates = 0
    errors: list[str] = []

    for index, row in df.iterrows():
        row_number = index + 2
        try:
            home_team_name = normalize_team_name(row["home_team"])
            away_team_name = normalize_team_name(row["away_team"])
            if not home_team_name or not away_team_name:
                raise ValueError("missing team")
            if home_team_name == away_team_name:
                raise ValueError("home and away teams must differ")

            home_goals = int(row["home_goals"])
            away_goals = int(row["away_goals"])
            if home_goals < 0 or away_goals < 0:
                raise ValueError("scores must be non-negative")

            match_date = pd.to_datetime(row["date"], errors="raise").date()
            competition = str(row["competition"]).strip()
            season = str(row["season"]).strip()
            if not competition or not season:
                raise ValueError("competition and season are required")
            neutral_site = parse_bool(row["neutral_site"])

            home_team = get_or_create_team(session, home_team_name)
            away_team = get_or_create_team(session, away_team_name)
            if _match_exists(
                session,
                match_date,
                competition,
                season,
                home_team.id,
                away_team.id,
                home_goals,
                away_goals,
                neutral_site,
            ):
                duplicates += 1
                continue

            session.add(
                Match(
                    date=match_date,
                    competition=competition,
                    season=season,
                    home_team_id=home_team.id,
                    away_team_id=away_team.id,
                    home_goals=home_goals,
                    away_goals=away_goals,
                    neutral_site=neutral_site,
                )
            )
            session.flush()
            inserted += 1
        except (ValueError, TypeError, IntegrityError) as exc:
            session.rollback()
            errors.append(f"row {row_number}: {exc}")

    session.commit()
    if rebuild_rating_history:
        rebuild_ratings(session, config)
    return IngestSummary(rows_read, inserted, duplicates, errors)
