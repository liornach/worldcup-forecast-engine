from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path
from urllib.request import Request, urlopen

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

MARTJ42_RESULTS_URL = (
    "https://cdn.jsdelivr.net/gh/martj42/international_results@master/results.csv"
)
MARTJ42_RESULTS_FALLBACK_URLS = (
    MARTJ42_RESULTS_URL,
    "https://raw.githubusercontent.com/martj42/international_results/master/results.csv"
)
REAL_MATCHES_PATH = Path("data/international_results.csv")
MARTJ42_COLUMNS = {
    "date",
    "home_team",
    "away_team",
    "home_score",
    "away_score",
    "tournament",
    "neutral",
}


@dataclass(frozen=True)
class IngestSummary:
    rows_read: int
    matches_inserted: int
    duplicates_skipped: int
    validation_errors: list[str]


@dataclass(frozen=True)
class DownloadSummary:
    url: str
    output_path: Path
    bytes_written: int


def normalize_team_name(value: object) -> str:
    if value is None or pd.isna(value):
        return ""
    return " ".join(str(value).strip().split()).title()


def download_real_results_csv(
    output_path: Path = REAL_MATCHES_PATH,
    url: str = MARTJ42_RESULTS_URL,
) -> DownloadSummary:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    urls = (url,) if url != MARTJ42_RESULTS_URL else MARTJ42_RESULTS_FALLBACK_URLS
    last_error: Exception | None = None
    content: bytes | None = None
    used_url = url
    for candidate_url in urls:
        try:
            request = Request(candidate_url, headers={"User-Agent": "Mozilla/5.0"})
            with urlopen(request, timeout=60) as response:
                content = response.read()
            used_url = candidate_url
            break
        except Exception as exc:
            last_error = exc
    if content is None:
        raise RuntimeError(f"Could not download real results CSV: {last_error}")
    output_path.write_bytes(content)
    return DownloadSummary(url=used_url, output_path=output_path, bytes_written=len(content))


def ensure_real_results_csv(output_path: Path = REAL_MATCHES_PATH) -> Path | None:
    if output_path.exists():
        return output_path
    try:
        download_real_results_csv(output_path)
    except Exception:
        return None
    return output_path


def normalize_input_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    if REQUIRED_COLUMNS.issubset(df.columns):
        return df
    if MARTJ42_COLUMNS.issubset(df.columns):
        normalized = pd.DataFrame(
            {
                "date": df["date"],
                "competition": df["tournament"],
                "season": pd.to_datetime(df["date"], errors="coerce")
                .dt.year.astype("Int64")
                .astype(str),
                "home_team": df["home_team"],
                "away_team": df["away_team"],
                "home_goals": df["home_score"],
                "away_goals": df["away_score"],
                "neutral_site": df["neutral"],
            }
        )
        return normalized
    return df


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
    df = normalize_input_dataframe(pd.read_csv(csv_path))
    missing_columns = REQUIRED_COLUMNS - set(df.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing_columns))}")

    rows_read = len(df)
    inserted = 0
    duplicates = 0
    errors: list[str] = []
    batch_size = 1000
    team_cache = {team.name: team for team in session.scalars(select(Team)).all()}
    existing_keys = {
        (
            match.date,
            match.competition,
            match.season,
            match.home_team_id,
            match.away_team_id,
            match.home_goals,
            match.away_goals,
            match.neutral_site,
        )
        for match in session.scalars(select(Match)).all()
    }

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

            home_team = team_cache.get(home_team_name)
            if not home_team:
                home_team = get_or_create_team(session, home_team_name)
                team_cache[home_team_name] = home_team
            away_team = team_cache.get(away_team_name)
            if not away_team:
                away_team = get_or_create_team(session, away_team_name)
                team_cache[away_team_name] = away_team

            match_key = (
                match_date,
                competition,
                season,
                home_team.id,
                away_team.id,
                home_goals,
                away_goals,
                neutral_site,
            )
            if match_key in existing_keys:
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
            existing_keys.add(match_key)
            inserted += 1
            if inserted % batch_size == 0:
                session.commit()
        except (ValueError, TypeError) as exc:
            errors.append(f"row {row_number}: {exc}")
        except IntegrityError as exc:
            session.rollback()
            errors.append(f"row {row_number}: {exc}")

    session.commit()
    if rebuild_rating_history:
        rebuild_ratings(session, config)
    return IngestSummary(rows_read, inserted, duplicates, errors)
