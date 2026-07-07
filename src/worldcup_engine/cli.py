from __future__ import annotations

from datetime import date
from pathlib import Path

import typer
from sqlalchemy import select
from sqlalchemy.orm import Session

from worldcup_engine.backtest import run_backtest
from worldcup_engine.config import get_config
from worldcup_engine.db import SessionLocal, engine, init_db
from worldcup_engine.ingest import (
    REAL_MATCHES_PATH,
    download_real_results_csv,
    ingest_csv,
    parse_bool,
)
from worldcup_engine.models import Team
from worldcup_engine.predict import latest_rating, predict_match

app = typer.Typer(help="World Cup forecasting engine")


def session_scope() -> Session:
    init_db(engine)
    return SessionLocal()


def parse_date_option(value: str | None, option_name: str) -> date | None:
    if value is None:
        return None
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise typer.BadParameter(
            f"{option_name} must be an ISO date like 2022-12-31"
        ) from exc


@app.command()
def download_data(output_path: Path = REAL_MATCHES_PATH) -> None:
    """Download the real international-results CSV dataset."""
    summary = download_real_results_csv(output_path)
    typer.echo(f"Downloaded: {summary.url}")
    typer.echo(f"Output: {summary.output_path}")
    typer.echo(f"Bytes written: {summary.bytes_written}")


@app.command()
def ingest(csv_path: Path) -> None:
    """Ingest historical international match results from CSV."""
    config = get_config()
    with session_scope() as session:
        summary = ingest_csv(session, csv_path, config)
    typer.echo(f"Rows read: {summary.rows_read}")
    typer.echo(f"Matches inserted: {summary.matches_inserted}")
    typer.echo(f"Duplicates skipped: {summary.duplicates_skipped}")
    typer.echo(f"Validation errors: {len(summary.validation_errors)}")
    for error in summary.validation_errors:
        typer.echo(f"  {error}")


@app.command()
def predict(
    home: str = typer.Option(..., "--home"),
    away: str = typer.Option(..., "--away"),
    competition: str = typer.Option("World Cup", "--competition"),
    neutral_site: str = typer.Option("true", "--neutral-site"),
) -> None:
    """Predict a match."""
    config = get_config()
    with session_scope() as session:
        prediction = predict_match(
            session,
            home,
            away,
            competition,
            parse_bool(neutral_site),
            config,
            persist=True,
        )

    typer.echo(f"{prediction.home_team} vs {prediction.away_team}\n")
    typer.echo(f"Home win: {prediction.home_win * 100:5.1f}%")
    typer.echo(f"Draw:     {prediction.draw * 100:5.1f}%")
    typer.echo(f"Away win: {prediction.away_win * 100:5.1f}%\n")
    typer.echo("Expected goals:")
    typer.echo(f"{prediction.home_team}: {prediction.expected_home_goals:7.2f}")
    typer.echo(f"{prediction.away_team}: {prediction.expected_away_goals:7.2f}\n")
    typer.echo("Most likely scorelines:")
    for score in prediction.top_scorelines:
        typer.echo(
            f"{score.home_goals}-{score.away_goals}  {score.probability * 100:5.1f}%"
        )


@app.command()
def backtest(
    competition: str = typer.Option("FIFA World Cup", "--competition"),
    from_date: str | None = typer.Option(None, "--from-date"),
    to_date: str | None = typer.Option(None, "--to-date"),
) -> None:
    """Run walk-forward backtesting."""
    config = get_config()
    parsed_from_date = parse_date_option(from_date, "--from-date")
    parsed_to_date = parse_date_option(to_date, "--to-date")
    with session_scope() as session:
        summary = run_backtest(
            session, config, competition, parsed_from_date, parsed_to_date
        )

    typer.echo(f"Backtest: {summary.competition or 'All competitions'}")
    typer.echo(f"Period: {summary.from_date} to {summary.to_date}\n")
    typer.echo(f"Matches tested: {summary.matches_tested}")
    typer.echo(f"Accuracy: {summary.accuracy * 100:.2f}%")
    typer.echo(f"Log loss: {summary.log_loss:.3f}")
    typer.echo(f"Brier score: {summary.brier_score:.3f}\n")
    typer.echo("Scoreline metrics:")
    typer.echo(f"Exact score accuracy: {summary.exact_score_accuracy * 100:.2f}%")
    typer.echo(f"Top-3 scoreline hit rate: {summary.top_3_scoreline_hit_rate * 100:.2f}%")
    typer.echo(f"Home goals MAE: {summary.home_goals_mae:.3f}")
    typer.echo(f"Away goals MAE: {summary.away_goals_mae:.3f}")
    typer.echo(f"Total goals MAE: {summary.total_goals_mae:.3f}")
    typer.echo(f"Scoreline log loss: {summary.scoreline_log_loss:.3f}\n")
    typer.echo("Calibration:")
    for label, bucket in summary.calibration.items():
        typer.echo(
            f"{label}: count={int(bucket['count'])}, accuracy={bucket['accuracy']:.3f}"
        )


@app.command()
def ratings() -> None:
    """Show latest team ratings."""
    config = get_config()
    with session_scope() as session:
        teams = session.scalars(select(Team).order_by(Team.name)).all()
        rows = [(team.name, latest_rating(session, team.name, config)) for team in teams]

    for name, rating in sorted(rows, key=lambda item: item[1], reverse=True):
        typer.echo(f"{name:24} {rating:.1f}")
