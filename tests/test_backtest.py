from datetime import date

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from worldcup_engine.backtest import run_backtest
from worldcup_engine.backtest import competition_matches
from worldcup_engine.config import EngineConfig
from worldcup_engine.models import Base, Match, Team


def test_backtesting_does_not_use_future_matches() -> None:
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine, expire_on_commit=False)
    config = EngineConfig(home_advantage=0, recent_goal_weight=0)

    with Session() as session:
        alpha = Team(name="Alpha")
        beta = Team(name="Beta")
        session.add_all([alpha, beta])
        session.flush()
        session.add_all(
            [
                Match(
                    date=date(2020, 1, 1),
                    competition="World Cup",
                    season="2020",
                    home_team_id=alpha.id,
                    away_team_id=beta.id,
                    home_goals=1,
                    away_goals=0,
                    neutral_site=True,
                ),
                Match(
                    date=date(2020, 1, 2),
                    competition="World Cup",
                    season="2020",
                    home_team_id=alpha.id,
                    away_team_id=beta.id,
                    home_goals=1,
                    away_goals=0,
                    neutral_site=True,
                ),
            ]
        )
        session.commit()

        summary = run_backtest(
            session,
            config,
            competition="World Cup",
            from_date=date(2020, 1, 1),
            to_date=date(2020, 1, 2),
            persist=False,
        )

    assert summary.matches_tested == 2
    assert summary.accuracy == 0.0


def test_world_cup_competition_alias_matches_fifa_world_cup() -> None:
    assert competition_matches("FIFA World Cup", "World Cup")
    assert not competition_matches("FIFA World Cup qualification", "World Cup")
