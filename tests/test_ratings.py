from worldcup_engine.config import EngineConfig
from worldcup_engine.ratings import EloRatingEngine, RatingState, expected_score


def test_elo_update_after_win() -> None:
    config = EngineConfig(k_factor=30, home_advantage=0)
    state = RatingState({}, config.default_rating)
    engine = EloRatingEngine(config)

    home_before, home_after, away_before, away_after = engine.rate_match(
        "France", "Argentina", 2, 0, True, state
    )

    assert home_before == 1500
    assert away_before == 1500
    assert home_after > home_before
    assert away_after < away_before


def test_elo_update_after_draw() -> None:
    config = EngineConfig(k_factor=30, home_advantage=0)
    state = RatingState({"France": 1600, "Argentina": 1500}, config.default_rating)
    engine = EloRatingEngine(config)

    _, home_after, _, away_after = engine.rate_match(
        "France", "Argentina", 1, 1, True, state
    )

    assert home_after < 1600
    assert away_after > 1500


def test_neutral_site_does_not_apply_home_advantage() -> None:
    config = EngineConfig(home_advantage=80)
    neutral = expected_score(1500, 1500, 0)
    with_advantage = expected_score(1500, 1500, config.home_advantage)

    assert neutral == 0.5
    assert with_advantage > neutral
