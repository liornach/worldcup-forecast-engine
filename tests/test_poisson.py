import numpy as np

from worldcup_engine.poisson import model_scorelines, result_probabilities, score_matrix


def test_score_matrix_produces_sane_probabilities() -> None:
    matrix = score_matrix(1.4, 1.1, max_goals=5)

    assert matrix.shape == (6, 6)
    assert np.all(matrix >= 0)
    assert 0.8 < matrix.sum() < 1.0


def test_result_probabilities_between_zero_and_one_and_sum_to_one() -> None:
    result = model_scorelines(1.4, 1.1, max_goals=5)

    assert 0 <= result.home_win <= 1
    assert 0 <= result.draw <= 1
    assert 0 <= result.away_win <= 1
    assert abs((result.home_win + result.draw + result.away_win) - 1.0) < 1e-9
    assert len(result.top_scorelines) == 5


def test_result_probabilities_raw_matrix_sum_is_modeled_range() -> None:
    matrix = score_matrix(1.2, 1.2, max_goals=5)
    home, draw, away = result_probabilities(matrix)

    assert abs(home + draw + away - 1.0) < 1e-9
