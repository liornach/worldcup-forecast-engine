from datetime import date

from worldcup_engine.fixtures import (
    _merge_scores,
    fetch_world_cup_fixture_summary,
    parse_al_jazeera_live_score,
    parse_cbs_live_score,
    parse_fox_boxscore_total,
    parse_fox_scores_html,
    parse_fox_schedule_html,
)


def test_parse_fox_schedule_html_returns_upcoming_games() -> None:
    html = """
    <h2>MON, JUL 6</h2>
    <span>MATCHUP</span><span>STATUS</span><span>LOCATION</span><span>ODDS</span>
    <img alt=" Portugal"><span>POR</span><span>VS</span>
    <img alt=" Spain"><span>ESP</span><span>7:00PM</span>
    <img alt="FOX"><span>Dallas Stadium,</span><span>Dallas</span><span>ESP -109</span>
    <h2>TUE, JUL 7</h2>
    <img alt=" Argentina"><span>ARG</span><span>VS</span>
    <img alt=" Egypt"><span>EGY</span><span>4:00PM</span>
    <img alt="FOX"><span>Atlanta Stadium,</span><span>Atlanta</span><span>ARG -265</span>
    <h2>About the 2026 World Cup</h2>
    """

    fixtures = parse_fox_schedule_html(html, today=date(2026, 7, 6), source="test")

    assert len(fixtures) == 2
    assert fixtures[0].home_team == "Portugal"
    assert fixtures[0].away_team == "Spain"
    assert fixtures[0].kickoff == "7:00PM"
    assert fixtures[0].status == "upcoming"
    assert fixtures[0].score is None
    assert fixtures[0].venue == "Dallas Stadium, Dallas"


def test_parse_fox_schedule_html_keeps_completed_and_live_games() -> None:
    html = """
    <h2>SUN, JUL 5</h2>
    <img alt=" Canada"><span>CAN</span><span>VS</span>
    <img alt=" Morocco"><span>MAR</span><span>0-3</span>
    <img alt="FOX"><span>Houston Stadium,</span><span>Houston</span><span>MAR -122</span>
    <img alt=" Brazil"><span>BRA</span><span>VS</span>
    <img alt=" Norway"><span>NOR</span><span>LIVE</span>
    <img alt="FOX"><span>New York Stadium,</span><span>New York</span><span>BRA -135</span>
    <h2>MON, JUL 6</h2>
    <img alt=" Portugal"><span>POR</span><span>VS</span>
    <img alt=" Spain"><span>ESP</span><span>7:00PM</span>
    <img alt="FOX"><span>Dallas Stadium,</span><span>Dallas</span><span>ESP -109</span>
    <h2>About the 2026 World Cup</h2>
    """

    fixtures = parse_fox_schedule_html(html, today=date(2026, 7, 6), source="test")

    assert len(fixtures) == 3
    assert fixtures[0].status == "completed"
    assert fixtures[0].score == "0-3"
    assert fixtures[1].status == "live"
    assert fixtures[2].home_team == "Portugal"


def test_fetch_world_cup_fixture_summary_groups_rows(monkeypatch) -> None:
    html = """
    <h2>SUN, JUL 5</h2>
    <img alt=" Canada"><span>CAN</span><span>VS</span>
    <img alt=" Morocco"><span>MAR</span><span>0-3</span>
    <img alt="FOX"><span>Houston Stadium,</span><span>Houston</span><span>MAR -122</span>
    <img alt=" Paraguay"><span>PAR</span><span>VS</span>
    <img alt=" France"><span>FRA</span><span>0-1</span>
    <img alt="FOX"><span>Philadelphia Stadium,</span><span>Philadelphia</span><span>FRA -524</span>
    <img alt=" Brazil"><span>BRA</span><span>VS</span>
    <img alt=" Norway"><span>NOR</span><span>LIVE</span>
    <img alt="FOX"><span>New York Stadium,</span><span>New York</span><span>BRA -135</span>
    <h2>MON, JUL 6</h2>
    <img alt=" Portugal"><span>POR</span><span>VS</span>
    <img alt=" Spain"><span>ESP</span><span>7:00PM</span>
    <img alt="FOX"><span>Dallas Stadium,</span><span>Dallas</span><span>ESP -109</span>
    <h2>About the 2026 World Cup</h2>
    """
    fixtures = parse_fox_schedule_html(html, today=date(2026, 7, 5), source="test")

    monkeypatch.setattr("worldcup_engine.fixtures.fetch_world_cup_fixtures", lambda: fixtures)
    monkeypatch.setattr("worldcup_engine.fixtures.current_fixture_date", lambda: date(2026, 7, 6))

    summary = fetch_world_cup_fixture_summary(upcoming_limit=5, recent_limit=2)

    assert [row.score for row in summary["recent_results"]] == ["0-3", "0-1"]
    assert summary["current"][0].home_team == "Brazil"
    assert summary["upcoming"][0].home_team == "Portugal"


def test_parse_fox_scores_html_reads_live_score_placeholders() -> None:
    html = """
    <h2>Today</h2>
    <span>ROUND OF 16</span><span>C1</span>
    <img alt="Brazil"><span>Brazil</span><span>BRA</span><span>-</span>
    <span>I2</span><img alt="Norway"><span>Norway</span><span>NOR</span><span>-</span>
    <span>-</span><img alt="Watch on FOX One">
    """

    rows = parse_fox_scores_html(html)

    assert len(rows) == 1
    assert rows[0].home_abbr == "BRA"
    assert rows[0].away_abbr == "NOR"
    assert rows[0].score is None


def test_parse_fox_boxscore_total_reads_total_columns() -> None:
    html = """
    <span>BRA</span><span>0</span><span>1</span><span>1</span>
    <span>NOR</span><span>0</span><span>0</span><span>0</span>
    """

    assert parse_fox_boxscore_total(html, "BRA", "NOR") == "1-0"


def test_parse_al_jazeera_live_score() -> None:
    html = """
    <span>Brazil</span><span>BRA</span><span>0</span>
    <span>July 5</span><span>81'</span><span>1</span>
    <span>Norway</span><span>NOR</span>
    """

    row = parse_al_jazeera_live_score(html)

    assert row is not None
    assert row.home_abbr == "BRA"
    assert row.away_abbr == "NOR"
    assert row.score == "0-1"
    assert row.minute == "81'"


def test_parse_cbs_live_score_reads_final_score() -> None:
    html = """
    <span>BRA</span><span>Brazil</span><span>1</span>
    <span>FT</span><span>2</span><span>NOR</span><span>Norway</span>
    """

    row = parse_cbs_live_score(html)

    assert row is not None
    assert row.home_abbr == "BRA"
    assert row.away_abbr == "NOR"
    assert row.score == "1-2"
    assert row.status == "completed"


def test_merge_scores_does_not_invent_live_score_from_placeholders() -> None:
    fixtures = parse_fox_schedule_html(
        """
        <h2>SUN, JUL 5</h2>
        <img alt=" Brazil"><span>BRA</span><span>VS</span>
        <img alt=" Norway"><span>NOR</span><span>LIVE</span>
        <img alt="FOX"><span>New York Stadium,</span><span>New York</span><span>BRA -135</span>
        <h2>About the 2026 World Cup</h2>
        """,
        today=date(2026, 7, 6),
        source="test",
    )
    score_rows = parse_fox_scores_html(
        """
        <h2>Today</h2>
        <span>ROUND OF 16</span><span>C1</span>
        <img alt="Brazil"><span>Brazil</span><span>BRA</span><span>-</span>
        <span>I2</span><img alt="Norway"><span>Norway</span><span>NOR</span><span>-</span>
        <span>-</span><img alt="Watch on FOX One">
        """
    )

    merged = _merge_scores(fixtures, score_rows)

    assert merged[0].score is None


def test_merge_scores_can_mark_stale_live_fixture_completed() -> None:
    fixtures = parse_fox_schedule_html(
        """
        <h2>SUN, JUL 5</h2>
        <img alt=" Brazil"><span>BRA</span><span>VS</span>
        <img alt=" Norway"><span>NOR</span><span>LIVE</span>
        <img alt="FOX"><span>New York Stadium,</span><span>New York</span><span>BRA -135</span>
        <h2>About the 2026 World Cup</h2>
        """,
        today=date(2026, 7, 6),
        source="test",
    )
    score_row = parse_cbs_live_score(
        """
        <span>BRA</span><span>Brazil</span><span>1</span>
        <span>FT</span><span>2</span><span>NOR</span><span>Norway</span>
        """
    )

    merged = _merge_scores(fixtures, [score_row])

    assert merged[0].status == "completed"
    assert merged[0].score == "1-2"
