from __future__ import annotations

import re
import time
from dataclasses import dataclass
from datetime import date, datetime
from html.parser import HTMLParser
from os import getenv
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError


FOX_WORLD_CUP_SCHEDULE_URL = "https://www.foxsports.com/soccer/fifa-world-cup/schedule"
FOX_WORLD_CUP_SCORES_URL = "https://www.foxsports.com/soccer/fifa-world-cup/scores"
AL_JAZEERA_LIVE_SCORE_URLS = [
    "https://www.aljazeera.com/sports/liveblog/2026/7/5/"
    "brazil-vs-norway-live-fifa-world-cup-2026-last-16"
]
CBS_LIVE_SCORE_URLS = [
    "https://www.cbssports.com/soccer/news/"
    "brazil-norway-live-updates-world-cup-2026-score-result/live/amp/"
]
# Live score pages can change minute by minute. Keep this short so the GUI does
# not hold stale current-game scores.
_CACHE_TTL_SECONDS = 10
_fixture_cache: tuple[float, list["Fixture"]] | None = None


@dataclass(frozen=True)
class Fixture:
    date: date
    home_team: str
    away_team: str
    home_abbr: str
    away_abbr: str
    kickoff: str
    status: str
    score: str | None
    venue: str
    source: str


@dataclass(frozen=True)
class ScoreRow:
    home_abbr: str
    away_abbr: str
    home_score: str
    away_score: str
    status: str
    detail_url: str | None = None
    minute: str | None = None

    @property
    def score(self) -> str | None:
        if self.home_score.isdigit() and self.away_score.isdigit():
            return f"{self.home_score}-{self.away_score}"
        return None


class _ScheduleTextParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []

    def handle_data(self, data: str) -> None:
        text = " ".join(data.split())
        if text:
            self.parts.append(text)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag != "img":
            return
        attributes = dict(attrs)
        alt = attributes.get("alt")
        if alt:
            self.parts.append(f"Image: {alt}")


def _extract_text_parts(html: str) -> list[str]:
    parser = _ScheduleTextParser()
    parser.feed(html)
    return parser.parts


def _is_date_heading(value: str) -> bool:
    return bool(
        re.fullmatch(
            r"(MON|TUE|WED|THU|FRI|SAT|SUN), "
            r"(JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC) \d{1,2}",
            value,
        )
    )


def _parse_heading_date(value: str, year: int = 2026) -> date:
    return datetime.strptime(f"{value} {year}", "%a, %b %d %Y").date()


def _team_from_image_token(value: str) -> str:
    return value.replace("Image:", "", 1).strip()


def _looks_like_odds(value: str) -> bool:
    return bool(re.fullmatch(r"[A-Z]{2,4}\s[+-]\d+", value.strip()))


def _looks_like_score(value: str) -> bool:
    return bool(re.fullmatch(r"\d+\s*-\s*\d+", value.strip()))


def _status_from_schedule_value(value: str) -> str:
    if value.upper() == "LIVE":
        return "live"
    if _looks_like_score(value):
        return "completed"
    if ":" in value:
        return "upcoming"
    return "unknown"


def _is_score_cell(value: str) -> bool:
    return value == "-" or value.isdigit()


def current_fixture_date() -> date:
    timezone_name = getenv("WORLDCUP_ENGINE_TIMEZONE", "Africa/Cairo")
    try:
        return datetime.now(ZoneInfo(timezone_name)).date()
    except ZoneInfoNotFoundError:
        return date.today()


def parse_fox_schedule_html(
    html: str,
    *,
    today: date | None = None,
    source: str = FOX_WORLD_CUP_SCHEDULE_URL,
) -> list[Fixture]:
    parts = _extract_text_parts(html)
    current_date: date | None = None
    parsed: list[Fixture] = []
    today = today or current_fixture_date()
    index = 0

    while index < len(parts):
        token = parts[index]
        if token == "About the 2026 World Cup":
            break
        if _is_date_heading(token):
            current_date = _parse_heading_date(token)
            index += 1
            continue
        if token in {"MATCHUP", "STATUS", "LOCATION", "ODDS"}:
            index += 1
            continue
        if (
            current_date is not None
            and token.startswith("Image:")
            and index + 5 < len(parts)
            and parts[index + 2] == "VS"
            and parts[index + 3].startswith("Image:")
        ):
            home_team = _team_from_image_token(parts[index])
            home_abbr = parts[index + 1].strip()
            away_team = _team_from_image_token(parts[index + 3])
            away_abbr = parts[index + 4].strip()
            kickoff = parts[index + 5].strip()
            status = _status_from_schedule_value(kickoff)
            index += 6

            if index < len(parts) and parts[index] == "Image: FOX":
                index += 1

            venue_parts: list[str] = []
            while index < len(parts):
                next_token = parts[index]
                if (
                    _is_date_heading(next_token)
                    or next_token.startswith("Image:")
                    or next_token == "About the 2026 World Cup"
                    or _looks_like_odds(next_token)
                ):
                    if _looks_like_odds(next_token):
                        index += 1
                    break
                venue_parts.append(next_token)
                index += 1

            if status in {"completed", "live", "upcoming"}:
                parsed.append(
                    Fixture(
                        date=current_date,
                        home_team=home_team,
                        away_team=away_team,
                        home_abbr=home_abbr,
                        away_abbr=away_abbr,
                        kickoff="" if status == "completed" else kickoff,
                        status=status,
                        score=kickoff if status == "completed" else None,
                        venue=" ".join(venue_parts).replace(" ,", ",").strip(),
                        source=source,
                    )
                )
            continue
        index += 1

    return parsed


def parse_fox_scores_html(html: str) -> list[ScoreRow]:
    rows: list[ScoreRow] = []
    chip_pattern = re.compile(
        r'<a href="(?P<href>/soccer/[^"]+game-boxscore-\d+)"[^>]*class="score-chip[^"]*"'
        r"(?P<body>.*?)</a>",
        re.DOTALL,
    )
    for match in chip_pattern.finditer(html):
        parts = _extract_text_parts(match.group("body"))
        row = _parse_score_parts(parts)
        if row:
            rows.append(
                ScoreRow(
                    home_abbr=row.home_abbr,
                    away_abbr=row.away_abbr,
                    home_score=row.home_score,
                    away_score=row.away_score,
                    status=row.status,
                    detail_url=f"https://www.foxsports.com{match.group('href')}",
                )
            )
    if rows:
        return rows

    parts = _extract_text_parts(html)
    row = _parse_score_parts(parts)
    return [row] if row else []


def _parse_score_parts(parts: list[str]) -> ScoreRow | None:
    index = 0

    while index < len(parts):
        if (
            parts[index].startswith("Image:")
            and index + 8 < len(parts)
            and _is_score_cell(parts[index + 3])
            and parts[index + 5].startswith("Image:")
            and _is_score_cell(parts[index + 8])
        ):
            home_abbr = parts[index + 2]
            home_score = parts[index + 3]
            away_abbr = parts[index + 7]
            away_score = parts[index + 8]
            status = "completed"
            if index + 9 < len(parts) and parts[index + 9] == "FINAL":
                status = "completed"
            elif home_score == "-" and away_score == "-":
                status = "scheduled"
            return ScoreRow(
                home_abbr=home_abbr,
                away_abbr=away_abbr,
                home_score=home_score,
                away_score=away_score,
                status=status,
            )
        index += 1

    return None


def parse_fox_boxscore_total(
    html: str,
    home_abbr: str,
    away_abbr: str,
) -> str | None:
    parts = _extract_text_parts(html)
    for index, token in enumerate(parts):
        if token != home_abbr:
            continue
        home_values = parts[index + 1 : index + 4]
        away_index = index + 4
        if (
            len(home_values) == 3
            and all(value.isdigit() for value in home_values)
            and away_index < len(parts)
            and parts[away_index] == away_abbr
        ):
            away_values = parts[away_index + 1 : away_index + 4]
            if len(away_values) == 3 and all(value.isdigit() for value in away_values):
                return f"{home_values[-1]}-{away_values[-1]}"
    return None


def parse_al_jazeera_live_score(html: str) -> ScoreRow | None:
    parts = _extract_text_parts(html)
    for index in range(len(parts) - 7):
        if (
            parts[index + 1].isupper()
            and parts[index + 2].isdigit()
            and re.fullmatch(r"[A-Z][a-z]+ \d{1,2}", parts[index + 3])
            and re.fullmatch(r"\d+'", parts[index + 4])
            and parts[index + 5].isdigit()
            and parts[index + 7].isupper()
        ):
            return ScoreRow(
                home_abbr=parts[index + 1],
                away_abbr=parts[index + 7],
                home_score=parts[index + 2],
                away_score=parts[index + 5],
                status="live",
                minute=parts[index + 4],
            )
    return None


def parse_cbs_live_score(html: str) -> ScoreRow | None:
    parts = _extract_text_parts(html)
    for index in range(len(parts) - 5):
        if (
            parts[index].isupper()
            and parts[index + 2].isdigit()
            and parts[index + 4].isdigit()
        ):
            status_token = parts[index + 3]
            away_index = next(
                (
                    candidate
                    for candidate in range(index + 5, min(index + 9, len(parts)))
                    if parts[candidate].isupper()
                ),
                None,
            )
            if away_index is not None and (
                status_token == "FT" or re.fullmatch(r"\d+'", status_token)
            ):
                status = "completed" if status_token == "FT" else "live"
                return ScoreRow(
                    home_abbr=parts[index],
                    away_abbr=parts[away_index],
                    home_score=parts[index + 2],
                    away_score=parts[index + 4],
                    status=status,
                    minute=status_token,
                )
    return None


def _fetch_html(url: str) -> str:
    request = Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urlopen(request, timeout=12) as response:
        return response.read().decode("utf-8", "replace")


def _merge_scores(fixtures: list[Fixture], score_rows: list[ScoreRow]) -> list[Fixture]:
    score_index = {
        (row.home_abbr, row.away_abbr): row
        for row in score_rows
    }
    merged: list[Fixture] = []
    for fixture in fixtures:
        score_row = score_index.get((fixture.home_abbr, fixture.away_abbr))
        if not score_row:
            merged.append(fixture)
            continue
        score = score_row.score
        if fixture.status == "live" and score is None and score_row.detail_url:
            try:
                score = parse_fox_boxscore_total(
                    _fetch_html(score_row.detail_url),
                    fixture.home_abbr,
                    fixture.away_abbr,
                )
            except Exception:
                score = None
        if score and (fixture.status == "live" or score_row.status == "completed"):
            status = "completed" if score_row.status == "completed" else fixture.status
            merged.append(
                Fixture(
                    date=fixture.date,
                    home_team=fixture.home_team,
                    away_team=fixture.away_team,
                    home_abbr=fixture.home_abbr,
                    away_abbr=fixture.away_abbr,
                    kickoff=score_row.minute or fixture.kickoff,
                    status=status,
                    score=score,
                    venue=fixture.venue,
                    source=fixture.source,
                )
            )
            continue
        merged.append(fixture)
    return merged


def fetch_world_cup_fixtures() -> list[Fixture]:
    global _fixture_cache
    now = time.time()
    if _fixture_cache and now - _fixture_cache[0] < _CACHE_TTL_SECONDS:
        return _fixture_cache[1]

    fixtures = parse_fox_schedule_html(_fetch_html(FOX_WORLD_CUP_SCHEDULE_URL))
    score_rows = parse_fox_scores_html(_fetch_html(FOX_WORLD_CUP_SCORES_URL))
    for live_url in AL_JAZEERA_LIVE_SCORE_URLS:
        try:
            live_score = parse_al_jazeera_live_score(_fetch_html(live_url))
        except Exception:
            live_score = None
        if live_score:
            score_rows.append(live_score)
    for live_url in CBS_LIVE_SCORE_URLS:
        try:
            live_score = parse_cbs_live_score(_fetch_html(live_url))
        except Exception:
            live_score = None
        if live_score:
            score_rows.append(live_score)
    fixtures = _merge_scores(fixtures, score_rows)
    _fixture_cache = (now, fixtures)
    return fixtures


def fetch_upcoming_world_cup_fixtures(limit: int = 12) -> list[Fixture]:
    today = current_fixture_date()
    fixtures = fetch_world_cup_fixtures()
    upcoming = [
        fixture
        for fixture in fixtures
        if fixture.status == "live"
        or (fixture.status == "upcoming" and fixture.date >= today)
    ]
    return upcoming[:limit]


def fetch_world_cup_fixture_summary(
    upcoming_limit: int = 12,
    recent_limit: int = 2,
) -> dict[str, list[Fixture]]:
    today = current_fixture_date()
    fixtures = fetch_world_cup_fixtures()
    current = [fixture for fixture in fixtures if fixture.status == "live"]
    upcoming = [
        fixture
        for fixture in fixtures
        if fixture.status == "upcoming" and fixture.date >= today
    ][:upcoming_limit]
    recent_results = [
        fixture
        for fixture in fixtures
        if fixture.status == "completed" and fixture.date <= today
    ][-recent_limit:]
    return {
        "current": current,
        "upcoming": upcoming,
        "recent_results": recent_results,
    }
