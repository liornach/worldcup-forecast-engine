from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import datetime
from os import getenv
from pathlib import Path
from zoneinfo import ZoneInfo

from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import HTMLResponse, RedirectResponse
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from worldcup_engine.backtest import run_backtest
from worldcup_engine.config import get_config
from worldcup_engine.db import SessionLocal, engine, get_session, init_db
from worldcup_engine.fixtures import (
    Fixture,
    fetch_upcoming_world_cup_fixtures,
    fetch_world_cup_fixture_summary,
)
from worldcup_engine.ingest import ensure_real_results_csv, ingest_csv, normalize_team_name
from worldcup_engine.models import BacktestResult, BacktestRun, Match, Team, TeamRating
from worldcup_engine.predict import latest_rating, predict_match


def seed_data_if_empty() -> None:
    init_db(engine)
    with SessionLocal() as session:
        match_count = session.scalar(select(func.count(Match.id))) or 0
        if match_count != 0:
            return
        real_path = ensure_real_results_csv()
        seed_path = real_path or Path("data/sample_matches.csv")
        if seed_path.exists():
            ingest_csv(session, seed_path, get_config())


@asynccontextmanager
async def lifespan(_: FastAPI):
    seed_data_if_empty()
    yield


app = FastAPI(title="World Cup Forecast Engine", lifespan=lifespan)


def fixture_to_dict(fixture: Fixture) -> dict[str, object]:
    return {
        "date": fixture.date.isoformat(),
        "home_team": fixture.home_team,
        "away_team": fixture.away_team,
        "home_abbr": fixture.home_abbr,
        "away_abbr": fixture.away_abbr,
        "kickoff": fixture.kickoff,
        "status": fixture.status,
        "score": fixture.score,
        "venue": fixture.venue,
        "source": fixture.source,
    }


@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    return RedirectResponse(url="/app", status_code=307)


@app.get("/app", include_in_schema=False)
def gui() -> HTMLResponse:
    return HTMLResponse(
        """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>World Cup Forecast Engine</title>
  <style>
    :root {
      color-scheme: light;
      --bg: #f6f7f9;
      --panel: #ffffff;
      --ink: #16202a;
      --muted: #657181;
      --line: #dce2e8;
      --accent: #0b7a75;
      --accent-dark: #075d59;
      --warn: #a24916;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      background: var(--bg);
      color: var(--ink);
    }
    header {
      background: #101820;
      color: white;
      padding: 28px clamp(18px, 4vw, 48px);
      border-bottom: 4px solid var(--accent);
    }
    header h1 {
      margin: 0 0 8px;
      font-size: clamp(28px, 4vw, 44px);
      letter-spacing: 0;
    }
    header p {
      margin: 0;
      color: #cbd6df;
      max-width: 760px;
      line-height: 1.5;
    }
    main {
      max-width: 1180px;
      margin: 0 auto;
      padding: 24px clamp(16px, 3vw, 32px) 48px;
    }
    .grid {
      display: grid;
      grid-template-columns: minmax(0, 1.15fr) minmax(320px, .85fr);
      gap: 20px;
      align-items: start;
    }
    section {
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 18px;
      box-shadow: 0 1px 2px rgba(16, 24, 32, 0.04);
    }
    h2 {
      font-size: 18px;
      margin: 0 0 16px;
    }
    label {
      display: block;
      font-size: 13px;
      font-weight: 650;
      color: #33404c;
      margin-bottom: 6px;
    }
    input, select {
      width: 100%;
      min-height: 40px;
      border: 1px solid #cbd4dc;
      border-radius: 6px;
      padding: 8px 10px;
      font: inherit;
      color: var(--ink);
      background: white;
    }
    input[type="checkbox"] {
      width: 18px;
      min-height: 18px;
      accent-color: var(--accent);
    }
    .form-grid {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 14px;
    }
    .checkbox-row {
      display: flex;
      align-items: center;
      gap: 10px;
      min-height: 40px;
      padding-top: 22px;
    }
    button {
      border: 0;
      border-radius: 6px;
      background: var(--accent);
      color: white;
      font: inherit;
      font-weight: 700;
      min-height: 40px;
      padding: 9px 14px;
      cursor: pointer;
    }
    button:hover { background: var(--accent-dark); }
    button.secondary {
      background: #e9eef2;
      color: #17232e;
    }
    button.secondary:hover { background: #dce4ea; }
    .actions {
      display: flex;
      gap: 10px;
      flex-wrap: wrap;
      margin-top: 16px;
    }
    .probabilities {
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 10px;
      margin: 16px 0;
    }
    .metric {
      background: #f3f6f8;
      border: 1px solid #e0e6eb;
      border-radius: 8px;
      padding: 12px;
    }
    .metric strong {
      display: block;
      font-size: 24px;
      margin-top: 4px;
    }
    table {
      width: 100%;
      border-collapse: collapse;
      font-size: 14px;
    }
    th, td {
      text-align: left;
      padding: 10px 8px;
      border-bottom: 1px solid var(--line);
      vertical-align: top;
    }
    th {
      color: #465362;
      font-size: 12px;
      text-transform: uppercase;
      letter-spacing: .04em;
    }
    .muted { color: var(--muted); }
    .error { color: var(--warn); font-weight: 650; }
    .stack { display: grid; gap: 20px; }
    @media (max-width: 860px) {
      .grid, .form-grid, .probabilities { grid-template-columns: 1fr; }
      .checkbox-row { padding-top: 0; }
    }
  </style>
</head>
<body>
  <header>
    <h1>World Cup Forecast Engine</h1>
    <p>Local team-level forecasts using historical results, Elo ratings, expected goals, Poisson scorelines, and walk-forward backtesting.</p>
  </header>
  <main>
    <div class="grid">
      <div class="stack">
        <section>
          <h2>Predict Match</h2>
          <form id="predict-form">
            <div class="form-grid">
              <div>
                <label for="home">Home team</label>
                <input id="home" name="home" value="France" list="team-options" autocomplete="off" placeholder="Type or select a team">
              </div>
              <div>
                <label for="away">Away team</label>
                <input id="away" name="away" value="Argentina" list="team-options" autocomplete="off" placeholder="Type or select a team">
              </div>
              <div>
                <label for="competition">Competition</label>
                <input id="competition" name="competition" value="World Cup" autocomplete="off">
              </div>
              <div class="checkbox-row">
                <input id="neutral_site" name="neutral_site" type="checkbox" checked>
                <label for="neutral_site" style="margin:0;">Neutral site</label>
              </div>
            </div>
            <div class="actions">
              <button type="submit">Predict</button>
            </div>
            <datalist id="team-options"></datalist>
          </form>
          <div id="prediction" class="muted" style="margin-top:16px;">Submit a matchup to see probabilities and scorelines.</div>
        </section>
        <section>
          <h2>Backtest</h2>
          <div class="form-grid">
            <div>
              <label for="backtest-competition">Competition</label>
              <input id="backtest-competition" value="FIFA World Cup" autocomplete="off">
            </div>
            <div class="actions" style="align-items:end; margin-top:22px;">
              <button id="run-backtest" type="button">Run Backtest</button>
              <button id="refresh-backtests" class="secondary" type="button">Refresh</button>
            </div>
          </div>
          <div id="backtest-result" class="muted" style="margin-top:14px;">No backtest run selected.</div>
        </section>
        <section>
          <h2>Upcoming World Cup Games</h2>
          <div class="actions" style="margin-top:0; margin-bottom:12px;">
            <button id="refresh-fixtures" class="secondary" type="button">Refresh</button>
          </div>
          <div id="fixtures" class="muted">Loading fixtures...</div>
        </section>
      </div>
      <div class="stack">
        <section>
          <h2>Ratings</h2>
          <div id="ratings" class="muted">Loading ratings...</div>
        </section>
        <section>
          <h2>Backtest Runs</h2>
          <div id="backtests" class="muted">Loading backtests...</div>
        </section>
      </div>
    </div>
  </main>
  <script>
    const COUNTRY_TEAMS = [
      'Afghanistan', 'Albania', 'Algeria', 'American Samoa', 'Andorra', 'Angola',
      'Anguilla', 'Antigua and Barbuda', 'Argentina', 'Armenia', 'Aruba',
      'Australia', 'Austria', 'Azerbaijan', 'Bahamas', 'Bahrain', 'Bangladesh',
      'Barbados', 'Belarus', 'Belgium', 'Belize', 'Benin', 'Bermuda', 'Bhutan',
      'Bolivia', 'Bosnia and Herzegovina', 'Botswana', 'Brazil',
      'British Virgin Islands', 'Brunei', 'Bulgaria', 'Burkina Faso', 'Burundi',
      'Cambodia', 'Cameroon', 'Canada', 'Cape Verde', 'Cayman Islands',
      'Central African Republic', 'Chad', 'Chile', 'China', 'Chinese Taipei',
      'Colombia', 'Comoros', 'Congo', 'Cook Islands', 'Costa Rica', 'Croatia',
      'Cuba', 'Curacao', 'Cyprus', 'Czech Republic', 'Denmark', 'Djibouti',
      'Dominica', 'Dominican Republic', 'DR Congo', 'Ecuador', 'Egypt',
      'El Salvador', 'England', 'Equatorial Guinea', 'Eritrea', 'Estonia',
      'Eswatini', 'Ethiopia', 'Faroe Islands', 'Fiji', 'Finland', 'France',
      'Gabon', 'Gambia', 'Georgia', 'Germany', 'Ghana', 'Gibraltar', 'Greece',
      'Grenada', 'Guam', 'Guatemala', 'Guinea', 'Guinea-Bissau', 'Guyana',
      'Haiti', 'Honduras', 'Hong Kong', 'Hungary', 'Iceland', 'India',
      'Indonesia', 'Iran', 'Iraq', 'Israel', 'Italy', 'Ivory Coast', 'Jamaica',
      'Japan', 'Jordan', 'Kazakhstan', 'Kenya', 'Kosovo', 'Kuwait',
      'Kyrgyzstan', 'Laos', 'Latvia', 'Lebanon', 'Lesotho', 'Liberia', 'Libya',
      'Liechtenstein', 'Lithuania', 'Luxembourg', 'Macau', 'Madagascar',
      'Malawi', 'Malaysia', 'Maldives', 'Mali', 'Malta', 'Mauritania',
      'Mauritius', 'Mexico', 'Moldova', 'Mongolia', 'Montenegro', 'Montserrat',
      'Morocco', 'Mozambique', 'Myanmar', 'Namibia', 'Nepal', 'Netherlands',
      'New Caledonia', 'New Zealand', 'Nicaragua', 'Niger', 'Nigeria',
      'North Korea', 'North Macedonia', 'Northern Ireland', 'Norway', 'Oman',
      'Pakistan', 'Palestine', 'Panama', 'Papua New Guinea', 'Paraguay', 'Peru',
      'Philippines', 'Poland', 'Portugal', 'Puerto Rico', 'Qatar', 'Romania',
      'Russia', 'Rwanda', 'Saint Kitts and Nevis', 'Saint Lucia',
      'Saint Vincent and the Grenadines', 'Samoa', 'San Marino',
      'Sao Tome and Principe', 'Saudi Arabia', 'Scotland', 'Senegal', 'Serbia',
      'Seychelles', 'Sierra Leone', 'Singapore', 'Slovakia', 'Slovenia',
      'Solomon Islands', 'Somalia', 'South Africa', 'South Korea', 'South Sudan',
      'Spain', 'Sri Lanka', 'Sudan', 'Suriname', 'Sweden', 'Switzerland',
      'Syria', 'Tahiti', 'Tajikistan', 'Tanzania', 'Thailand', 'Timor-Leste',
      'Togo', 'Tonga', 'Trinidad and Tobago', 'Tunisia', 'Turkey',
      'Turkmenistan', 'Turks and Caicos Islands', 'Uganda', 'Ukraine',
      'United Arab Emirates', 'United States', 'Uruguay', 'US Virgin Islands',
      'Uzbekistan', 'Vanuatu', 'Venezuela', 'Vietnam', 'Wales', 'Yemen',
      'Zambia', 'Zimbabwe'
    ];
    const fmtPct = value => `${(value * 100).toFixed(1)}%`;
    const esc = value => String(value).replace(/[&<>"']/g, char => ({
      '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
    }[char]));

    async function api(path, options = {}) {
      const response = await fetch(path, options);
      if (!response.ok) {
        const body = await response.text();
        throw new Error(body || `Request failed: ${response.status}`);
      }
      return response.json();
    }

    function renderError(target, error) {
      document.querySelector(target).innerHTML = `<span class="error">${esc(error.message)}</span>`;
    }

    async function loadRatings() {
      try {
        const rows = await api('/ratings');
        const sorted = rows.sort((a, b) => b.rating - a.rating);
        const teamNames = Array.from(new Set([
          ...COUNTRY_TEAMS,
          ...sorted.map(row => row.team)
        ])).sort((a, b) => a.localeCompare(b));
        document.querySelector('#team-options').innerHTML = teamNames.map(team => `
          <option value="${esc(team)}"></option>
        `).join('');
        document.querySelector('#ratings').innerHTML = `
          <table>
            <thead><tr><th>Team</th><th>Rating</th></tr></thead>
            <tbody>${sorted.map(row => `
              <tr><td>${esc(row.team)}</td><td>${Number(row.rating).toFixed(1)}</td></tr>
            `).join('')}</tbody>
          </table>`;
      } catch (error) {
        renderError('#ratings', error);
      }
    }

    async function loadBacktests() {
      try {
        const rows = await api('/backtests');
        document.querySelector('#backtests').innerHTML = rows.length ? `
          <table>
            <thead><tr><th>ID</th><th>Competition</th><th>Matches</th><th>Accuracy</th></tr></thead>
            <tbody>${rows.map(row => `
              <tr>
                <td>${row.id}</td>
                <td>${esc(row.competition || 'All')}</td>
                <td>${row.matches_tested}</td>
                <td>${fmtPct(row.accuracy)}</td>
              </tr>
            `).join('')}</tbody>
          </table>` : 'No backtest runs yet.';
      } catch (error) {
        renderError('#backtests', error);
      }
    }

    async function loadFixtures() {
      try {
        const data = await api('/fixtures/summary?upcoming_limit=12&recent_limit=2');
        const renderMatchRows = (rows, valueKey) => rows.map(row => `
          <tr>
            <td>${esc(row.date)}</td>
            <td>${esc(row.home_team)} vs ${esc(row.away_team)}</td>
            <td>${esc(row[valueKey] || '')}</td>
            <td>${esc(row.venue || '')}</td>
          </tr>
        `).join('');
        const renderCurrentRows = rows => rows.map(row => `
          <tr>
            <td>${esc(row.date)}</td>
            <td>${esc(row.home_team)} vs ${esc(row.away_team)}</td>
            <td>${esc(row.score || row.kickoff || row.status)}</td>
            <td>${esc(row.venue || '')}</td>
          </tr>
        `).join('');
        document.querySelector('#fixtures').innerHTML = `
          <h3 style="margin:0 0 8px;">Current Games</h3>
          ${data.current.length ? `
          <table>
            <thead><tr><th>Date</th><th>Match</th><th>Score</th><th>Venue</th></tr></thead>
            <tbody>${renderCurrentRows(data.current)}</tbody>
          </table>` : '<p class="muted">No games currently live.</p>'}

          <h3 style="margin:18px 0 8px;">Last Two Results</h3>
          ${data.recent_results.length ? `
          <table>
            <thead><tr><th>Date</th><th>Match</th><th>Score</th><th>Venue</th></tr></thead>
            <tbody>${renderMatchRows(data.recent_results, 'score')}</tbody>
          </table>` : '<p class="muted">No recent results found.</p>'}

          <h3 style="margin:18px 0 8px;">Upcoming Games</h3>
          ${data.upcoming.length ? `
          <table>
            <thead><tr><th>Date</th><th>Match</th><th>Kickoff</th><th>Venue</th></tr></thead>
            <tbody>${renderMatchRows(data.upcoming, 'kickoff')}</tbody>
          </table>` : '<p class="muted">No upcoming fixtures found.</p>'}
          <p class="muted" style="margin:10px 0 0;">Source: FOX Sports schedule and scores pages. Last refreshed: ${esc(data.generated_at || '')}</p>`;
      } catch (error) {
        renderError('#fixtures', error);
      }
    }

    document.querySelector('#predict-form').addEventListener('submit', async event => {
      event.preventDefault();
      const params = new URLSearchParams({
        home: document.querySelector('#home').value,
        away: document.querySelector('#away').value,
        competition: document.querySelector('#competition').value,
        neutral_site: document.querySelector('#neutral_site').checked
      });
      document.querySelector('#prediction').textContent = 'Calculating...';
      try {
        const data = await api(`/predict?${params}`);
        const probs = data.probabilities;
        document.querySelector('#prediction').innerHTML = `
          <h3 style="margin:0 0 8px;">${esc(data.home_team)} vs ${esc(data.away_team)}</h3>
          <div class="probabilities">
            <div class="metric"><span>Home win</span><strong>${fmtPct(probs.home_win)}</strong></div>
            <div class="metric"><span>Draw</span><strong>${fmtPct(probs.draw)}</strong></div>
            <div class="metric"><span>Away win</span><strong>${fmtPct(probs.away_win)}</strong></div>
          </div>
          <table>
            <thead><tr><th>Expected goals</th><th></th></tr></thead>
            <tbody>${Object.entries(data.expected_goals).map(([team, goals]) => `
              <tr><td>${esc(team)}</td><td>${Number(goals).toFixed(2)}</td></tr>
            `).join('')}</tbody>
          </table>
          <table style="margin-top:12px;">
            <thead><tr><th>Scoreline</th><th>Probability</th></tr></thead>
            <tbody>${data.top_scorelines.map(row => `
              <tr><td>${esc(row.score)}</td><td>${fmtPct(row.probability)}</td></tr>
            `).join('')}</tbody>
          </table>`;
      } catch (error) {
        renderError('#prediction', error);
      }
    });

    document.querySelector('#run-backtest').addEventListener('click', async () => {
      const competition = document.querySelector('#backtest-competition').value;
      document.querySelector('#backtest-result').textContent = 'Running backtest...';
      try {
        const data = await api(`/backtests?competition=${encodeURIComponent(competition)}`, { method: 'POST' });
        document.querySelector('#backtest-result').innerHTML = `
          <div class="probabilities">
            <div class="metric"><span>Matches</span><strong>${data.matches_tested}</strong></div>
            <div class="metric"><span>Accuracy</span><strong>${fmtPct(data.accuracy)}</strong></div>
            <div class="metric"><span>Log loss</span><strong>${Number(data.log_loss).toFixed(3)}</strong></div>
          </div>`;
        await loadBacktests();
      } catch (error) {
        renderError('#backtest-result', error);
      }
    });

    document.querySelector('#refresh-backtests').addEventListener('click', loadBacktests);
    document.querySelector('#refresh-fixtures').addEventListener('click', loadFixtures);
    loadRatings();
    loadBacktests();
    loadFixtures();
    window.setInterval(loadFixtures, 30000);
  </script>
</body>
</html>
        """
    )


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/fixtures")
def fixtures(limit: int = 12) -> list[dict[str, object]]:
    try:
        upcoming = fetch_upcoming_world_cup_fixtures(limit=max(1, min(limit, 50)))
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Could not fetch fixtures: {exc}") from exc
    return [fixture_to_dict(fixture) for fixture in upcoming]


@app.get("/fixtures/summary")
def fixture_summary(
    upcoming_limit: int = 12,
    recent_limit: int = 2,
) -> dict[str, object]:
    try:
        summary = fetch_world_cup_fixture_summary(
            upcoming_limit=max(1, min(upcoming_limit, 50)),
            recent_limit=max(1, min(recent_limit, 10)),
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Could not fetch fixtures: {exc}") from exc
    timezone_name = getenv("WORLDCUP_ENGINE_TIMEZONE", "Africa/Cairo")
    return {
        "generated_at": datetime.now(ZoneInfo(timezone_name)).isoformat(),
        "current": [fixture_to_dict(fixture) for fixture in summary["current"]],
        "upcoming": [fixture_to_dict(fixture) for fixture in summary["upcoming"]],
        "recent_results": [
            fixture_to_dict(fixture) for fixture in summary["recent_results"]
        ],
    }


@app.get("/predict")
def predict(
    home: str,
    away: str,
    competition: str = "World Cup",
    neutral_site: bool = True,
    session: Session = Depends(get_session),
) -> dict[str, object]:
    config = get_config()
    prediction = predict_match(
        session, home, away, competition, neutral_site, config, persist=False
    )
    return {
        "home_team": prediction.home_team,
        "away_team": prediction.away_team,
        "competition": prediction.competition,
        "neutral_site": prediction.neutral_site,
        "probabilities": prediction.probabilities,
        "expected_goals": {
            prediction.home_team: prediction.expected_home_goals,
            prediction.away_team: prediction.expected_away_goals,
        },
        "top_scorelines": [
            {
                "score": f"{score.home_goals}-{score.away_goals}",
                "home_goals": score.home_goals,
                "away_goals": score.away_goals,
                "probability": score.probability,
            }
            for score in prediction.top_scorelines
        ],
    }


@app.get("/teams/{team_name}/rating-history")
def rating_history(
    team_name: str,
    session: Session = Depends(get_session),
) -> list[dict[str, object]]:
    team = session.scalar(select(Team).where(Team.name == normalize_team_name(team_name)))
    if not team:
        raise HTTPException(status_code=404, detail="Team not found")
    rows = session.scalars(
        select(TeamRating)
        .where(TeamRating.team_id == team.id)
        .order_by(TeamRating.id)
    ).all()
    return [
        {
            "match_id": row.match_id,
            "date": row.match.date.isoformat(),
            "rating_before": row.rating_before,
            "rating_after": row.rating_after,
        }
        for row in rows
    ]


@app.get("/ratings")
def ratings(session: Session = Depends(get_session)) -> list[dict[str, object]]:
    config = get_config()
    teams = session.scalars(select(Team).order_by(Team.name)).all()
    return [
        {"team": team.name, "rating": latest_rating(session, team.name, config)}
        for team in teams
    ]


@app.get("/backtests")
def backtests(session: Session = Depends(get_session)) -> list[dict[str, object]]:
    runs = session.scalars(select(BacktestRun).order_by(BacktestRun.id.desc())).all()
    return [
        {
            "id": run.id,
            "competition": run.competition,
            "from_date": run.from_date.isoformat() if run.from_date else None,
            "to_date": run.to_date.isoformat() if run.to_date else None,
            "matches_tested": run.matches_tested,
            "accuracy": run.accuracy,
            "log_loss": run.log_loss,
            "brier_score": run.brier_score,
            "created_at": run.created_at.isoformat(),
        }
        for run in runs
    ]


@app.get("/backtests/{backtest_id}")
def backtest_detail(
    backtest_id: int,
    session: Session = Depends(get_session),
) -> dict[str, object]:
    run = session.get(BacktestRun, backtest_id)
    if not run:
        raise HTTPException(status_code=404, detail="Backtest not found")
    results = session.scalars(
        select(BacktestResult).where(BacktestResult.run_id == run.id).order_by(BacktestResult.id)
    ).all()
    return {
        "id": run.id,
        "competition": run.competition,
        "matches_tested": run.matches_tested,
        "accuracy": run.accuracy,
        "log_loss": run.log_loss,
        "brier_score": run.brier_score,
        "results": [
            {
                "match_id": result.match_id,
                "actual_outcome": result.actual_outcome,
                "predicted_outcome": result.predicted_outcome,
                "probabilities": {
                    "home_win": result.home_win_prob,
                    "draw": result.draw_prob,
                    "away_win": result.away_win_prob,
                },
                "correct": result.correct,
            }
            for result in results
        ],
    }


@app.post("/backtests")
def create_backtest(
    competition: str | None = "World Cup",
    session: Session = Depends(get_session),
) -> dict[str, object]:
    summary = run_backtest(session, get_config(), competition=competition)
    return {
        "id": summary.run_id,
        "matches_tested": summary.matches_tested,
        "accuracy": summary.accuracy,
        "log_loss": summary.log_loss,
        "brier_score": summary.brier_score,
        "exact_score_accuracy": summary.exact_score_accuracy,
        "top_3_scoreline_hit_rate": summary.top_3_scoreline_hit_rate,
        "home_goals_mae": summary.home_goals_mae,
        "away_goals_mae": summary.away_goals_mae,
        "total_goals_mae": summary.total_goals_mae,
        "scoreline_log_loss": summary.scoreline_log_loss,
        "calibration": summary.calibration,
    }
