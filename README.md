# worldcup-forecast-engine

`worldcup-forecast-engine` is a local Python forecasting engine for international football matches, focused on World Cup-style team-level prediction.

It takes historical match results, builds Elo-style national-team ratings, converts team strength into expected goals, models scorelines with Poisson distributions, and evaluates predictions with walk-forward backtesting.

## What v1 Supports

- CSV ingestion for historical international match results.
- Automatic download of a real public international-results dataset on first Docker startup.
- Team normalization and duplicate match avoidance.
- SQLite persistence by default.
- Elo-style team ratings with home advantage and neutral-site handling.
- Expected-goals estimates from rating differences and recent team goals.
- Team-level attack, defense, tempo, competition-baseline, and shrinkage features for expected goals.
- Poisson scoreline modeling from 0-0 through 5-5 by default.
- Result probabilities for home win, draw, and away win.
- Exact-score backtest metrics.
- Walk-forward backtesting without future data leakage.
- CLI commands through `worldcup-engine`.
- FastAPI JSON endpoints.
- A small browser GUI served by the API container.

## What v1 Does Not Support

This version intentionally does not implement player stats, injuries, lineup chemistry, betting odds, xG data, dashboards, or advanced machine learning. It does not call external prediction APIs. Scraping/download support is limited to public match-result and fixture/scores pages.

## Data Format

CSV input must include:

```csv
date,competition,season,home_team,away_team,home_goals,away_goals,neutral_site
```

Rules:

- `date` must be parseable as an ISO-style date.
- `competition` can be values such as `World Cup`, `World Cup Qualifier`, `Euro`, `Copa America`, `AFCON`, `Asian Cup`, `Friendly`, or `Nations League`.
- `season` can be a year or tournament cycle.
- `neutral_site` accepts boolean-like values: `true/false`, `1/0`, `yes/no`.
- Rows with missing teams or scores are rejected.
- Duplicate matches are skipped.

## Run With Docker Compose

From the repository root:

```bash
cd worldcup-forecast-engine
docker compose up --build
```

Leave this process running while you work. Docker Compose mounts `./src` into the container and runs Uvicorn with `--reload`, so Python/HTML changes under `src/` are picked up automatically. Refresh the browser after the server reloads.

After the first build, use this for normal runs:

```bash
docker compose up
```

Use `docker compose up --build` again only after changing Docker/image inputs such as `Dockerfile`, `pyproject.toml`, dependencies, or `docker-compose.yml`.

Open the GUI in your browser:

```text
http://localhost:8000
```

The root endpoint `/` redirects to `/app`, so either of these URLs works:

```text
http://localhost:8000
http://localhost:8000/app
```

Run in the background instead:

```bash
docker compose up --build -d
```

View logs:

```bash
docker compose logs -f api
```

Stop the app:

```bash
docker compose down
```

On startup, the container creates the SQLite tables, downloads the real international match-results dataset to `data/international_results.csv` if it is not already present, and ingests it when the database has no matches yet. If the real dataset cannot be downloaded, it falls back to `data/sample_matches.csv`.

The real dataset is `martj42/international_results`, a public CSV of men's full international results from 1872 onward:

```text
https://github.com/martj42/international_results
```

Docker Compose stores SQLite at:

```text
data/worldcup_engine.db
```

Reset the local database and re-ingest the real dataset:

```bash
docker compose down
rm -f data/worldcup_engine.db
docker compose up
```

Run CLI commands inside the Docker image:

```bash
docker compose run --rm api worldcup-engine ratings
docker compose run --rm api worldcup-engine download-data
docker compose run --rm api worldcup-engine ingest data/international_results.csv
docker compose run --rm api worldcup-engine predict --home France --away Argentina --competition "World Cup" --neutral-site true
docker compose run --rm api worldcup-engine backtest --competition "World Cup" --from-date 2018-01-01 --to-date 2022-12-31
```

## Local Development

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

For now, the app is intended to be accessed through Docker Compose. The local development setup is only for tests and code changes.

## GUI

The browser interface supports:

- Match prediction for two national teams.
- Home/draw/away probabilities.
- Expected goals.
- Most likely scorelines.
- Current, upcoming, and recent World Cup games from a scraped public schedule page.
- Current team ratings.
- Running and listing backtests.

## CLI Examples

```bash
docker compose run --rm api worldcup-engine download-data
docker compose run --rm api worldcup-engine ingest data/international_results.csv
docker compose run --rm api worldcup-engine ratings
docker compose run --rm api worldcup-engine predict --home France --away Argentina --competition "World Cup" --neutral-site true
docker compose run --rm api worldcup-engine backtest --competition "World Cup" --from-date 2018-01-01 --to-date 2022-12-31
```

These commands run inside the same Docker image used by the web app.

## API Examples

Endpoints:

```http
GET /
GET /app
GET /health
GET /fixtures
GET /fixtures/summary
GET /predict?home=France&away=Argentina&competition=World%20Cup&neutral_site=true
GET /teams/France/rating-history
GET /ratings
GET /backtests
GET /backtests/1
POST /backtests?competition=World%20Cup
```

## Backtesting

Backtesting is walk-forward. For each match in chronological order, the engine predicts using only ratings created from earlier matches, records the predicted probabilities, compares them to the actual result, then updates ratings with the real match.

This avoids data leakage: a match is never predicted using future results.

Reported metrics:

- Accuracy.
- Multiclass log loss.
- Three-class Brier score.
- Calibration buckets based on predicted confidence.
- Exact score accuracy.
- Top-3 scoreline hit rate.
- Home, away, and total goals MAE.
- Scoreline log loss.

## Model Explanation

The rating model is Elo-style:

- Default team rating: `1500`.
- Configurable K-factor.
- Configurable home advantage.
- Neutral-site matches do not apply home advantage.
- Wins, draws, and losses update both teams chronologically.

Prediction converts adjusted Elo difference into expected goals, blends in recent team goals when available, and combines team-level attack, defense, and tempo profiles with a competition scoring baseline. Team goal profiles use sample-size shrinkage so sparse teams are pulled toward global averages.

The expected-goals estimates feed a Poisson score matrix. The modeled score range defaults to `0..5`, and result probabilities are normalized over that modeled range.

## Limitations

This is a deliberately simple v1 model. It is useful for local experimentation and software structure, not production-grade forecasting. It does not know player availability, tactical context, travel effects, squad strength, betting market information, or true xG quality.

The included `data/sample_matches.csv` is fake and exists only as a fallback/demo file. The normal Docker path uses the real public international-results dataset.

## Future Improvements

- real international match dataset
- team strength decay over time
- competition weighting
- player availability
- squad strength
- injury adjustments
- lineup-based prediction
- xG-based modeling
- odds comparison
- dashboard
