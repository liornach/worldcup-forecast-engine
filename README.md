# worldcup-forecast-engine

`worldcup-forecast-engine` is a local Python forecasting engine for international football matches, focused on World Cup-style team-level prediction.

It takes historical match results, builds Elo-style national-team ratings, converts team strength into expected goals, models scorelines with Poisson distributions, and evaluates predictions with walk-forward backtesting.

## What v1 Supports

- CSV ingestion for historical international match results.
- Team normalization and duplicate match avoidance.
- SQLite persistence by default.
- Elo-style team ratings with home advantage and neutral-site handling.
- Expected-goals estimates from rating differences and recent team goals.
- Poisson scoreline modeling from 0-0 through 5-5 by default.
- Result probabilities for home win, draw, and away win.
- Walk-forward backtesting without future data leakage.
- CLI commands through `worldcup-engine`.
- FastAPI JSON endpoints.
- A small browser GUI served by the API container.

## What v1 Does Not Support

This version intentionally does not implement player stats, injuries, lineup chemistry, betting odds, xG data, scraping, dashboards, or advanced machine learning. It does not call external prediction APIs.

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

On startup, the container creates the SQLite tables and loads `data/sample_matches.csv` if the database has no matches yet. Docker Compose stores SQLite at:

```text
data/worldcup_engine.db
```

Reset the local demo database:

```bash
docker compose down
rm -f data/worldcup_engine.db
docker compose up --build
```

Run CLI commands inside the Docker image:

```bash
docker compose run --rm api worldcup-engine ratings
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
- Current team ratings.
- Running and listing backtests.

## CLI Examples

```bash
docker compose run --rm api worldcup-engine ingest data/sample_matches.csv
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

## Model Explanation

The rating model is Elo-style:

- Default team rating: `1500`.
- Configurable K-factor.
- Configurable home advantage.
- Neutral-site matches do not apply home advantage.
- Wins, draws, and losses update both teams chronologically.

Prediction converts adjusted Elo difference into expected goals, blends in recent team goals when available, then builds a Poisson score matrix. The modeled score range defaults to `0..5`, and result probabilities are normalized over that modeled range.

## Limitations

This is a deliberately simple v1 model. It is useful for local experimentation and software structure, not production-grade forecasting. It does not know player availability, tactical context, travel effects, squad strength, betting market information, or true xG quality.

The included sample data is fake and exists only to demonstrate ingestion, prediction, and backtesting.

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
