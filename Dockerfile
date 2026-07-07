FROM python:3.11-slim

WORKDIR /app
COPY pyproject.toml README.md ./
RUN python - <<'PY' && pip install --no-cache-dir -r /tmp/requirements.txt
import tomllib
from pathlib import Path

project = tomllib.loads(Path("pyproject.toml").read_text())
Path("/tmp/requirements.txt").write_text(
    "\n".join(project["project"]["dependencies"]) + "\n"
)
PY
COPY src ./src
COPY data ./data
RUN pip install --no-cache-dir --no-deps .

EXPOSE 8000
CMD ["uvicorn", "worldcup_engine.api:app", "--host", "0.0.0.0", "--port", "8000"]
