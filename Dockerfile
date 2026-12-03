# Clinic API and voice worker share one image; compose runs them as two services.
FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PROJECT_ENVIRONMENT=/opt/venv
COPY --from=ghcr.io/astral-sh/uv:0.9.5 /uv /usr/local/bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project
COPY README.md ./
COPY src ./src
COPY scripts ./scripts
RUN uv sync --frozen --no-dev && /opt/venv/bin/python -m clinic_agent.agent download-files
ENV PATH=/opt/venv/bin:$PATH LOG_DIR=/data/logs CLINIC_DB=/data/clinic.db
