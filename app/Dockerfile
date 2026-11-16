FROM python:3.14.10-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:0.13.8 /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-build --no-dev --no-editable

FROM python:3.14.10-slim AS production

ENV PYTHONUNBUFFERED=1 PATH="/app/.venv/bin:$PATH"
ARG DOCKER_USER=1000
RUN groupadd --gid ${DOCKER_USER} stt && \
    useradd --uid ${DOCKER_USER} --gid stt --create-home stt
WORKDIR /app
COPY --from=builder /app/.venv /app/.venv
COPY ./app ./app
COPY logging-config.yaml ./
USER stt
EXPOSE 8000
CMD ["python", "-m", "app.main"]
