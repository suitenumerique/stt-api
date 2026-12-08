# syntax=docker/dockerfile:1
FROM python:3.13.18-slim-bookworm AS base

COPY --from=ghcr.io/astral-sh/uv:0.13.8 /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy
COPY pyproject.toml uv.lock ./

FROM base AS builder
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-build --no-dev --no-editable

FROM base AS local-dev

ENV PYTHONUNBUFFERED=1 PATH="/app/.venv/bin:$PATH"
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-build --group dev
COPY ./app ./app
COPY ./gitlint ./gitlint
COPY logging-config.yaml ./
EXPOSE 8000
CMD ["python", "-m", "app.main"]

# Keep production last so builds without --target still publish the runtime image.
FROM nvidia/cuda:13.0.2-cudnn-runtime-ubuntu24.04 AS production

ENV PYTHONUNBUFFERED=1 PATH="/app/.venv/bin:$PATH"
# Python is built against Debian bookworm's older glibc, compatible with Ubuntu 24.04.
COPY --from=builder /usr/local/bin/python3.13 /usr/local/bin/python3.13
COPY --from=builder /usr/local/lib/libpython3.13.so* /usr/local/lib/
COPY --from=builder /usr/local/lib/python3.13 /usr/local/lib/python3.13
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg ca-certificates libexpat1 libffi8 libbz2-1.0 liblzma5 libsqlite3-0 \
    && rm -rf /var/lib/apt/lists/* && ldconfig
ARG DOCKER_USER=1000
# The CUDA Ubuntu base includes a user with UID 1000.
RUN if id ubuntu >/dev/null 2>&1; then userdel ubuntu; fi && \
    groupadd --system stt && \
    useradd --uid ${DOCKER_USER} --gid stt --create-home stt
WORKDIR /app
COPY --from=builder /app/.venv /app/.venv
COPY --exclude=tests --exclude=tests_with_gpu ./app ./app
COPY logging-config.yaml ./
RUN ln -s python3.13 /usr/local/bin/python3
USER stt
EXPOSE 8000
CMD ["python3.13", "-m", "app.main"]
