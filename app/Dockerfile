# syntax=docker/dockerfile:1
ARG PYTHON_VERSION=3.13.18

FROM ghcr.io/astral-sh/uv:0.13.8 AS uv

FROM python:${PYTHON_VERSION}-slim-bookworm AS local-dev

COPY --from=uv /uv /usr/local/bin/uv
ENV PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app
COPY pyproject.toml uv.lock ./

# Install FFmpeg for local runs.
RUN apt-get update && \
    apt-get install -y --no-install-recommends ffmpeg && \
    rm -rf /var/lib/apt/lists/*

# Include the lint and test tools used by the Makefile.
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-build --group dev

COPY ./app ./app
COPY ./gitlint ./gitlint
COPY logging-config.yaml ./

EXPOSE 8000
CMD ["python", "-m", "app.main"]


FROM nvidia/cuda:13.0.2-cudnn-runtime-ubuntu24.04 AS runtime

ENV PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH"

# Allow security upgrades to install new dependencies without removing packages.
RUN apt-get update && \
    DEBIAN_FRONTEND=noninteractive apt-get -y --with-new-pkgs upgrade && \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        ca-certificates \
        ffmpeg && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app


FROM runtime AS builder

ARG PYTHON_VERSION
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_PYTHON_INSTALL_DIR=/opt/python \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

# uv installs the API dependencies, so omit the bundled pip and its vendored code.
RUN uv python install --no-bin "${PYTHON_VERSION}" && \
    uv pip uninstall --break-system-packages \
        --python "$(uv python find --managed-python "${PYTHON_VERSION}")" pip

COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-build --no-dev --no-editable \
        --managed-python --python "${PYTHON_VERSION}"


# Keep production last so it is the default build target.
FROM runtime AS production

# The virtual environment links to the managed interpreter by absolute path.
COPY --from=builder /opt/python /opt/python
COPY --from=builder /app/.venv /app/.venv

ARG DOCKER_USER=1000
# Free UID 1000 for the runtime user when the CUDA base ships an ubuntu account.
RUN if id ubuntu >/dev/null 2>&1; then userdel ubuntu; fi && \
    groupadd --system stt && \
    useradd --uid "${DOCKER_USER}" --gid stt --create-home stt

COPY --exclude=tests --exclude=tests_with_gpu ./app ./app
COPY pyproject.toml logging-config.yaml ./

USER stt
EXPOSE 8000
CMD ["python", "-m", "app.main"]
