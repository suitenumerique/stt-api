# STT API

FastAPI speech-to-text API following the structure and custom API contract of
[meet-whisperx](https://github.com/suitenumerique/meet-whisperx).

**Inference is currently mocked.** Every nonempty upload returns the same
`Mock transcription.` segment with synthetic word timings and speaker labels.
Audio is not decoded, language hints do not affect the result, and no model is
downloaded. No GPU, Hugging Face token, or inference libraries are required.

## Development

Requires Python 3.14.10+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --locked --group dev
cp .env.example .env
RELOAD=true uv run python -m app.main
```

The API listens on port 8000. Interactive documentation is at
<http://localhost:8000/docs>.

```bash
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run pre-commit install
```

Dependencies are pinned in `pyproject.toml` and resolved in `uv.lock`. After
changing dependencies, run `uv lock` and commit both files. The `dev` group
contains development tools; production installs only runtime dependencies.

## API

Protected routes use `Authorization: Bearer <API_KEY>`.

| Method | Path | Behavior |
| ------ | ---- | -------- |
| POST | `/v1/audio/transcriptions` | Multipart `file`, optional `model` and `language` |
| GET | `/v1/models` | List the configured model |
| GET | `/v1/models/{model}` | Retrieve the configured model; unknown IDs return 404 |
| GET | `/health` | Public health check, empty 200 response |
| GET | `/info` | Public application name, version, and mock inference flag |

```bash
curl http://localhost:8000/v1/audio/transcriptions \
  -H 'Authorization: Bearer local-development-key' \
  -F 'file=@sample.wav' \
  -F 'model=mock-stt' \
  -F 'language=fr'
```

Transcriptions return `segments` (each with `start`, `end`, `text`, `words`, and
`speaker`) and a flat `word_segments` list. Words include `word`, `start`, `end`,
`score`, and `speaker`. This matches Meet WhisperX's custom response, which is
not the OpenAI transcription response format. `response_format`, streaming,
translation, and real alignment/diarization are not implemented.

Missing files return 422; empty uploads and unsupported language hints return
400; unknown models return 404; missing or invalid credentials return 403.

## Configuration

Settings are read from environment variables and `.env`; environment variables
take precedence.

| Variable | Default | Purpose |
| -------- | ------- | ------- |
| `API_KEY` | Required | Bearer token; explicitly empty disables authentication |
| `TRANSCRIBE_MODEL` | `mock-stt` | Model identifier advertised and accepted by the API |
| `SUPPORTED_LANGUAGES` | `["en","fr","nl","de"]` | Accepted mock language hints, as a JSON list |
| `PORT` | `8000` | Server port |
| `RELOAD` | `false` | Development auto-reload |
| `ROOT_PATH` | Empty | Path prefix for reverse proxy deployments |
| `LOGGING_CONFIG` | `logging-config.yaml` | Uvicorn logging configuration |
| `DEBUG` | `false` | Debug logging |
| `TIMEOUT_KEEP_ALIVE` | `60` | HTTP keep-alive timeout in seconds |

## Container and CI

```bash
docker build -f app/Dockerfile --target production -t stt-api .
docker run --rm --env-file .env -p 8000:8000 stt-api
```

The container uses Python 3.14.10, locked production dependencies, and a non-root
user. GitHub Actions follows Meet WhisperX's shared `suitenumerique/ci`
workflows for Ruff, project quality, workflow security, and Docker publication,
plus a CPU-only pytest job. Docker builds run on pull requests; pushes to `main`,
`v*` tags, and manual runs publish `lasuite/stt-api` using the repository secrets
`DOCKER_HUB_USER` and `DOCKER_HUB_PASSWORD`.

Code lives in `app/endpoints`, `app/schemas`, `app/services`, and `app/utils`.
The mock implementation is isolated in `app/services/transcription.py` for the
next model integration commit. Contract tests live in `app/tests`.

## Contributing

Follow the [La Suite contribution guidelines](https://suitenumerique.gitbook.io/handbook).
Commit titles follow `<gitmoji>(<scope>) <subject>` as configured in `.gitlint`.
