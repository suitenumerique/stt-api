# STT API

FastAPI speech-to-text API using a mounted **pyannoteAI Local** SDK for
diarization and an external **vLLM** deployment of NVIDIA Nemotron 3.5 Transcribe for speech recognition. The API returns the segment and word format used by
[meet-whisperx](https://github.com/suitenumerique/meet-whisperx).

## Development

Requires [uv](https://docs.astral.sh/uv/) and Python 3.13, which is also the
Python version used by the production container and mounted SDK.

```bash
uv sync --locked --no-build --python 3.13
uv run --locked pytest
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked pre-commit install
```

The default tests use doubles for the pyannoteAI SDK and the Nemotron HTTP
endpoint. They run on CPU with public dependencies.

## Deployment

The [deployment guide](docs/deployment.md) covers the air-gapped pyannote
mount, the PoC's vLLM configuration, and the real-world smoke test. The API
listens on port 8000 by default and serves interactive documentation at
<http://localhost:8000/docs>.

## API

Protected routes use `Authorization: Bearer <API_KEY>`.

| Method | Path | Behavior |
| ------ | ---- | -------- |
| POST | `/v1/audio/transcriptions` | Multipart `file`, optional `model`, `language`, `prompt`, `word_timestamps`, `num_speakers`, `min_speakers`, and `max_speakers` |
| GET | `/v1/models` | List the configured transcription model |
| GET | `/v1/models/{model}` | Retrieve the configured model |
| GET | `/health` | Public health check, empty 200 response |
| GET | `/info` | Public application name and version |

```bash
curl http://localhost:8000/v1/audio/transcriptions \
  -H 'Authorization: Bearer local-development-key' \
  -F 'file=@sample.wav' \
  -F 'language=fr'
```

Omit `language` for automatic detection. If you send `model`, use the ID
returned by `/v1/models`. Missing files return 422. Empty uploads and
unsupported language hints return 400. Unknown models return 404. Missing or
invalid credentials return 403.

Send an optional `prompt` to replace the default transcription instructions
for every audio clip, for example
`-F 'prompt=Transcrivez mot à mot. Le nom du projet est La Suite numérique.'`.
Use the language of the audio. If you also pass `language`, the API appends
that language hint to the prompt. An omitted or empty prompt uses the default.

Set `num_speakers` for an exact speaker count, for example
`-F 'num_speakers=2'`. To constrain a range, set `min_speakers`,
`max_speakers`, or both. All three default to `None`, which lets pyannote
estimate the count automatically. Counts must be positive integers.
Combining an exact count with a bound or setting the minimum above the
maximum returns 400.

With `word_timestamps=true` (the default), the response contains `segments` with `start`, `end`, `text`, `words`, and
`speaker`. The flat `word_segments` list contains `word`, `start`, `end`,
`score`, and `speaker`. Each word is assigned to one native speaker turn
using speaker and timestamp information. Native turn text and boundaries are
retained. `score` is `null` when unavailable.

Send `-F 'word_timestamps=false'` to skip CTC alignment and get the raw clip
transcripts joined in the order pyannote supplies them. The response includes
a top-level `text` field and empty `segments` and `word_segments` lists.
Pyannote still prepares the audio and supplies cut points.

When more audio remains than fits in a single clip, the API chooses the
latest pyannote cut in the final 15% of the allowed window. If that window
has no cut point, the API splits at the configured maximum duration.

## Configuration

Environment variables override `.env` values.

| Variable | Default | Purpose |
| -------- | ------- | ------- |
| `API_KEY` | Required | Bearer token. Set an empty value to disable authentication |
| `NEMOTRON_BASE_URL` | Required at startup | External vLLM API base URL |
| `NEMOTRON_API_KEY` | Empty | Optional bearer token for vLLM |
| `TRANSCRIBE_MODEL` | `nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-FP8` | vLLM served model name |
| `DIARIZATION_BATCH_SIZE` | `8` | Pyannote batch size, minimum 8 |
| `NEMOTRON_MAX_CLIP_SECONDS` | `300` | Maximum audio seconds per vLLM request, minimum 1 |
| `DIARIZATION_MODE` | `accuracy` | `accuracy`, `balance`, or `speed` |
| `SUPPORTED_LANGUAGES` | `["en","fr","nl","de"]` | Accepted language hints, as a JSON list |
| `PORT` | `8000` | Server port |
| `RELOAD` | `false` | Development auto-reload |
| `ROOT_PATH` | Empty | Path prefix for reverse proxy deployments |
| `LOGGING_CONFIG` | `logging-config.yaml` | Uvicorn logging configuration |
| `DEBUG` | `false` | Debug logging |
| `TIMEOUT_KEEP_ALIVE` | `60` | HTTP keep-alive timeout in seconds |

## CI

CI runs Ruff, CPU-only pytest, and container scanning. Pushes to `main`, tags
matching `v*`, and manual runs publish `lasuite/stt-api` using `DOCKER_HUB_USER`
and `DOCKER_HUB_PASSWORD`.

## Contributing

Follow the [La Suite contribution guidelines](https://suitenumerique.gitbook.io/handbook).
Commit titles follow `<gitmoji>(<scope>) <subject>` as configured in `.gitlint`.
