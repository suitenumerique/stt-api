# STT API

FastAPI speech-to-text API using the **pyannoteAI Local** SDK for
diarization and an external **vLLM** deployment of NVIDIA Nemotron 3.5 Transcribe for speech recognition. The API returns the segment and word format used by
[meet-whisperx](https://github.com/suitenumerique/meet-whisperx).

## Development

Run the development checks with Docker and Make.

```bash
make check
```

Use `make lint` for Ruff lint and format checks or `make test` for pytest.
These targets build the `local-dev` image and run the checks in containers.
The default tests use doubles for the pyannoteAI SDK and the Nemotron HTTP
endpoint. They run on CPU with public dependencies.

## Deployment

The [deployment guide](docs/deployment.md) covers GPU Docker setup, staging
the air-gapped pyannote packages, vLLM configuration, and the smoke test. The API
listens on port 8000 by default and serves interactive documentation at
<http://localhost:8000/docs>.

## API

Protected routes use `Authorization: Bearer <API_KEY>`.

| Method | Path | Behavior |
| ------ | ---- | -------- |
| POST | `/v1/audio/transcriptions` | Transcribe and diarize an audio upload |
| GET | `/v1/models` | List the configured transcription model |
| GET | `/v1/models/{model}` | Retrieve the configured model |
| GET | `/health` | Public health check, empty 200 response |
| GET | `/info` | Public application name and version |

Send `file` and any options as fields in the `multipart/form-data` request body.

| Purpose | Body fields |
| ------- | ----------- |
| Audio upload (required) | `file` |
| Transcription (Nemotron) | `transcription_model`, `transcription_language`, `transcription_prompt`, `transcription_word_timestamps`, plus the generation settings below |
| Diarization (Pyannote) | `diarization_num_speakers`, `diarization_min_speakers`, `diarization_max_speakers`, `diarization_vad_sensitivity`, `diarization_crosstalk_sensitivity`, `diarization_verbose` |

Existing callers should update their form field names to the prefixed names
above. The server ignores the previous unprefixed fields.

```bash
curl http://localhost:8000/v1/audio/transcriptions \
  -H 'Authorization: Bearer local-development-key' \
  -F 'file=@sample.wav' \
  -F 'transcription_language=fr' \
  -F 'diarization_num_speakers=2'
```

Missing files return 422. Empty uploads return 400. Missing or invalid
credentials return 403.

When using the OpenAI Python SDK, put the prefixed options in `extra_body`,
for example `extra_body={"transcription_language": "fr", "diarization_num_speakers": 2}`.
The SDK still requires its own `model` argument. To select a model on this
server, send `transcription_model` in `extra_body`.

### Transcription (Nemotron)

Omit `transcription_language` for automatic detection. Unsupported language hints return
400. If you send `transcription_model`, use the ID returned by `/v1/models`. Unknown
models return 404.

Send an optional `transcription_prompt` to replace the default transcription instructions
for every audio clip, for example
`-F 'transcription_prompt=Transcrivez mot à mot. Le nom du projet est La Suite numérique.'`.
Use the language of the audio. If you also pass `transcription_language`, the API appends
that language hint to the prompt. An omitted or empty prompt uses the default.

Optional Nemotron generation settings apply to each audio clip. Omit them to
use the defaults.

| Body field | Default | Accepted values |
| ---------- | ------- | --------------- |
| `transcription_temperature` | `0` | 0 to 2 |
| `transcription_top_p` | `1` | Greater than 0 and at most 1 |
| `transcription_seed` | `0` | Signed 64-bit integer |
| `transcription_max_tokens` | `2048` | Positive integer, measured in output tokens per clip |

With `transcription_word_timestamps=true` (the default), the response contains `segments` with `start`, `end`, `text`, `words`, and
`speaker`. The flat `word_segments` list contains `word`, `start`, `end`,
`score`, and `speaker`. Each word is assigned to one native speaker turn
using speaker and timestamp information. Native turn text and boundaries are
retained. `score` is `null` when unavailable.

Send `-F 'transcription_word_timestamps=false'` to skip CTC alignment and get the raw clip
transcripts joined in the order pyannote supplies them. The response includes
a top-level `text` field and empty `segments` and `word_segments` lists.
Pyannote still prepares the audio.

Nemotron splits audio into clips of `NEMOTRON_MAX_CLIP_SECONDS`, with a
shorter final clip when needed.

### Diarization (Pyannote)

Set `diarization_num_speakers` for an exact speaker count. To constrain a range, set
`diarization_min_speakers`, `diarization_max_speakers`, or both. Omit all three to let Pyannote
estimate the count automatically. Counts must be positive integers.
Combining an exact count with a bound or setting the minimum above the
maximum returns 400.

PyannoteAI Local 4.2.0 supports these additional request options:

| Body field | SDK default | Purpose |
| ---------- | ----------- | ------- |
| `diarization_vad_sensitivity` | `0.0` | Speech detection sensitivity from `-5.0` to `5.0`. Higher values detect more speech. |
| `diarization_crosstalk_sensitivity` | `0.0` | Overlapping speech detection sensitivity from `-5.0` to `5.0`. Higher values detect more overlap. |
| `diarization_verbose` | `false` | Enable verbose SDK output in the server logs. |

Omitted fields use the mounted SDK's defaults. Pipeline mode and batch size
are set at startup through `DIARIZATION_MODE` and `DIARIZATION_BATCH_SIZE`.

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
| `NEMOTRON_CONCURRENT_CLIPS` | `1` | Maximum in-flight vLLM requests per pyannote audio group |
| `NEMOTRON_TIMEOUT_SECONDS` | `300` | HTTP timeout in seconds for each Nemotron request phase. Must be positive and finite |
| `PYANNOTE_API_TOKEN` | Unset | Set explicitly to an empty value for air-gapped SDK builds that require the token argument |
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

## Releases

With `uv` installed, run `./bin/prepare-release.sh 0.1.1`, replacing `0.1.1`
with the intended version. The script updates `pyproject.toml` and `uv.lock`.
Review and commit both files. After the release commit lands on `main`, push a
matching tag such as `v0.1.1` to trigger the Docker image workflow.

## Contributing

Follow the [La Suite contribution guidelines](https://suitenumerique.gitbook.io/handbook).
Commit titles follow `<gitmoji>(<scope>) <subject>` as configured in `.gitlint`.
