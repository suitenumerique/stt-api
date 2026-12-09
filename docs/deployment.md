# Deploy with air-gapped pyannote and external vLLM

## Prepare the pyannote packages

Follow pyannoteAI's instructions to obtain the air-gapped Local SDK and
`pyannoteai-stt`. The tested versions are Local 4.2.0 and STT 0.2.1.
Install both with their dependencies, including Local's `io` extra, into a
fresh directory readable by the API container (UID 1000 by default). Use
Linux x86_64 wheels compatible with Python 3.13.

For example, with the vendor and dependency wheels in `/srv/stt/wheelhouse`:

```bash
uv pip install --python 3.13 --target /srv/stt/pyannote-packages \
  --offline --no-index --find-links /srv/stt/wheelhouse --only-binary=:all: \
  'pyannoteai-local[io]==4.2.0' 'pyannoteai-stt==0.2.1'
```

## Run the Nemotron FP8 PoC on vLLM

On the vLLM host, use the CUDA 13 toolkit with `nvcc` on `PATH`,
vLLM 0.32.0, and the NeMo Speech plugin. Allow about 100 GB of disk space.
NVIDIA's environment instructions include the GPU requirements and checkpoint
setup. [NVIDIA model card](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-FP8#environment-setup)

```bash
git clone https://github.com/NVIDIA-NeMo/Speech.git nemo-speech
cd nemo-speech
uv venv --python 3.13 .venv
UV_PROJECT_ENVIRONMENT="$PWD/.venv" uv sync \
  --locked --extra asr --extra vllm --no-install-project
uv pip install --python .venv/bin/python --no-deps \
  -e . 'av==19.0.2' 'opencv-python-headless==5.0.0.93'
source .venv/bin/activate
nvcc --version
vllm --version
vllm download-kernels
hf download nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-FP8 \
  --local-dir ./NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-FP8
```

This is the PoC serving profile with a five-minute audio limit. The V1 runner,
NeMo middleware, and per-request multimodal options enable CTC word timestamps.

```bash
export VLLM_PLUGINS=nemo_speechlm
export VLLM_USE_V2_MODEL_RUNNER=0
export VLLM_DISABLED_KERNELS=FlashInferFP8ScaledMMLinearKernel
vllm serve ./NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-FP8 \
  --host 127.0.0.1 --port 8000 \
  --served-model-name nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-FP8 \
  --trust-remote-code --dtype bfloat16 --kv-cache-dtype auto \
  --gpu-memory-utilization 0.85 --max-model-len 8192 \
  --max-num-seqs 16 --max-num-batched-tokens 4096 \
  --enable-chunked-prefill --no-enable-prefix-caching \
  --mamba-backend triton --mamba-cache-mode none \
  --mm-processor-cache-gb 0 --no-async-scheduling \
  --limit-mm-per-prompt '{"audio":{"count":1,"length":4800000}}' \
  --speculative-config '{"method":"mtp","num_speculative_tokens":8}' \
  --reasoning-parser nemotron_v3 --trust-request-mm-kwargs \
  --middleware nemo.collections.speechlm2.vllm.salm.ctc_serving.ctc_timestamp_middleware
```

Set `--host` and `--port` so the API can reach vLLM. If the processes share a
host, give them different ports. If they share a GPU, leave VRAM for pyannote
when setting vLLM's memory and concurrency limits.

Configure `NEMOTRON_BASE_URL` with the reachable URL including `/v1` and set
`TRANSCRIBE_MODEL` to the vLLM served model name. Set `NEMOTRON_API_KEY` if
vLLM requires a bearer token. Keep `NEMOTRON_MAX_CLIP_SECONDS` within the
server's audio limit. The `audio.length` value is measured in samples at
16 kHz, so 300 seconds requires 4,800,000 samples. Also check the server's
decode and context limits if increasing the clip duration. vLLM schedules and
batches incoming requests. `NEMOTRON_CONCURRENT_CLIPS` controls how many clips
the API sends concurrently within each pyannote audio group. The default is
`1`. The API returns results in clip order. Measure GPU memory and output
differences before increasing concurrency on a shared GPU.

## Run the API container

### Build the image and verify GPU access

Run the Docker commands from the repository root. Install the NVIDIA driver and
Container Toolkit on the Docker host. The examples use Docker's CDI device
support. [NVIDIA Container Toolkit setup](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)

```bash
docker build -f app/Dockerfile --target production -t stt-api:local .
docker run --rm --device nvidia.com/gpu=all --entrypoint nvidia-smi stt-api:local -L
```

You can bake the staged packages into a local image using
[Dockerfile.pyannote](../app/Dockerfile.pyannote). The named build context is
the installed package directory. The image copies it to `/opt/pyannote`
and sets `PYTHONPATH` accordingly. Keep download credentials out of the named
context.

```bash
docker build -f app/Dockerfile.pyannote \
  --build-context pyannote_packages=/srv/stt/pyannote-packages \
  -t stt-api:pyannote .
```

### Connect the API to vLLM

For vLLM listening on `127.0.0.1:8000` on the Docker host, use host networking
and bind the STT API to `127.0.0.1:8001`. Set these values in `.env` for a local
test. Replace the example bearer token for a shared deployment.

```dotenv
API_KEY=local-development-key
NEMOTRON_BASE_URL=http://127.0.0.1:8000/v1
TRANSCRIBE_MODEL=nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-FP8
PYANNOTE_API_TOKEN=
```

An explicit empty `PYANNOTE_API_TOKEN` supplies the runtime argument required
by the tested Local wheel in air-gapped mode. Omit the setting for SDK builds
whose `Pipeline` constructor takes no token argument. Use the vendor download
credential only during package staging. Mount any separate model or license
files at the paths specified by your SDK.

Start the image with the packages baked in.

```bash
docker run --rm --network host --device nvidia.com/gpu=all --env-file .env \
  --entrypoint /app/.venv/bin/uvicorn stt-api:pyannote \
  app.main:create_app --factory --host 127.0.0.1 --port 8001 \
  --log-config /app/logging-config.yaml
```

For package updates independent of the image, start the base image with a
read-only mount instead.

```bash
docker run --rm --network host --device nvidia.com/gpu=all --env-file .env \
  --mount type=bind,source=/srv/stt/pyannote-packages,target=/opt/pyannote,readonly \
  -e PYTHONPATH=/opt/pyannote --entrypoint /app/.venv/bin/uvicorn stt-api:local \
  app.main:create_app --factory --host 127.0.0.1 --port 8001 \
  --log-config /app/logging-config.yaml
```

For vLLM in another container, attach the API to the same Docker network and
use the vLLM service name in `NEMOTRON_BASE_URL`. For vLLM on another host, use
its reachable address. With bridge networking, use the image's default command,
leave `PORT=8000`, and publish the API with `-p 127.0.0.1:8001:8000` if it only
needs to be reachable from the Docker host.

## Run the real-world smoke test

From a second terminal, check the container and transcribe a short recording.
Use the bearer token configured in `.env`.

```bash
curl -fsS http://127.0.0.1:8001/health
curl --fail-with-body http://127.0.0.1:8001/v1/audio/transcriptions \
  -H 'Authorization: Bearer local-development-key' \
  -F 'file=@/path/to/sample.wav' \
  -F transcription_word_timestamps=true
```

On a GPU host with compatible runtime libraries, point the test at the
installed SDK and a short recording containing speech. Use the same vLLM
settings as in production.

```bash
PYTHONPATH=/srv/stt/pyannote-packages PYANNOTE_API_TOKEN= \
  STT_TEST_AUDIO=/path/to/sample.wav \
  uv run --locked pytest app/tests_with_gpu -v
```

The test exercises the API with and without CTC timestamps. Watch the API logs
for pyannote startup, request queue time, clip boundaries and duration,
WAV encoding time, vLLM HTTP time (including server-side alignment when
requested), and total transcription time.
