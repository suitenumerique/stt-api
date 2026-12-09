# Deploy with air-gapped pyannote and external vLLM

## Provision the pyannote mount

Use the air-gapped pyannoteAI Local distribution and the companion
`pyannoteai-stt` package supplied by pyannoteAI. The API imports
`pyannoteai.local.Pipeline` and `pyannoteai.stt.STT`. It initializes the
pipeline with `batch_size` and `mode`, without a Run jobs key. Follow the
vendor's instructions for the model assets and any local license files that
come with your wheel.

Prepare the packages outside this repository on Linux x86_64 with Python 3.13
and a CUDA stack compatible with the production image (CUDA 13, cuDNN 9,
and FFmpeg). Use a fresh target directory for each SDK version.

### Install from an authorized Python package index

Use the private index supplied by pyannoteAI or your internal mirror. Configure
the index credentials on the provisioning host. Set `PYANNOTE_INDEX_URL` to
the index URL and `PYANNOTE_AIRGAP_SPEC` and `PYANNOTE_STT_SPEC` to the
vendor's pinned package requirements, including the audio I/O extra if the
vendor specifies one. The public PyPI `pyannoteai-local` entry is a
placeholder. [PyPI package notice](https://pypi.org/project/pyannoteai-local/)

```bash
uv pip install --python 3.13 --target /srv/stt/pyannote-packages \
  --only-binary :all: --index "$PYANNOTE_INDEX_URL" \
  "$PYANNOTE_AIRGAP_SPEC" "$PYANNOTE_STT_SPEC"
```

### Install from copied wheels

Copy the two vendor wheels and their dependency wheels to a wheelhouse such as
`/srv/stt/wheelhouse`. Set `PYANNOTE_AIRGAP_WHEEL` and `PYANNOTE_STT_WHEEL`
to the absolute paths of the vendor wheels inside it. If the vendor names an
audio I/O extra, append it to the relevant wheel argument, for example
`"${PYANNOTE_AIRGAP_WHEEL}[io]"`.

```bash
uv pip install --python 3.13 --target /srv/stt/pyannote-packages \
  --offline --no-index --find-links /srv/stt/wheelhouse --only-binary :all: \
  "$PYANNOTE_AIRGAP_WHEEL" "$PYANNOTE_STT_WHEEL"
```

## Run the Nemotron FP8 PoC on vLLM

On the separate vLLM host, use the CUDA 13 toolkit with `nvcc` on `PATH`,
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

Set `API_KEY` and the vLLM settings in `.env`. Mount the installed directory
read-only and make it importable via `PYTHONPATH`. Mount any separate local
model or license files at the locations expected by your air-gapped SDK.

```bash
docker build -f app/Dockerfile --target production -t stt-api .
docker run --rm --gpus all --env-file .env -p 8000:8000 \
  --mount type=bind,source=/srv/stt/pyannote-packages,target=/opt/pyannote,readonly \
  -e PYTHONPATH=/opt/pyannote stt-api
```

The mount must be readable by the container's non-root user. If vLLM runs in
another container, attach the API to the same network with `--network` and use
the vLLM service name in `NEMOTRON_BASE_URL`.

## Run the real-world smoke test

On a GPU host with compatible runtime libraries, point the test at the
installed SDK and a short recording containing speech. Use the same vLLM
settings as in production.

```bash
PYTHONPATH=/srv/stt/pyannote-packages STT_TEST_AUDIO=/path/to/sample.wav \
  uv run --locked pytest app/tests_with_gpu -v
```

The test exercises the API with and without CTC timestamps. Watch the API logs
for pyannote startup, request queue time, clip boundaries and duration,
WAV encoding time, vLLM HTTP time (including server-side alignment when
requested), and total transcription time.
