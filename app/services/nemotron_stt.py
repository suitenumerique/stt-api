"""Send pyannote's audio clips to Nemotron for transcription."""

import logging
import wave
from base64 import b64encode
from dataclasses import dataclass
from io import BytesIO
from math import isfinite
from time import perf_counter

import httpx
from pydantic import SecretStr

logger = logging.getLogger("api")


@dataclass(frozen=True)
class NemotronGenerationOptions:
    """Resolved sampling settings and output token budget for each clip."""

    temperature: float
    top_p: float
    seed: int
    max_tokens: int


class NemotronSTT:
    sample_rate = 16000

    def __init__(
        self,
        *,
        model: str,
        max_clip_seconds: int,
        timeout_seconds: float,
        base_url: str,
        api_key: SecretStr | None,
    ):
        self._model = model
        self._max_clip_seconds = max_clip_seconds
        self.language: str | None = None
        self.prompt: str | None = None
        self.generation_options: NemotronGenerationOptions | None = None
        self.word_timestamps = True
        self.unaligned_transcripts: list[str] = []
        self._completion_url = f"{base_url.rstrip('/')}/chat/completions"
        token = api_key.get_secret_value() if api_key else None
        headers = {"Authorization": f"Bearer {token}"} if token else None
        self._client = httpx.Client(
            headers=headers,
            timeout=timeout_seconds,
            trust_env=False,
        )

    @property
    def id(self) -> str:
        return self._model

    @property
    def target_max_duration(self) -> int:
        return self._max_clip_seconds

    def _transcribe_clip(self, bounds, *, waveform, prompt, generation_options):
        start, end = bounds
        offset, end_time = start / self.sample_rate, end / self.sample_rate
        encode_started = perf_counter()
        pcm = (waveform[start:end] * 32768).round().clip(-32768, 32767).astype("<i2")
        buffer = BytesIO()
        with wave.open(buffer, "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(self.sample_rate)
            wav.writeframes(pcm.tobytes())
        url = "data:audio/wav;base64," + b64encode(buffer.getvalue()).decode("ascii")
        body = {
            "model": self.id,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "audio_url", "audio_url": {"url": url}},
                    ],
                }
            ],
            "temperature": generation_options.temperature,
            "top_p": generation_options.top_p,
            "seed": generation_options.seed,
            "max_tokens": generation_options.max_tokens,
            # Preserve the token stream expected by the CTC middleware.
            "chat_template_kwargs": {"enable_thinking": False},
            "skip_special_tokens": False,
            "spaces_between_special_tokens": False,
        }
        if self.word_timestamps:
            body["mm_processor_kwargs"] = {"capture_ctc_timestamps": True}
        try:
            request_started = perf_counter()
            response = self._client.post(self._completion_url, json=body)
            logger.info(
                "Nemotron clip %.3f-%.3fs (audio=%.3fs, wav_encode=%.3fs, "
                "http=%.3fs, status=%d)",
                offset,
                end_time,
                (end - start) / self.sample_rate,
                request_started - encode_started,
                perf_counter() - request_started,
                response.status_code,
            )
            response.raise_for_status()
            result = response.json()
            choice = result["choices"][0]
            finish_reason = choice["finish_reason"]
            if finish_reason != "stop":
                raise ValueError(f"unexpected finish reason: {finish_reason}")
            if not self.word_timestamps:
                return (choice["message"]["content"] or "").strip(), []
            alignment = result.get("ctc_timestamps")
            if alignment is None:
                raise ValueError("missing CTC timestamps from the NeMo middleware")
            if alignment["error"] is not None:
                raise ValueError(f"CTC alignment failed: {alignment['error']}")
            words = []
            for word in alignment["words"]:
                word_start, word_end = float(word["start"]), float(word["end"])
                if (
                    not (isfinite(word_start) and isfinite(word_end))
                    or word_end < word_start
                ):
                    raise ValueError("invalid CTC word timestamps")
                words.append(
                    (
                        min(end_time, offset + max(0.0, word_start)),
                        min(end_time, offset + max(0.0, word_end)),
                        word["word"].strip(),
                    )
                )
            return "", words
        except (
            httpx.HTTPError,
            ValueError,
            TypeError,
            KeyError,
            IndexError,
            AttributeError,
        ) as error:
            raise RuntimeError(
                f"Nemotron request failed at {offset:.3f}s: {error}"
            ) from error

    def apply(self, file, cut_points=None):
        """Transcribe fixed-duration clips with options bound by the service.

        Accept cut_points for Pyannote's STT interface. Clip length is governed
        solely by target_max_duration, and the final clip may be shorter.
        """
        started = perf_counter()
        try:
            prompt = self.prompt
            generation_options = self.generation_options
            if prompt is None or generation_options is None:
                raise RuntimeError(
                    "Bind a prompt and generation options before applying NemotronSTT"
                )
            if self.language:
                prompt += f" The expected primary language code is {self.language}."
            # pyannote supplies a mono tensor resampled to sample_rate.
            waveform = file["waveform"].squeeze(0).cpu().numpy()
            num_samples = len(waveform)
            max_samples = self.target_max_duration * self.sample_rate
            clip_starts = range(0, num_samples, max_samples)
            duration = num_samples / self.sample_rate
            logger.info(
                "Prepared Nemotron audio in %.3fs (audio=%.3fs, clips=%d, "
                "clip_limit=%ds, word_timestamps=%s)",
                perf_counter() - started,
                duration,
                len(clip_starts),
                self.target_max_duration,
                self.word_timestamps,
            )
            words = []
            for start in clip_starts:
                clip = (start, min(start + max_samples, num_samples))
                text, clip_words = self._transcribe_clip(
                    clip,
                    waveform=waveform,
                    prompt=prompt,
                    generation_options=generation_options,
                )
                words.extend(clip_words)
                if text:
                    self.unaligned_transcripts.append(text)
            elapsed = perf_counter() - started
            logger.info(
                "Finished Nemotron ASR in %.3fs (audio=%.3fs, clips=%d, words=%d)",
                elapsed,
                duration,
                len(clip_starts),
                len(words),
            )
            return words
        except Exception:
            logger.exception(
                "Nemotron ASR failed after %.3fs", perf_counter() - started
            )
            raise

    def close(self):
        self._client.close()
