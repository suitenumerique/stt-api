"""Send pyannote's audio clips to Nemotron for transcription."""

import logging
import wave
from base64 import b64encode
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from io import BytesIO
from math import isfinite
from time import perf_counter

import httpx
from pydantic import SecretStr

logger = logging.getLogger("api")


@dataclass(frozen=True)
class NemotronOptions:
    """Resolved transcription options shared by every clip of one upload."""

    language: str | None
    prompt: str
    word_timestamps: bool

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
        concurrent_clips: int = 1,
    ):
        self._model = model
        self._max_clip_seconds = max_clip_seconds
        self._concurrent_clips = concurrent_clips
        self.options: NemotronOptions | None = None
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

    def _transcribe_clip(self, bounds, *, waveform, prompt, options: NemotronOptions):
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
            "temperature": options.temperature,
            "top_p": options.top_p,
            "seed": options.seed,
            "max_tokens": options.max_tokens,
            # Preserve the token stream expected by the CTC middleware.
            "chat_template_kwargs": {"enable_thinking": False},
            "skip_special_tokens": False,
            "spaces_between_special_tokens": False,
        }
        if options.word_timestamps:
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
            usage = result.get("usage")
            if not isinstance(usage, dict):
                usage = {}
            # Log the token budget before rejecting a truncated completion.
            logger.info(
                "Nemotron vLLM response for clip %.3f-%.3fs "
                "(response_id=%r, model=%r, finish_reason=%r, requested_max_tokens=%d, "
                "prompt_tokens=%s, completion_tokens=%s, total_tokens=%s)",
                offset,
                end_time,
                result.get("id"),
                result.get("model"),
                finish_reason,
                options.max_tokens,
                usage.get("prompt_tokens"),
                usage.get("completion_tokens"),
                usage.get("total_tokens"),
            )
            if finish_reason != "stop":
                raise ValueError(f"unexpected finish reason: {finish_reason}")
            if not options.word_timestamps:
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
            options = self.options
            if options is None:
                raise RuntimeError(
                    "Bind transcription options before applying NemotronSTT"
                )
            prompt = options.prompt
            if options.language:
                prompt += f" The expected primary language code is {options.language}."
            # pyannote supplies a mono tensor resampled to sample_rate.
            waveform = file["waveform"].squeeze(0).cpu().numpy()
            num_samples = len(waveform)
            max_samples = self.target_max_duration * self.sample_rate
            clip_starts = range(0, num_samples, max_samples)
            duration = num_samples / self.sample_rate
            logger.info(
                "Prepared Nemotron audio in %.3fs (audio=%.3fs, clips=%d, "
                "clip_limit=%ds, concurrent_clips=%d, word_timestamps=%s)",
                perf_counter() - started,
                duration,
                len(clip_starts),
                self.target_max_duration,
                self._concurrent_clips,
                options.word_timestamps,
            )
            clips = (
                (start, min(start + max_samples, num_samples)) for start in clip_starts
            )
            transcribe_clip = partial(
                self._transcribe_clip, waveform=waveform, prompt=prompt, options=options
            )
            executor = (
                ThreadPoolExecutor(max_workers=self._concurrent_clips)
                if self._concurrent_clips > 1 and len(clip_starts) > 1
                else None
            )
            words = []
            try:
                # Both maps yield results in audio order. Workers only return results.
                map_clips = executor.map if executor is not None else map
                for text, clip_words in map_clips(transcribe_clip, clips):
                    words.extend(clip_words)
                    if text:
                        self.unaligned_transcripts.append(text)
            finally:
                if executor is not None:
                    executor.shutdown(cancel_futures=True)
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
