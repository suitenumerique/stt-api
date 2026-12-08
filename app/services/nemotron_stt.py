"""Send pyannote's audio clips to Nemotron for transcription."""

import logging
import wave
from base64 import b64encode
from bisect import bisect_right
from io import BytesIO
from math import isfinite
from time import perf_counter

import httpx
from pydantic import SecretStr

logger = logging.getLogger("api")

TRANSCRIPTION_PROMPT = (
    "Transcribe the audio word for word in the original languages. Preserve fillers, "
    "hesitations, repetitions, false starts, and language switches. Preserve the exact "
    "names, numbers, and units you hear. Use punctuation and capitalization. "
    "Return only the transcript, without translation, paraphrase, or invented words. "
    "Expect one speaker. Listen carefully for French administrative terms and acronyms."
)


class NemotronSTT:
    sample_rate = 16000

    def __init__(
        self,
        *,
        model: str,
        max_clip_seconds: int,
        base_url: str,
        api_key: SecretStr | None,
    ):
        self._model = model
        self._max_clip_seconds = max_clip_seconds
        self.language: str | None = None
        self.word_timestamps = True
        self.unaligned_transcripts: list[str] = []
        self._completion_url = f"{base_url.rstrip('/')}/chat/completions"
        token = api_key.get_secret_value() if api_key else None
        headers = {"Authorization": f"Bearer {token}"} if token else None
        self._client = httpx.Client(
            headers=headers,
            timeout=300,
            trust_env=False,
        )

    @property
    def id(self) -> str:
        return self._model

    @property
    def target_max_duration(self) -> int:
        return self._max_clip_seconds

    def _clip_samples(self, num_samples, cut_points):
        boundaries = [0]
        for point in () if cut_points is None else cut_points:
            point = float(point)
            if not isfinite(point):
                raise ValueError("Cut points must be finite timestamps in seconds")
            sample = round(point * self.sample_rate)
            if sample < boundaries[-1] or sample > num_samples:
                raise ValueError("Cut points must be ordered and within the waveform")
            boundaries.append(sample)
        max_samples = self.target_max_duration * self.sample_rate
        preferred_min = (85 * max_samples + 99) // 100
        clips = []
        start = 0
        while num_samples - start > max_samples:
            limit = start + max_samples
            # Look for the latest pyannote cut that falls in the final 15%.
            candidate = boundaries[bisect_right(boundaries, limit) - 1]
            end = candidate if candidate >= start + preferred_min else limit
            clips.append((start, end))
            start = end
        if start < num_samples:
            clips.append((start, num_samples))
        return clips

    def _transcribe_clip(self, bounds, *, waveform, prompt):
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
            "temperature": 0,
            "top_p": 1,
            "seed": 0,
            "max_tokens": 2048,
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
        started = perf_counter()
        try:
            # pyannote supplies a mono tensor resampled to sample_rate.
            waveform = file["waveform"].squeeze(0).cpu().numpy()
            clips = self._clip_samples(len(waveform), cut_points)
            prompt = TRANSCRIPTION_PROMPT
            if self.language:
                prompt += f" The expected primary language code is {self.language}."
            duration = len(waveform) / self.sample_rate
            logger.info(
                "Prepared Nemotron audio in %.3fs (audio=%.3fs, clips=%d, "
                "clip_limit=%ds, word_timestamps=%s)",
                perf_counter() - started,
                duration,
                len(clips),
                self.target_max_duration,
                self.word_timestamps,
            )
            words = []
            for clip in clips:
                text, clip_words = self._transcribe_clip(
                    clip, waveform=waveform, prompt=prompt
                )
                words.extend(clip_words)
                if text:
                    self.unaligned_transcripts.append(text)
            elapsed = perf_counter() - started
            logger.info(
                "Finished Nemotron ASR in %.3fs (audio=%.3fs, clips=%d, words=%d)",
                elapsed,
                duration,
                len(clips),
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
