import logging
from pathlib import Path
from threading import Lock
from time import perf_counter

from fastapi import Request

from app.schemas.audio import AudioTranscription, Segment, Word
from app.services.nemotron_stt import NemotronGenerationOptions, NemotronSTT
from app.utils.config import Settings

logger = logging.getLogger("api")


def normalize_transcription(result: dict) -> AudioTranscription:
    """Adapt native Pyannote output to the existing segment/word response.

    Assign boundary words once, preferring their speaker, timestamp overlap,
    and then the nearest turn. Preserve native turn text and boundaries.
    """
    started = perf_counter()
    segments = [
        Segment(
            start=turn["start"],
            end=turn["end"],
            text=turn["text"],
            speaker=turn.get("speaker"),
            words=[],
        )
        for turn in result["turn_level_transcription"]
    ]
    words = [
        Word(
            word=item["text"],
            start=item.get("start"),
            end=item.get("end"),
            speaker=item.get("speaker"),
            score=item.get("score"),
        )
        for item in result["word_level_transcription"]
    ]
    if words and not segments:
        raise ValueError("Pyannote returned words without speaker turns")
    matching_started = perf_counter()
    for word in words:
        candidates = [s for s in segments if word.speaker and s.speaker == word.speaker]
        candidates = candidates or segments

        def match(segment, word=word):
            start = word.start if word.start is not None else segment.start
            end = word.end if word.end is not None else start
            overlap = max(0.0, min(end, segment.end) - max(start, segment.start))
            distance = max(segment.start - end, start - segment.end, 0.0)
            return overlap, -distance

        max(candidates, key=match).words.append(word)
    payload_started = perf_counter()
    transcription = AudioTranscription(
        segments=segments, word_segments=[word.model_dump() for word in words]
    )
    finished = perf_counter()
    logger.info(
        "Normalized transcription in %.3fs (segments=%d, words=%d, "
        "build_models=%.3fs, match_words=%.3fs, build_payload=%.3fs)",
        finished - started,
        len(segments),
        len(words),
        matching_started - started,
        payload_started - matching_started,
        finished - payload_started,
    )
    return transcription


class TranscriptionService:
    def __init__(self, settings: Settings):
        if settings.nemotron_base_url is None:
            raise ValueError("Set NEMOTRON_BASE_URL to the vLLM API base URL")

        try:
            from pyannoteai.local import Pipeline
            from pyannoteai.stt import STT
        except ImportError as error:
            raise RuntimeError(
                "Make the mounted air-gapped pyannoteAI Local and STT packages and their "
                "dependencies importable via PYTHONPATH"
            ) from error

        class PyannoteNemotronSTT(NemotronSTT, STT):
            """Expose the Nemotron client through the mounted STT interface."""

        self._lock = Lock()
        started = perf_counter()
        logger.info(
            "Loading air-gapped pyannote pipeline (batch_size=%d, mode=%s)",
            settings.diarization_batch_size,
            settings.diarization_mode,
        )
        self.pipeline = Pipeline(
            batch_size=settings.diarization_batch_size,
            mode=settings.diarization_mode,
        )
        logger.info("Loaded pyannote pipeline in %.2fs", perf_counter() - started)
        try:
            self.stt = PyannoteNemotronSTT(
                model=settings.transcribe_model,
                max_clip_seconds=settings.nemotron_max_clip_seconds,
                timeout_seconds=settings.nemotron_timeout_seconds,
                base_url=str(settings.nemotron_base_url),
                api_key=settings.nemotron_api_key,
            )
        except Exception:
            self.pipeline.drop()
            raise

    def transcribe(
        self,
        audio_path: Path,
        language: str | None,
        *,
        prompt: str,
        generation_options: NemotronGenerationOptions,
        word_timestamps: bool = True,
        num_speakers: int | None = None,
        min_speakers: int | None = None,
        max_speakers: int | None = None,
        vad_sensitivity: float | None = None,
        crosstalk_sensitivity: float | None = None,
        verbose: bool | None = None,
    ) -> AudioTranscription:
        """Transcribe the audio using the supplied prompt.

        The prompt, language hint, and generation options apply to every clip.
        Omitted diarization options use the mounted SDK's defaults.
        """
        # Older mounts can handle requests that omit the new SDK keywords.
        diarization_options = {
            name: value
            for name, value in (
                ("vad_sensitivity", vad_sensitivity),
                ("crosstalk_sensitivity", crosstalk_sensitivity),
                ("verbose", verbose),
            )
            if value is not None
        }
        queued_at = perf_counter()
        # Serialize access to the shared pipeline and per-request STT state.
        with self._lock:
            started = perf_counter()
            logger.info(
                "Starting transcription (queue_wait=%.2fs, model=%s, word_timestamps=%s, "
                "num_speakers=%s, min_speakers=%s, max_speakers=%s)",
                started - queued_at,
                self.stt.id,
                word_timestamps,
                num_speakers,
                min_speakers,
                max_speakers,
            )
            self.stt.language = language
            # Pyannote calls STT.apply without request options.
            self.stt.prompt = prompt
            self.stt.generation_options = generation_options
            self.stt.word_timestamps = word_timestamps
            try:
                native_result = self.pipeline.transcribe(
                    str(audio_path),
                    self.stt,
                    num_speakers=num_speakers,
                    min_speakers=min_speakers,
                    max_speakers=max_speakers,
                    **diarization_options,
                )
                result = (
                    normalize_transcription(native_result)
                    if word_timestamps
                    else AudioTranscription(
                        segments=[],
                        word_segments=[],
                        text=" ".join(self.stt.unaligned_transcripts),
                    )
                )
            except Exception:
                logger.exception(
                    "Transcription failed after %.2fs", perf_counter() - started
                )
                raise
            finally:
                self.stt.language = None
                self.stt.prompt = None
                self.stt.generation_options = None
                self.stt.word_timestamps = True
                self.stt.unaligned_transcripts.clear()
        logger.info(
            "Finished transcription in %.2fs (segments=%d, words=%d)",
            perf_counter() - started,
            len(result.segments),
            len(result.word_segments or []),
        )
        return result

    def close(self):
        try:
            self.pipeline.drop()
        finally:
            self.stt.close()


def get_transcription_service(request: Request) -> TranscriptionService:
    return request.app.state.transcription_service
