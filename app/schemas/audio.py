from typing import Any

from pydantic import BaseModel, Field

DEFAULT_TRANSCRIPTION_PROMPT = (
    "Transcribe the audio word for word in the original languages. Preserve fillers, "
    "hesitations, repetitions, false starts, and language switches. Preserve the exact "
    "names, numbers, and units you hear. Use punctuation and capitalization. "
    "Return only the transcript, without translation, paraphrase, or invented words. "
    "Expect one speaker. Listen carefully for French administrative terms and acronyms."
)


class Word(BaseModel):
    word: str
    start: float | None = None
    end: float | None = None
    score: float | None = None
    speaker: str | None = None


class Segment(BaseModel):
    start: float
    end: float
    text: str
    words: list[Word]
    speaker: str | None = None


class AudioTranscription(BaseModel):
    segments: list[Segment]
    word_segments: list[dict[str, Any]] | None = None
    text: str | None = Field(default=None, exclude_if=lambda value: value is None)
