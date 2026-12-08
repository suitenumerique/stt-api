from typing import Any

from pydantic import BaseModel, Field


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
