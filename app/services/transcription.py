from app.schemas.audio import AudioTranscription, Segment, Word
from app.utils.config import Settings


def transcribe(
    audio: bytes, settings: Settings, language: str | None = None
) -> AudioTranscription:
    """Mock inference boundary. Audio and language do not affect the result yet.

    Timestamps and speaker labels are synthetic, not measured from the upload.
    Replace this implementation when adding the real model backend.
    """
    words = [
        Word(word="Mock", start=0.0, end=0.5, score=1.0, speaker="SPEAKER_00"),
        Word(
            word="transcription.", start=0.5, end=1.0, score=1.0, speaker="SPEAKER_00"
        ),
    ]
    return AudioTranscription(
        segments=[
            Segment(
                start=0.0,
                end=1.0,
                text="Mock transcription.",
                words=words,
                speaker="SPEAKER_00",
            )
        ],
        word_segments=[word.model_dump() for word in words],
    )
