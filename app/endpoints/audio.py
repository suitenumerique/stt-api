import logging
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile

from app.schemas.audio import DEFAULT_TRANSCRIPTION_PROMPT, AudioTranscription
from app.services.transcription import TranscriptionService, get_transcription_service
from app.utils.config import Settings, get_settings
from app.utils.security import check_api_key

router = APIRouter(dependencies=[Depends(check_api_key)])
logger = logging.getLogger("api")


@router.post("/audio/transcriptions")
def audio_transcriptions(
    settings: Annotated[Settings, Depends(get_settings)],
    file: Annotated[UploadFile, File()],
    service: Annotated[TranscriptionService, Depends(get_transcription_service)],
    model: Annotated[str | None, Form()] = None,
    language: Annotated[str | None, Form()] = None,
    prompt: Annotated[
        str, Form(description="Transcription prompt used for every audio clip.")
    ] = DEFAULT_TRANSCRIPTION_PROMPT,
    word_timestamps: Annotated[
        bool, Form(description="Include CTC word timestamps and speaker labels.")
    ] = True,
    num_speakers: Annotated[
        int | None, Form(ge=1, description="Exact number of speakers.")
    ] = None,
    min_speakers: Annotated[
        int | None, Form(ge=1, description="Lower bound on the number of speakers.")
    ] = None,
    max_speakers: Annotated[
        int | None, Form(ge=1, description="Upper bound on the number of speakers.")
    ] = None,
) -> AudioTranscription:
    """Transcribe and diarize audio, following Meet WhisperX's response contract.

    This custom response is not the OpenAI transcription response format.
    """
    if model is not None and model != settings.transcribe_model:
        raise HTTPException(status_code=404, detail="Model not found.")
    if language is not None and language not in settings.supported_languages:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported language '{language}' for transcription.",
        )
    if num_speakers is not None and (
        min_speakers is not None or max_speakers is not None
    ):
        raise HTTPException(
            status_code=400,
            detail="Use either num_speakers or min_speakers and/or max_speakers.",
        )
    if (
        min_speakers is not None
        and max_speakers is not None
        and min_speakers > max_speakers
    ):
        raise HTTPException(
            status_code=400,
            detail="min_speakers must be less than or equal to max_speakers.",
        )
    # FastAPI runs this synchronous endpoint in its worker pool. Copy in bounded
    # chunks and keep the file alive until inference finishes, including errors.
    with NamedTemporaryFile() as audio:
        copyfileobj(file.file, audio, length=1024 * 1024)
        size = audio.tell()
        if not size:
            raise HTTPException(status_code=400, detail="Audio file is empty.")
        audio.flush()
        logger.info("Received audio upload (bytes=%d)", size)
        return service.transcribe(
            Path(audio.name),
            language,
            prompt=prompt,
            word_timestamps=word_timestamps,
            num_speakers=num_speakers,
            min_speakers=min_speakers,
            max_speakers=max_speakers,
        )
