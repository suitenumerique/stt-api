import logging
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile

from app.schemas.audio import DEFAULT_TRANSCRIPTION_PROMPT, AudioTranscription
from app.services.nemotron_stt import NemotronOptions
from app.services.transcription import (
    DiarizationOptions,
    TranscriptionService,
    get_transcription_service,
)
from app.utils.config import Settings, get_settings
from app.utils.security import check_api_key

router = APIRouter(dependencies=[Depends(check_api_key)])
logger = logging.getLogger("api")


@router.post("/audio/transcriptions")
def audio_transcriptions(
    settings: Annotated[Settings, Depends(get_settings)],
    file: Annotated[UploadFile, File(description="Audio to transcribe and diarize.")],
    service: Annotated[TranscriptionService, Depends(get_transcription_service)],
    # Transcription options for Nemotron.
    transcription_model: Annotated[
        str | None,
        Form(
            description="Nemotron transcription model ID.",
        ),
    ] = None,
    transcription_language: Annotated[
        str | None,
        Form(
            description="Expected primary language for Nemotron.",
        ),
    ] = None,
    transcription_prompt: Annotated[
        str,
        Form(
            description="Nemotron transcription prompt used for every audio clip.",
        ),
    ] = DEFAULT_TRANSCRIPTION_PROMPT,
    transcription_word_timestamps: Annotated[
        bool,
        Form(
            description="Enable Nemotron CTC word alignment and include speaker labels.",
        ),
    ] = True,
    transcription_temperature: Annotated[
        float, Form(ge=0, le=2, description="Nemotron sampling temperature.")
    ] = 0,
    transcription_top_p: Annotated[
        float, Form(gt=0, le=1, description="Nemotron nucleus sampling threshold.")
    ] = 1,
    transcription_seed: Annotated[
        int, Form(ge=-(2**63), le=2**63 - 1, description="Nemotron sampling seed.")
    ] = 0,
    transcription_max_tokens: Annotated[
        int, Form(ge=1, description="Maximum Nemotron output tokens per clip.")
    ] = 2048,
    # Diarization options for Pyannote.
    diarization_num_speakers: Annotated[
        int | None,
        Form(
            ge=1,
            description="Exact speaker count for Pyannote diarization.",
        ),
    ] = None,
    diarization_min_speakers: Annotated[
        int | None,
        Form(
            ge=1,
            description="Minimum speaker count for Pyannote diarization.",
        ),
    ] = None,
    diarization_max_speakers: Annotated[
        int | None,
        Form(
            ge=1,
            description="Maximum speaker count for Pyannote diarization.",
        ),
    ] = None,
    diarization_vad_sensitivity: Annotated[
        float | None,
        Form(ge=-5, le=5, description="Sensitivity of Pyannote speech detection."),
    ] = None,
    diarization_crosstalk_sensitivity: Annotated[
        float | None,
        Form(
            ge=-5,
            le=5,
            description="Sensitivity of Pyannote overlapping speech detection.",
        ),
    ] = None,
    diarization_verbose: Annotated[
        bool | None, Form(description="Enable verbose output from the Pyannote SDK.")
    ] = None,
) -> AudioTranscription:
    """Transcribe and diarize audio, following Meet WhisperX's response contract.

    Send the audio and options as multipart/form-data request body fields.

    **Transcription (Nemotron)** uses the `transcription_*` fields. Sampling
    settings and the output token limit apply to every clip. Word alignment
    enables speaker labels in the response.

    **Diarization (Pyannote)** uses the `diarization_*` fields. Provide either
    an exact speaker count or bounds.
    """
    if (
        transcription_model is not None
        and transcription_model != settings.transcribe_model
    ):
        raise HTTPException(status_code=404, detail="Model not found.")
    if (
        transcription_language is not None
        and transcription_language not in settings.supported_languages
    ):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported language '{transcription_language}' for transcription.",
        )
    if diarization_num_speakers is not None and (
        diarization_min_speakers is not None or diarization_max_speakers is not None
    ):
        raise HTTPException(
            status_code=400,
            detail=(
                "Use either diarization_num_speakers or "
                "diarization_min_speakers and/or diarization_max_speakers."
            ),
        )
    if (
        diarization_min_speakers is not None
        and diarization_max_speakers is not None
        and diarization_min_speakers > diarization_max_speakers
    ):
        raise HTTPException(
            status_code=400,
            detail=(
                "diarization_min_speakers must be less than or equal to "
                "diarization_max_speakers."
            ),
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
            transcription=NemotronOptions(
                language=transcription_language,
                prompt=transcription_prompt,
                word_timestamps=transcription_word_timestamps,
                temperature=transcription_temperature,
                top_p=transcription_top_p,
                seed=transcription_seed,
                max_tokens=transcription_max_tokens,
            ),
            diarization=DiarizationOptions(
                num_speakers=diarization_num_speakers,
                min_speakers=diarization_min_speakers,
                max_speakers=diarization_max_speakers,
                vad_sensitivity=diarization_vad_sensitivity,
                crosstalk_sensitivity=diarization_crosstalk_sensitivity,
                verbose=diarization_verbose,
            ),
        )
