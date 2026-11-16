from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile

from app.schemas.audio import AudioTranscription
from app.services.transcription import transcribe
from app.utils.config import Settings, get_settings
from app.utils.security import check_api_key

router = APIRouter(dependencies=[Depends(check_api_key)])


@router.post("/audio/transcriptions")
async def audio_transcriptions(
    settings: Annotated[Settings, Depends(get_settings)],
    file: Annotated[UploadFile, File()],
    model: Annotated[str | None, Form()] = None,
    language: Annotated[str | None, Form()] = None,
) -> AudioTranscription:
    """Return mock segments and word timings, following Meet WhisperX's contract.

    This custom response is not the OpenAI transcription response format.
    Uploaded content is not decoded or transcribed by the mock backend.
    """
    if model is not None and model != settings.transcribe_model:
        raise HTTPException(status_code=404, detail="Model not found.")
    if language is not None and language not in settings.supported_languages:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported language '{language}' for transcription.",
        )
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Audio file is empty.")
    return transcribe(content, settings, language)
