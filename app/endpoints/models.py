from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException

from app.schemas.models import Model, Models
from app.utils.config import Settings, get_settings
from app.utils.security import check_api_key

router = APIRouter(dependencies=[Depends(check_api_key)])


@router.get("/models")
def list_models(settings: Annotated[Settings, Depends(get_settings)]) -> Models:
    return Models(data=[Model(id=settings.transcribe_model)])


@router.get("/models/{model:path}")
def retrieve_model(
    model: str, settings: Annotated[Settings, Depends(get_settings)]
) -> Model:
    if model != settings.transcribe_model:
        raise HTTPException(status_code=404, detail="Model not found.")
    return Model(id=settings.transcribe_model)
