from typing import Literal

from pydantic import BaseModel


class Model(BaseModel):
    id: str
    object: Literal["model"] = "model"
    created: int = 0
    owned_by: str = "stt-api"
    type: Literal["automatic-speech-recognition"] = "automatic-speech-recognition"


class Models(BaseModel):
    object: Literal["list"] = "list"
    data: list[Model]
