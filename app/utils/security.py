from secrets import compare_digest
from typing import Annotated

from fastapi import Depends, HTTPException, Security
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.utils.config import Settings, get_settings

auth_scheme = HTTPBearer(scheme_name="API key", auto_error=False)


def check_api_key(
    settings: Annotated[Settings, Depends(get_settings)],
    credentials: Annotated[HTTPAuthorizationCredentials | None, Security(auth_scheme)],
) -> None:
    if not settings.api_key:
        return
    if credentials is None or not compare_digest(
        credentials.credentials.encode(), settings.api_key.encode()
    ):
        raise HTTPException(status_code=403, detail="Invalid API key.")
