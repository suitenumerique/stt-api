from typing import Annotated

import uvicorn
from fastapi import Depends, FastAPI

from app.endpoints import audio, models, monitoring
from app.utils.config import Settings, get_settings


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    application = FastAPI(
        title="La Suite STT API",
        description="Speech-to-text API with a mock inference backend.",
        version=settings.app_version,
        license_info={"name": "MIT License", "identifier": "MIT"},
        root_path=settings.root_path,
    )
    application.dependency_overrides[get_settings] = lambda: settings
    application.include_router(monitoring.router, tags=["Monitoring"])
    application.include_router(models.router, tags=["Model"], prefix="/v1")
    application.include_router(audio.router, tags=["Audio"], prefix="/v1")

    @application.get("/info")
    def info(settings: Annotated[Settings, Depends(get_settings)]):
        return {
            "app_name": settings.app_name,
            "app_version": settings.app_version,
            "mock_inference": True,
        }

    return application


if __name__ == "__main__":
    settings = get_settings()
    uvicorn.run(
        "app.main:create_app",
        factory=True,
        host="0.0.0.0",
        port=settings.port,
        log_level="debug" if settings.debug else "info",
        log_config=settings.logging_config,
        reload=settings.reload,
        timeout_keep_alive=settings.timeout_keep_alive,
    )
