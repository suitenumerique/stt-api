from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

APP_VERSION = "0.1.0"


class Settings(BaseSettings):
    api_key: str
    app_name: str = "stt-api"
    app_version: str = APP_VERSION
    transcribe_model: str = "mock-stt"
    supported_languages: list[str] = ["en", "fr", "nl", "de"]
    port: int = Field(default=8000, ge=1, le=65535)
    reload: bool = False
    root_path: str = ""
    logging_config: str | None = "logging-config.yaml"
    debug: bool = False
    timeout_keep_alive: int = Field(default=60, ge=0)

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


@lru_cache
def get_settings() -> Settings:
    return Settings()
