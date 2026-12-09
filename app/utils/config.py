import tomllib
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import AnyHttpUrl, Field, FiniteFloat, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parents[2]
DEFAULT_TRANSCRIBE_MODEL = "nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-FP8"


def get_release() -> str:
    """Read the backend version, returning "NA" if project metadata is unavailable."""
    try:
        with (BASE_DIR / "pyproject.toml").open("rb") as pyproject:
            return tomllib.load(pyproject)["project"]["version"]
    except (FileNotFoundError, KeyError, tomllib.TOMLDecodeError):
        return "NA"


class Settings(BaseSettings):
    api_key: SecretStr
    app_name: str = "stt-api"
    app_version: str = Field(default_factory=get_release)
    transcribe_model: str = DEFAULT_TRANSCRIBE_MODEL
    nemotron_base_url: AnyHttpUrl | None = None
    nemotron_api_key: SecretStr | None = None
    nemotron_timeout_seconds: FiniteFloat = Field(default=300, gt=0)
    nemotron_max_clip_seconds: int = Field(default=300, ge=1)
    nemotron_concurrent_clips: int = Field(default=1, ge=1)
    pyannote_api_token: SecretStr | None = None
    diarization_batch_size: int = Field(default=8, ge=8)
    diarization_mode: Literal["accuracy", "balance", "speed"] = "accuracy"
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
