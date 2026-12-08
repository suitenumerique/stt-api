from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.utils.config import Settings


@pytest.fixture(autouse=True)
def isolate_settings_environment(monkeypatch):
    for name in Settings.model_fields:
        monkeypatch.delenv(name.upper(), raising=False)


@pytest.fixture
def service_factory():
    factory = Mock()
    words = [
        {
            "word": "Mock",
            "start": 0.0,
            "end": 0.5,
            "score": 1.0,
            "speaker": "SPEAKER_00",
        },
        {
            "word": "transcription.",
            "start": 0.5,
            "end": 1.0,
            "score": 1.0,
            "speaker": "SPEAKER_00",
        },
    ]
    factory.return_value.transcribe.return_value = {
        "segments": [
            {
                "start": 0.0,
                "end": 1.0,
                "text": "Mock transcription.",
                "words": words,
                "speaker": "SPEAKER_00",
            }
        ],
        "word_segments": words,
    }
    return factory


@pytest.fixture
def client(service_factory):
    settings = Settings(api_key="test-key", _env_file=None)
    with TestClient(create_app(settings, service_factory)) as client:
        client.headers["Authorization"] = "Bearer test-key"
        yield client
