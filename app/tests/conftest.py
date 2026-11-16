import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.utils.config import Settings


@pytest.fixture(autouse=True)
def isolate_settings_environment(monkeypatch):
    for name in Settings.model_fields:
        monkeypatch.delenv(name.upper(), raising=False)


@pytest.fixture
def client():
    settings = Settings(api_key="test-key", _env_file=None)
    with TestClient(create_app(settings)) as client:
        client.headers["Authorization"] = "Bearer test-key"
        yield client
