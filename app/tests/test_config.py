import pytest
from pydantic import ValidationError

from app.utils.config import Settings


def test_api_key_is_required():
    with pytest.raises(ValidationError, match="api_key"):
        Settings(_env_file=None)


def test_environment_overrides_dotenv(tmp_path, monkeypatch):
    dotenv = tmp_path / ".env"
    dotenv.write_text("API_KEY=from-file\nPORT=8010\n")
    monkeypatch.setenv("API_KEY", "from-environment")
    settings = Settings(_env_file=dotenv)
    assert settings.api_key.get_secret_value() == "from-environment"
    assert "from-environment" not in repr(settings)
    assert "from-environment" not in settings.model_dump_json()
    assert settings.port == 8010
