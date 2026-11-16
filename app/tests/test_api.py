from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.utils.config import Settings


def transcribe(client, **fields):
    return client.post(
        "/v1/audio/transcriptions",
        files={"file": ("sample.wav", b"mock audio", "audio/wav")},
        data=fields,
    )


def test_transcription_contract(client):
    response = transcribe(client)
    assert response.status_code == 200
    body = response.json()
    segment = body["segments"][0]
    assert segment["text"] == "Mock transcription."
    assert segment["start"] == 0.0
    assert segment["end"] == 1.0
    assert segment["speaker"] == "SPEAKER_00"
    assert segment["words"] == body["word_segments"]
    assert segment["words"][0] == {
        "word": "Mock",
        "start": 0.0,
        "end": 0.5,
        "score": 1.0,
        "speaker": "SPEAKER_00",
    }
    assert transcribe(client, language="fr").json() == body


def test_inference_boundary_receives_request(client):
    with patch("app.endpoints.audio.transcribe", return_value={"segments": []}) as mock:
        response = transcribe(client, model="mock-stt", language="fr")
    assert response.status_code == 200
    mock.assert_called_once()
    audio, settings, language = mock.call_args.args
    assert audio == b"mock audio"
    assert settings.transcribe_model == "mock-stt"
    assert language == "fr"


@pytest.mark.parametrize(
    ("fields", "status"),
    [({"model": "missing"}, 404), ({"language": "xx"}, 400)],
)
def test_invalid_transcription_options(client, fields, status):
    assert transcribe(client, **fields).status_code == status


def test_file_required(client):
    assert client.post("/v1/audio/transcriptions").status_code == 422


def test_empty_file(client):
    response = client.post(
        "/v1/audio/transcriptions", files={"file": ("empty.wav", b"", "audio/wav")}
    )
    assert response.status_code == 400


@pytest.mark.parametrize("authorization", [None, "Bearer wrong", "Basic test-key"])
@pytest.mark.parametrize(
    "path", ["/v1/models", "/v1/models/mock-stt", "/v1/audio/transcriptions"]
)
def test_authentication(client, authorization, path):
    client.headers.pop("Authorization")
    if authorization:
        client.headers["Authorization"] = authorization
    response = (
        transcribe(client) if path.endswith("transcriptions") else client.get(path)
    )
    assert response.status_code == 403


def test_explicitly_disabled_authentication():
    with TestClient(create_app(Settings(api_key="", _env_file=None))) as client:
        assert transcribe(client).status_code == 200
        assert client.get("/v1/models").status_code == 200


def test_models(client):
    response = client.get("/v1/models")
    assert response.status_code == 200
    body = response.json()
    assert body["object"] == "list"
    assert len(body["data"]) == 1
    model = body["data"][0]
    assert model["id"] == "mock-stt"
    assert model["object"] == "model"
    assert model["type"] == "automatic-speech-recognition"
    assert client.get("/v1/models/mock-stt").json() == model
    assert client.get("/v1/models/missing").status_code == 404


def test_configured_model():
    settings = Settings(api_key="", transcribe_model="custom/model", _env_file=None)
    with TestClient(create_app(settings)) as client:
        assert client.get("/v1/models/custom/model").status_code == 200
        assert transcribe(client, model="custom/model").status_code == 200
        assert transcribe(client, model="mock-stt").status_code == 404


def test_monitoring_and_docs_are_public(client):
    client.headers.pop("Authorization")
    assert client.get("/health").status_code == 200
    assert client.get("/health").content == b""
    assert client.get("/info").json() == {
        "app_name": "stt-api",
        "app_version": "0.1.0",
        "mock_inference": True,
    }
    assert client.get("/docs").status_code == 200
    assert client.get("/openapi.json").status_code == 200
