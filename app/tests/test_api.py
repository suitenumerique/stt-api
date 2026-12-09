import tomllib
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.schemas.audio import DEFAULT_TRANSCRIPTION_PROMPT
from app.services.nemotron_stt import NemotronOptions
from app.services.transcription import DiarizationOptions
from app.utils.config import DEFAULT_TRANSCRIBE_MODEL, Settings


def transcribe(client, **fields):
    return client.post(
        "/v1/audio/transcriptions",
        files={"file": ("sample.wav", b"mock audio", "audio/wav")},
        data=fields,
    )


def test_transcription_contract(client, service_factory):
    response = transcribe(client)
    assert response.status_code == 200
    service = service_factory.return_value
    assert service.transcribe.call_args.kwargs["transcription"] == NemotronOptions(
        None, DEFAULT_TRANSCRIPTION_PROMPT, True, 0, 1, 0, 2048
    )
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
    assert transcribe(client, transcription_language="fr").json() == body
    assert transcribe(client, transcription_prompt="").json() == body
    assert (
        service.transcribe.call_args.kwargs["transcription"].prompt
        == DEFAULT_TRANSCRIPTION_PROMPT
    )


def test_openapi_declares_prompt_default(client):
    schema = client.get("/openapi.json").json()
    endpoint = schema["paths"]["/v1/audio/transcriptions"]["post"]
    body = endpoint["requestBody"]["content"]["multipart/form-data"]["schema"]
    fields = schema["components"]["schemas"][body["$ref"].rsplit("/", 1)[-1]]
    assert fields["required"] == ["file"]
    assert set(fields["properties"]) == {
        "file",
        "transcription_model",
        "transcription_language",
        "transcription_prompt",
        "transcription_word_timestamps",
        "transcription_temperature",
        "transcription_top_p",
        "transcription_seed",
        "transcription_max_tokens",
        "diarization_num_speakers",
        "diarization_min_speakers",
        "diarization_max_speakers",
        "diarization_vad_sensitivity",
        "diarization_crosstalk_sensitivity",
        "diarization_verbose",
    }
    prompt = fields["properties"]["transcription_prompt"]
    assert prompt["type"] == "string"
    assert prompt["default"] == DEFAULT_TRANSCRIPTION_PROMPT


def test_inference_boundary_receives_request(client, service_factory):
    service = service_factory.return_value
    result = service.transcribe.return_value
    paths = []

    def transcribe_file(path, *, transcription, diarization):
        assert isinstance(path, Path)
        assert path.read_bytes() == b"mock audio"
        assert not path.suffix
        assert transcription == NemotronOptions(
            "fr", "Transcrivez mot à mot.", True, 0.5, 0.8, 42, 1024
        )
        assert diarization == DiarizationOptions(
            min_speakers=2,
            max_speakers=3,
            vad_sensitivity=-1.5,
            crosstalk_sensitivity=2.0,
            verbose=True,
        )
        paths.append(path)
        return result

    service.transcribe.side_effect = transcribe_file
    response = transcribe(
        client,
        transcription_model=DEFAULT_TRANSCRIBE_MODEL,
        transcription_language="fr",
        transcription_prompt="Transcrivez mot à mot.",
        transcription_word_timestamps="true",
        transcription_temperature="0.5",
        transcription_top_p="0.8",
        transcription_seed="42",
        transcription_max_tokens="1024",
        diarization_min_speakers="2",
        diarization_max_speakers="3",
        diarization_vad_sensitivity="-1.5",
        diarization_crosstalk_sensitivity="2.0",
        diarization_verbose="true",
    )
    assert response.status_code == 200
    service.transcribe.assert_called_once()
    assert len(paths) == 1
    assert not paths[0].exists()


def test_inference_failure_removes_upload(client, service_factory):
    paths = []

    def fail(path, **options):
        assert path.read_bytes() == b"mock audio"
        paths.append(path)
        raise RuntimeError("inference failed")

    service_factory.return_value.transcribe.side_effect = fail
    with pytest.raises(RuntimeError, match="inference failed"):
        transcribe(client)
    assert len(paths) == 1
    assert not paths[0].exists()


def test_word_timestamps_can_be_disabled(client, service_factory):
    service = service_factory.return_value
    service.transcribe.return_value = {
        "segments": [],
        "word_segments": [],
        "text": "Mock unaligned transcript.",
    }
    response = transcribe(client, transcription_word_timestamps="false")
    assert response.status_code == 200
    assert response.json() == service.transcribe.return_value
    assert service.transcribe.call_args.kwargs["transcription"].word_timestamps is False
    assert (
        transcribe(client, transcription_word_timestamps="invalid").status_code == 422
    )


@pytest.mark.parametrize(
    ("fields", "status"),
    [
        ({"transcription_model": "missing"}, 404),
        ({"transcription_language": "xx"}, 400),
        ({"transcription_temperature": "2.1"}, 422),
        ({"transcription_top_p": "0"}, 422),
        ({"transcription_seed": "1.5"}, 422),
        ({"transcription_max_tokens": "0"}, 422),
    ],
)
def test_invalid_transcription_options(client, fields, status):
    assert transcribe(client, **fields).status_code == status


@pytest.mark.parametrize(
    ("fields", "status"),
    [
        ({"diarization_num_speakers": "0"}, 422),
        ({"diarization_min_speakers": "-1"}, 422),
        ({"diarization_max_speakers": "2.5"}, 422),
        ({"diarization_num_speakers": "2", "diarization_min_speakers": "1"}, 400),
        ({"diarization_num_speakers": "2", "diarization_max_speakers": "3"}, 400),
        ({"diarization_min_speakers": "3", "diarization_max_speakers": "2"}, 400),
        ({"diarization_vad_sensitivity": "-5.1"}, 422),
        ({"diarization_crosstalk_sensitivity": "5.1"}, 422),
        ({"diarization_verbose": "invalid"}, 422),
    ],
)
def test_invalid_diarization_options(client, service_factory, fields, status):
    assert transcribe(client, **fields).status_code == status
    service_factory.return_value.transcribe.assert_not_called()


def test_file_required(client):
    assert client.post("/v1/audio/transcriptions").status_code == 422


def test_empty_file(client, service_factory):
    response = client.post(
        "/v1/audio/transcriptions", files={"file": ("empty.wav", b"", "audio/wav")}
    )
    assert response.status_code == 400
    service_factory.return_value.transcribe.assert_not_called()


@pytest.mark.parametrize("authorization", [None, "Bearer wrong", "Basic test-key"])
@pytest.mark.parametrize(
    "path",
    [
        "/v1/models",
        f"/v1/models/{DEFAULT_TRANSCRIBE_MODEL}",
        "/v1/audio/transcriptions",
    ],
)
def test_authentication(client, authorization, path):
    client.headers.pop("Authorization")
    if authorization:
        client.headers["Authorization"] = authorization
    response = (
        transcribe(client) if path.endswith("transcriptions") else client.get(path)
    )
    assert response.status_code == 403


def test_explicitly_disabled_authentication(service_factory):
    with TestClient(
        create_app(Settings(api_key="", _env_file=None), service_factory)
    ) as client:
        assert transcribe(client).status_code == 200
        assert client.get("/v1/models").status_code == 200


def test_models(client):
    response = client.get("/v1/models")
    assert response.status_code == 200
    body = response.json()
    assert body["object"] == "list"
    assert len(body["data"]) == 1
    model = body["data"][0]
    assert model["id"] == DEFAULT_TRANSCRIBE_MODEL
    assert model["object"] == "model"
    assert model["type"] == "automatic-speech-recognition"
    assert client.get(f"/v1/models/{DEFAULT_TRANSCRIBE_MODEL}").json() == model
    assert client.get("/v1/models/missing").status_code == 404


def test_configured_model(service_factory):
    settings = Settings(api_key="", transcribe_model="custom/model", _env_file=None)
    with TestClient(create_app(settings, service_factory)) as client:
        assert client.get("/v1/models/custom/model").status_code == 200
        assert transcribe(client, transcription_model="custom/model").status_code == 200
        assert (
            transcribe(client, transcription_model=DEFAULT_TRANSCRIBE_MODEL).status_code
            == 404
        )


def test_monitoring_and_docs_are_public(client):
    project_file = Path(__file__).resolve().parents[2] / "pyproject.toml"
    with project_file.open("rb") as pyproject:
        version = tomllib.load(pyproject)["project"]["version"]
    client.headers.pop("Authorization")
    assert client.get("/health").status_code == 200
    assert client.get("/health").content == b""
    assert client.get("/info").json() == {
        "app_name": "stt-api",
        "app_version": version,
    }
    assert client.get("/docs").status_code == 200
    assert client.get("/openapi.json").status_code == 200
