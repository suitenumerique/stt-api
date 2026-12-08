from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.main import create_app
from app.schemas.audio import DEFAULT_TRANSCRIPTION_PROMPT
from app.services.nemotron_stt import NemotronGenerationOptions, NemotronSTT
from app.services.transcription import TranscriptionService, normalize_transcription
from app.tests.fake_pyannote import STT, install_fake_pyannote
from app.utils.config import Settings


@pytest.fixture
def native_result():
    return {
        "turn_level_transcription": [
            {"start": 0.0, "end": 1.0, "text": "Hello", "speaker": "A"},
            {"start": 1.0, "end": 2.0, "text": "world", "speaker": "B"},
        ],
        "word_level_transcription": [
            {"start": 0.2, "end": 0.8, "text": "Hello", "speaker": "A"},
            {"start": 0.9, "end": 1.5, "text": "world", "speaker": "B"},
        ],
    }


def test_native_output_keeps_public_payload(native_result):
    body = normalize_transcription(native_result).model_dump()
    assert set(body) == {"segments", "word_segments"}
    for segment, word in zip(body["segments"], body["word_segments"]):
        assert set(segment) == {"start", "end", "text", "speaker", "words"}
        assert set(word) == {"word", "start", "end", "score", "speaker"}
        assert segment["words"] == [word]
        assert segment["text"] == word["word"]
        assert word["score"] is None
    assert body["segments"][1]["words"][0]["start"] == 0.9


def test_word_assignment_uses_overlap_and_nearest_turn(native_result):
    words = native_result["word_level_transcription"]
    words[0].pop("speaker")
    words[1].update(start=3.0, end=3.2, speaker=None)
    result = normalize_transcription(native_result)
    assert [s.words[0].word for s in result.segments] == ["Hello", "world"]


def test_silence_keeps_empty_lists():
    result = normalize_transcription(
        {"turn_level_transcription": [], "word_level_transcription": []}
    )
    assert result.model_dump() == {"segments": [], "word_segments": []}


@pytest.mark.parametrize(
    "options",
    [
        {"diarization_batch_size": 7},
        {"nemotron_max_clip_seconds": 0},
        {"nemotron_timeout_seconds": 0},
        {"nemotron_timeout_seconds": "inf"},
    ],
)
def test_invalid_inference_settings(options):
    with pytest.raises(ValidationError):
        Settings(api_key="", _env_file=None, **options)


@pytest.fixture
def backend(native_result, monkeypatch):
    return install_fake_pyannote(monkeypatch, native_result)


@pytest.fixture
def settings():
    return Settings(
        api_key="",
        nemotron_base_url="http://nemotron:8000/v1",
        transcribe_model="custom/nemotron",
        diarization_batch_size=32,
        nemotron_max_clip_seconds=120,
        _env_file=None,
    )


@pytest.fixture
def service(backend, settings):
    service = TranscriptionService(settings)
    try:
        yield service
    finally:
        service.close()


def test_missing_nemotron_base_url(settings):
    with pytest.raises(ValueError, match="NEMOTRON_BASE_URL"):
        TranscriptionService(settings.model_copy(update={"nemotron_base_url": None}))


def test_air_gapped_pipeline_and_nemotron_settings(backend, settings, monkeypatch):
    assert settings.nemotron_timeout_seconds == 300
    monkeypatch.setenv("NEMOTRON_TIMEOUT_SECONDS", "45.5")
    settings = Settings(
        _env_file=None, **settings.model_dump(exclude={"nemotron_timeout_seconds"})
    )
    with TestClient(create_app(settings)) as client:
        stt = client.app.state.transcription_service.stt
        backend.assert_called_once_with(batch_size=32, mode="accuracy")
        assert isinstance(stt, STT)
        assert (stt.id, stt.target_max_duration) == ("custom/nemotron", 120)
        assert stt._client.timeout.read == 45.5
        assert not stt._client.is_closed
    backend.return_value.drop.assert_called_once()
    assert stt._client.is_closed


def test_failed_nemotron_client_setup_releases_diarization(
    backend, settings, monkeypatch
):
    monkeypatch.setattr(
        NemotronSTT, "__init__", Mock(side_effect=RuntimeError("client setup failed"))
    )
    with pytest.raises(RuntimeError, match="client setup failed"):
        TranscriptionService(settings)
    backend.return_value.drop.assert_called_once()


@pytest.mark.parametrize(
    ("fields", "expected_counts"),
    [
        ({}, (None, None, None)),
        ({"diarization_num_speakers": "2"}, (2, None, None)),
        ({"diarization_min_speakers": "2"}, (None, 2, None)),
        ({"diarization_max_speakers": "4"}, (None, None, 4)),
        (
            {"diarization_min_speakers": "2", "diarization_max_speakers": "2"},
            (None, 2, 2),
        ),
    ],
)
def test_diarization_options_reach_pyannote(backend, settings, fields, expected_counts):
    if fields:
        fields = {
            **fields,
            "diarization_vad_sensitivity": "0",
            "diarization_crosstalk_sensitivity": "5",
            "diarization_verbose": "false",
        }
    with TestClient(create_app(settings)) as client:
        response = client.post(
            "/v1/audio/transcriptions",
            files={"file": ("sample.wav", b"mock audio", "audio/wav")},
            data=fields,
        )
    assert response.status_code == 200
    backend.return_value.transcribe.assert_called_once()
    expected_options = dict(
        zip(("num_speakers", "min_speakers", "max_speakers"), expected_counts)
    )
    if fields:
        expected_options.update(
            vad_sensitivity=0.0, crosstalk_sensitivity=5.0, verbose=False
        )
    assert backend.return_value.transcribe.call_args.kwargs == expected_options


@pytest.mark.parametrize("fail", [False, True])
def test_service_uses_existing_file_and_resets_request_state(
    service, backend, native_result, fail, tmp_path
):
    audio_path = tmp_path / "audio"
    audio_path.write_bytes(b"audio")

    generation_options = NemotronGenerationOptions(0.5, 0.8, 42, 1024)

    def transcribe(path, adapter, **speaker_counts):
        assert path == str(audio_path)
        assert audio_path.read_bytes() == b"audio"
        assert adapter is service.stt
        assert adapter.language == "fr"
        assert adapter.prompt == "Transcrivez mot à mot."
        assert adapter.generation_options == generation_options
        assert not adapter.word_timestamps
        adapter.unaligned_transcripts.extend(["Hello.", "World."])
        if fail:
            raise RuntimeError("inference failed")
        return native_result

    backend.return_value.transcribe.side_effect = transcribe
    options = {
        "prompt": "Transcrivez mot à mot.",
        "word_timestamps": False,
        "generation_options": generation_options,
    }
    if fail:
        with pytest.raises(RuntimeError, match="inference failed"):
            service.transcribe(audio_path, "fr", **options)
    else:
        result = service.transcribe(audio_path, "fr", **options)
        assert result.model_dump() == {
            "segments": [],
            "word_segments": [],
            "text": "Hello. World.",
        }
    assert service.stt.language is None
    assert service.stt.prompt is None
    assert service.stt.generation_options is None
    assert service.stt.word_timestamps
    assert service.stt.unaligned_transcripts == []
    assert audio_path.read_bytes() == b"audio"
    backend.return_value.transcribe.side_effect = None
    assert service.transcribe(
        audio_path,
        None,
        prompt=DEFAULT_TRANSCRIPTION_PROMPT,
        generation_options=generation_options,
    ).segments


def test_model_lifecycle(service_factory):
    settings = Settings(api_key="", _env_file=None)
    with TestClient(create_app(settings, service_factory)) as client:
        assert client.get("/health").status_code == 200
        service_factory.assert_called_once_with(settings)
        service_factory.return_value.close.assert_not_called()
    service_factory.return_value.close.assert_called_once()
