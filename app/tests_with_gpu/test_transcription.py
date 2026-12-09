"""Opt-in inference smoke test; excluded from the default CPU test suite."""

import json
import os
from collections import Counter
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.utils.config import Settings


def test_real_transcription_response():
    audio_path = os.environ.get("STT_TEST_AUDIO")
    if not audio_path:
        pytest.skip("Set STT_TEST_AUDIO to a short audio file containing speech")
    settings = Settings()
    headers = {"Authorization": f"Bearer {settings.api_key.get_secret_value()}"}
    with (
        TestClient(create_app(settings)) as client,
        Path(audio_path).open("rb") as audio,
    ):
        response = client.post(
            "/v1/audio/transcriptions",
            headers=headers,
            files={"file": (Path(audio_path).name, audio)},
        )
        audio.seek(0)
        unaligned = client.post(
            "/v1/audio/transcriptions",
            headers=headers,
            files={"file": (Path(audio_path).name, audio)},
            data={"transcription_word_timestamps": "false"},
        )
    assert response.status_code == 200, response.text
    body = response.json()
    assert set(body) == {"segments", "word_segments"}
    assert body["segments"] and body["word_segments"]
    nested = []
    for segment in body["segments"]:
        assert set(segment) == {"start", "end", "text", "words", "speaker"}
        assert segment["end"] >= segment["start"]
        nested.extend(segment["words"])
    for word in body["word_segments"]:
        assert set(word) == {"word", "start", "end", "score", "speaker"}
    assert Counter(json.dumps(w, sort_keys=True) for w in nested) == Counter(
        json.dumps(w, sort_keys=True) for w in body["word_segments"]
    )
    assert unaligned.status_code == 200, unaligned.text
    body = unaligned.json()
    assert body["segments"] == body["word_segments"] == []
    assert body["text"].strip()
