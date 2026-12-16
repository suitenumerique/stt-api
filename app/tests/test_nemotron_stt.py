import json
import wave
from base64 import b64decode
from io import BytesIO
from threading import Event
from unittest.mock import MagicMock, Mock

import httpx
import pytest
from pydantic import SecretStr

from app.schemas.audio import DEFAULT_TRANSCRIPTION_PROMPT
from app.services.nemotron_stt import NemotronOptions, NemotronSTT


@pytest.fixture
def adapter():
    adapter = NemotronSTT(
        model="custom/nemotron",
        max_clip_seconds=300,
        timeout_seconds=300,
        base_url="http://nemotron:8000/v1/",
        api_key=SecretStr("nemotron-key"),
    )
    try:
        yield adapter
    finally:
        adapter.close()


@pytest.mark.parametrize("word_timestamps", [True, False])
@pytest.mark.parametrize("concurrent_clips", [1, 2])
@pytest.mark.parametrize(
    "request_prompt", [DEFAULT_TRANSCRIPTION_PROMPT, "Transcrivez mot à mot."]
)
def test_apply_sends_wav_requests_in_clip_order(
    adapter, monkeypatch, word_timestamps, request_prompt, concurrent_clips
):
    client_options = adapter._client.headers
    adapter.options = NemotronOptions(
        "fr", request_prompt, word_timestamps, 0.5, 0.8, 42, 1024
    )
    monkeypatch.setattr(adapter, "_max_clip_seconds", 1)
    monkeypatch.setattr(adapter, "_concurrent_clips", concurrent_clips)
    completion_order = []
    second_clip_done = Event()
    sample_rate = adapter.sample_rate
    waveform = Mock()
    samples = waveform.squeeze.return_value.cpu.return_value.numpy.return_value
    samples.__len__ = Mock(return_value=sample_rate + 2)

    def get_clip(bounds):
        pcm_clip = MagicMock()
        cast = pcm_clip.__mul__.return_value.round.return_value.clip.return_value.astype
        cast.return_value.tobytes.return_value = bounds.start.to_bytes(2, "little") * (
            bounds.stop - bounds.start
        )
        return pcm_clip

    samples.__getitem__ = Mock(side_effect=get_clip)

    def handler(request):
        assert str(request.url) == "http://nemotron:8000/v1/chat/completions"
        assert request.headers["Authorization"] == "Bearer nemotron-key"
        body = json.loads(request.content)
        assert body["model"] == "custom/nemotron"
        assert body["temperature"] == 0.5
        assert body["top_p"] == 0.8
        assert body["seed"] == 42
        assert body["max_tokens"] == 1024
        if word_timestamps:
            assert body["mm_processor_kwargs"] == {"capture_ctc_timestamps": True}
        else:
            assert "mm_processor_kwargs" not in body
        assert body["chat_template_kwargs"] == {"enable_thinking": False}
        assert not body["skip_special_tokens"]
        prompt, audio = body["messages"][0]["content"]
        assert (
            prompt["text"]
            == f"{request_prompt} The expected primary language code is fr."
        )
        prefix, payload = audio["audio_url"]["url"].split(",", 1)
        assert prefix == "data:audio/wav;base64"
        with wave.open(BytesIO(b64decode(payload)), "rb") as wav:
            assert wav.getnchannels() == 1
            assert wav.getsampwidth() == 2
            assert wav.getframerate() == sample_rate
            first_sample = int.from_bytes(wav.readframes(1), "little")
            assert wav.getnframes() == (2 if first_sample else sample_rate)
        text = f" word{first_sample} "
        completion = {
            "choices": [{"finish_reason": "stop", "message": {"content": text}}]
        }
        if word_timestamps:
            completion["ctc_timestamps"] = {
                "error": None,
                "words": [{"start": 0, "end": 2, "word": text}],
            }
        if concurrent_clips == 2 and first_sample == 0:
            assert second_clip_done.wait(timeout=5)
        completion_order.append(first_sample)
        if first_sample != 0:
            second_clip_done.set()
        return httpx.Response(200, json=completion)

    with httpx.Client(
        transport=httpx.MockTransport(handler), headers=client_options
    ) as client:
        monkeypatch.setattr(adapter, "_client", client)
        words = adapter.apply({"waveform": waveform}, cut_points=[0.9])
    expected_order = [0, sample_rate] if concurrent_clips == 1 else [sample_rate, 0]
    assert completion_order == expected_order
    if word_timestamps:
        assert words == [
            (0.0, 1.0, "word0"),
            (1.0, 1.0 + 2 / sample_rate, f"word{sample_rate}"),
        ]
        assert adapter.unaligned_transcripts == []
    else:
        assert words == []
        assert adapter.unaligned_transcripts == ["word0", f"word{sample_rate}"]


@pytest.mark.parametrize(
    ("finish_reason", "alignment", "message"),
    [
        ("length", None, "unexpected finish reason: length"),
        ("stop", None, "missing CTC timestamps"),
        ("stop", {"error": "no_capture"}, "CTC alignment failed: no_capture"),
    ],
)
def test_rejects_incomplete_transcriptions(
    adapter, finish_reason, alignment, message, monkeypatch, caplog
):
    caplog.set_level("INFO", logger="api")
    completion = {
        "choices": [
            {"finish_reason": finish_reason, "message": {"content": "partial text"}}
        ],
        "ctc_timestamps": alignment,
    }
    if finish_reason == "length":
        completion.update(
            id="chatcmpl-test",
            model="custom/nemotron",
            usage={
                "prompt_tokens": 3800,
                "completion_tokens": 4096,
                "total_tokens": 7896,
            },
        )
    response = httpx.Response(
        200,
        json=completion,
        request=httpx.Request("POST", "http://nemotron:8000/v1/chat/completions"),
    )
    monkeypatch.setattr(adapter._client, "post", Mock(return_value=response))
    samples = MagicMock()
    pcm = samples.__getitem__.return_value
    cast = pcm.__mul__.return_value.round.return_value.clip.return_value.astype
    cast.return_value.tobytes.return_value = b"\0\0"
    with pytest.raises(RuntimeError, match=message):
        adapter._transcribe_clip(
            (0, 1),
            waveform=samples,
            prompt="Transcribe",
            options=NemotronOptions(None, "Transcribe", True, 0, 1, 0, 4096),
        )
    assert f"finish_reason={finish_reason!r}, requested_max_tokens=4096" in caplog.text
    if finish_reason == "length":
        assert "response_id='chatcmpl-test', model='custom/nemotron'" in caplog.text
        assert (
            "prompt_tokens=3800, completion_tokens=4096, total_tokens=7896"
            in caplog.text
        )
    else:
        assert (
            "prompt_tokens=None, completion_tokens=None, total_tokens=None"
            in caplog.text
        )
    assert "partial text" not in caplog.text
