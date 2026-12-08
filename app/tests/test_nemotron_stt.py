import json
import wave
from base64 import b64decode
from io import BytesIO
from unittest.mock import MagicMock, Mock

import httpx
import pytest
from pydantic import SecretStr

from app.schemas.audio import DEFAULT_TRANSCRIPTION_PROMPT
from app.services.nemotron_stt import NemotronSTT


@pytest.fixture
def adapter():
    adapter = NemotronSTT(
        model="custom/nemotron",
        max_clip_seconds=300,
        base_url="http://nemotron:8000/v1/",
        api_key=SecretStr("nemotron-key"),
    )
    try:
        yield adapter
    finally:
        adapter.close()


def test_cut_points_and_clip_limit(adapter):
    assert adapter._clip_samples(
        850 * adapter.sample_rate,
        [0, 60, 255, 290, 290, 302, 545, 546, 580, 595, 845, 850],
    ) == [
        (start * adapter.sample_rate, end * adapter.sample_rate)
        for start, end in [(0, 290), (290, 580), (580, 850)]
    ]
    assert adapter._clip_samples(0, None) == []


def test_cut_window_boundary_and_hard_cap(adapter):
    assert adapter._clip_samples(925 * adapter.sample_rate, [240, 255, 509, 745]) == [
        (start * adapter.sample_rate, end * adapter.sample_rate)
        for start, end in [(0, 255), (255, 555), (555, 855), (855, 925)]
    ]


@pytest.mark.parametrize("cut_points", [[-1], [21], [10, 5], [float("nan")]])
def test_rejects_invalid_cut_points(adapter, cut_points):
    with pytest.raises(ValueError, match="Cut points"):
        adapter._clip_samples(20 * adapter.sample_rate, cut_points)


@pytest.mark.parametrize("word_timestamps", [True, False])
@pytest.mark.parametrize(
    "request_prompt", [DEFAULT_TRANSCRIPTION_PROMPT, "Transcrivez mot à mot."]
)
def test_apply_sends_wav_requests_in_clip_order(
    adapter, monkeypatch, word_timestamps, request_prompt
):
    client_options = adapter._client.headers
    adapter.language = "fr"
    adapter.prompt = request_prompt
    adapter.word_timestamps = word_timestamps
    monkeypatch.setattr(adapter, "_max_clip_seconds", 1)
    clip_starts = []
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
            clip_starts.append(first_sample)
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
        return httpx.Response(200, json=completion)

    with httpx.Client(
        transport=httpx.MockTransport(handler), headers=client_options
    ) as client:
        monkeypatch.setattr(adapter, "_client", client)
        words = adapter.apply({"waveform": waveform})
    assert clip_starts == [0, sample_rate]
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
    adapter, finish_reason, alignment, message, monkeypatch
):
    response = httpx.Response(
        200,
        json={
            "choices": [{"finish_reason": finish_reason}],
            "ctc_timestamps": alignment,
        },
        request=httpx.Request("POST", "http://nemotron:8000/v1/chat/completions"),
    )
    monkeypatch.setattr(adapter._client, "post", Mock(return_value=response))
    samples = MagicMock()
    pcm = samples.__getitem__.return_value
    cast = pcm.__mul__.return_value.round.return_value.clip.return_value.astype
    cast.return_value.tobytes.return_value = b"\0\0"
    with pytest.raises(RuntimeError, match=message):
        adapter._transcribe_clip((0, 1), waveform=samples, prompt="Transcribe")
