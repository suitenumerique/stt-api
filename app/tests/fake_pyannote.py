"""Test doubles for the mounted air-gapped pyannoteAI SDK."""

import sys
from abc import ABC, abstractmethod
from types import ModuleType
from unittest.mock import create_autospec


class STT(ABC):
    @property
    @abstractmethod
    def id(self): ...

    @property
    @abstractmethod
    def target_max_duration(self): ...

    @abstractmethod
    def apply(self, file, cut_points=None): ...


class Pipeline:
    def __init__(self, *, batch_size, mode): ...

    def transcribe(
        self,
        path,
        stt,
        num_speakers=None,
        min_speakers=None,
        max_speakers=None,
        vad_sensitivity=0.0,
        crosstalk_sensitivity=0.0,
        verbose=False,
    ): ...

    def drop(self): ...


def install_fake_pyannote(monkeypatch, transcription):
    local = ModuleType("pyannoteai.local")
    local.Pipeline = create_autospec(Pipeline)
    local.Pipeline.return_value.transcribe.return_value = transcription
    stt = ModuleType("pyannoteai.stt")
    stt.STT = STT
    monkeypatch.setitem(sys.modules, "pyannoteai.local", local)
    monkeypatch.setitem(sys.modules, "pyannoteai.stt", stt)
    return local.Pipeline
