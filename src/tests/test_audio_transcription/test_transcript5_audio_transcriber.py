import numpy as np
import pytest

from joint_embedding_dataset.audio_transcription.transcript5_audio_transcriptor import (
    WhisperTranscriber,
    choose_whisper_model,
)
from joint_embedding_dataset.audio_transcription.transcript0_config import config


def test_normalize_device_str_handles_string_and_object():
    class FakeDevice:
        type = "cuda"

    assert WhisperTranscriber._normalize_device_str("cpu") == "cpu"
    assert WhisperTranscriber._normalize_device_str(FakeDevice()) == "cuda"


def test_choose_whisper_model_prefers_existing_local_path(tmp_path):
    local_model = tmp_path / "model-dir"
    local_model.mkdir()

    resolved = choose_whisper_model(model_type="small", model_path=local_model)

    assert resolved == str(local_model)


def test_transcribe_segment_returns_whisper_output_object(monkeypatch):
    transcriber = WhisperTranscriber.__new__(WhisperTranscriber)
    captured = {}
    transcriber.vad_params = dict(config.ATC_VAD_PARAMS)
    transcriber.model_size_or_path = "small"
    transcriber.device_str = "cpu"

    class FakeWord:
        def __init__(self, word, start, end, probability):
            self.word = word
            self.start = start
            self.end = end
            self.probability = probability

    class FakeSegment:
        def __init__(self):
            self.start = 0.0
            self.end = 0.7
            self.text = " hello "
            self.words = [FakeWord("hello", 0.0, 0.3, 0.9)]

    class FakeInfo:
        language = "en"
        language_probability = 0.95
        duration = 12.3

    class FakeModel:
        def transcribe(self, input_data, **kwargs):
            captured["input_data"] = input_data
            captured["kwargs"] = kwargs
            return iter([FakeSegment()]), FakeInfo()

    transcriber.model = FakeModel()

    monkeypatch.setattr(
        transcriber,
        "_prepare_audio_input",
        lambda audio_input, sr=None: (np.array([9.0, 8.0, 7.0], dtype=np.float32), 16000),
    )

    result = transcriber.transcribe_segment(np.array([1.0, 2.0, 3.0], dtype=np.float32), sr=16000)

    assert isinstance(result, dict)
    assert "segments" in result
    assert "metadata" in result
    assert result["segments"][0]["text"] == "hello"
    assert result["metadata"]["language"] == "en"
    assert np.array_equal(captured["input_data"], np.array([9.0, 8.0, 7.0], dtype=np.float32))
    assert captured["kwargs"]["word_timestamps"] is True
    assert captured["kwargs"]["language"] == config.WHISPER_LANGUAGE
    assert captured["kwargs"]["vad_filter"] is True


def test_transcribe_file_uses_raw_audio_and_calls_vad(monkeypatch):
    captured = {}

    class FakeInfo:
        language = "en"
        language_probability = 0.90
        duration = 20.0

    class FakeModel:
        def __init__(self, *args, **kwargs):
            pass

        def transcribe(self, input_data, **kwargs):
            captured["input_data"] = input_data
            captured["kwargs"] = kwargs
            return iter([]), FakeInfo()

    monkeypatch.setattr(
        "joint_embedding_dataset.audio_transcription.transcript5_audio_transcriptor.WhisperModel",
        FakeModel,
    )

    transcriber = WhisperTranscriber(model_size="tiny", device="cpu")

    sample_audio_path = config.INPUT_DIR / "koak_20260206_204426.mp3"
    result = transcriber.transcribe_file(sample_audio_path, language="en", apply_vad=True)

    assert sample_audio_path.exists()
    assert isinstance(result, dict)
    assert result["segments"] == []
    assert result["metadata"]["language"] == "en"
    assert captured["input_data"] == str(sample_audio_path)
    assert captured["kwargs"]["vad_filter"] is True
    assert captured["kwargs"]["vad_parameters"] == config.ATC_VAD_PARAMS


def test_transcribe_file_can_skip_vad(monkeypatch):
    captured = {}

    class FakeInfo:
        language = "en"
        language_probability = 0.90
        duration = 20.0

    class FakeModel:
        def __init__(self, *args, **kwargs):
            pass

        def transcribe(self, input_data, **kwargs):
            captured["kwargs"] = kwargs
            return iter([]), FakeInfo()

    monkeypatch.setattr(
        "joint_embedding_dataset.audio_transcription.transcript5_audio_transcriptor.WhisperModel",
        FakeModel,
    )

    transcriber = WhisperTranscriber(model_size="tiny", device="cpu")

    sample_audio_path = config.INPUT_DIR / "koak_20260206_204426.mp3"
    result = transcriber.transcribe_file(sample_audio_path, language="en", apply_vad=False)

    assert result["segments"] == []
    assert captured["kwargs"]["vad_filter"] is False
    assert captured["kwargs"]["vad_parameters"] is None
