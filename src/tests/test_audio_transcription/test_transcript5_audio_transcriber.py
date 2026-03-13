import numpy as np
import pytest

pytest.importorskip("whisper")

from joint_embedding_dataset.audio_transcription.transcript5_audio_transcriber import WhisperTranscriber


def test_normalize_device_str_handles_string_and_object():
    class FakeDevice:
        type = "cuda"

    assert WhisperTranscriber._normalize_device_str("cpu") == "cpu"
    assert WhisperTranscriber._normalize_device_str(FakeDevice()) == "cuda"


def test_transcribe_segment_resamples_audio_when_needed(monkeypatch):
    transcriber = WhisperTranscriber.__new__(WhisperTranscriber)
    captured = {}

    class FakeModel:
        def transcribe(self, audio, **kwargs):
            captured["audio"] = audio
            captured["kwargs"] = kwargs
            return {"segments": [{"start": 0.0, "end": 0.7, "text": "hello"}]}

    transcriber.model = FakeModel()

    monkeypatch.setattr(
        "librosa.resample",
        lambda audio, orig_sr, target_sr: np.array([9.0, 8.0, 7.0], dtype=np.float32),
    )

    result = transcriber.transcribe_segment(np.array([1.0, 2.0], dtype=np.float32), sr=8000)

    assert result == [{"start": 0.0, "end": 0.7, "text": "hello"}]
    assert np.array_equal(captured["audio"], np.array([9.0, 8.0, 7.0], dtype=np.float32))
    assert captured["kwargs"]["word_timestamps"] is True


def test_transcribe_file_delegates_to_transcribe_segment(monkeypatch):
    transcriber = WhisperTranscriber.__new__(WhisperTranscriber)

    monkeypatch.setattr(
        transcriber,
        "transcribe_segment",
        lambda audio_path, language: [{"text": f"{audio_path}-{language}"}],
    )

    result = transcriber.transcribe_file("clip.wav", language="fr")

    assert result == [{"text": "clip.wav-fr"}]
