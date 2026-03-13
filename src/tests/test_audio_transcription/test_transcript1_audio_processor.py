from pathlib import Path

import numpy as np
import pytest

from joint_embedding_dataset.audio_transcription.transcript1_audio_processor import AudioProcessor


def test_load_audio_returns_loaded_audio(monkeypatch):
    expected_audio = np.array([0.1, 0.2, 0.3], dtype=np.float32)

    def fake_load(file_path, sr, mono):
        assert file_path == "input.wav"
        assert sr == 8000
        assert mono is True
        return expected_audio, 8000

    monkeypatch.setattr(
        "joint_embedding_dataset.audio_transcription.transcript1_audio_processor.librosa.load",
        fake_load,
    )

    audio, sample_rate = AudioProcessor.load_audio("input.wav", target_sr=8000)

    assert sample_rate == 8000
    assert np.array_equal(audio, expected_audio)


def test_load_audio_wraps_loader_exception(monkeypatch):
    def fake_load(*args, **kwargs):
        raise RuntimeError("bad file")

    monkeypatch.setattr(
        "joint_embedding_dataset.audio_transcription.transcript1_audio_processor.librosa.load",
        fake_load,
    )

    with pytest.raises(Exception, match="Error loading audio"):
        AudioProcessor.load_audio("input.wav")


def test_extract_segment_returns_expected_slice():
    audio = np.arange(20, dtype=np.float32)

    segment = AudioProcessor.extract_segment(audio, sr=4, start_time=1.0, end_time=3.0)

    assert np.array_equal(segment, np.array([4, 5, 6, 7, 8, 9, 10, 11], dtype=np.float32))


def test_convert_to_wav_uses_default_output_suffix(monkeypatch):
    expected_audio = np.array([0.0, 1.0], dtype=np.float32)
    captured = {}

    monkeypatch.setattr(
        AudioProcessor,
        "load_audio",
        staticmethod(lambda input_path: (expected_audio, 16000)),
    )

    def fake_save(audio, sr, output_path):
        captured["audio"] = audio
        captured["sr"] = sr
        captured["output_path"] = output_path

    monkeypatch.setattr(AudioProcessor, "save_audio", staticmethod(fake_save))

    output_path, audio, sample_rate = AudioProcessor.convert_to_wav("example.mp3")

    assert output_path == Path("example.wav")
    assert np.array_equal(audio, expected_audio)
    assert sample_rate == 16000
    assert captured["sr"] == 16000
    assert captured["output_path"] == Path("example.wav")
