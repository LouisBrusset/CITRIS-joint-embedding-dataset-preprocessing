from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from joint_embedding_dataset.audio_transcription.transcript1_audio_processor import AudioProcessor
from joint_embedding_dataset.audio_transcription.transcript0_config import config


# Path to a real audio file used across all tests
SAMPLE_MP3 = Path(__file__).parent.parent.parent.parent / "data" / "raw_audio" / "koak_20260206_204426.mp3"


def test_load_audio_returns_numpy_array_with_correct_sample_rate():
    """load_audio should return a mono float32 array at the target sample rate."""
    audio, sr = AudioProcessor.load_audio(SAMPLE_MP3)
    assert isinstance(audio, np.ndarray)
    assert audio.ndim == 1           # mono
    assert sr == config.TARGET_SAMPLE_RATE
    assert len(audio) > 0


def test_save_audio_creates_wav_file(tmp_path):
    """save_audio should write a valid .wav file at the given path."""
    audio, sr = AudioProcessor.load_audio(SAMPLE_MP3)
    output_wav = tmp_path / "output.wav"

    AudioProcessor.save_audio(audio, sr, output_wav)
    assert output_wav.exists()
    assert output_wav.suffix == ".wav"

    # original MP3 must not be touched
    assert SAMPLE_MP3.exists()
    output_wav.unlink()  # clean up


def test_extract_segment_returns_correct_length():
    """extract_segment should return exactly (end - start) * sr samples."""
    audio, sr = AudioProcessor.load_audio(SAMPLE_MP3)
    start, end = 1.0, 3.0

    segment = AudioProcessor.extract_segment(audio, sr, start, end)
    expected_samples = int((end - start) * sr)
    assert len(segment) == expected_samples


def test_extract_save_reload_roundtrip(tmp_path):
    """
    Extracting a segment, saving it, then reloading should give the same data.
    load → extract → save → reload
    """
    audio, sr = AudioProcessor.load_audio(SAMPLE_MP3)
    segment = AudioProcessor.extract_segment(audio, sr, 0.0, 2.0)
    output_wav = tmp_path / "segment.wav"
    AudioProcessor.save_audio(segment, sr, output_wav)
    assert output_wav.exists()

    reloaded, reloaded_sr = AudioProcessor.load_audio(output_wav, target_sr=sr)
    assert reloaded_sr == sr
    assert len(reloaded) == len(segment)
    assert np.allclose(reloaded, segment, atol=1e-4)
    output_wav.unlink()  # clean up


def test_convert_mp3_to_wav_produces_wav_file(tmp_path):
    """convert_mp3_to_wav should create a .wav file and return (path, audio, sr)."""
    output_wav = tmp_path / "converted.wav"
    result_path, audio, sr = AudioProcessor.convert_mp3_to_wav(SAMPLE_MP3, output_path=output_wav)

    assert result_path == output_wav
    assert result_path.exists()
    assert result_path.suffix == ".wav"
    assert isinstance(audio, np.ndarray)
    assert sr == config.TARGET_SAMPLE_RATE

    # original MP3 must not be touched
    assert SAMPLE_MP3.exists()
    output_wav.unlink()  # clean up


if __name__ == "__main__":
    test_load_audio_returns_numpy_array_with_correct_sample_rate()
    test_save_audio_creates_wav_file(tmp_path=config.TEMP_DIR)
    test_extract_segment_returns_correct_length()
    test_extract_save_reload_roundtrip(tmp_path=config.TEMP_DIR)
    test_convert_mp3_to_wav_produces_wav_file(tmp_path=config.TEMP_DIR)
    print("All tests passed!")