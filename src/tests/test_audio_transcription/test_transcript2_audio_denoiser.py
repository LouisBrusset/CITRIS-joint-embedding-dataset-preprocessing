import numpy as np

from joint_embedding_dataset.audio_transcription.transcript2_audio_denoiser import AudioDenoiser


def test_denoise_returns_input_for_none_method():
    denoiser = AudioDenoiser(method="none")
    audio = np.array([0.1, 0.2, 0.3], dtype=np.float32)

    result = denoiser.denoise(audio, sr=16000)

    assert np.array_equal(result, audio)


def test_denoise_dispatches_to_spectral_subtraction(monkeypatch):
    denoiser = AudioDenoiser(method="spectral")
    audio = np.array([0.0, 0.5, -0.5], dtype=np.float32)

    monkeypatch.setattr(denoiser, "_spectral_subtraction", lambda a, sr: np.array([1.0, 2.0]))

    result = denoiser.denoise(audio, sr=8000)

    assert np.array_equal(result, np.array([1.0, 2.0]))


def test_denoise_dispatches_to_demucs(monkeypatch):
    denoiser = AudioDenoiser(method="demucs")
    audio = np.array([0.0, 0.5, -0.5], dtype=np.float32)

    monkeypatch.setattr(denoiser, "_demucs_denoise", lambda a, sr: np.array([3.0, 4.0]))

    result = denoiser.denoise(audio, sr=8000)

    assert np.array_equal(result, np.array([3.0, 4.0]))


def test_spectral_subtraction_returns_non_empty_signal():
    denoiser = AudioDenoiser(method="spectral")
    duration_seconds = 1.0
    sample_rate = 16000
    time_axis = np.linspace(0, duration_seconds, int(sample_rate * duration_seconds), endpoint=False)
    audio = np.sin(2 * np.pi * 440 * time_axis).astype(np.float32)

    result = denoiser._spectral_subtraction(audio, sample_rate)

    assert result.size > 0
    assert np.isfinite(result).all()
