import numpy as np
import pytest

from joint_embedding_dataset.audio_transcription.transcript0_config import config
from joint_embedding_dataset.audio_transcription.transcript2_audio_denoiser import AudioDenoiser, NoiseProfile
from joint_embedding_dataset.audio_transcription.transcript1_audio_processor import AudioProcessor


# Audio file and noise timecodes identified manually (pure background noise section)
SAMPLE_MP3 = config.INPUT_DIR / "koak_20260206_204426.mp3"
NOISE_BEGIN = 578.4   # 9'38''
NOISE_END   = 579.1   # 9'39''


# ---------------------------------------------------------------------------
# NoiseProfile
# ---------------------------------------------------------------------------

def test_noise_profile_returns_numpy_array():
    """estimate_noise_profile should return a 1-D float array and the sample rate."""
    profiler = NoiseProfile()
    noise_segment, sr = profiler.estimate_noise_profile(SAMPLE_MP3, NOISE_BEGIN, NOISE_END)

    assert isinstance(noise_segment, np.ndarray)
    assert noise_segment.ndim == 1
    assert sr == config.TARGET_SAMPLE_RATE


def test_noise_profile_length_matches_timecodes():
    """The extracted noise segment must contain exactly (end - begin) * sr samples."""
    profiler = NoiseProfile()
    noise_segment, sr = profiler.estimate_noise_profile(SAMPLE_MP3, NOISE_BEGIN, NOISE_END)

    expected_samples = int((NOISE_END - NOISE_BEGIN) * sr)
    assert len(noise_segment) == expected_samples


def test_noise_profile_saves_wav_in_temp_dir():
    """estimate_noise_profile must write noise_profile.wav in TEMP_DIR."""
    noise_wav = config.TEMP_DIR / "noise_profile.wav"

    NoiseProfile().estimate_noise_profile(SAMPLE_MP3, NOISE_BEGIN, NOISE_END)

    assert noise_wav.exists()


def test_noise_profile_segment_is_not_silent():
    """The noise segment should contain actual (non-zero) audio energy."""
    profiler = NoiseProfile()
    noise_segment, _ = profiler.estimate_noise_profile(SAMPLE_MP3, NOISE_BEGIN, NOISE_END)

    assert np.max(np.abs(noise_segment)) > 0.0


# ---------------------------------------------------------------------------
# AudioDenoiser – spectral subtraction
# ---------------------------------------------------------------------------

# Speech section used for the denoising test: 5:40 → 7:40
SEGMENT_BEGIN = 340.0   # 5'40''
SEGMENT_END   = 460.0   # 7'40''


def test_spectral_denoising_produces_shorter_or_equal_length_output():
    """
    Denoise a 2-minute extract with spectral subtraction.
    ISTFT may trim a few samples, so the denoised length must be <= the input length
    but close enough (within one STFT hop of 512 samples).
    """
    audio, sr = AudioProcessor.load_audio(SAMPLE_MP3)
    segment = AudioProcessor.extract_segment(audio, sr, SEGMENT_BEGIN, SEGMENT_END)

    denoiser = AudioDenoiser(method="spectral")
    denoised = denoiser.denoise(segment, sr)

    assert isinstance(denoised, np.ndarray)
    assert denoised.ndim == 1
    assert len(denoised) > 0
    assert len(denoised) <= len(segment)
    assert len(segment) - len(denoised) <= 512   # at most one hop trimmed


def test_spectral_denoising_saves_result_to_temp_dir():
    """Denoised segment is saved as a WAV file in TEMP_DIR and is non-empty."""
    audio, sr = AudioProcessor.load_audio(SAMPLE_MP3)
    segment = AudioProcessor.extract_segment(audio, sr, SEGMENT_BEGIN, SEGMENT_END)

    denoiser = AudioDenoiser(method="spectral")
    denoised = denoiser.denoise(segment, sr)

    output_path = config.TEMP_DIR / "denoised_segment.wav"
    AudioProcessor.save_audio(denoised, sr, output_path)

    assert output_path.exists()
    assert output_path.stat().st_size > 0


def test_spectral_denoising_reduces_rms_energy():
    """Spectral subtraction should lower or maintain the RMS energy of the signal."""
    audio, sr = AudioProcessor.load_audio(SAMPLE_MP3)
    segment = AudioProcessor.extract_segment(audio, sr, SEGMENT_BEGIN, SEGMENT_END)

    denoiser = AudioDenoiser(method="spectral")
    denoised = denoiser.denoise(segment, sr)

    rms_before = np.sqrt(np.mean(segment ** 2))
    rms_after  = np.sqrt(np.mean(denoised[:len(segment)] ** 2))

    assert rms_after <= rms_before

