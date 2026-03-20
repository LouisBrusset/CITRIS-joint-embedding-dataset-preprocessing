# Standard library imports
from pathlib import Path

# Third-party imports
import numpy as np
import torch
import librosa

# Local imports
from joint_embedding_dataset.audio_transcription.transcript0_config import config
from joint_embedding_dataset.audio_transcription.transcript1_audio_processor import AudioProcessor


class NoiseProfile:
    """
    Class to estimate noise profile from a given audio segment.
    This class uses the AudioProcessor to load and process the audio, cutting a segment that is likely to contain only noise and write it in wav format.

    The use have to be careful to select a segment that is representative of the noise in the audio, and that does not contain speech or other important sounds.
    Then th user must specify the path to the file and the timecodes of the noise segment (in seconds) to extract the noise profile.
    """
    def __init__(self, audio_processor=AudioProcessor):
        self.audio_processor = audio_processor
    
    def estimate_noise_profile(self, file_path: Path, noise_begin: float = 0.0, noise_end: float = 5.0, save_noise: bool = True):
        """
        Estimate noise profile from the first few seconds of the audio.
        
        Args:
            file_path: Path to the input audio file (MP3 or WAV)
            noise_begin: Start time of the noise segment in seconds
            noise_end: End time of the noise segment in seconds
            save_noise: Whether to save the extracted noise segment as a WAV file in TEMP_DIR

        Returns:
            noise_segment: 1D numpy array of the noise segment
            sr: Sample rate of the noise segment
        """
        audio, sr = self.audio_processor.load_audio(file_path)
        noise_segment = self.audio_processor.extract_segment(audio, sr, noise_begin, noise_end)
        if save_noise:
            noise_output_path = Path(config.TEMP_DIR) / "noise_profile.wav"
            self.audio_processor.save_audio(noise_segment, sr, noise_output_path)
        return noise_segment, sr


class AudioDenoiser:
    """
    Class AudioDenoiser for adaptive audio denoising.
    Arguments:
        - method: str, "spectral" for spectral subtraction, "demucs" for deep learning-based denoising (if available), if "none" or not specified, no denoising is applied.
        - device: str, "cuda" or "dml" or "cpu" for deep learning models
    """
    def __init__(self, method: str = "spectral", device=config.DEVICE):
        self.method = method
        self.device = device
    
    def denoise(self, audio: np.ndarray, sr: int):
        """
        Denoise the audio using the specified method.
        
        Args:
            audio: 1D numpy array of audio samples
            sr: Sample rate of the audio

        Returns:
            denoised_audio: 1D numpy array of the denoised audio
        """
        if self.method == "spectral":
            return self._spectral_subtraction(audio, sr)
        elif self.method == "demucs":
            return self._demucs_denoise(audio, sr)
        elif self.method == "none":
            return audio
        else:
            return audio
    
    def _spectral_subtraction(self, audio: np.ndarray, sr: int, noise_threshold: float = 0.1):
        """
        Simple spectral subtraction filtering.
        We use the Noise profile class to estimate the noise profile, and then we apply spectral subtraction to reduce the noise.
        
        Here I specifically searched for noise. I found in "koak_20260206_204426.mp3" from 579s to 580s (9'39'' to 9'40'').

        Args:
            audio: 1D numpy array of audio samples
            sr: Sample rate of the audio
            noise_threshold: float, scaling factor for noise subtraction (default: 0.1)

        Returns:
            denoised_audio: 1D numpy array of the denoised audio
        """
        noisy_audio_path = config.INPUT_DIR / "koak_20260206_204426.mp3"
        noise_profile = NoiseProfile().estimate_noise_profile(noisy_audio_path, noise_begin=579.0, noise_end=580.0)[0]
        noise_fft = librosa.stft(noise_profile, n_fft=2048, hop_length=512)
        noise_magnitude = np.abs(noise_fft).mean(axis=1)  # Average magnitude across time

        audio_fft = librosa.stft(audio, n_fft=2048, hop_length=512)
        magnitude = np.abs(audio_fft)
        phase = np.exp(1.j * np.angle(audio_fft))
        
        # Noise subtraction & reconstruction
        magnitude_denoised = magnitude - noise_threshold * noise_magnitude[:, np.newaxis]
        magnitude_denoised = np.maximum(magnitude_denoised, 0)
        denoised = librosa.istft(magnitude_denoised * phase, hop_length=512)
        return denoised
    
    def _demucs_denoise(self, audio: np.ndarray, sr: int):
        """
        Denoising with Demucs (if installed).
        
        Args:
            audio: 1D numpy array of audio samples
            sr: Sample rate of the audio

        Returns:
            denoised_audio: 1D numpy array of the denoised audio
        """
        try:
            from demucs import pretrained
            from demucs.apply import apply_model
            
            model = pretrained.get_model('htdemucs').to(self.device)
            
            audio_tensor = torch.from_numpy(audio).float().to(self.device)
            audio_tensor = audio_tensor.unsqueeze(0).unsqueeze(0)  # [1, 1, T]
            
            # Apply the model to get the denoised source (first source is usually the vocals)
            with torch.no_grad():
                sources = apply_model(model, audio_tensor, device=self.device)
                denoised = sources[0, 0].cpu().numpy()  # First source (vocals)
            return denoised
        except ImportError:
            print("Demucs not installed, using spectral filtering instead.")
            return self._spectral_subtraction(audio, sr)