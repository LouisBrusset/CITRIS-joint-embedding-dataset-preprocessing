# Standard library imports
from pathlib import Path

# Third-party imports
import numpy as np
import torch
import librosa

# Local imports
from joint_embedding_dataset.audio_transcription.transcript0_config import config


class AudioDenoiser:
    """
    Class AudioDenoiser for adaptive audio denoising.
    Arguments:
        - method: str, "spectral" for spectral subtraction, "demucs" for deep learning-based denoising (if available), if "none" or not specified, no denoising is applied.
        - device: str, "cuda" or "dml" or "cpu" for deep learning models
    """
    def __init__(self, method="spectral", device=config.DEVICE):
        self.method = method
        self.device = device
    
    def denoise(self, audio, sr):
        """Denoise the audio using the specified method."""
        if self.method == "spectral":
            return self._spectral_subtraction(audio, sr)
        elif self.method == "demucs":
            return self._demucs_denoise(audio, sr)
        elif self.method == "none":
            return audio
        else:
            return audio
    
    def _spectral_subtraction(self, audio, sr, noise_threshold=0.1):
        """Simple spectral subtraction filtering."""
        D = librosa.stft(audio, n_fft=2048, hop_length=512)
        magnitude = np.abs(D)
        phase = np.exp(1.j * np.angle(D))
        
        # Noise estimation (using the first 50 frames)
        # This method is really simple
        # We can improve it later by using a selected dataset-specific noise profile (audio with noise only)
        noise_frames = min(50, magnitude.shape[1])
        noise_profile = np.mean(magnitude[:, :noise_frames], axis=1, keepdims=True)
        
        # Noise subtraction & reconstruction
        magnitude_denoised = magnitude - noise_threshold * noise_profile
        magnitude_denoised = np.maximum(magnitude_denoised, 0)
        denoised = librosa.istft(magnitude_denoised * phase, hop_length=512)
        return denoised
    
    def _demucs_denoise(self, audio, sr):
        """Denoising with Demucs (if installed)."""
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