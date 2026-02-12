# Standard library imports
from pathlib import Path
import os

# Third-party imports
import numpy as np
import torch
import whisper

# Local imports
from joint_embedding_dataset.audio_transcription.transcript0_config import config


class WhisperTranscriber:
    def __init__(self, model_size=config.WHISPER_MODEL, device=config.DEVICE):
        self.device = device
        print(f"Loading Whisper model - size: {model_size}...")
        
        # Normalize device to string (torch_directml.device() -> 'cpu' or 'dml:0')
        device_str = self._normalize_device_str(device)
        
        # Ensure Whisper cache directory exists
        whisper_cache = config.MODELS_DIR / "whisper"
        whisper_cache.mkdir(parents=True, exist_ok=True)
        os.environ["XDG_CACHE_HOME"] = str(whisper_cache)
        
        self.model = whisper.load_model(model_size, device=device_str)
        print(f"Model correctly loaded on {device_str}")
    
    @staticmethod
    def _normalize_device_str(device):
        """Convert any device type to string (torch.device, torch_directml, etc)."""
        if isinstance(device, str):
            return device
        if hasattr(device, "type"):
            dt = device.type
            if dt in {"cpu", "cuda", "mps"}:
                return dt
            return "cpu"
        return "cpu"
    
    def transcribe_segment(self, audio, sr=16000, language=config.WHISPER_LANGUAGE):
        """Transcribe an audio segment with ATC parameters"""
        # Whisper expects 16kHz
        if sr != 16000:
            import librosa
            audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
            sr = 16000
        
        # Transcribe with ATC-specific parameters
        result = self.model.transcribe(
            audio,
            language=language,
            initial_prompt=config.INITIAL_PROMPT,
            condition_on_previous_text=False,
            # Decoding parameters
            temperature=0.0,
            best_of=5,
            beam_size=5,
            # Speech detection parameters
            no_speech_threshold=0.3,
            compression_ratio_threshold=3.0,
            word_timestamps=True
        )
        
        return result["segments"]
    
    def transcribe_file(self, audio_path, language=config.WHISPER_LANGUAGE):
        """Transcribe a complete audio file"""
        return self.transcribe_segment(audio_path, language=language)