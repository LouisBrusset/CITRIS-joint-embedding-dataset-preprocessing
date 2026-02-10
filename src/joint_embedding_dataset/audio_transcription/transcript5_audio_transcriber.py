# Standard library imports
from pathlib import Path

# Third-party imports
import numpy as np
import torch
import whisper

# Local imports
from joint_embedding_dataset.audio_transcription.transcript0_config import WHISPER_MODEL, WHISPER_LANGUAGE, INITIAL_PROMPT, ATC_VAD_PARAMS, DEVICE


class WhisperTranscriber:
    def __init__(self, model_size=WHISPER_MODEL, device=DEVICE):
        self.device = device
        print(f"Loading Whisper model - size: {model_size}...")
        self.model = whisper.load_model(model_size, device=device)
        print(f"Model correctly loaded on {device}")
    
    def transcribe_segment(self, audio, sr=16000, language=WHISPER_LANGUAGE):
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
            initial_prompt=INITIAL_PROMPT,
            condition_on_previous_text=False,
            # Decoding parameters
            temperature=0.0,
            best_of=5,
            beam_size=5,
            # Speech detection parameters
            no_speech_threshold=0.3,
            compression_ratio_threshold=3.0,
            log_prob_threshold=-1.0,
            word_timestamps=True
        )
        
        return result["segments"]
    
    def transcribe_file(self, audio_path, language=WHISPER_LANGUAGE):
        """Transcribe a complete audio file"""
        return self.transcribe_segment(audio_path, language=language)