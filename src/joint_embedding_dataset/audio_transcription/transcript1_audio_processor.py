# Standard library imports
from pathlib import Path

# Third-party imports
import numpy as np
import librosa
import soundfile as sf

# Local imports
from joint_embedding_dataset.audio_transcription.transcript0_config import TARGET_SAMPLE_RATE


class AudioProcessor:
    @staticmethod
    def load_audio(file_path, target_sr=TARGET_SAMPLE_RATE):
        """Load an audio file (MP3/WAV) and convert it to mono 16kHz"""
        try:
            audio, sr = librosa.load(file_path, sr=target_sr, mono=True)
            return audio, sr
        except Exception as e:
            raise Exception(f"Error loading audio: {str(e)}")
    
    @staticmethod
    def save_audio(audio, sr, output_path):
        """Save audio as WAV"""
        output_path = Path(output_path)
        output_path.parent.mkdir(exist_ok=True)
        sf.write(str(output_path), audio, sr)
    
    @staticmethod
    def extract_segment(audio, sr, start_time, end_time):
        """Extract an audio segment given start and end times in seconds."""
        start_sample = int(start_time * sr)
        end_sample = int(end_time * sr)
        return audio[start_sample:end_sample]
    
    @staticmethod
    def convert_to_wav(input_path, output_path=None):
        """Convert an MP3 to WAV"""
        audio, sr = AudioProcessor.load_audio(input_path)
        if output_path is None:
            output_path = Path(input_path).with_suffix('.wav')
        AudioProcessor.save_audio(audio, sr, output_path)
        return output_path, audio, sr