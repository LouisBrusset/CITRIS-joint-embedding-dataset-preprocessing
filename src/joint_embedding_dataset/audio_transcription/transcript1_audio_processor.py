# Standard library imports
from pathlib import Path

# Third-party imports
import numpy as np
import librosa
import soundfile as sf

# Local imports
from joint_embedding_dataset.audio_transcription.transcript0_config import config


class AudioProcessor:
    @staticmethod
    def load_audio(file_path: Path, target_sr: int = config.TARGET_SAMPLE_RATE):
        """
        Load an audio file (MP3/WAV) and convert it to mono 16kHz
        
        Args:
            file_path: Path to the input audio file (MP3 or WAV)
            target_sr: Target sample rate (default: 16000 Hz)

        Returns:
            audio: Loaded audio as a 1D numpy array (mono)
            sr: Sample rate of the loaded audio (should be target_sr)
        """
        try:
            audio, sr = librosa.load(file_path, sr=target_sr, mono=True)
            return audio, sr
        except Exception as e:
            raise Exception(f"Error loading audio: {str(e)}")
    
    @staticmethod
    def save_audio(audio: np.ndarray, sr: int, output_path: Path):
        """
        Save audio as WAV
        
        Args:
            audio: 1D numpy array of audio samples
            sr: Sample rate of the audio
            output_path: Path to save the WAV file

        Returns:
            None
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(exist_ok=True)
        sf.write(str(output_path), audio, sr)
    
    @staticmethod
    def extract_segment(audio: np.ndarray, sr: int, start_time: float, end_time: float):
        """
        Extract an audio segment given start and end times in seconds.
        
        Args:
            audio: 1D numpy array of audio samples
            sr: Sample rate of the audio
            start_time: Start time in seconds
            end_time: End time in seconds

        Returns:
            segment: Extracted audio segment as a 1D numpy array
        """
        start_sample = int(start_time * sr)
        end_sample = int(end_time * sr)
        return audio[start_sample:end_sample]
    
    @staticmethod
    def convert_mp3_to_wav(input_path: Path, output_path: Path = None):
        """
        Convert an MP3 to WAV
        
        input_path: Path to the input MP3 file
        output_path: Optional path to save the WAV file. If None, saves in the same directory with .wav extension.
        """
        audio, sr = AudioProcessor.load_audio(input_path)
        if output_path is None:
            output_path = Path(input_path).with_suffix('.wav')
        AudioProcessor.save_audio(audio, sr, output_path)
        return output_path, audio, sr