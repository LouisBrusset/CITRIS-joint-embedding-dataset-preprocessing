# Standard library imports
from pathlib import Path

# Third-party imports
import torch
import torchaudio
import soundfile as sf
from asteroid.models import ConvTasNet
import librosa

# Local imports
from joint_embedding_dataset.audio_transcription.transcript0_config import DEVICE


class SourceSeparator:
    def __init__(self, model_name="ConvTasNet", device=DEVICE):
        self.device = device
        
        try:    # Load a pre-trained ConvTasNet model
            self.model = ConvTasNet.from_pretrained("mpariente/ConvTasNet_WSJ0-2mix")
            self.model.to(self.device)
            self.model.eval()
        except ImportError:
            print("Asteroid library not found. Please install it to use source separation.")
    
    def separate(self, audio, sr, n_sources=2):
        """Separate the given audio into n_sources using ConvTasNet."""
        
        # Prepare audio for ConvTasNet
        audio_tensor = torch.from_numpy(audio).float().to(self.device)
        audio_tensor = audio_tensor.unsqueeze(0)  # [1, T]
        
        # Separation
        with torch.no_grad():
            separated = self.model(audio_tensor)
        
        # Convert to numpy
        sources = []
        for i in range(min(n_sources, separated.shape[1])):
            source = separated[0, i].cpu().numpy()
            sources.append(source)
        
        return sources
    
    def separate_segment(self, audio_path, start_time, end_time, output_dir, n_sources=2):
        """Separate a specific segment from the audio file."""
        audio, sr = librosa.load(audio_path, sr=16000, mono=True)
        
        # Extract segment
        start_sample = int(start_time * sr)
        end_sample = int(end_time * sr)
        segment = audio[start_sample:end_sample]
        
        # Separation
        sources = self.separate(segment, sr, n_sources)
        
        # Save
        output_files = []
        for i, source in enumerate(sources):
            output_path = Path(output_dir) / f"overlap_{start_time:.1f}s_source_{i}.wav"
            sf.write(str(output_path), source, sr)
            output_files.append(str(output_path))
        
        return output_files