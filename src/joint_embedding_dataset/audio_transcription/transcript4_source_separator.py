# Standard library imports
from pathlib import Path

# Third-party imports
import torch
import torchaudio
import soundfile as sf
from asteroid.models import ConvTasNet
from huggingface_hub import snapshot_download
import librosa

# Local imports
from joint_embedding_dataset.audio_transcription.transcript0_config import config


class SourceSeparator:
    def __init__(self, model_name="ConvTasNet", device=config.DEVICE):
        self.device = device
        
        try:    # Load a pre-trained ConvTasNet model
            repo_id = "JorisCos/ConvTasNet_Libri2Mix_sepclean_8k"
            cache_dir = str(config.HF_MODELS_DIR / "hub")
            self._ensure_model(repo_id, cache_dir=cache_dir)
            self.model = ConvTasNet.from_pretrained(
                repo_id,
                cache_dir=cache_dir,
                use_auth_token=config.HF_TOKEN,
            )
            self.model.to(self.device)
            self.model.eval()
        except ImportError:
            print("Asteroid library not found. Please install it to use source separation.")

    def _ensure_model(self, repo_id, cache_dir):
        snapshot_download(
            repo_id=repo_id,
            cache_dir=cache_dir,
            local_dir_use_symlinks=False,
            token=config.HF_TOKEN,
        )
    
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