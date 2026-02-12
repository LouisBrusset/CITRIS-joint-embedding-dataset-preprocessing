# Third-party imports
import numpy as np
import torch
from huggingface_hub import snapshot_download
from pyannote.audio import Pipeline
from pyannote.core import Segment

# Local imports
from joint_embedding_dataset.audio_transcription.transcript0_config import config


class OverlapDetector:
    def __init__(self, device=config.DEVICE):
        self.device = device
        # pyannote models are CPU-only for now
        # Pyannote VAD pipeline (CPU only)
        vad_repo = "pyannote/voice-activity-detection"
        overlap_repo = "pyannote/overlapped-speech-detection"
        segmentation_repo = "pyannote/segmentation"

        cache_dir = str(config.HF_MODELS_DIR / "hub")
        self._ensure_model(vad_repo, cache_dir=cache_dir)
        self._ensure_model(overlap_repo, cache_dir=cache_dir)
        self._ensure_model(segmentation_repo, cache_dir=cache_dir)

        self.vad_pipeline = Pipeline.from_pretrained(
            vad_repo,
            use_auth_token=config.HF_TOKEN,
            cache_dir=cache_dir,
        ).to(torch.device("cpu"))
        # For overlap detection (CPU only)
        self.overlap_pipeline = Pipeline.from_pretrained(
            overlap_repo,
            use_auth_token=config.HF_TOKEN,
            cache_dir=cache_dir,
        ).to(torch.device("cpu"))

    def _ensure_model(self, repo_id, cache_dir):
        snapshot_download(
            repo_id=repo_id,
            cache_dir=cache_dir,
            local_dir_use_symlinks=False,
            token=config.HF_TOKEN,
        )
    
    def detect(self, audio_path, min_overlap_duration=0.1):
        """Detect voice activity and overlaps"""
        # VAD detection
        vad_result = self.vad_pipeline(audio_path)
        
        segments = []
        for segment, track, label in vad_result.itertracks(yield_label=True):
            if label == "SPEECH":
                segments.append({
                    'start': segment.start,
                    'end': segment.end,
                    'type': 'single',  # Default type, may be updated to 'overlap'
                    'track': track
                })
        
        # Overlap detection
        overlap_result = self.overlap_pipeline(audio_path)
        overlaps = []
        
        for segment, track, label in overlap_result.itertracks(yield_label=True):
            if label == "SPEECH":
                # Find VAD segments that overlap this region
                overlapping_segments = []
                for seg in segments:
                    if (seg['end'] > segment.start and seg['start'] < segment.end):
                        overlap_duration = min(seg['end'], segment.end) - max(seg['start'], segment.start)
                        if overlap_duration >= min_overlap_duration:
                            overlapping_segments.append(seg)
                
                if len(overlapping_segments) >= 2:
                    overlaps.append({
                        'start': segment.start,
                        'end': segment.end,
                        'segments': overlapping_segments[:2]  # Take first 2 for separation
                    })
                    
                    # Mark as overlapping in the original segments
                    for seg in overlapping_segments[:2]:
                        seg['type'] = 'overlap'
        
        return {
            'segments': segments,
            'overlaps': overlaps
        }