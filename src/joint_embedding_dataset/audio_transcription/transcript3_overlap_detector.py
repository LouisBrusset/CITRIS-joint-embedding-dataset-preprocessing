# Third-party imports
import numpy as np
import torch
from pyannote.audio import Pipeline
from pyannote.core import Segment

# Local imports
from joint_embedding_dataset.audio_transcription.transcript0_config import HF_TOKEN, DEVICE


class OverlapDetector:
    def __init__(self, device=DEVICE):
        self.device = device
        # pyannote models are CPU-only for now
        # Pyannote VAD pipeline (CPU only)
        self.vad_pipeline = Pipeline.from_pretrained(
            "pyannote/voice-activity-detection",
            use_auth_token=HF_TOKEN
        ).to(torch.device("cpu"))
        # For overlap detection (CPU only)
        self.overlap_pipeline = Pipeline.from_pretrained(
            "pyannote/overlapped-speech-detection",
            use_auth_token=HF_TOKEN
        ).to(torch.device("cpu"))
    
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