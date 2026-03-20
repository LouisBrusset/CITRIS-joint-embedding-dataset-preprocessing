# Standard library imports
import os
import shutil
import json
from datetime import datetime, timezone
from pathlib import Path

# Local imports
from joint_embedding_dataset.audio_transcription.transcript0_config import config


def ensure_dirs():
    """Ensure required output/temp/model directories exist."""
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    config.TEMP_DIR.mkdir(parents=True, exist_ok=True)
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    config.HF_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    config.WSP_MODELS_DIR.mkdir(parents=True, exist_ok=True)


def save_intermediate(data, filename: str):
    """Saving intermediate data for debugging."""
    output_path = config.TEMP_DIR / filename
    if isinstance(data, dict) or isinstance(data, list):
        with open(output_path, 'w') as f:
            json.dump(data, f, indent=2, default=str)
    return output_path

def cleanup_temp(keep_intermediate: bool = False):
    """Clean up the temporary directory if it exists and if we're not saving intermediate files."""
    if not keep_intermediate and config.TEMP_DIR.exists():
        shutil.rmtree(config.TEMP_DIR)
        config.TEMP_DIR.mkdir()

# function to remove -> iso utc timestamp
def format_timestamp(seconds: float) -> str:
    """DateTime formatting for SRT files (HH:MM:SS,mmm)."""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = seconds % 60
    millis = int((secs - int(secs)) * 1000)
    secs = int(secs)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"
