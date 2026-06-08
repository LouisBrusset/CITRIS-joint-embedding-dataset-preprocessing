# Standard library imports
import os
import shutil
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Union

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


# function to find all files in a directory with a specific extension
def find_files_with_extension(directory: Path, extension: str) -> List[Path]:
    """Recursively find all files with a given extension in a directory."""
    return sorted(directory.rglob(f"*{extension}"))


# function to recover ATC com audio file name from a directory path and with timestamp boundaries (using the find_files_with_extension function with .mp3)
def recover_audio_filename(directory: Path, start_time: float, end_time: float) -> Union[Path, None]:
    """
    Recover the original ATC com audio file name based on directory and timestamp boundaries.
    Excepting issues, file names are in the format: "*********_YYYYMMDD_HHMMSS.mp3" where the timestamp corresponds to the start time of the recording and ***** is the name of the ATC frequency.
    """
    if not directory.exists():
        candidates = []
        if directory.parent.exists():
            candidates = sorted(p.name for p in directory.parent.iterdir() if p.is_dir())
        candidate_msg = f" Available directories: {', '.join(candidates)}." if candidates else ""
        raise FileNotFoundError(f"Audio directory does not exist: {directory}.{candidate_msg}")

    if type(start_time) is str or type(end_time) is str:
        raise TypeError("start_time and end_time must be POSIX timestamps, not strings.")

    start_dt = datetime.fromtimestamp(start_time, tz=timezone.utc)
    end_dt = datetime.fromtimestamp(end_time, tz=timezone.utc)

    # Search for .mp3 files in the directory
    audio_files = find_files_with_extension(directory, ".mp3")
    kept_audio_files = []
    for audio_file in audio_files:
        # retrieve the timestamps from the filename (format: "*********_YYYYMMDD_HHMMSS.mp3") with the start time
        try:
            filename = audio_file.stem  # Get the filename without extension e.g. "koak_20260206_204426"
            start_time_audio = filename[-15:]  # Extract the timestamp part (YYYYMMDD_HHMMSS) e.g. ""20260206_204426"
            start_time_audio = datetime.strptime(start_time_audio, "%Y%m%d_%H%M%S").replace(tzinfo=timezone.utc)   # e.g. "2026-02-06 20:44:26+00:00"
        except Exception as e:
            print(f"Error processing file {audio_file}: {e}")
            continue
        if start_dt <= start_time_audio <= end_dt:
            kept_audio_files.append(audio_file)

    if not kept_audio_files:
        raise FileNotFoundError(
            f"No audio files found in {directory} between "
            f"{start_dt.isoformat()} and {end_dt.isoformat()}."
        )
    return kept_audio_files





if __name__ == "__main__":
    path = Path("./data/raw_audio")
    start_time = datetime(2026, 2, 6, 20, 44, 25, tzinfo=timezone.utc).timestamp()
    end_time_1 = datetime(2026, 2, 6, 20, 44, 52, tzinfo=timezone.utc).timestamp()
    end_time_2 = datetime(2026, 2, 6, 20, 44, 54, tzinfo=timezone.utc).timestamp()

    file_list = recover_audio_filename(path, start_time, end_time_2)
    print(f"Found {len(file_list)} .mp3 files in {path}")
    print("Sample files:")
    for file in file_list[:5]:
        print("    ", file)


