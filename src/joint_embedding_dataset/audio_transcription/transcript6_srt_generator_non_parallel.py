# Standard library imports
from datetime import datetime, timedelta, timezone
from typing import List, Dict, Optional, Tuple
from pathlib import Path

#Third-party imports
from mutagen.id3 import ID3

# Local imports 
from joint_embedding_dataset.audio_transcription.transcript0_config import config
from joint_embedding_dataset.audio_transcription.transcript0_utils import recover_audio_filename
from joint_embedding_dataset.audio_transcription.transcript5_audio_transcriptor import WhisperTranscriber


def read_recording_timestamps(
        mp3_filepath: str, 
        verbose: bool = False
    ) -> Tuple[Optional[str], Optional[str]]:
    """Reads the recording start and end timestamps from an MP3's metadata.

    Returns a tuple ``(start_time, end_time)`` as strings when available.
    """
    try:
        try:
            tags = ID3(mp3_filepath)
        except Exception:
            print(f"METADATA - No ID3 tags found in {mp3_filepath}")
            # take the filename as a fallback and try to parse timestamps from it
            filename = Path(mp3_filepath).stem  # Get the filename without extension e.g. "koak_20260206_204426"
            start_time = filename[-15:]  # Extract the timestamp part (YYYYMMDD_HHMMSS) e.g. ""20260206_204426"
            start_time = datetime.strptime(start_time, "%Y%m%d_%H%M%S").replace(tzinfo=timezone.utc)   # e.g. "2026-02-06 20:44:26+00:00"
            return str(start_time), None
        
        start_time = None
        end_time = None
        for frame in tags.getall('TXXX'):
            if frame.desc == 'Recording Start Time':
                start_time = str(frame.text[0])
                if start_time and end_time:
                    break
            if frame.desc == 'Recording End Time':
                end_time = str(frame.text[0])
                if start_time and end_time:
                    break
        start_str = start_time if start_time else "Not found"
        end_str = end_time if end_time else "Not found"
        
        if verbose:
            print(f"METADATA - File: {mp3_filepath}")
            print(f"METADATA -     Recording Start: {start_str}")
            print(f"METADATA -     Recording End: {end_str}")

        return start_time, end_time
    
    except Exception as e:
        print(f"Error reading {mp3_filepath}: {e}")
        return None, None


def write_or_add_srt(
        segments: List[Dict],
        output_path: str,
        method: str = "w",
    ) -> None:
    """
    Write SRT using relative timecodes from segments.

    Args:
        segments: List of transcription segments with 'start', 'end', 'text' and 'words' keys.
        recording_start_iso: ISO 8601 string of the recording start time (e.g., "2024-01-01T12:00:00Z").
        output_path: Path to save the generated SRT file.
        method: File write mode - "w" to overwrite or "a" to append to existing SRT.
    """
    if method == "a":
        try:
            with open(output_path, "r", encoding="utf-8") as fh:
                content = fh.read().strip()
                if content:
                    last_block = content.split("\n\n")[-1]
                    last_index = int(last_block.split("\n")[0])
                else:
                    last_index = 0
        except FileNotFoundError:
            raise FileNotFoundError(f"Cannot append to {output_path} because it does not exist.")
    else:
        last_index = 0
    
    with open(output_path, method, encoding="utf-8") as fh:
        for idx, segment in enumerate(segments, 1):
            abs_start = timedelta(seconds=segment["start"])
            abs_end = timedelta(seconds=segment["end"])

            fh.write(f"{last_index + idx}\n")
            fh.write(f"{abs_start} --> {abs_end}\n")
            fh.write(f"{segment['text'].strip()}\n\n")

    return None



def write_or_add_srt_absolute_timestamps(
        segments: List[Dict], 
        recording_start_iso: str, 
        output_path: str,
        method: str = "w",
    ) -> None:
    """
    Write SRT using absolute UTC timestamps from a recording start datetime.

    Args:
        segments: List of transcription segments with 'start', 'end', 'text' and 'words' keys.
        recording_start_iso: ISO 8601 string of the recording start time (e.g., "2024-01-01T12:00:00Z").
        output_path: Path to save the generated SRT file.
        method: File write mode - "w" to overwrite or "a" to append to existing SRT.
    """
    if not recording_start_iso:
        raise ValueError("Recording start time is required to build absolute timestamps")

    normalized_start = recording_start_iso.strip().replace("Z", "+00:00").replace(" UTC", "")
    try:
        start_dt = datetime.fromisoformat(normalized_start)
    except ValueError as exc:
        raise ValueError(f"Recording start time is not a valid ISO timestamp: {recording_start_iso}") from exc

    if start_dt.tzinfo is None:
        start_dt = start_dt.replace(tzinfo=timezone.utc)
    else:
        start_dt = start_dt.astimezone(timezone.utc)

    if method == "a":
        try:
            with open(output_path, "r", encoding="utf-8") as fh:
                content = fh.read().strip()
                if content:
                    last_block = content.split("\n\n")[-1]
                    last_index = int(last_block.split("\n")[0])
                else:
                    last_index = 0
        except FileNotFoundError:
            raise FileNotFoundError(f"Cannot append to {output_path} because it does not exist.")
    else:
        last_index = 0

    with open(output_path, method, encoding="utf-8") as fh:
        for idx, segment in enumerate(segments, 1):
            abs_start = start_dt + timedelta(seconds=segment["start"])
            abs_end = start_dt + timedelta(seconds=segment["end"])

            fh.write(f"{last_index + idx}\n")
            fh.write(f"{abs_start.isoformat(timespec='milliseconds')} --> {abs_end.isoformat(timespec='milliseconds')}\n")
            fh.write(f"{segment['text'].strip()}\n\n")



# Creat a big SRT with many mp3 files
def create_srt_from_directory(
        input_directory: str, 
        start_time: float, 
        end_time: float, 
        output_path: str = config.OUTPUT_DIR / "transcript.srt", 
        verbose: bool = True
        ) -> None:

    path_list = recover_audio_filename(Path(input_directory), start_time, end_time)
    print(len(path_list), "files found for SRT creation.")

    model = WhisperTranscriber(
        model_size = config.WHISPER_MODEL,
        model_path = None,
        device=None,
        force_cpu = False
    )

    for path_input in path_list:
        result= model.transcribe_file(path_input)
        if verbose:
            print(f"Transcribed {path_input} with {len(result['segments'])} segments.")
        segments = result["segments"]
        recording_start, _ = read_recording_timestamps(path_input, verbose=verbose)
        write_or_add_srt_absolute_timestamps(
            segments, 
            recording_start, 
            output_path, 
            method="a" if output_path.exists() else "w"
        )
    return None



def srt_creation_wrapper(verbose: bool = True) -> None:

    # start_time = datetime(2026, 2, 6, 5, 41, 42, tzinfo=timezone.utc).timestamp()
    start_time = datetime(2026, 2, 7, 4, 15, 10, tzinfo=timezone.utc).timestamp()
    end_time = datetime(2026, 5, 7, 20, 44, 54, tzinfo=timezone.utc).timestamp()
    create_srt_from_directory(
        input_directory=config.INPUT_DIR, 
        start_time=start_time, 
        end_time=end_time, 
        output_path=config.OUTPUT_DIR / "transcript_1.srt",
        verbose=verbose
    )
    return None


if __name__ == "__main__":
    srt_creation_wrapper(verbose=True)




