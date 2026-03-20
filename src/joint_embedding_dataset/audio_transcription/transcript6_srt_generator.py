# Standard library imports
from datetime import datetime, timedelta, timezone
from typing import List, Dict, Optional, Tuple

#Third-party imports
from mutagen.id3 import ID3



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
            return None, None
        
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
