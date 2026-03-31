# Standard library imports
from pathlib import Path

# Third-party imports
import numpy as np
import torch

# Local imports
from joint_embedding_dataset.audio_transcription.transcript0_config import config
from joint_embedding_dataset.audio_transcription.transcript5_audio_transcriptor import WhisperTranscriber
from joint_embedding_dataset.audio_transcription.transcript6_srt_generator import write_or_add_srt, write_or_add_srt_absolute_timestamps, read_recording_timestamps


#path_input = config.INPUT_DIR / "koak_20260206_204426.mp3"
path_input = Path("./data/raw_audio/koak_20260206_204426.mp3")

model = WhisperTranscriber(
    model_size = config.WHISPER_MODEL,
    model_path = None,
    device=None,
    force_cpu = False
)

result= model.transcribe_file(path_input)
segments = result["segments"]
metadata = result["metadata"]
print(segments)

"""
recording_start, recording_end = read_recording_timestamps(path_input, verbose=True)

#write_or_add_srt(segments, config.OUTPUT_DIR / "koak_20260206_204426.srt")
write_or_add_srt_absolute_timestamps(segments, recording_start, config.OUTPUT_DIR / "koak_20260206_204426__2.srt")


new_segment = {
    "start": 940.0,
    "end": 955.0,
    "text": "TEST ------ This is an additional segment.",
    "words": [
        {"start": 940.0, "end": 942.0, "text": "This is an"},
        {"start": 942.0, "end": 955.0, "text": "additional segment."}
    ]
}

#write_or_add_srt([new_segment], config.OUTPUT_DIR / "koak_20260206_204426.srt", method="a")
write_or_add_srt_absolute_timestamps([new_segment], recording_start, config.OUTPUT_DIR / "koak_20260206_204426.srt", method="a")
"""
