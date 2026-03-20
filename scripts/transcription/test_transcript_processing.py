# Standard library imports
from pathlib import Path

# Local imports
from joint_embedding_dataset.transcription_formating.srt_config import config
from joint_embedding_dataset.transcription_formating.preprocess_transcription import normalize_phonetic, replace_phonetic_in_srt


input_path = config.INPUT_DIR / "koak_20260206_204426.srt"
output_path = config.OUTPUT_DIR / "koak_20260206_204426_normalized.srt"

replace_phonetic_in_srt(input_path, output_path)