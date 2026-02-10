# Standard library imports
import os
import json
from pathlib import Path

# Processing parameters
def get_available_device(force_device=None):
    """
    Check for available device (GPU or CPU) with NVIDIA or AMD support.
    Else, check for Intel Iris Xe support.
    If none available, default to CPU.
    """
    if force_device:
        print(f"Force device: {force_device}")
        return force_device
    else:
        try:
            import torch
            if torch.cuda.is_available():
                return "cuda"
            else:
                raise ImportError("CUDA not available")
        except ImportError:
            try:
                import torch_directml
                if torch_directml.is_available():
                    return "dml"
                else:
                    raise ImportError("DirectML not available as well")
            except ImportError:
                return "cpu"


class Config:
    # Paths
    BASE_DIR = Path(__file__).parent
    INPUT_DIR = BASE_DIR.parent.parent.parent / "data" / "raw_audio"
    OUTPUT_DIR = BASE_DIR.parent.parent.parent / "results" / "transcriptions"
    TEMP_DIR = OUTPUT_DIR / "temp"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    TEMP_DIR.mkdir(parents=True, exist_ok=True)

    # Huggingface API token
    # Obtain your token at https://huggingface.co/settings/tokens
    with open(BASE_DIR / "huggingface_token.json", "r") as token_file:
        HF_TOKEN = json.load(token_file)["token"]

    # Pipeline parameters
    SAVE_INTERMEDIATE = True
    DENOISE = True

    # VAD (Voice Activity Detection) parameters - ATC-specific
    ATC_VAD_PARAMS = {
        'threshold': 0.3,
        'min_speech_duration_ms': 50,
        'max_speech_duration_s': 30,
        'min_silence_duration_ms': 300,
        'speech_pad_ms': 800,
    }

    # Whisper parameters - ATC-specific
    WHISPER_MODEL = "large-v3"  # Choose between "small", "medium", "large-v2", etc. based on resources
    WHISPER_LANGUAGE = "en"
    INITIAL_PROMPT = "ATC communication, pilot, tower, clear, runway, heading, altitude"

    # Others
    TARGET_SAMPLE_RATE = 16000
    DEVICE = get_available_device()


config = Config()