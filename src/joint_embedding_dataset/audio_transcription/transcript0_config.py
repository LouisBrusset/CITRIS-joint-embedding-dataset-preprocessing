# Standard library imports
import os
import json
from pathlib import Path


def _normalize_device(force_device):
    if hasattr(force_device, "type"):
        return force_device
    if isinstance(force_device, str):
        if force_device.lower() == "dml":
            import torch_directml
            return torch_directml.device()
        import torch
        return torch.device(force_device)
    return force_device

def get_available_device(force_device=None):
    """
    Check for available device (GPU or CPU) with NVIDIA or DirectML support.
    If none available, default to CPU.
    """
    if force_device:
        print(f"Force device: {force_device}")
        return _normalize_device(force_device)
    try:
        import torch
        if torch.cuda.is_available():
            return torch.device("cuda")
    except Exception:
        pass
    try:
        import torch_directml
        return torch_directml.device()
    except Exception:
        import torch
        return torch.device("cpu")


class Config:
    TOWER_NAME = "koak_del_gnd_twr"

    # Paths
    BASE_DIR = Path(__file__).parent
    #INPUT_DIR = BASE_DIR.parent.parent.parent / "data" / "raw_audio"
    #INPUT_DIR = Path("C:/Users/louis/projet-info/CITRIS-llm-for-atc-dataset/results/parallel_recording_haf_jordan/khaf2")
    INPUT_DIR = Path(f"D:/dataset_joint_voice_trajectory_v1/{TOWER_NAME}/")
    #OUTPUT_DIR = BASE_DIR.parent.parent.parent / "results" / "transcriptions"
    OUTPUT_DIR = Path(f"D:/dataset_joint_voice_trajectory_v1/transcriptions/")
    TEMP_DIR = OUTPUT_DIR / "temp"
    MODELS_DIR = BASE_DIR.parent.parent.parent / "models"
    HF_MODELS_DIR = MODELS_DIR / "huggingface"
    WSP_MODELS_DIR = MODELS_DIR / "whisper"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    TEMP_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    HF_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    WSP_MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # Use local models cache under ./models/huggingface
    os.environ.setdefault("HF_HOME", str(HF_MODELS_DIR))
    os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(HF_MODELS_DIR))
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS", "1")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    # Whisper cache directory (./models/whisper)
    os.environ.setdefault("XDG_CACHE_HOME", str(WSP_MODELS_DIR))

    # Huggingface API token
    # Obtain your token at https://huggingface.co/settings/tokens
    with open(BASE_DIR / "huggingface_token.json", "r") as token_file:
        HF_TOKEN = json.load(token_file)["token"]

    # Pipeline parameters
    SAVE_INTERMEDIATE = False
    DENOISE = True
    DENOISE_METHOD = "spectral"  # Options: "spectral", "demucs" or "none"

    # VAD (Voice Activity Detection) parameters - ATC-specific
    ATC_VAD_PARAMS = {
        'threshold': 0.3,
        'min_speech_duration_ms': 50,
        'max_speech_duration_s': 30,
        'min_silence_duration_ms': 300,
        'speech_pad_ms': 800,
    }

    # Whisper parameters - ATC-specific
    TRANSCRIPTION_MODEL = "whisper"  # "whisper" or "wav2vect2"
    WHISPER_MODEL = "large-v3"  # Choose between "small", "medium", "large-v2", "large-v3", etc. based on resources
    SOURCE_LANGUAGE = "en"
    INITIAL_PROMPT = "ATC communication, pilot, tower, clear, runway, heading, altitude"

    # Others
    TARGET_SAMPLE_RATE = 16000
    DEVICE = get_available_device()

    # Checkpoint / resume
    # If True, files already transcribed (JSON in TEMP_DIR) are skipped on restart.
    # Set to False to force a full re-transcription from scratch.
    RESUME = True


config = Config()