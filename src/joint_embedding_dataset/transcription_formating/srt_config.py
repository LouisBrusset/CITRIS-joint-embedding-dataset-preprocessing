# Standard library imports
from pathlib import Path



class Config:
    # Paths
    ROOT_DIR = Path(__file__).parent.parent.parent.parent
    BASE_DIR = Path(__file__).parent
    INPUT_DIR = BASE_DIR.parent.parent.parent / "results" / "transcriptions"
    OUTPUT_DIR = BASE_DIR.parent.parent.parent / "results" / "transcriptions_normalized"
    TEMP_DIR = OUTPUT_DIR / "temp"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    TEMP_DIR.mkdir(parents=True, exist_ok=True)

    # Pipeline parameters
    SAVE_INTERMEDIATE = True



config = Config()