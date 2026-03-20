# Standard library imports
from pathlib import Path

class Config:
    # Paths
    ROOT_DIR = Path(__file__).parent.parent.parent.parent
    BASE_DIR = Path(__file__).parent
    INPUT_DIR = ROOT_DIR / "data" / "raw_trajectory"
    OUTPUT_DIR = ROOT_DIR / "results" / "filtered_trajectory"
    TEMP_DIR = OUTPUT_DIR / "temp"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    TEMP_DIR.mkdir(parents=True, exist_ok=True)

    # Pipeline parameters
    SAVE_INTERMEDIATE = True

config = Config()