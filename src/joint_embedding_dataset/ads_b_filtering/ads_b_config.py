# Standard library imports
from pathlib import Path

from joint_embedding_dataset.paths import DATASET_ROOT

class Config:
    # Paths
    ROOT_DIR = Path(__file__).parent.parent.parent.parent
    BASE_DIR = Path(__file__).parent
    INPUT_DIR = DATASET_ROOT / "adsb"
    OUTPUT_DIR = ROOT_DIR / "results" / "filtered_trajectory"
    TEMP_DIR = OUTPUT_DIR / "temp"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    TEMP_DIR.mkdir(parents=True, exist_ok=True)

    # Pipeline parameters
    SAVE_INTERMEDIATE = True
    SPEED_IN_CARTESIAN = True
    POS_IN_CARTESIAN = True

config = Config()
