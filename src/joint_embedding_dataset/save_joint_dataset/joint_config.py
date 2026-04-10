# Standard library imports
from pathlib import Path

class Config:
    # Paths
    SOURCE_FREQUENCY = "koak_norcal_app"

    ROOT_DIR = Path(__file__).parent.parent.parent.parent
    BASE_DIR = Path(__file__).parent
    INPUT_DIR = ROOT_DIR / "results" / "multimodal_linking"
    DATAVOICE_DIR = Path(f"D:/dataset_joint_voice_trajectory_v1/{SOURCE_FREQUENCY}")
    DATATRAJECTORY_DIR = Path("D:/dataset_joint_voice_trajectory_v1/adsb")
    OTHER_DATA_DIR = ROOT_DIR / "data" / "others"
    OUTPUT_DIR = Path(f"D:/joint_dataset_voice_traj_v1/{SOURCE_FREQUENCY}")
    TEMP_DIR = ROOT_DIR / "results" / "linking" / "temp"
    TEMP_DIR.mkdir(parents=True, exist_ok=True)

    # Pipeline parameters
    SAVE_INTERMEDIATE = True



config = Config()