# Standard library imports
from pathlib import Path

class Config:
    # Paths
    #TOWER_NAME = "knuq_gnd_twr"
    #TOWER_NAME = "koak_del_gnd_twr"
    #TOWER_NAME = "koak_norcal_app"
    #TOWER_NAME = "ksfo_del_gnd_alt__twr_alt__2"
    #TOWER_NAME = "ksfo_koak_norcal_dep"
    #TOWER_NAME = "ksfo_norcal_app2_l"
    #TOWER_NAME = "ksjc_del_gnd"
    TOWER_NAME = "ksjc_twr2"

    ROOT_DIR = Path(__file__).parent.parent.parent.parent
    BASE_DIR = Path(__file__).parent
    INPUT_DIR = ROOT_DIR / "results" / "multimodal_linking"
    INPUT_DIR = Path(f"D:/dataset_joint_voice_trajectory_v1/transcript_callsign_detections/{TOWER_NAME}")
    DATAVOICE_DIR = Path(f"D:/dataset_joint_voice_trajectory_v1/{TOWER_NAME}")
    DATATRAJECTORY_DIR = Path("D:/dataset_joint_voice_trajectory_v1/adsb")
    OTHER_DATA_DIR = ROOT_DIR / "data" / "others"
    OUTPUT_DIR = Path(f"D:/joint_dataset_voice_traj_v2/{TOWER_NAME}")
    TEMP_DIR = ROOT_DIR / "results" / "linking" / "temp"
    TEMP_DIR.mkdir(parents=True, exist_ok=True)

    # Pipeline parameters
    SAVE_INTERMEDIATE = True

    # Date filter — set to None to process all samples
    # Example: DATE_START = "2024-01-15", DATE_END = "2024-01-16"
    DATE_START: str | None = None
    DATE_END:   str | None = None
    DATE_START = "2026-02-12T00:00:00"
    DATE_END = "2026-02-13T00:00:00"

    # --- Joint audio↔trajectory alignment ---
    # How to anchor the utterance timestamp before applying any offset:
    # - "start": use phrase_start
    # - "end":   use phrase_end (often better for instruction→execution alignment)
    UTTERANCE_ANCHOR: str = "start"

    # Trajectory time shift applied after anchoring, in seconds.
    # Defaults are all 0.0 to preserve legacy behavior.
    TRAJ_OFFSET_S_INSTRUCTION: float = 0.0
    TRAJ_OFFSET_S_READBACK: float = 0.0
    TRAJ_OFFSET_S_FREQUENCY_CHANGE: float = 0.0
    TRAJ_OFFSET_S_INFO: float = 0.0
    TRAJ_OFFSET_S_OTHER: float = 0.0


config = Config()