# Standard library imports
from pathlib import Path



class Config:
    #TOWER_NAME = "knuq_gnd_twr"
    #TOWER_NAME = "koak_del_gnd_twr"
    #TOWER_NAME = "koak_norcal_app"
    #TOWER_NAME = "ksfo_del_gnd_alt__twr_alt__2"
    #TOWER_NAME = "ksfo_koak_norcal_dep"
    #TOWER_NAME = "ksfo_norcal_app2_l"
    #TOWER_NAME = "ksjc_del_gnd"
    #TOWER_NAME = "ksjc_twr2"
    TOWER_NAME = None

    # Paths
    ROOT_DIR = Path(__file__).parent.parent.parent.parent
    BASE_DIR = Path(__file__).parent
    #INPUT_DIR = ROOT_DIR / "results" / "transcriptions"
    INPUT_DIR = Path(f"D:/dataset_joint_voice_trajectory_v1/transcriptions/")
    OTHER_DATA_DIR = ROOT_DIR / "data" / "others"
    OUTPUT_DIR = ROOT_DIR / "results" / "transcriptions_normalized"
    TEMP_DIR = OUTPUT_DIR / "temp"
    #LINKING_OUTPUT_DIR = ROOT_DIR / "results" / "multimodal_linking"
    LINKING_OUTPUT_DIR = Path(f"D:/dataset_joint_voice_trajectory_v1/transcript_callsign_detections/{TOWER_NAME}")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    TEMP_DIR.mkdir(parents=True, exist_ok=True)
    LINKING_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Pipeline parameters
    SAVE_INTERMEDIATE = True

    # Input files used by flight-to-transcription linking
    DEFAULT_TRANSCRIPTION_FILE = INPUT_DIR / f"transcript_{TOWER_NAME}.srt"
    DEFAULT_FLIGHTS_FILE = OTHER_DATA_DIR / "flight_callsigns.csv"

    # Search window around each ADS-B flight (applied symmetrically before start and after end)
    SEARCH_WINDOW_BEFORE_START_MINUTES = 1
    SEARCH_WINDOW_AFTER_END_MINUTES = 1

    # Matching behavior
    ENABLE_CONSECUTIVE_PAIR_SEARCH = True
    MIN_SUFFIX_CHARS_FOR_PARTIAL = 3
    MAX_SUFFIX_CHARS_FOR_PARTIAL = 5

    # Output files
    DEFAULT_LINKING_RESULTS_FILE = LINKING_OUTPUT_DIR / f"callsign_matches_{TOWER_NAME}.json"



config = Config()