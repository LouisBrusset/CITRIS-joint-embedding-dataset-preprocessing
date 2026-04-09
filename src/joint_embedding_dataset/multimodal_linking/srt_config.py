# Standard library imports
from pathlib import Path



class Config:
    # Paths
    ROOT_DIR = Path(__file__).parent.parent.parent.parent
    BASE_DIR = Path(__file__).parent
    INPUT_DIR = ROOT_DIR / "results" / "transcriptions"
    OTHER_DATA_DIR = ROOT_DIR / "data" / "others"
    OUTPUT_DIR = ROOT_DIR / "results" / "transcriptions_normalized"
    TEMP_DIR = OUTPUT_DIR / "temp"
    LINKING_OUTPUT_DIR = ROOT_DIR / "results" / "multimodal_linking"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    TEMP_DIR.mkdir(parents=True, exist_ok=True)
    LINKING_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Pipeline parameters
    SAVE_INTERMEDIATE = True

    # Input files used by flight-to-transcription linking
    DEFAULT_TRANSCRIPTION_FILE = INPUT_DIR / "A_transcript_20260206_054142__20260207_204454.srt"
    DEFAULT_FLIGHTS_FILE = OTHER_DATA_DIR / "flight_callsigns.csv"

    # Search window around each ADS-B flight (applied symmetrically before start and after end)
    SEARCH_WINDOW_BEFORE_START_MINUTES = 2
    SEARCH_WINDOW_AFTER_END_MINUTES = 2

    # Matching behavior
    ENABLE_CONSECUTIVE_PAIR_SEARCH = True
    MIN_SUFFIX_CHARS_FOR_PARTIAL = 3
    MAX_SUFFIX_CHARS_FOR_PARTIAL = 5

    # Output files
    DEFAULT_LINKING_RESULTS_FILE = LINKING_OUTPUT_DIR / "flight_to_transcription_matches.json"



config = Config()