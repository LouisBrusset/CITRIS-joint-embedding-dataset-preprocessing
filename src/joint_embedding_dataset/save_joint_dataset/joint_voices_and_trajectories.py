"""Build the joint voice-trajectory dataset.

For each regex match in flight_to_transcription_matches_postprocessed.json:
  - Extract the matching audio clip from the corresponding MP3 recording
  - Extract the ADS-B trajectory window centred on the phrase start timestamp
  - Save audio, trajectory, and metadata to a per-sample directory

Output structure:
  OUTPUT_DIR/
    sample_000000/
      audio.mp3          # phrase audio clip with ID3 timestamp tags
      trajectory.npz     # ADS-B arrays keyed by column name
      metadata.json      # contextual information
"""

# Standard library imports
import json
import logging
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

# Third-party imports
import numpy as np
import pandas as pd
from mutagen.id3 import ID3
from mutagen.id3._frames import TXXX  # type: ignore[import]
from mutagen.id3._util import ID3NoHeaderError  # type: ignore[import]
from pydub import AudioSegment

# Local imports
from joint_embedding_dataset.save_joint_dataset.joint_config import config

# ─── Logging ──────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ─── Constants ────────────────────────────────────────────────────────────────

# Trajectory window around phrase start: 9 before + 1 current + 4 after = 14.
N_TRAJ_BEFORE: int = 9    # ADS-B points strictly before phrase start
N_TRAJ_AFTER: int = 4     # ADS-B points strictly after phrase start
N_TRAJ_TOTAL: int = N_TRAJ_BEFORE + 1 + N_TRAJ_AFTER  # 14

# How far back/forward (seconds) to search in CSV for trajectory points.
# ADS-B gaps can be 5–15 s; 19 points could span up to ~5 min.
TRAJ_SEARCH_BEFORE_S: int = 15 * 60   # 15 min
TRAJ_SEARCH_AFTER_S: int = 3 * 60     # 3 min

# Columns to keep in the output trajectory (in output order).
TRAJ_COLUMNS_OUT: list[str] = [
    "icao24",
    "callsign",
    "time_position",
    "longitude",
    "latitude",
    "geo_altitude",
    "velocity",
    "true_track",
    "vertical_rate",
    "timestamp",
]

# Superset loaded from CSV (includes on_ground for the altitude zeroing rule).
TRAJ_COLUMNS_LOAD: list[str] = TRAJ_COLUMNS_OUT + ["on_ground"]

# Estimated max recording duration (seconds); used to bound the audio search.
AUDIO_MAX_DURATION_S: int = 16 * 60  # 16 min

# Parallel workers for sample processing.
MAX_WORKERS: int = 4

# ─── Shared CSV cache ─────────────────────────────────────────────────────────

_csv_cache: dict[Path, pd.DataFrame] = {}
_csv_cache_lock = threading.Lock()


def _load_csv_cached(path: Path) -> pd.DataFrame:
    """Load an ADS-B CSV, caching each file in memory after the first read."""
    with _csv_cache_lock:
        if path not in _csv_cache:
            log.info(f"Loading CSV into cache: {path.name}")
            df = pd.read_csv(
                path,
                usecols=TRAJ_COLUMNS_LOAD,
                dtype={"icao24": str, "callsign": str, "timestamp": str},
            )
            df["callsign"] = df["callsign"].str.strip()
            _csv_cache[path] = df
        return _csv_cache[path]


# ─── 1. CSV timestamp index ───────────────────────────────────────────────────


def build_csv_time_index(trajectory_dir: Path) -> dict[Path, tuple[int, int]]:
    """Return {csv_path: (min_time_position, max_time_position)} for each CSV.

    Reads only the time_position column to keep memory usage low.
    """
    index: dict[Path, tuple[int, int]] = {}
    for csv_path in sorted(trajectory_dir.glob("flight_log-*.csv")):
        tp = pd.read_csv(csv_path, usecols=["time_position"])["time_position"]
        lo, hi = int(tp.min()), int(tp.max())
        index[csv_path] = (lo, hi)
        log.info(f"  {csv_path.name}: time_position [{lo}, {hi}]")
    return index


def _csv_files_for_window(
    ts_start: int,
    ts_end: int,
    index: dict[Path, tuple[int, int]],
) -> list[Path]:
    """Return paths of CSV files whose time range overlaps [ts_start, ts_end]."""
    return [
        path
        for path, (lo, hi) in index.items()
        if lo <= ts_end and hi >= ts_start
    ]


# ─── 2. Audio file index ──────────────────────────────────────────────────────


class AudioFileInfo:
    """Lightweight holder for an MP3 file and its recording start time (UTC)."""

    __slots__ = ("path", "recording_start")

    def __init__(self, path: Path, recording_start: datetime) -> None:
        self.path = path
        self.recording_start = recording_start


def build_audio_file_index(voice_dir: Path) -> list[AudioFileInfo]:
    """Parse audio filenames and return a list sorted by recording_start.

    Expected filename format: ``<prefix>_YYYYMMDD_HHMMSS.mp3``
    (e.g. ``koak_app_20260206_054203.mp3``).
    """
    result: list[AudioFileInfo] = []
    for mp3_path in voice_dir.glob("*.mp3"):
        parts = mp3_path.stem.rsplit("_", 2)  # ["koak_app", "20260206", "054203"]
        if len(parts) < 3:
            log.warning(f"Cannot parse datetime from filename: {mp3_path.name}")
            continue
        try:
            dt = datetime.strptime(parts[-2] + parts[-1], "%Y%m%d%H%M%S")
            result.append(AudioFileInfo(path=mp3_path, recording_start=dt.replace(tzinfo=timezone.utc)))
        except ValueError:
            log.warning(f"Cannot parse datetime from filename: {mp3_path.name}")
    return sorted(result, key=lambda x: x.recording_start)


def find_audio_file(
    phrase_start: datetime,
    audio_index: list[AudioFileInfo],
) -> Optional[AudioFileInfo]:
    """Return the AudioFileInfo whose recording window contains phrase_start."""
    phrase_ts = phrase_start.timestamp()
    # Walk in reverse: the latest recording that still started before phrase_start
    for info in reversed(audio_index):
        rec_ts = info.recording_start.timestamp()
        if rec_ts <= phrase_ts <= rec_ts + AUDIO_MAX_DURATION_S:
            return info
    return None


# ─── 3. Audio cutting ─────────────────────────────────────────────────────────


def cut_and_save_audio(
    audio_info: AudioFileInfo,
    phrase_start: datetime,
    phrase_end: datetime,
    output_path: Path,
) -> None:
    """Cut the audio clip and write it with ID3 timestamp tags.

    Uses pydub for the cut and mutagen for the custom ID3 frames.
    """
    AUDIO_END_PADDING_MS: int = 250  # 0.25 s padding to avoid cutting the last word

    rec_ts = audio_info.recording_start.timestamp()
    start_ms = int((phrase_start.timestamp() - rec_ts) * 1000)
    end_ms = int((phrase_end.timestamp() - rec_ts) * 1000) + AUDIO_END_PADDING_MS

    audio = AudioSegment.from_mp3(audio_info.path)
    clip = audio[max(0, start_ms):end_ms]
    clip.export(str(output_path), format="mp3")

    # Embed temporal metadata as custom ID3 TXXX frames
    try:
        tags = ID3(str(output_path))
    except ID3NoHeaderError:
        tags = ID3()

    for desc, value in [
        ("phrase_start", phrase_start.isoformat()),
        ("phrase_end", phrase_end.isoformat()),
        ("recording_start", audio_info.recording_start.isoformat()),
        ("source_frequency", config.SOURCE_FREQUENCY),
    ]:
        tags.add(TXXX(encoding=3, desc=desc, text=value))

    tags.save(str(output_path))


# ─── 4. Trajectory extraction ─────────────────────────────────────────────────


def load_trajectory(
    icao24: str,
    callsign: str,
    phrase_dt: datetime,
    csv_time_index: dict[Path, tuple[int, int]],
    n_before: int = N_TRAJ_BEFORE,
    n_after: int = N_TRAJ_AFTER,
) -> Optional[pd.DataFrame]:
    """Load the ADS-B trajectory window for (icao24, callsign) around phrase_dt.

    Returns a DataFrame with columns TRAJ_COLUMNS_OUT and at most
    ``n_before + 1 + n_after`` rows, or None if no data is found.

    Rule: if on_ground is True for a point, geo_altitude is forced to 0.
    """
    phrase_unix = int(phrase_dt.timestamp())
    ts_start = phrase_unix - TRAJ_SEARCH_BEFORE_S
    ts_end = phrase_unix + TRAJ_SEARCH_AFTER_S

    relevant_csvs = _csv_files_for_window(ts_start, ts_end, csv_time_index)
    if not relevant_csvs:
        log.warning(f"No CSV files cover time window for {icao24}/{callsign} at {phrase_dt.isoformat()}")
        return None

    frames: list[pd.DataFrame] = []
    for csv_path in relevant_csvs:
        df = _load_csv_cached(csv_path)
        mask = (
            (df["icao24"] == icao24)
            & (df["callsign"] == callsign)
            & (df["time_position"] >= ts_start)
            & (df["time_position"] <= ts_end)
        )
        subset = df.loc[mask, TRAJ_COLUMNS_LOAD]
        if not subset.empty:
            frames.append(subset)

    if not frames:
        log.warning(f"No ADS-B rows found for {icao24}/{callsign} around {phrase_dt.isoformat()}")
        return None

    combined = (
        pd.concat(frames, ignore_index=True)
        .drop_duplicates(subset=["time_position"])
        .sort_values("time_position")
        .reset_index(drop=True)
    )

    # on_ground → geo_altitude = 0
    combined.loc[combined["on_ground"].astype(bool), "geo_altitude"] = 0.0

    # Find the point closest to phrase_unix, then slice the window
    diffs = (combined["time_position"] - phrase_unix).abs()
    center_idx = int(diffs.idxmin())
    start_idx = max(0, center_idx - n_before)
    end_idx = min(len(combined) - 1, center_idx + n_after)

    return combined.iloc[start_idx : end_idx + 1][TRAJ_COLUMNS_OUT].reset_index(drop=True)


# ─── 5. Metadata builder ──────────────────────────────────────────────────────


def build_metadata(
    icao24: str,
    callsign: str,
    flight_start: str,
    flight_end: str,
    match: dict,
    match_type: str,
    recording_start: Optional[datetime],
    traj_df: Optional[pd.DataFrame],
    sample_idx: int,
) -> dict:
    """Assemble the metadata dict for one sample."""
    traj_meta: dict = {}
    if traj_df is not None and not traj_df.empty:
        traj_meta = {
            "n_points": len(traj_df),
            "traj_time_start": traj_df["timestamp"].iloc[0],
            "traj_time_end": traj_df["timestamp"].iloc[-1],
            "columns": TRAJ_COLUMNS_OUT,
        }

    return {
        "sample_index": sample_idx,
        "source_frequency": config.SOURCE_FREQUENCY,
        "icao24": icao24,
        "callsign": callsign,
        "flight_start": flight_start,
        "flight_end": flight_end,
        "match_type": match_type,
        "detected_callsign": match["detected_callsign"],
        "phrase_start": match["phrase_start"],
        "phrase_end": match["phrase_end"],
        "transcription_text": match["transcription_text"],
        "unit_type": match["unit_type"],
        "recording_start": recording_start.isoformat() if recording_start else None,
        "trajectory": traj_meta,
    }


# ─── 6. Save sample ───────────────────────────────────────────────────────────


def save_sample(
    output_dir: Path,
    sample_idx: int,
    audio_info: Optional[AudioFileInfo],
    phrase_start: datetime,
    phrase_end: datetime,
    traj_df: Optional[pd.DataFrame],
    metadata: dict,
) -> None:
    """Write audio, trajectory, and metadata to OUTPUT_DIR/sample_{idx:06d}/."""
    sample_dir = output_dir / f"sample_{sample_idx:06d}"
    sample_dir.mkdir(parents=True, exist_ok=True)

    # --- Audio ---
    if audio_info is not None:
        cut_and_save_audio(audio_info, phrase_start, phrase_end, sample_dir / "audio.mp3")

    # --- Trajectory ---
    # Each column saved as a named array; load with np.load('trajectory.npz')
    if traj_df is not None and not traj_df.empty:
        arrays: dict[str, np.ndarray] = {col: traj_df[col].to_numpy() for col in TRAJ_COLUMNS_OUT}
        np.savez_compressed(str(sample_dir / "trajectory.npz"), **arrays)  # type: ignore[call-arg]

    # --- Metadata ---
    with open(sample_dir / "metadata.json", "w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2, ensure_ascii=False)


# ─── 7. Process a single match ────────────────────────────────────────────────


def process_single_match(
    sample_idx: int,
    flight: dict,
    match: dict,
    match_type: str,
    audio_index: list[AudioFileInfo],
    csv_time_index: dict[Path, tuple[int, int]],
    output_dir: Path,
) -> None:
    """Full pipeline for one (flight, match_type, match) tuple."""
    icao24: str = flight["icao24"]
    callsign: str = flight["callsign_adsb"].strip()

    phrase_start = datetime.fromisoformat(match["phrase_start"])
    phrase_end = datetime.fromisoformat(match["phrase_end"])

    # Audio
    audio_info = find_audio_file(phrase_start, audio_index)
    if audio_info is None:
        log.warning(f"[{sample_idx:06d}] No audio file found for {phrase_start.isoformat()}")

    # Trajectory
    traj_df = load_trajectory(
        icao24=icao24,
        callsign=callsign,
        phrase_dt=phrase_start,
        csv_time_index=csv_time_index,
    )
    if traj_df is None or traj_df.empty:
        log.warning(f"[{sample_idx:06d}] No trajectory for {icao24}/{callsign} at {phrase_start.isoformat()}")

    metadata = build_metadata(
        icao24=icao24,
        callsign=callsign,
        flight_start=flight["flight_start"],
        flight_end=flight["flight_end"],
        match=match,
        match_type=match_type,
        recording_start=audio_info.recording_start if audio_info else None,
        traj_df=traj_df,
        sample_idx=sample_idx,
    )

    save_sample(
        output_dir=output_dir,
        sample_idx=sample_idx,
        audio_info=audio_info,
        phrase_start=phrase_start,
        phrase_end=phrase_end,
        traj_df=traj_df,
        metadata=metadata,
    )

    log.info(
        f"[{sample_idx:06d}] OK — {icao24}/{callsign} "
        f"| {match['transcription_text'][:60]}"
    )


# ─── 8. Main entry point ──────────────────────────────────────────────────────


def run_modality_matching() -> None:
    """Build the full joint dataset from the postprocessed matches JSON."""
    matches_path = config.INPUT_DIR / "flight_to_transcription_matches_postprocessed.json"
    output_dir = config.OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    log.info(f"Matches file : {matches_path}")
    log.info(f"Audio dir    : {config.DATAVOICE_DIR}")
    log.info(f"Trajectory dir: {config.DATATRAJECTORY_DIR}")
    log.info(f"Output dir   : {output_dir}")

    with open(matches_path, encoding="utf-8") as fh:
        flights: list[dict] = json.load(fh)

    log.info("Building audio file index …")
    audio_index = build_audio_file_index(config.DATAVOICE_DIR)
    log.info(f"  {len(audio_index)} audio files found.")

    log.info("Building CSV timestamp index …")
    csv_time_index = build_csv_time_index(config.DATATRAJECTORY_DIR)
    log.info(f"  {len(csv_time_index)} CSV files indexed.")

    # Flatten all (flight, match_type, match) tuples with a unique global index
    work_items: list[tuple[int, dict, dict, str]] = []
    for flight in flights:
        for match_type, matches in flight.get("regex_matches", {}).items():
            for match in matches:
                work_items.append((len(work_items), flight, match, match_type))

    log.info(f"Total samples: {len(work_items)}")

    errors: list[tuple[int, Exception]] = []

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {
            executor.submit(
                process_single_match,
                idx,
                flight,
                match,
                match_type,
                audio_index,
                csv_time_index,
                output_dir,
            ): idx
            for idx, flight, match, match_type in work_items
        }
        for future in as_completed(futures):
            idx = futures[future]
            try:
                future.result()
            except Exception as exc:
                log.error(f"[{idx:06d}] FAILED — {exc}")
                errors.append((idx, exc))

    n_ok = len(work_items) - len(errors)
    log.info(f"Finished — {n_ok}/{len(work_items)} samples saved, {len(errors)} errors.")
    if errors:
        log.warning(f"Failed indices: {sorted(i for i, _ in errors)}")


if __name__ == "__main__":
    run_modality_matching()
