"""Build the joint voice-trajectory dataset.

For each regex match in flight_to_transcription_matches_postprocessed.json:
  - Extract the matching audio clip from the corresponding MP3 recording
  - Extract the ADS-B trajectory window centred on the phrase start timestamp
  - Save all samples into sharded HDF5 files

Output structure:
  OUTPUT_DIR/
    shard_0000.h5        # up to SHARD_SIZE samples
      /waveforms         # vlen int16, shape (N,)       — audio at AUDIO_SAMPLE_RATE Hz mono
      /trajectories      # float32, shape (N, 14, 7)    — NaN-padded, gzip compressed
      /sample_indices    # int32,   shape (N,)          — -1 means not yet written
      /metadata_json     # vlen str, shape (N,)         — JSON string per sample
      /utterance_types   # vlen str, shape (N,)         — direct filter field
      /transcription_texts # vlen str, shape (N,)       — direct filter field
    shard_0001.h5
    ...
"""

# Standard library imports
import json
import logging
import math
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

# Third-party imports
import h5py
import numpy as np
import pandas as pd
import tqdm
from pydub import AudioSegment

# Local imports
from joint_embedding_dataset.save_joint_dataset.joint_config import config

# ─── Logging ──────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=os.environ.get("LOG_LEVEL", "WARNING").upper(),
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ─── Utterance classification (minimal heuristics) ───────────────────────────


def classify_utterance_type(text: str) -> str:
    """Coarse classify ATC transcript text.

    Categories are intentionally broad to support alignment choices:
      - instruction
      - readback
      - frequency_change
      - info
      - other

    This is a lightweight heuristic (keyword-based), not a full NLP model.
    """
    if not text:
        return "other"

    t = " ".join(text.upper().strip().split())

    # Frequency changes are common and usually not directly predictive of motion.
    if any(k in t for k in ("CONTACT ", "MONITOR ", "SWITCH ", "ON ", "FREQUENCY")) and any(
        k in t for k in ("TOWER", "GROUND", "DEPARTURE", "APPROACH", "CENTER", "UNICOM", "RADIO")
    ):
        return "frequency_change"

    # Acknowledgements/readbacks.
    if any(k in t for k in ("ROGER", "WILCO", "AFFIRM", "NEGATIVE", "SAY AGAIN", "STANDBY", "COPY")):
        return "readback"

    # Actionable control instructions / clearances.
    instruction_keywords = (
        "TURN ", "HEADING", "CLIMB", "DESCEND", "MAINTAIN", "ALTITUDE", "SPEED", "REDUCE", "INCREASE",
        "CLEARED", "CLEARANCE", "HOLD SHORT", "LINE UP", "WAIT", "TAXI", "BACK TAXI", "CROSS ",
        "FOLLOW", "GO AROUND", "JOIN ", "PROCEED", "DIRECT", "VECTOR",
    )
    if any(k in t for k in instruction_keywords):
        return "instruction"

    # Informational phrases that often don't map to immediate maneuver.
    info_keywords = (
        "WIND", "ALTIMETER", "QNH", "TRAFFIC", "RADAR CONTACT", "ADVISE", "REPORT", "FIELD IN SIGHT",
        "RUNWAY", "VISIBILITY", "CEILING",
    )
    if any(k in t for k in info_keywords):
        return "info"

    return "other"


def _trajectory_offset_seconds_for_type(utterance_type: str) -> float:
    ut = utterance_type.lower().strip()
    if ut == "instruction":
        return float(getattr(config, "TRAJ_OFFSET_S_INSTRUCTION", 0.0))
    if ut == "readback":
        return float(getattr(config, "TRAJ_OFFSET_S_READBACK", 0.0))
    if ut == "frequency_change":
        return float(getattr(config, "TRAJ_OFFSET_S_FREQUENCY_CHANGE", 0.0))
    if ut == "info":
        return float(getattr(config, "TRAJ_OFFSET_S_INFO", 0.0))
    return float(getattr(config, "TRAJ_OFFSET_S_OTHER", 0.0))


def _select_anchor_dt(phrase_start: datetime, phrase_end: datetime) -> tuple[str, datetime]:
    """Return (anchor_basis, anchor_dt) based on config. Defaults to phrase_start."""
    basis = str(getattr(config, "UTTERANCE_ANCHOR", "start")).lower().strip()
    if basis == "end":
        return "end", phrase_end
    return "start", phrase_start

# ─── Constants ────────────────────────────────────────────────────────────────

# Trajectory window around phrase start: 9 before + 1 current + 4 after = 14.
N_TRAJ_BEFORE: int = 9
N_TRAJ_AFTER: int = 4
N_TRAJ_TOTAL: int = N_TRAJ_BEFORE + 1 + N_TRAJ_AFTER  # 14

# How far back/forward (seconds) to search in CSV for trajectory points.
TRAJ_SEARCH_BEFORE_S: int = 15 * 60
TRAJ_SEARCH_AFTER_S: int = 3 * 60

# All columns loaded from CSV (on_ground used for altitude zeroing, then dropped).
TRAJ_COLUMNS_OUT: list[str] = [
    "icao24", "callsign", "time_position", "longitude", "latitude",
    "geo_altitude", "velocity", "true_track", "vertical_rate", "timestamp",
]
TRAJ_COLUMNS_LOAD: list[str] = TRAJ_COLUMNS_OUT + ["on_ground"]

# Numeric trajectory columns stored in HDF5 (string cols go in metadata_json).
TRAJ_NUMERIC_COLS: list[str] = [
    "time_position", "longitude", "latitude", "geo_altitude",
    "velocity", "true_track", "vertical_rate",
]
N_TRAJ_NUMERIC: int = len(TRAJ_NUMERIC_COLS)  # 7

# Audio output format.
AUDIO_MAX_DURATION_S: int = 16 * 60
AUDIO_SAMPLE_RATE: int = 16_000           # Hz, mono
AUDIO_END_PADDING_MS: int = 750           # avoid cutting last word

# HDF5 sharding: up to SHARD_SIZE samples per file.
SHARD_SIZE: int = 10_000

# Parallel workers for sample processing.
MAX_WORKERS: int = (os.cpu_count() or 4) * 4

# ─── Shared audio cache ───────────────────────────────────────────────────────
# LRU cache capped at AUDIO_CACHE_MAX_FILES decoded files (~30 MB each).

AUDIO_CACHE_MAX_FILES: int = 8

_audio_cache: dict[Path, AudioSegment] = {}
_audio_cache_lock = threading.Lock()


def _load_audio_cached(path: Path) -> AudioSegment:
    """Decode and resample an MP3 once; evict LRU entry when cache is full."""
    with _audio_cache_lock:
        if path in _audio_cache:
            _audio_cache[path] = _audio_cache.pop(path)
            return _audio_cache[path]
        log.info(f"Loading audio into cache: {path.name}")
        audio = AudioSegment.from_mp3(path)
        _audio_cache[path] = audio.set_frame_rate(AUDIO_SAMPLE_RATE).set_channels(1)
        if len(_audio_cache) > AUDIO_CACHE_MAX_FILES:
            del _audio_cache[next(iter(_audio_cache))]
        return _audio_cache[path]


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
    """Return {csv_path: (min_time_position, max_time_position)} for each CSV."""
    index: dict[Path, tuple[int, int]] = {}
    for csv_path in sorted(trajectory_dir.glob("flight_log-*.csv")):
        tp = pd.read_csv(csv_path, usecols=["time_position"])["time_position"]
        index[csv_path] = (int(tp.min()), int(tp.max()))
    return index


def _csv_files_for_window(
    ts_start: int,
    ts_end: int,
    index: dict[Path, tuple[int, int]],
) -> list[Path]:
    return [p for p, (lo, hi) in index.items() if lo <= ts_end and hi >= ts_start]


# ─── 2. Audio file index ──────────────────────────────────────────────────────


class AudioFileInfo:
    __slots__ = ("path", "recording_start")

    def __init__(self, path: Path, recording_start: datetime) -> None:
        self.path = path
        self.recording_start = recording_start


def build_audio_file_index(voice_dir: Path) -> list[AudioFileInfo]:
    """Parse MP3 filenames (<prefix>_YYYYMMDD_HHMMSS.mp3), return sorted list."""
    result: list[AudioFileInfo] = []
    for mp3_path in voice_dir.glob("*.mp3"):
        parts = mp3_path.stem.rsplit("_", 2)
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
    phrase_ts = phrase_start.timestamp()
    for info in reversed(audio_index):
        rec_ts = info.recording_start.timestamp()
        if rec_ts <= phrase_ts <= rec_ts + AUDIO_MAX_DURATION_S:
            return info
    return None


# ─── 3. Audio cutting ─────────────────────────────────────────────────────────


def cut_audio_to_array(
    audio_info: AudioFileInfo,
    phrase_start: datetime,
    phrase_end: datetime,
) -> np.ndarray:
    """Return the audio clip as an int16 numpy array at AUDIO_SAMPLE_RATE Hz mono."""
    rec_ts = audio_info.recording_start.timestamp()
    start_ms = int((phrase_start.timestamp() - rec_ts) * 1000)
    end_ms = int((phrase_end.timestamp() - rec_ts) * 1000) + AUDIO_END_PADDING_MS

    audio = _load_audio_cached(audio_info.path)
    clip = audio[max(0, start_ms):end_ms]
    return np.array(clip.get_array_of_samples(), dtype=np.int16)  # type: ignore[union-attr]


# ─── 4. Trajectory extraction ─────────────────────────────────────────────────


def load_trajectory(
    icao24: str,
    callsign: str,
    phrase_dt: datetime,
    csv_time_index: dict[Path, tuple[int, int]],
    n_before: int = N_TRAJ_BEFORE,
    n_after: int = N_TRAJ_AFTER,
) -> Optional[pd.DataFrame]:
    """Return a DataFrame (TRAJ_COLUMNS_OUT) of up to n_before+1+n_after rows."""
    phrase_unix = int(phrase_dt.timestamp())
    ts_start = phrase_unix - TRAJ_SEARCH_BEFORE_S
    ts_end = phrase_unix + TRAJ_SEARCH_AFTER_S

    relevant_csvs = _csv_files_for_window(ts_start, ts_end, csv_time_index)
    if not relevant_csvs:
        log.warning(f"No CSV covers window for {icao24}/{callsign} at {phrase_dt.isoformat()}")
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
        log.warning(f"No ADS-B rows for {icao24}/{callsign} around {phrase_dt.isoformat()}")
        return None

    combined = (
        pd.concat(frames, ignore_index=True)
        .drop_duplicates(subset=["time_position"])
        .sort_values("time_position")
        .reset_index(drop=True)
    )
    combined.loc[combined["on_ground"].astype(bool), "geo_altitude"] = 0.0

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
    traj_df: pd.DataFrame,
    sample_idx: int,
    phrase_start: datetime,
    traj_anchor_dt: datetime,
    traj_offset_s: float,
    utterance_type: str,
    utterance_anchor_basis: str,
    audio_n_samples: int,
    shard_idx: int,
    pos_in_shard: int,
) -> dict:
    phrase_end_dt = datetime.fromisoformat(match["phrase_end"])
    phrase_duration_s = (phrase_end_dt - phrase_start).total_seconds()
    time_of_day_utc_h = phrase_start.hour + phrase_start.minute / 60.0 + phrase_start.second / 3600.0

    # Trajectory point closest to chosen anchor (which may be shifted).
    center_pos = int((traj_df["time_position"] - traj_anchor_dt.timestamp()).abs().idxmin())
    center_row = traj_df.iloc[center_pos]

    traj_meta: dict = {
        "n_points": len(traj_df),
        "traj_time_start": traj_df["timestamp"].iloc[0],
        "traj_time_end": traj_df["timestamp"].iloc[-1],
        "numeric_columns": TRAJ_NUMERIC_COLS,
        "icao24_per_point": traj_df["icao24"].tolist(),
        "callsign_per_point": traj_df["callsign"].tolist(),
        "timestamp_per_point": traj_df["timestamp"].tolist(),
    }

    return {
        "sample_index": sample_idx,
        "shard_idx": shard_idx,
        "pos_in_shard": pos_in_shard,
        "source_frequency": config.TOWER_NAME,
        "icao24": icao24,
        "callsign": callsign,
        "flight_start": flight_start,
        "flight_end": flight_end,
        "match_type": match_type,
        "detected_callsign": match["detected_callsign"],
        "phrase_start": match["phrase_start"],
        "phrase_end": match["phrase_end"],
        "utterance_type": utterance_type,
        "utterance_anchor_basis": utterance_anchor_basis,
        "traj_offset_s": traj_offset_s,
        "traj_anchor_dt": traj_anchor_dt.isoformat(),
        "phrase_duration_s": phrase_duration_s,
        "time_of_day_utc_h": time_of_day_utc_h,
        "transcription_text": match["transcription_text"],
        "unit_type": match["unit_type"],
        "recording_start": recording_start.isoformat() if recording_start else None,
        "audio_sample_rate": AUDIO_SAMPLE_RATE,
        "audio_n_samples": audio_n_samples,
        # Backward-compat fields (historically tied to phrase); now tied to traj anchor.
        "lat_at_phrase": float(center_row["latitude"]),
        "lon_at_phrase": float(center_row["longitude"]),
        "alt_at_phrase": float(center_row["geo_altitude"]),
        # Explicit fields to avoid ambiguity.
        "lat_at_traj_anchor": float(center_row["latitude"]),
        "lon_at_traj_anchor": float(center_row["longitude"]),
        "alt_at_traj_anchor": float(center_row["geo_altitude"]),
        "trajectory": traj_meta,
    }


# ─── 6. HDF5 shard management ─────────────────────────────────────────────────


def _ensure_string_dataset(f: h5py.File, name: str, size: int) -> None:
    """Create a vlen string dataset when opening older shards."""
    if name in f:
        if f[name].shape != (size,):
            raise ValueError(
                f"Existing dataset {name!r} has shape {f[name].shape}, expected {(size,)}"
            )
        return
    f.create_dataset(name, shape=(size,), dtype=h5py.string_dtype())


def init_shards(output_dir: Path, total_samples: int) -> dict[int, threading.Lock]:
    """Pre-allocate HDF5 shard files; patch existing shards for resume support."""
    n_shards = math.ceil(total_samples / SHARD_SIZE)
    locks: dict[int, threading.Lock] = {}

    for i in range(n_shards):
        shard_path = output_dir / f"shard_{i:04d}.h5"
        size = min(SHARD_SIZE, total_samples - i * SHARD_SIZE)
        locks[i] = threading.Lock()

        mode = "a" if shard_path.exists() else "w"
        with h5py.File(shard_path, mode) as f:
            if "waveforms" not in f:
                f.create_dataset("waveforms", shape=(size,), dtype=h5py.vlen_dtype(np.int16))
            if "trajectories" not in f:
                f.create_dataset(
                    "trajectories",
                    shape=(size, N_TRAJ_TOTAL, N_TRAJ_NUMERIC),
                    dtype=np.float32,
                    compression="gzip",
                    chunks=(min(256, size), N_TRAJ_TOTAL, N_TRAJ_NUMERIC),
                )
            if "sample_indices" not in f:
                f.create_dataset("sample_indices", shape=(size,), dtype=np.int32, fillvalue=-1)
            _ensure_string_dataset(f, "metadata_json", size)
            _ensure_string_dataset(f, "utterance_types", size)
            _ensure_string_dataset(f, "transcription_texts", size)

    return locks


def collect_done_indices(output_dir: Path) -> set[int]:
    """Scan existing shards and return the set of already-written sample indices."""
    done: set[int] = set()
    for shard_path in sorted(output_dir.glob("shard_*.h5")):
        with h5py.File(shard_path, "r") as f:
            done.update(int(i) for i in f["sample_indices"][:] if i >= 0)
    return done


# ─── 7. Save sample ───────────────────────────────────────────────────────────


def save_sample(
    output_dir: Path,
    sample_idx: int,
    waveform: np.ndarray,
    traj_df: pd.DataFrame,
    metadata: dict,
    shard_locks: dict[int, threading.Lock],
) -> None:
    """Write one sample (waveform, trajectory, metadata) into its HDF5 shard."""
    shard_idx = sample_idx // SHARD_SIZE
    pos = sample_idx % SHARD_SIZE
    shard_path = output_dir / f"shard_{shard_idx:04d}.h5"

    traj_array = traj_df[TRAJ_NUMERIC_COLS].values[:N_TRAJ_TOTAL].astype(np.float32)

    with shard_locks[shard_idx]:
        with h5py.File(shard_path, "a") as f:
            f["waveforms"][pos] = waveform
            f["trajectories"][pos] = traj_array
            f["sample_indices"][pos] = sample_idx
            f["metadata_json"][pos] = json.dumps(metadata, ensure_ascii=False)
            f["utterance_types"][pos] = metadata["utterance_type"]
            f["transcription_texts"][pos] = metadata["transcription_text"]


# ─── 8. Process a single match ────────────────────────────────────────────────


def process_single_match(
    sample_idx: int,
    flight: dict,
    match: dict,
    match_type: str,
    audio_index: list[AudioFileInfo],
    csv_time_index: dict[Path, tuple[int, int]],
    output_dir: Path,
    shard_locks: dict[int, threading.Lock],
    done_indices: set[int],
) -> None:
    if sample_idx in done_indices:
        return

    icao24: str = flight["icao24"]
    callsign: str = flight["callsign_adsb"].strip()
    phrase_start = datetime.fromisoformat(match["phrase_start"])
    phrase_end = datetime.fromisoformat(match["phrase_end"])

    transcription_text = str(match.get("transcription_text", ""))
    utterance_type = classify_utterance_type(transcription_text)
    utterance_anchor_basis, base_anchor_dt = _select_anchor_dt(phrase_start, phrase_end)
    traj_offset_s = _trajectory_offset_seconds_for_type(utterance_type)
    traj_anchor_dt = base_anchor_dt + timedelta(seconds=traj_offset_s)

    audio_info = find_audio_file(phrase_start, audio_index)
    if audio_info is None:
        log.warning(f"[{sample_idx:08d}] No audio file for {phrase_start.isoformat()}")

    traj_df = load_trajectory(
        icao24=icao24,
        callsign=callsign,
        phrase_dt=traj_anchor_dt,
        csv_time_index=csv_time_index,
    )
    if traj_df is None or len(traj_df) < N_TRAJ_TOTAL:
        log.warning(f"[{sample_idx:08d}] Incomplete trajectory ({len(traj_df) if traj_df is not None else 0}/{N_TRAJ_TOTAL}) — skipping.")
        return

    waveform = (
        cut_audio_to_array(audio_info, phrase_start, phrase_end)
        if audio_info is not None
        else np.array([], dtype=np.int16)
    )

    shard_idx = sample_idx // SHARD_SIZE
    pos_in_shard = sample_idx % SHARD_SIZE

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
        phrase_start=phrase_start,
        traj_anchor_dt=traj_anchor_dt,
        traj_offset_s=traj_offset_s,
        utterance_type=utterance_type,
        utterance_anchor_basis=utterance_anchor_basis,
        audio_n_samples=len(waveform),
        shard_idx=shard_idx,
        pos_in_shard=pos_in_shard,
    )

    save_sample(
        output_dir=output_dir,
        sample_idx=sample_idx,
        waveform=waveform,
        traj_df=traj_df,
        metadata=metadata,
        shard_locks=shard_locks,
    )


# ─── 9. Retry wrapper ─────────────────────────────────────────────────────────

_MAX_RETRIES: int = 5
_RETRY_DELAY_S: float = 1.0


def process_single_match_with_retry(
    sample_idx: int,
    flight: dict,
    match: dict,
    match_type: str,
    audio_index: list[AudioFileInfo],
    csv_time_index: dict[Path, tuple[int, int]],
    output_dir: Path,
    shard_locks: dict[int, threading.Lock],
    done_indices: set[int],
) -> bool:
    if sample_idx in done_indices:
        return True

    for attempt in range(1, _MAX_RETRIES + 1):
        try:
            process_single_match(
                sample_idx, flight, match, match_type,
                audio_index, csv_time_index, output_dir,
                shard_locks, done_indices,
            )
            return True
        except Exception as exc:
            log.warning(f"[{sample_idx:08d}] Attempt {attempt}/{_MAX_RETRIES} failed — {exc}")
            if attempt < _MAX_RETRIES:
                time.sleep(_RETRY_DELAY_S)
    log.error(f"[{sample_idx:08d}] All {_MAX_RETRIES} attempts failed — skipping.")
    return False


# ─── 10. Main entry point ─────────────────────────────────────────────────────


def run_modality_matching() -> None:
    """Build the full joint dataset from the postprocessed matches JSON."""
    matches_path = config.INPUT_DIR / f"callsign_matches_{config.TOWER_NAME}_postprocessed.json"
    output_dir = config.OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(matches_path, encoding="utf-8") as fh:
        flights: list[dict] = json.load(fh)

    audio_index = build_audio_file_index(config.DATAVOICE_DIR)
    csv_time_index = build_csv_time_index(config.DATATRAJECTORY_DIR)

    # Flatten and sort by phrase_start so samples from the same MP3 are consecutive.
    raw_items: list[tuple[dict, dict, str]] = []
    for flight in flights:
        for match_type, matches in flight.get("regex_matches", {}).items():
            for match in matches:
                raw_items.append((flight, match, match_type))

    raw_items.sort(key=lambda t: t[1]["phrase_start"])

    # Optional date filter — keeps indices stable (no re-indexing).
    date_start = config.DATE_START
    date_end = config.DATE_END
    if date_start or date_end:
        raw_items = [
            (flight, match, match_type)
            for flight, match, match_type in raw_items
            if (date_start is None or match["phrase_start"] >= date_start)
            and (date_end   is None or match["phrase_start"] <= date_end)
        ]

    work_items: list[tuple[int, dict, dict, str]] = [
        (i, flight, match, match_type) for i, (flight, match, match_type) in enumerate(raw_items)
    ]

    total = len(work_items)
    log.warning(f"Total samples: {total} → {math.ceil(total / SHARD_SIZE)} shards")

    shard_locks = init_shards(output_dir, total)
    done_indices = collect_done_indices(output_dir)
    if done_indices:
        log.warning(f"Resuming: {len(done_indices)} samples already done, skipping.")

    errors: list[tuple[int, Exception]] = []

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {
            executor.submit(
                process_single_match_with_retry,
                idx, flight, match, match_type,
                audio_index, csv_time_index, output_dir,
                shard_locks, done_indices,
            ): idx
            for idx, flight, match, match_type in work_items
        }
        for future in tqdm.tqdm(as_completed(futures), total=len(futures), desc="Processing samples"):
            idx = futures[future]
            try:
                if not future.result():
                    errors.append((idx, RuntimeError("all retries exhausted")))
            except Exception as exc:
                log.error(f"[{idx:08d}] FAILED — {exc}")
                errors.append((idx, exc))

    n_ok = total - len(errors)
    log.warning(f"Finished — {n_ok}/{total} samples saved, {len(errors)} errors.")
    if errors:
        log.warning(f"Failed indices: {sorted(i for i, _ in errors)}")


if __name__ == "__main__":
    run_modality_matching()
