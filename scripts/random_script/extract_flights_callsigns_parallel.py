"""Extract unique flights from ADS-B CSV files without loading everything at once."""

# Standard library imports
from concurrent.futures import ThreadPoolExecutor, as_completed
from os import cpu_count
from pathlib import Path
import sys
from typing import Any, Iterable, cast

# Third-party imports
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from joint_embedding_dataset.paths import DATASET_ROOT

INPUT_COLUMNS = ["icao24", "callsign", "timestamp"]
OUTPUT_COLUMNS = ["icao24", "callsign", "timestamp_start", "timestamp_end"]
MAX_GAP = pd.Timedelta(hours=1)
SCRIPT_DATA_DIR = Path(__file__).parent / "data"
TEMP_RESULTS_DIR = SCRIPT_DATA_DIR / "temp"
FINAL_OUTPUT_PATH = SCRIPT_DATA_DIR / "flight_callsigns.csv"
MERGED_OUTPUT_PATH = TEMP_RESULTS_DIR / "flight_callsigns_merged.csv"


def _normalize_callsign(value: Any) -> Any:
    """Return a cleaned callsign or pd.NA for empty/missing values."""
    if pd.isna(value):
        return pd.NA
    cleaned = str(value).strip().upper()
    return cleaned if cleaned else pd.NA


def _callsign_key(value: Any) -> str | None:
    """Return a hashable key for callsign comparisons, keeping missing values equal."""
    if pd.isna(value):
        return None
    cleaned = str(value).strip().upper()
    return cleaned or None


def _callsign_changed(curr: Any, prev: Any) -> bool:
    """Treat missing callsigns as equal to avoid NaN != NaN false splits."""
    if pd.isna(curr) and pd.isna(prev):
        return False
    if pd.isna(curr) or pd.isna(prev):
        return True
    return curr != prev


def _ensure_parent_dir(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def _load_adsb_dataframe(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, usecols=INPUT_COLUMNS)
    if df.empty:
        return df

    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="s")
    df["callsign_norm"] = df["callsign"].map(_normalize_callsign)
    return df.sort_values(by=["icao24", "callsign_norm", "timestamp"], kind="mergesort")


def _extract_unique_flights_from_file(input_path: Path, output_path: Path) -> int:
    """Extract flight starts from a single CSV and save them to a temporary result."""
    _ensure_parent_dir(output_path)

    df = _load_adsb_dataframe(input_path)
    if df.empty:
        pd.DataFrame(columns=OUTPUT_COLUMNS).to_csv(output_path, index=False)
        return 0

    kept_rows: list[dict[str, Any]] = []
    previous_row: Any = None

    for row in df.itertuples(index=False):
        if (
            previous_row is None
            or row.icao24 != previous_row.icao24
            or _callsign_changed(row.callsign_norm, previous_row.callsign_norm)
            or (row.timestamp - previous_row.timestamp) > MAX_GAP
        ):
            if kept_rows:
                kept_rows[-1]["timestamp_end"] = previous_row.timestamp
            kept_rows.append(
                {
                    "icao24": row.icao24,
                    "callsign": row.callsign_norm,
                    "timestamp_start": row.timestamp,
                    "timestamp_end": pd.NaT,
                }
            )

        previous_row = row

    if kept_rows and previous_row is not None:
        kept_rows[-1]["timestamp_end"] = previous_row.timestamp

    pd.DataFrame.from_records(kept_rows, columns=OUTPUT_COLUMNS).to_csv(
        output_path,
        index=False,
    )
    return len(kept_rows)


def _read_result_file(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if df.empty:
        return df

    df["timestamp_start"] = pd.to_datetime(df["timestamp_start"])
    df["timestamp_end"] = pd.to_datetime(df["timestamp_end"])
    df["callsign"] = df["callsign"].map(_normalize_callsign)
    return df.sort_values(by=["icao24", "callsign", "timestamp_start"], kind="mergesort")


def _merge_result_file(
        previous_last_timestamps: dict[tuple[Any, str | None], Any],
        result_path: Path,
        merged_output_path: Path,
    ) -> int:
    """Append one cleaned result file to the merged file while trimming overlaps."""
    result_df = _read_result_file(result_path)
    if result_df.empty:
        return 0

    kept_indices: list[int] = []
    for index, row in enumerate(result_df.itertuples(index=False)):
        key = (row.icao24, _callsign_key(row.callsign))
        previous_timestamp = previous_last_timestamps.get(key)
        current_timestamp = cast(Any, row.timestamp_start)

        if previous_timestamp is not None and (current_timestamp - previous_timestamp) <= MAX_GAP:
            continue

        kept_indices.append(index)
        previous_last_timestamps[key] = current_timestamp

    if not kept_indices:
        return 0

    kept_df = result_df.iloc[kept_indices]
    _ensure_parent_dir(merged_output_path)
    kept_df.to_csv(merged_output_path, mode="a", header=False, index=False)
    return len(kept_df)


def _sort_and_save_final_csv(merged_output_path: Path, final_output_path: Path) -> int:
    merged_df = pd.read_csv(merged_output_path)
    if merged_df.empty:
        pd.DataFrame(columns=OUTPUT_COLUMNS).to_csv(final_output_path, index=False)
        return 0

    merged_df["timestamp_start"] = pd.to_datetime(merged_df["timestamp_start"])
    merged_df["timestamp_end"] = pd.to_datetime(merged_df["timestamp_end"])
    merged_df["callsign"] = merged_df["callsign"].map(_normalize_callsign)
    merged_df = merged_df.sort_values(
        by=["icao24", "callsign", "timestamp_start"],
        kind="mergesort",
        na_position="last",
    )
    merged_df.to_csv(final_output_path, index=False)
    return len(merged_df)


def process_flight_callsigns(
        input_file_paths: Iterable[Path],
        *,
        max_workers: int | None = None,
        temp_dir: Path = TEMP_RESULTS_DIR,
        merged_output_path: Path = MERGED_OUTPUT_PATH,
        final_output_path: Path = FINAL_OUTPUT_PATH,
    ) -> int:
    """Process all ADS-B files, merge their deduplicated outputs and save the final CSV."""
    input_file_paths = list(input_file_paths)
    if not input_file_paths:
        pd.DataFrame(columns=OUTPUT_COLUMNS).to_csv(final_output_path, index=False)
        return 0

    temp_dir.mkdir(parents=True, exist_ok=True)
    _ensure_parent_dir(merged_output_path)
    _ensure_parent_dir(final_output_path)

    worker_count = max_workers if max_workers is not None else (cpu_count() or 1)
    worker_count = max(1, min(worker_count, len(input_file_paths)))

    temp_results: list[Path | None] = [None] * len(input_file_paths)

    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        future_to_index: dict[Any, tuple[int, Path]] = {}
        for index, input_path in enumerate(input_file_paths):
            temp_output_path = temp_dir / f"{index:03d}_{input_path.stem}_unique_flights.csv"
            future = executor.submit(_extract_unique_flights_from_file, input_path, temp_output_path)
            future_to_index[future] = (index, temp_output_path)

        for future in as_completed(future_to_index):
            index, temp_output_path = future_to_index[future]
            future.result()
            temp_results[index] = temp_output_path

    merged_output_path.write_text("icao24,callsign,timestamp_start,timestamp_end\n", encoding="utf-8")
    previous_last_timestamps: dict[tuple[Any, str | None], Any] = {}
    merged_rows = 0

    for temp_result_path in temp_results:
        if temp_result_path is None:
            continue
        merged_rows += _merge_result_file(previous_last_timestamps, temp_result_path, merged_output_path)

    final_rows = _sort_and_save_final_csv(merged_output_path, final_output_path)
    print(f"Temporary results written to: {temp_dir}")
    print(f"Merged result written to: {merged_output_path}")
    print(f"Final result written to: {final_output_path}")
    print(f"Flights kept after merge: {merged_rows}")
    return final_rows


if __name__ == "__main__":
    data_dir = DATASET_ROOT / "adsb"
    input_file_paths = [data_dir / f"flight_log-{i}.csv" for i in range(0, 11)]

    total_written = process_flight_callsigns(input_file_paths)
    print(f"Flight callsigns written to file: {total_written}")
