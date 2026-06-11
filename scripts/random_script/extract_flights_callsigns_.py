# Stadard library imports
from pathlib import Path
import sys

# Third-party imports
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from joint_embedding_dataset.paths import DATASET_ROOT


def _normalize_callsign(value):
    """Return a cleaned callsign or pd.NA for empty/missing values."""
    if pd.isna(value):
        return pd.NA
    cleaned = str(value).strip().upper()
    return cleaned if cleaned else pd.NA


def _callsign_changed(curr, prev) -> bool:
    """Treat missing callsigns as equal to avoid NaN != NaN false splits."""
    if pd.isna(curr) and pd.isna(prev):
        return False
    if pd.isna(curr) or pd.isna(prev):
        return True
    return curr != prev

def merge_csv_files(paths):
    dfs = []
    for path in paths:
        df = pd.read_csv(path)
        dfs.append(df)
    merged_df = pd.concat(dfs, ignore_index=True)
    return merged_df

def find_flight_callsigns(paths):
    merged_df = merge_csv_files(paths)
    print(f"Merged dataframe shape: {merged_df.shape}")
    merged_df["timestamp"] = pd.to_datetime(merged_df["timestamp"], unit='s')
    merged_df["callsign_norm"] = merged_df["callsign"].apply(_normalize_callsign)
    merged_df = merged_df.sort_values(by=['icao24', 'callsign_norm', 'timestamp'])
    max_gap = pd.Timedelta(hours=1)
    output_csv_path = Path(__file__).parent / "data/flight_callsigns_2.csv"

    if len(merged_df) == 0:
        pd.DataFrame(columns=['icao24', 'callsign', 'timestamp_start', 'timestamp_end']).to_csv(output_csv_path, index=False)
        return 0

    kept_rows = []

    for i in range(len(merged_df)):
        print(f"Processing row {i}/{len(merged_df)}", end='\r')
        is_new_flight = (
            i == 0
            or (merged_df.iloc[i]['icao24'] != merged_df.iloc[i - 1]['icao24'])
            or _callsign_changed(merged_df.iloc[i]['callsign_norm'], merged_df.iloc[i - 1]['callsign_norm'])
            or ((merged_df.iloc[i]['timestamp'] - merged_df.iloc[i - 1]['timestamp']) > max_gap)
        )
        if is_new_flight:
            if kept_rows:
                kept_rows[-1]['timestamp_end'] = merged_df.iloc[i - 1]['timestamp']
            kept_rows.append({
                'icao24': merged_df.iloc[i]['icao24'],
                'callsign': merged_df.iloc[i]['callsign_norm'],
                'timestamp_start': merged_df.iloc[i]['timestamp'],
                'timestamp_end': pd.NaT,
            })

    # Last flight ends at the last row of the dataframe
    if kept_rows:
        kept_rows[-1]['timestamp_end'] = merged_df.iloc[-1]['timestamp']

    pd.DataFrame(kept_rows).to_csv(output_csv_path, index=False)
    return len(kept_rows)



if __name__ == "__main__":

    data_dir = DATASET_ROOT / "adsb"
    input_paths = [
        data_dir / f"flight_log-{i}.csv"
        for i in range(0, 11)
    ]

    total_written = find_flight_callsigns(input_paths)
    print(f"Flight callsigns written to file: {total_written}")
