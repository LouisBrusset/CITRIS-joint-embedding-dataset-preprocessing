# Stadard library imports
from pathlib import Path

# Third-party imports
import pandas as pd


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

    # Initialize output CSV with header.
    pd.DataFrame(columns=['icao24', 'callsign', 'timestamp']).to_csv(output_csv_path, index=False)
    written_count = 0

    if len(merged_df) == 0:
        return written_count

    # Keep the first sorted row as first detected flight.
    first_row = merged_df.iloc[0]
    pd.DataFrame([
        {
            'icao24': first_row['icao24'],
            'callsign': first_row['callsign_norm'],
            'timestamp': first_row['timestamp'],
        }
    ]).to_csv(output_csv_path, mode='a', header=False, index=False)
    written_count += 1

    for i in range(1, len(merged_df)):
        print(f"Processing row {i}/{len(merged_df)}", end='\r')
        # if the icao24 or callsign changes, or if the timestamp difference is greater than 1 hour, then we consider it a new flight
        if (
            (merged_df.iloc[i]['icao24'] != merged_df.iloc[i - 1]['icao24'])
            or _callsign_changed(merged_df.iloc[i]['callsign_norm'], merged_df.iloc[i - 1]['callsign_norm'])
            or ((merged_df.iloc[i]['timestamp'] - merged_df.iloc[i - 1]['timestamp']) > max_gap)
        ):
            pd.DataFrame(
                [{
                    'icao24': merged_df.iloc[i]['icao24'],
                    'callsign': merged_df.iloc[i]['callsign_norm'],
                    'timestamp': merged_df.iloc[i]['timestamp'],
                }]
            ).to_csv(output_csv_path, mode='a', header=False, index=False)
            written_count += 1

    return written_count



if __name__ == "__main__":

    data_dir = Path("D:/dataset_joint_voice_trajectory_v1/adsb")
    input_paths = [
        data_dir / f"flight_log-{i}.csv"
        for i in range(0, 11)
    ]

    total_written = find_flight_callsigns(input_paths)
    print(f"Flight callsigns written to file: {total_written}")
