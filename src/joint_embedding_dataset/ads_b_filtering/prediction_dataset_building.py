# Standard library imports
from pathlib import Path
from datetime import datetime
import warnings
from typing import List, Tuple

# Third-party imports
import numpy as np
import pandas as pd
import netCDF4 as nc
import tqdm

# Local imports
from joint_embedding_dataset.ads_b_filtering.ads_b_config import config
from joint_embedding_dataset.ads_b_filtering.geometric_transformations import speed_in_cartesian_coordinates, lat_long_in_cartesian_coordinates


def load_and_preprocess_adsb_file(file_path: Path, geometric_transform: bool = True) -> pd.DataFrame:
    """
    Load ADS-B data from a CSV file and preprocess it by handling missing values and ensuring correct data types.

    Args:
        file_path : Path    
            Path to the input CSV file containing ADS-B data.
        geometric_transform : bool
            If True, applies geometric transformation to compute speed in Cartesian coordinates.

    Returns:
        pd.DataFrame
            Preprocessed ADS-B data.
    """
    df = pd.read_csv(file_path)
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="s")
    # Keep only relevant columns
    df = df[["timestamp", "icao24", "callsign", "time_position", "longitude", "latitude", "geo_altitude", "velocity", "true_track", "vertical_rate"]]
    # Drop rows where velocity is NaN
    df = df.dropna(subset=["velocity"])
    # Fill NaN values in geo_altitude and vertical_rate with 0
    df["geo_altitude"] = df["geo_altitude"].fillna(0)
    df["vertical_rate"] = df["vertical_rate"].fillna(0)
    # Fill NaN callsigns by backward filling within each aircraft group (handle 5 NaNs in a row and then delete remaining NaNs)
    df['callsign'] = df.groupby('icao24')['callsign'].bfill().bfill().bfill().bfill().bfill()
    df = df.dropna(subset=['callsign'])
    # Check for remaining NaN values
    assert df.isnull().sum().sum() == 0, "There are still NaN values in the dataset after preprocessing."

    # Apply geometric transformation to compute speed in Cartesian coordinates (x, y, vx, vy, vz)
    if geometric_transform:
        if config.POS_IN_CARTESIAN:
            df = lat_long_in_cartesian_coordinates(df, temporary_saving=config.SAVE_INTERMEDIATE, temp_file_path=config.TEMP_DIR / f"{file_path.stem}_lat_long_cartesian.csv")
        if config.SPEED_IN_CARTESIAN:
            df = speed_in_cartesian_coordinates(df, temporary_saving=config.SAVE_INTERMEDIATE, temp_file_path=config.TEMP_DIR / f"{file_path.stem}_speed_cartesian.csv")
    return df


def extract_trajectory_sequences(
        df: pd.DataFrame,
        offset: int = 1,
    ) -> Tuple[List[np.ndarray], List[str], List[str], List[np.ndarray]]:
    """
    Extract fixed-length sequences (14 time steps) from ADS-B data.

    Args:
        df : pandas.DataFrame
            Must contain columns: timestamp, icao24, callsign, time_position, longitude, latitude, geo_altitude, velocity, true_track, vertical_rate (and x, y, z, vx, vy, vz if geometric transformation is applied).
            Timestamp should be in seconds (Unix time) or convertible to float.
        offset : int
            Step size (in rows) when sliding the 14‑point window along a flight.
            offset=1 yields maximum sequences (overlapping), offset=14 gives non‑overlapping.

    Returns:
        sequences : List[np.ndarray]
            List of arrays, each of shape (14, i) containing features.
        icao_list : List[str]
            ICAO24 identifier for each sample.
        callsign_list : List[str]
            Callsign for each sample (first callsign in the window).
        timestamps_list : List[np.ndarray]
            Array of 14 timestamps (seconds) for each sample.
    """
    # Ensure timestamp is numeric
    df['timestamp'] = pd.to_datetime(df['timestamp']).astype(int) // 10**6      # from microseconds to seconds

    # Sort by aircraft and time
    df = df.sort_values(['icao24', 'timestamp']).reset_index(drop=True)

    # Prepare containers for sequences and metadata
    sequences = []       # list of (sample, 14, i) arrays per sample
    icao_list = []       # icao24 per sample
    callsign_list = []   # callsign per sample
    timestamps_list = [] # array of 14 timestamps per sample
    time_position_list = [] # array of 14 time_position per sample

    # Group by aircraft with tqdm progress bar. Remove the progress bar when processing is finished to speed up the code.
    for icao, group in tqdm.tqdm(df.groupby('icao24', sort=False), desc="Processing aircraft", leave=False):
        group = group.reset_index(drop=True)
        n = len(group)
        if n < 14:
            continue  # not enough points for any sequence

        # Detect flight boundaries: callsign change or time gap > 2 min
        # We'll build a list of segments (start_idx, end_idx) within this group
        segments = []
        start = 0
        for i in range(1, n):
            time_diff = group.loc[i, 'timestamp'] - group.loc[i-1, 'timestamp']
            callsign_same = (group.loc[i, 'callsign'] == group.loc[i-1, 'callsign'])
            if time_diff > 120 or not callsign_same:
                # End of segment at i-1
                if i - start >= 14:
                    segments.append((start, i))  # exclusive end index
                start = i
        # Last segment
        if n - start >= 14:
            segments.append((start, n))

        # For each segment, slide window with given offset
        for seg_start, seg_end in segments:
            seg_len = seg_end - seg_start
            max_window_start = seg_len - 14
            for window_start in range(0, max_window_start + 1, offset):
                window_end = window_start + 14
                idx = seg_start + window_start
                # Extract the 14‑point window
                window = group.iloc[idx : idx+14]
                # Extract feature columns (order matters)
                if config.POS_IN_CARTESIAN and config.SPEED_IN_CARTESIAN:
                    features = window[['longitude', 'latitude', 'geo_altitude', 'velocity', 'true_track', 'vertical_rate', 'x', 'y', 'z', 'vx', 'vy', 'vz']].values
                elif config.SPEED_IN_CARTESIAN:
                    features = window[['longitude', 'latitude', 'geo_altitude', 'velocity', 'true_track', 'vertical_rate', 'vx', 'vy', 'vz']].values
                elif config.POS_IN_CARTESIAN:
                    features = window[['longitude', 'latitude', 'geo_altitude', 'velocity', 'true_track', 'vertical_rate', 'x', 'y', 'z']].values
                else:
                    features = window[['longitude', 'latitude', 'geo_altitude', 'velocity', 'true_track', 'vertical_rate']].values
                sequences.append(features)      # shape (14, 6) or (14, 9) or (14, 12) depending on config
                icao_list.append(icao)
                callsign_list.append(window['callsign'].iloc[0])  # first callsign in window
                timestamps_list.append(window['timestamp'].values)  # shape (14,)
                time_position_list.append(window['time_position'].values)  # shape (14,)
    return sequences, icao_list, callsign_list, timestamps_list, time_position_list


def process_adsb_files(
        file_paths: List[Path],
        offset: int = 1,
        output_path: Path = None
    ) -> None:
    """
    Process multiple ADS-B CSV files, extract trajectory sequences, and save them into a single NetCDF file.
    More over, during the processing of each file, the 13 last timestamps of the previous file are kept in memory to ensure that sequences spanning across files are not missed.
    This is crucial for maintaining the continuity of trajectories when they are split across multiple files.

    Args:
        file_paths : List[Path]
            List of paths to CSV files in chronological order.
        offset : int
            Step size for sliding window.
        output_path : Path
            Path where the NetCDF file will be saved.

    Returns:
        None
    """
    all_sequences = []
    all_icao = []
    all_callsign = []
    all_timestamps = []
    all_time_positions = []

    buffer_last_13_timestamps = None  # To keep the last 13 timestamps from the previous file for continuity across files

    # Process each file with progress bar
    for file_path in tqdm.tqdm(file_paths, desc="Processing files"):
        print(f"\nLoading {file_path.name}...")
        df = load_and_preprocess_adsb_file(file_path, geometric_transform=True)
        print(len(df))

        if buffer_last_13_timestamps is not None:
            # Append the buffer to the current dataframe to ensure continuity
            df = pd.concat([buffer_last_13_timestamps, df], ignore_index=True)
            print(len(df))

        last_13_timestamps = df['timestamp'].unique()[-13:].tolist()
        print(len(last_13_timestamps))
        buffer_last_13_timestamps = df[df['timestamp'].isin(last_13_timestamps)].copy()
        print(len(buffer_last_13_timestamps))

        
        print(f"Extracting sequences from {file_path.name}...")
        seq, icao, cs, ts, tp = extract_trajectory_sequences(df, offset)
        print(f"Extracted {len(seq)} sequences from {file_path.name}.")
        all_sequences.extend(seq)
        all_icao.extend(icao)
        all_callsign.extend(cs)
        all_timestamps.extend(ts)
        all_time_positions.extend(tp)

    if len(all_sequences) == 0:
        print("No sequences generated.")
        return

    # Convert to numpy array
    data = np.array(all_sequences)  # shape (N, 14, 6)
    timestamps_array = np.array(all_timestamps)  # shape (N, 14)
    time_positions_array = np.array(all_time_positions)  # shape (N, 14)

    # Write NetCDF file
    with nc.Dataset(output_path, 'w', format='NETCDF4') as ds:
        ds.createDimension('sample', data.shape[0])
        ds.createDimension('sequence', 14)
        if config.POS_IN_CARTESIAN and config.SPEED_IN_CARTESIAN:
            ds.createDimension('feature', 12)
        elif (config.SPEED_IN_CARTESIAN and not config.POS_IN_CARTESIAN) or (config.POS_IN_CARTESIAN and not config.SPEED_IN_CARTESIAN):
             ds.createDimension('feature', 9)
        else:
            ds.createDimension('feature', 6)

        # Main trajectory data
        traj_var = ds.createVariable('trajectory', 'f4', ('sample', 'sequence', 'feature'))
        traj_var[:] = data
        traj_var.feature_names = ','.join(['longitude', 'latitude', 'geo_altitude', 'velocity', 'true_track', 'vertical_rate', 'x', 'y', 'z', 'vx', 'vy', 'vz'] 
                                          if (config.POS_IN_CARTESIAN and config.SPEED_IN_CARTESIAN) else (['longitude', 'latitude', 'geo_altitude', 'velocity', 'true_track', 'vertical_rate', 'vx', 'vy', 'vz'] 
                                                                           if (config.SPEED_IN_CARTESIAN and not config.POS_IN_CARTESIAN) else (['longitude', 'latitude', 'geo_altitude', 'velocity', 'true_track', 'vertical_rate', 'x', 'y', 'z'] 
                                                                                                                                                if (config.POS_IN_CARTESIAN and not config.SPEED_IN_CARTESIAN) else ['longitude', 'latitude', 'geo_altitude', 'velocity', 'true_track', 'vertical_rate'])))

        # Metadata
        icao_var = ds.createVariable('icao24', str, ('sample',))
        icao_var[:] = np.array(all_icao, dtype='S')

        callsign_var = ds.createVariable('callsign', str, ('sample',))
        callsign_var[:] = np.array(all_callsign, dtype='S')

        time_var = ds.createVariable('timestamps', 'f8', ('sample', 'sequence'))
        time_var[:] = timestamps_array

        time_position_var = ds.createVariable('time_positions', 'f8', ('sample', 'sequence'))
        time_position_var[:] = time_positions_array

        ds.description = 'ADS-B trajectory sequences (14 time steps) for prediction tasks'
        ds.offset = offset

    print(f"Saved {data.shape[0]} samples to {output_path}")


file_paths = [
    config.INPUT_DIR / "flight_log-0.csv",
    config.INPUT_DIR / "flight_log-1.csv",
    config.INPUT_DIR / "flight_log-2.csv",
    config.INPUT_DIR / "flight_log-3.csv",
    config.INPUT_DIR / "flight_log-4.csv",
    config.INPUT_DIR / "flight_log-5.csv",
    config.INPUT_DIR / "flight_log-6.csv",
    config.INPUT_DIR / "flight_log-7.csv",
    config.INPUT_DIR / "flight_log-8.csv",
]
output_path=config.OUTPUT_DIR / "trajectories_test.nc"

process_adsb_files(file_paths, offset=5, output_path=output_path)
