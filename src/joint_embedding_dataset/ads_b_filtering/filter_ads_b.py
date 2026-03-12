"""
Main orchestration function to build the trajectory dataset from raw ADS-B data.

This script reads the input CSV, applies filtering to extract 15‑point trajectory
segments, transforms them into a local normalized frame, and saves the result.
"""

from pathlib import Path

import pandas as pd

from joint_embedding_dataset.ads_b_filtering.ads_b_points_selection import extract_all_trajectories
from joint_embedding_dataset.ads_b_filtering.geometric_transformations import transform_trajectory_segment


def build_dataset(
    input_csv: str,
    output_csv: str,
    id_type: str = 'callsign',
    offset: int = 1,
    t: float = None,
    max_gap_seconds: float = 300.0,
    ref_index: int = 3
) -> None:
    """
    Main function to create the ADS-B trajectory dataset.

    Steps:
      1. Read raw CSV data.
      2. For every aircraft (identified by `id_type`), extract all possible
         15‑point continuous segments with the given `offset`.
      3. Transform each segment: convert positions to local Cartesian coordinates,
         translate to the reference point, rotate to align with its velocity.
      4. Concatenate all transformed segments and save to `output_csv`.

    Parameters
    ----------
    input_csv : str
        Path to the input CSV file with raw ADS-B data.
        Expected columns: icao24, callsign, origin_country, time_position,
        last_contact, longitude, latitude, baro_altitude, on_ground, velocity,
        true_track, vertical_rate, sensors, geo_altitude, squawk, spi,
        position_source, timestamp.
    output_csv : str
        Path where the output CSV will be saved.
    id_type : {'callsign', 'icao24'}, default='callsign'
        Which column to use for grouping aircraft.
    offset : int, default=1
        Step (number of points) between the start of consecutive 15‑point segments.
    t : float, optional
        If given, only points with timestamp <= t are considered.
    max_gap_seconds : float, default=300
        Maximum allowed time gap (in seconds) between two consecutive points to consider
        them part of the same continuous trajectory segment.
    ref_index : int, default=3
        Index (0‑based) of the point used as reference for translation and rotation
        in the transformation. Typically 3 to centre around the 10th point.
    """
    # Read the raw data
    df = pd.read_csv(input_csv)

    # Ensure timestamp is numeric (if it's a datetime string, convert to Unix time)
    # Here we assume it's already numeric (seconds since epoch).
    # If not, you may need to adapt this part.
    if not pd.api.types.is_numeric_dtype(df['timestamp']):
        df['timestamp'] = pd.to_datetime(df['timestamp']).astype(int) // 10**9

    # Extract all trajectory segments and apply transformation
    transformed_segments = extract_all_trajectories(
        df=df,
        id_type=id_type,
        offset=offset,
        t=t,
        max_gap_seconds=max_gap_seconds,
        transform_func=transform_trajectory_segment,
        ref_index=ref_index
    )

    # Save to output CSV
    transformed_segments.to_csv(output_csv, index=False)
    print(f"Saved {len(transformed_segments)} points (from multiple segments) to {output_csv}")


if __name__ == "__main__":

    root_dir = Path(__file__).parent.parent.parent.parent
    input_csv = root_dir / "data/raw_trajectory/flight_log-1.csv"
    output_csv = root_dir / "results/filtered_trajectory/flight_log-1_filtered.csv"
    input_csv.parent.mkdir(parents=True, exist_ok=True)
    output_csv.parent.mkdir(parents=True, exist_ok=True) 
    id_type = "callsign"        # Choice of 'callsign' or 'icao24'
    offset = 1                  # Step between consecutive segments (1 for maximum overlap)
    t = None                    # No time filtering
    max_gap_seconds = 300.0     # 5 minutes
    ref_index = 9               # 10th point as reference

    build_dataset(
        input_csv=input_csv,
        output_csv=output_csv,
        id_type=id_type,
        offset=offset,
        t=t,
        max_gap_seconds=max_gap_seconds,
        ref_index=ref_index
    )