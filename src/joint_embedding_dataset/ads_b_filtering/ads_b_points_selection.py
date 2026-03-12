"""
Filtering functions to extract trajectories of 15 consecutive ADS-B points
from a given aircraft or from the whole dataset.
"""

import pandas as pd
import numpy as np
from typing import Optional, Union, List, Tuple


def count_max_segments_for_aircraft(
    df: pd.DataFrame,
    aircraft_id: str,
    id_type: str = 'callsign',
    offset: int = 1,
    t: Optional[float] = None,
    max_gap_seconds: float = 300.0
) -> int:
    """
    For a given aircraft (identified by callsign or icao24), count the maximum number
    of disjoint (or overlapping) segments of 15 consecutive ADS-B points that can be
    extracted from its continuous trajectory, considering an offset between segment starts.

    The trajectory is first filtered by time if `t` is provided (points with timestamp <= t).
    Then it is split into continuous segments where the time gap between consecutive points
    is <= max_gap_seconds. For each continuous segment of length L, the number of
    15‑point segments that can be taken with step `offset` is:
        max(0, floor((L - 15) / offset) + 1)
    The function returns the sum over all continuous segments.

    Parameters
    ----------
    df : pd.DataFrame
        Full ADS-B dataset. Must contain columns: 'timestamp', 'callsign', 'icao24'.
    aircraft_id : str
        The identifier (callsign or icao24) of the aircraft.
    id_type : {'callsign', 'icao24'}, default='callsign'
        Which column to use for filtering.
    offset : int, default=1
        Step (number of points) between the start of consecutive 15‑point segments.
    t : float, optional
        If given, only points with timestamp <= t are considered.
    max_gap_seconds : float, default=300
        Maximum allowed time gap (in seconds) between two consecutive points to consider
        them part of the same continuous trajectory segment.

    Returns
    -------
    int
        Total number of 15‑point segments that can be extracted.
    """
    # Filter by aircraft
    if id_type not in ['callsign', 'icao24']:
        raise ValueError("id_type must be 'callsign' or 'icao24'")
    mask = df[id_type] == aircraft_id
    if t is not None:
        mask &= df['timestamp'] <= t
    traj = df.loc[mask].sort_values('timestamp').copy()

    if len(traj) < 15:
        return 0

    # Split into continuous segments based on time gaps
    time_diff = traj['timestamp'].diff()
    segment_breaks = time_diff > max_gap_seconds
    traj['segment_id'] = segment_breaks.cumsum()

    total_segments = 0
    for _, seg in traj.groupby('segment_id'):
        L = len(seg)
        if L >= 15:
            n_segments = (L - 15) // offset + 1
            total_segments += n_segments

    return total_segments


def extract_all_trajectories(
    df: pd.DataFrame,
    id_type: str = 'callsign',
    offset: int = 1,
    t: Optional[float] = None,
    max_gap_seconds: float = 300.0,
    transform_func: Optional[callable] = None,
    **transform_kwargs
) -> pd.DataFrame:
    """
    Iterate over all unique aircraft identifiers (callsign or icao24) in the dataset,
    extract every possible 15‑point continuous segment (with given offset) from each
    aircraft's trajectory, and apply a transformation function to each segment.

    The trajectory of each aircraft is first filtered by time if `t` is provided,
    then split into continuous parts (time gaps <= max_gap_seconds). For each continuous
    part, we slide a window of 15 points with step `offset` and collect the segment.
    Each segment is then passed to `transform_func` (if provided) to compute derived
    features. The resulting DataFrames are concatenated.

    Parameters
    ----------
    df : pd.DataFrame
        Full ADS-B dataset. Must contain at least the columns: 'timestamp',
        'callsign', 'icao24', 'longitude', 'latitude', 'geo_altitude',
        'velocity', 'true_track', 'vertical_rate'.
    id_type : {'callsign', 'icao24'}, default='callsign'
        Which column to use for grouping aircraft.
    offset : int, default=1
        Step (number of points) between the start of consecutive 15‑point segments.
    t : float, optional
        If given, only points with timestamp <= t are considered.
    max_gap_seconds : float, default=300
        Maximum allowed time gap (in seconds) between two consecutive points to consider
        them part of the same continuous trajectory segment.
    transform_func : callable, optional
        A function that takes a DataFrame (the 15‑point segment) and returns a new
        DataFrame with the same number of rows and the desired columns (e.g., x,y,z,vx,vy,vz).
        If None, the raw segment (with original columns) is returned.
    **transform_kwargs
        Additional keyword arguments passed to `transform_func`.

    Returns
    -------
    pd.DataFrame
        Concatenated DataFrame of all transformed segments.
    """
    if id_type not in ['callsign', 'icao24']:
        raise ValueError("id_type must be 'callsign' or 'icao24'")

    # Apply global time filter if requested
    if t is not None:
        df = df[df['timestamp'] <= t].copy()

    # Sort by timestamp to prepare for continuity check
    df = df.sort_values(['timestamp'])

    all_segments = []
    # Process each aircraft independently
    for aircraft_id, group in df.groupby(id_type, sort=False):
        # Already sorted globally, but ensure within group
        traj = group.sort_values('timestamp').reset_index(drop=True)

        if len(traj) < 15:
            continue

        # Split into continuous segments based on time gaps
        time_diff = traj['timestamp'].diff()
        segment_breaks = time_diff > max_gap_seconds
        traj['segment_id'] = segment_breaks.cumsum()

        for _, seg in traj.groupby('segment_id'):
            L = len(seg)
            if L < 15:
                continue
            # Slide a window of 15 points with given offset
            for start in range(0, L - 14, offset):
                window = seg.iloc[start:start+15].copy()
                # Drop temporary column if present (avoid interference)
                if 'segment_id' in window.columns:
                    window = window.drop(columns=['segment_id'])
                # Apply transformation if provided
                if transform_func is not None:
                    window = transform_func(window, **transform_kwargs)
                all_segments.append(window)

    if all_segments:
        return pd.concat(all_segments, ignore_index=True)
    else:
        return pd.DataFrame()