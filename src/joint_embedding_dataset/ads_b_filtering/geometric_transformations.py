# Standard library imports
from pathlib import Path

# Third-party imports
import numpy as np
import pandas as pd

# Local imports
from joint_embedding_dataset.ads_b_filtering.ads_b_config import config


def speed_in_cartesian_coordinates(
        trajectory: pd.DataFrame, 
        temporary_saving: bool = True, 
        temp_file_path: Path = config.TEMP_DIR / f"test_geometric_change_speed.csv"
    ) -> pd.DataFrame:
    """
    Compute the speed in Cartesian coordinates (ex, ey, ez) from the trajectory data.

    Args:
        trajectory : pd.DataFrame
            A DataFrame containing the trajectory data with columns: 
            ["timestamp", "icao24", "callsign", "time_position", "longitude", "latitude", "geo_altitude", "velocity", "true_track", "vertical_rate", ("x", "y", "z")].
        temporary_saving : bool
            If True, saves the resulting DataFrame with Cartesian speed to a temporary CSV file for debugging purposes.
        temp_file_path : Path
            The path where the temporary CSV file will be saved if temporary_saving is True.
    
    Returns:
        pd.DataFrame
            A DataFrame containing the trajectory data with columns:
            ["timestamp", "icao24", "callsign", "time_position", "longitude", "latitude", "geo_altitude", "velocity", "true_track", "vertical_rate", ("x", "y", "z"), "vx", "vy", "vz"]
            where vx, vy, vz are the speed components in Cartesian coordinates.
    """
    # Decompose ground speed using true_track in local horizontal axes (true_track is measured clockwise from North).
    track_rad = np.radians(trajectory["true_track"].values)
    vx = trajectory["velocity"].values * np.cos(track_rad)
    vy = trajectory["velocity"].values * np.sin(track_rad)
    vz = trajectory["vertical_rate"].values

    cartesian_trajectory = trajectory.copy()
    cartesian_trajectory["vx"] = vx
    cartesian_trajectory["vy"] = vy
    cartesian_trajectory["vz"] = vz

    if temporary_saving:
        cartesian_trajectory.to_csv(temp_file_path, index=False)
        print(f"Saved temporary cartesian trajectory to {temp_file_path}")

    return cartesian_trajectory


def lat_long_in_cartesian_coordinates(
        trajectory: pd.DataFrame, 
        temporary_saving: bool = True, 
        temp_file_path: Path = config.TEMP_DIR / f"test_geometric_change_lat_long.csv"
    ) -> pd.DataFrame:
    """
    Convert geodetic coordinates to local Cartesian coordinates.

    Args:
        trajectory : pd.DataFrame
            A DataFrame containing the trajectory data with columns: 
            ["timestamp", "icao24", "callsign", "time_position", "longitude", "latitude", "geo_altitude", "velocity", "true_track", "vertical_rate", ("vx", "vy", "vz")]
        temporary_saving : bool
            If True, saves the resulting DataFrame with Cartesian coordinates to a temporary CSV file for debugging purposes.
        temp_file_path : Path
            The path where the temporary CSV file will be saved if temporary_saving is True.
    Returns:
        pd.DataFrame
            A DataFrame containing the trajectory data with columns:
            ["timestamp", "icao24", "callsign", "time_position", "longitude", "latitude", "geo_altitude", "velocity", "true_track", "vertical_rate", "x", "y", "z", ("vx", "vy", "vz")]
            where x, y, z are local Cartesian coordinates in meters.
    """
    lat = trajectory["latitude"].values
    lon = trajectory["longitude"].values
    alt = trajectory["geo_altitude"].values
    R = 6371000.0
    lat_rad = np.radians(lat)
    lon_rad = np.radians(lon)
    lat_ref = np.radians(37.0)      # Reference latitude for local Cartesian conversion (can be the minimum latitude in the dataset)
    lon_ref = np.radians(-123.0)    # Reference longitude for local Cartesian conversion (can be the minimum longitude in the dataset)
    x = (R + alt) * (lon_rad - lon_ref) * np.cos(lat_rad)
    y = (R + alt) * (lat_rad - lat_ref)
    z = alt

    cartesian_trajectory = trajectory.copy()
    cartesian_trajectory["x"] = x
    cartesian_trajectory["y"] = y
    cartesian_trajectory["z"] = z

    if temporary_saving:
        cartesian_trajectory.to_csv(temp_file_path, index=False)
        print(f"Saved temporary cartesian trajectory to {temp_file_path}")

    return cartesian_trajectory

