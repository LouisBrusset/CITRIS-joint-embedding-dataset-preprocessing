"""
Geometric transformation functions for ADS-B data:
- Convert velocity and track to Cartesian velocity components (vx, vy, vz).
- Normalize positions by translating to a reference point and rotating to align
  with the velocity vector at that point.
"""

import pandas as pd
import numpy as np
from typing import Tuple

# Earth radius in meters (spherical approximation)
R_EARTH = 6371000.0


def velocity_to_cartesian(
    velocity: float,
    true_track: float,
    vertical_rate: float
) -> Tuple[float, float, float]:
    """
    Convert speed, track angle and vertical rate to Cartesian velocity components
    in the local East-North-Up (ENU) frame.

    Parameters
    ----------
    velocity : float
        Horizontal speed (m/s).
    true_track : float
        True track angle (degrees clockwise from true north).
    vertical_rate : float
        Vertical rate (m/s, positive upward).

    Returns
    -------
    tuple (vx, vy, vz)
        vx : eastward component (m/s)
        vy : northward component (m/s)
        vz : upward component (m/s)
    """
    track_rad = np.radians(true_track)
    vx = velocity * np.sin(track_rad)
    vy = velocity * np.cos(track_rad)
    vz = vertical_rate
    return vx, vy, vz


def transform_trajectory_segment(
    segment: pd.DataFrame,
    ref_index: int = 3
) -> pd.DataFrame:
    """
    Transform a 15‑point trajectory segment:
      1. Convert (lon, lat, alt) to local Cartesian coordinates (x, y, z) in meters,
         using a spherical Earth approximation. The origin is arbitrary but fixed
         for the segment.
      2. Compute global ENU velocities (vx, vy, vz) from velocity, true_track, vertical_rate.
      3. Translate all points so that the point at `ref_index` becomes the origin.
      4. Rotate the (x, y) coordinates so that the velocity vector at the reference
         point aligns with the positive x‑axis.
      5. Apply the same rotation to the velocity components (vx, vy).

    The transformation parameters (reference longitude, latitude, altitude, and rotation angle)
    are stored as constant columns in the output DataFrame to allow inversion.

    Parameters
    ----------
    segment : pd.DataFrame
        A DataFrame containing exactly 15 rows and the following columns:
        'longitude', 'latitude', 'geo_altitude', 'velocity', 'true_track', 'vertical_rate'.
    ref_index : int, default=3
        Index (0‑based) of the point used as reference for translation and rotation.
        Typically 3 (the 4th point) to centre the segment around the 10th point.

    Returns
    -------
    pd.DataFrame
        A new DataFrame with the same number of rows (15) and the following columns:
        'x', 'y', 'z'        : transformed coordinates (meters)
        'vx', 'vy', 'vz'      : transformed velocity components (m/s)
        'ref_lon', 'ref_lat', 'ref_alt' : reference position (original)
        'ref_angle'            : rotation angle applied (radians)
        (plus any original columns that were not used, if desired, but not required)
    """
    if len(segment) != 15:
        raise ValueError("Segment must contain exactly 15 rows.")

    # Make a copy to avoid modifying the original
    seg = segment.copy()

    # --- Step 1: Convert positions to local Cartesian (ENU) ---
    # Reference point for the local frame: the point at ref_index
    lon_ref = seg.iloc[ref_index]['longitude']
    lat_ref = seg.iloc[ref_index]['latitude']
    alt_ref = seg.iloc[ref_index]['geo_altitude']

    # Convert degrees to radians for trig functions
    lon_rad = np.radians(seg['longitude'])
    lat_rad = np.radians(seg['latitude'])
    lon_ref_rad = np.radians(lon_ref)
    lat_ref_rad = np.radians(lat_ref)

    # Differences in radians
    dlon = lon_rad - lon_ref_rad
    dlat = lat_rad - lat_ref_rad

    # Approximate distances in meters
    x_global = R_EARTH * np.cos(lat_ref_rad) * dlon
    y_global = R_EARTH * dlat
    z_global = seg['geo_altitude'] - alt_ref

    # --- Step 2: Compute global velocity components ---
    vx_global, vy_global, vz_global = zip(*seg.apply(
        lambda row: velocity_to_cartesian(
            row['velocity'], row['true_track'], row['vertical_rate']
        ), axis=1
    ))
    vx_global = np.array(vx_global)
    vy_global = np.array(vy_global)
    vz_global = np.array(vz_global)

    # --- Step 3: Translation already done (x_global, y_global, z_global are relative to ref) ---

    # --- Step 4: Rotation to align velocity at ref_index with x-axis ---
    vx_ref = vx_global[ref_index]
    vy_ref = vy_global[ref_index]

    # Angle to rotate so that (vx_ref, vy_ref) points to +x
    # We want: after rotation, vx' = sqrt(vx_ref^2+vy_ref^2), vy' = 0
    # Rotation matrix: [cosθ  sinθ; -sinθ  cosθ] applied to (vx,vy) yields (vx',vy')
    # To align (vx_ref, vy_ref) with +x, we need to rotate by -atan2(vy_ref, vx_ref)
    # (because we want to bring the vector to the x-axis).
    angle = -np.arctan2(vy_ref, vx_ref)   # rotation angle in radians

    cos_a = np.cos(angle)
    sin_a = np.sin(angle)

    # Apply rotation to positions
    x_rot = x_global * cos_a + y_global * sin_a
    y_rot = -x_global * sin_a + y_global * cos_a
    z_rot = z_global   # no rotation in z

    # Apply rotation to velocities
    vx_rot = vx_global * cos_a + vy_global * sin_a
    vy_rot = -vx_global * sin_a + vy_global * cos_a
    vz_rot = vz_global

    # --- Step 5: Build output DataFrame ---
    result = pd.DataFrame({
        'x': x_rot,
        'y': y_rot,
        'z': z_rot,
        'vx': vx_rot,
        'vy': vy_rot,
        'vz': vz_rot,
        'ref_lon': lon_ref,
        'ref_lat': lat_ref,
        'ref_alt': alt_ref,
        'ref_angle': angle
    })

    # Optionally keep original identifiers if present
    for col in ['callsign', 'icao24', 'timestamp']:
        if col in seg.columns:
            result[col] = seg[col].values

    return result