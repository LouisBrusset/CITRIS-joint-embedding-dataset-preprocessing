"""
ADS-B Data Processing and Coordinate Transformations
====================================================

This module provides functions to transform ADS-B trajectory data from
geodetic (longitude, latitude) to Cartesian coordinates relative to a
bounding box, and then to a cylindrical coordinate system centered at the
initial position of a specific aircraft and aligned with its initial
velocity direction.

The transformations are designed for aircraft trajectories in the San
Francisco Bay area. A sample trajectory is generated and both Cartesian
and cylindrical representations are visualized.

Author: Assistant
Date: 2025-03-23
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.patches import Polygon
import pandas as pd

# ----------------------------------------------------------------------
# Constants for approximate meter-per-degree conversion (San Francisco area)
# ----------------------------------------------------------------------
LAT_REF = 37.75  # approximate center latitude for scale calculation
METERS_PER_DEG_LAT = 111_000.0  # 1° latitude ≈ 111 km
METERS_PER_DEG_LON = 111_000.0 * np.cos(np.radians(LAT_REF))  # ~88.5 km


def latlon_to_xy(lon, lat, lon_min, lat_min):
    """
    Convert (lon, lat) to Cartesian (x, y) using a simple equirectangular
    projection relative to the lower-left corner of the bounding box.

    Parameters
    ----------
    lon : float
        Longitude in degrees.
    lat : float
        Latitude in degrees.
    lon_min : float
        Minimum longitude of the bounding box (degrees).
    lat_min : float
        Minimum latitude of the bounding box (degrees).

    Returns
    -------
    x : float
        Easting coordinate in meters.
    y : float
        Northing coordinate in meters.
    """
    x = (lon - lon_min) * METERS_PER_DEG_LON
    y = (lat - lat_min) * METERS_PER_DEG_LAT
    return x, y


def cartesian_transform_row(lon, lat, alt, speed_h, speed_v, heading,
                            lon_min, lat_min):
    """
    Transform one row of ADS-B data to Cartesian coordinates and velocity
    components.

    Parameters
    ----------
    lon, lat : float
        Longitude, latitude in degrees.
    alt : float
        Altitude in meters (or feet, but keep consistent).
    speed_h : float
        Horizontal speed in m/s.
    speed_v : float
        Vertical speed in m/s (positive = climb).
    heading : float
        True heading in degrees clockwise from north.
    lon_min, lat_min : float
        Lower-left corner of the bounding box (degrees).

    Returns
    -------
    list
        [x, y, alt, vx, vy, vz] where:
          x, y      : Cartesian coordinates in meters.
          alt       : altitude (unchanged, assumed meters).
          vx, vy    : horizontal velocity components in m/s
                      (vx east, vy north).
          vz        : vertical speed (same as speed_v).
    """
    # Convert heading to radians (clockwise from north)
    heading_rad = np.radians(heading)
    vx = speed_h * np.sin(heading_rad)   # east component
    vy = speed_h * np.cos(heading_rad)   # north component

    # Convert position
    x, y = latlon_to_xy(lon, lat, lon_min, lat_min)

    return [x, y, alt, vx, vy, speed_v]


def cartesian_transform_trajectory(df, lon_min, lon_max, lat_min, lat_max):
    """
    Transform an entire DataFrame of ADS-B records to Cartesian coordinates.

    Parameters
    ----------
    df : pandas.DataFrame
        Must contain columns: 'longitude', 'latitude', 'altitude',
        'vitesse_horizontale', 'vitesse_verticale', 'orientation'.
    lon_min, lon_max, lat_min, lat_max : float
        Bounding box limits (degrees). Only lon_min and lat_min are used
        for the projection; the others are kept for consistency.

    Returns
    -------
    pandas.DataFrame
        DataFrame with columns: 'x', 'y', 'alt', 'vx', 'vy', 'vz'.
    """
    rows = []
    for _, row in df.iterrows():
        transformed = cartesian_transform_row(
            row['longitude'], row['latitude'], row['altitude'],
            row['vitesse_horizontale'], row['vitesse_verticale'],
            row['orientation'], lon_min, lat_min
        )
        rows.append(transformed)
    return pd.DataFrame(rows, columns=['x', 'y', 'alt', 'vx', 'vy', 'vz'])


def cylindrical_transform(trajectory):
    """
    Transform a Cartesian trajectory to a cylindrical coordinate system
    centered at the initial aircraft position and aligned with its initial
    velocity direction.

    Parameters
    ----------
    trajectory : np.ndarray or list of lists
        Array of shape (N, 6) where each row is [x, y, alt, vx, vy, vz].

    Returns
    -------
    cylindrical : np.ndarray
        Array of shape (N, 6) with columns:
        [rho, phi, z, v_rho, v_phi, v_z].
        - rho   : radial distance from origin (meters)
        - phi   : azimuth angle (radians) measured from the initial velocity
                  direction (positive counter‑clockwise)
        - z     : altitude (meters)
        - v_rho : radial velocity (m/s)
        - v_phi : tangential velocity (m/s, positive CCW)
        - v_z   : vertical velocity (m/s)
    """
    trajectory = np.asarray(trajectory)
    N = trajectory.shape[0]

    # Initial position and velocity
    p0 = trajectory[0, :2]   # (x0, y0)
    v0 = trajectory[0, 3:5]  # (vx0, vy0)

    # Reference direction: unit vector along initial velocity
    ref_norm = np.linalg.norm(v0)
    if ref_norm == 0:
        raise ValueError("Initial velocity is zero, cannot define reference direction.")
    e_ref = v0 / ref_norm

    cylindrical = np.zeros((N, 6))

    for i in range(N):
        # Position relative to origin
        dx = trajectory[i, 0] - p0[0]
        dy = trajectory[i, 1] - p0[1]
        rho = np.hypot(dx, dy)
        if rho > 0:
            # Radial unit vector (from origin to point)
            e_rho = np.array([dx, dy]) / rho
            # Tangential unit vector (counter‑clockwise perpendicular)
            e_phi = np.array([-dy, dx]) / rho
        else:
            # At the origin, direction undefined; use previous valid or zero
            e_rho = np.array([1.0, 0.0]) if i == 0 else e_rho_prev
            e_phi = np.array([0.0, 1.0]) if i == 0 else e_phi_prev

        # Angle between position vector and reference direction
        # Use signed angle: phi = arctan2( cross(e_ref, e_rho), dot(e_ref, e_rho) )
        if rho > 0:
            cross_z = e_ref[0] * e_rho[1] - e_ref[1] * e_rho[0]  # z-component of cross
            dot = np.dot(e_ref, e_rho)
            phi = np.arctan2(cross_z, dot)
        else:
            phi = 0.0

        # Velocity components in cylindrical basis
        v_cart = trajectory[i, 3:5]  # (vx, vy)
        if rho > 0:
            v_rho = np.dot(v_cart, e_rho)
            v_phi = np.dot(v_cart, e_phi)
        else:
            v_rho = 0.0
            v_phi = 0.0

        cylindrical[i] = [rho, phi, trajectory[i, 2], v_rho, v_phi, trajectory[i, 5]]

        e_rho_prev = e_rho
        e_phi_prev = e_phi

    return cylindrical


def generate_sample_trajectory(n_points=20):
    """
    Generate a synthetic ADS-B trajectory for one aircraft in the San
    Francisco Bay area. The trajectory is curved (right turn) and climbing.

    Parameters
    ----------
    n_points : int
        Number of points in the trajectory.

    Returns
    -------
    df : pandas.DataFrame
        DataFrame with columns:
        'longitude', 'latitude', 'altitude',
        'vitesse_horizontale', 'vitesse_verticale', 'orientation'.
    bbox : tuple
        (lon_min, lon_max, lat_min, lat_max) for the San Francisco area.
    """
    # Define bounding box for San Francisco Bay area
    lon_min, lon_max = -122.5, -122.3
    lat_min, lat_max = 37.6, 37.8

    # Generate a smooth curve: start near SFO, heading north, then turn east
    # and climb.
    t = np.linspace(0, 10, n_points)  # arbitrary time

    # Base coordinates: circle arc of radius ~0.05 deg, center at (lon_c, lat_c)
    lon_c = -122.42
    lat_c = 37.65
    radius_deg = 0.05
    # Angle starts at 0 (point east of center) but we want the initial heading
    # not aligned with a Cartesian axis, so add a small offset.
    start_angle = -np.pi / 2 + np.radians(20.0)   # offset from axis alignment
    delta_angle = np.pi / 2    # turn 90° over trajectory
    angle = start_angle + delta_angle * t / t[-1]

    lon = lon_c + radius_deg * np.cos(angle)
    lat = lat_c + radius_deg * np.sin(angle)

    # Altitude: climb from 1000 m to 3000 m
    alt = np.linspace(1000, 3000, n_points)

    # Speeds: constant horizontal speed 150 m/s, vertical speed 200 m/s? Actually
    # climb rate: (3000-1000)/10 = 200 m/s (unrealistic but fine for demo)
    vitesse_h = 150.0 * np.ones(n_points)
    vitesse_v = 200.0 * np.ones(n_points)

    # Heading: follow the path. Compute from derivative of position.
    # Approximate heading as direction of velocity along the arc.
    heading = np.zeros(n_points)
    for i in range(n_points):
        if i < n_points - 1:
            dlon = lon[i+1] - lon[i]
            dlat = lat[i+1] - lat[i]
            # Heading clockwise from north: atan2(dlon, dlat) in degrees
            heading[i] = np.degrees(np.arctan2(dlon, dlat))
        else:
            heading[i] = heading[i-1]

    # Ensure heading in [0, 360)
    heading = heading % 360

    # Create DataFrame
    df = pd.DataFrame({
        'longitude': lon,
        'latitude': lat,
        'altitude': alt,
        'vitesse_horizontale': vitesse_h,
        'vitesse_verticale': vitesse_v,
        'orientation': heading
    })

    bbox = (lon_min, lon_max, lat_min, lat_max)
    return df, bbox


# ----------------------------------------------------------------------
# Visualization functions
# ----------------------------------------------------------------------

def plot_cartesian(traj_cart, title="Cartesian trajectory"):
    """
    Plot the Cartesian trajectory in 3D and in 2D plan view.

    Parameters
    ----------
    traj_cart : np.ndarray or pandas.DataFrame
        Array of shape (N, 6) with columns [x, y, alt, vx, vy, vz].
    title : str
        Title for the figure.
    """
    traj = np.asarray(traj_cart)
    x, y, alt = traj[:, 0], traj[:, 1], traj[:, 2]
    vx, vy, vz = traj[:, 3], traj[:, 4], traj[:, 5]

    fig = plt.figure(figsize=(14, 5))

    # 3D plot
    ax1 = fig.add_subplot(121, projection='3d')
    ax1.plot(x, y, alt, 'b-', linewidth=2, label='Trajectory')
    ax1.scatter(x[0], y[0], alt[0], c='g', s=80, label='Start')
    ax1.scatter(x[-1], y[-1], alt[-1], c='r', s=80, label='End')
    # Add velocity arrows every 4th point
    skip = 4
    ax1.quiver(x[::skip], y[::skip], alt[::skip],
               vx[::skip], vy[::skip], vz[::skip],
               length=2, normalize=False, color='k', alpha=0.5)
    ax1.set_xlabel('X (m)')
    ax1.set_ylabel('Y (m)')
    ax1.set_zlabel('Altitude (m)')
    ax1.set_title(title + ' (3D)')
    ax1.legend()
    # Normalize 3D axes scale
    x_range = np.ptp(x)
    y_range = np.ptp(y)
    z_range = np.ptp(alt)
    max_range = max(x_range, y_range, z_range)
    x_mid = (x.max() + x.min()) / 2
    y_mid = (y.max() + y.min()) / 2
    z_mid = (alt.max() + alt.min()) / 2
    ax1.set_xlim(x_mid - max_range / 2, x_mid + max_range / 2)
    ax1.set_ylim(y_mid - max_range / 2, y_mid + max_range / 2)
    ax1.set_zlim(z_mid - max_range / 2, z_mid + max_range / 2)
    ax1.set_box_aspect((1, 1, 1))

    # 2D plan view (x-y)
    ax2 = fig.add_subplot(122)
    ax2.plot(x, y, 'b-', linewidth=2)
    ax2.scatter(x[0], y[0], c='g', s=80, label='Start')
    ax2.scatter(x[-1], y[-1], c='r', s=80, label='End')
    ax2.quiver(x[::skip], y[::skip], vx[::skip], vy[::skip],
               scale=1, scale_units='xy', angles='xy', color='k', alpha=0.5)
    ax2.set_xlabel('X (m)')
    ax2.set_ylabel('Y (m)')
    ax2.set_title(title + ' (plan view)')
    ax2.axis('equal')
    ax2.legend()
    ax2.grid(True)

    plt.tight_layout()
    plt.show()


def plot_cylindrical(traj_cyl, title="Cylindrical coordinates"):
    """
    Plot the cylindrical trajectory: polar plot of (phi, rho) and 3D plot.

    Parameters
    ----------
    traj_cyl : np.ndarray or pandas.DataFrame
        Array of shape (N, 6) with columns [rho, phi, z, v_rho, v_phi, v_z].
    title : str
        Title for the figure.
    """
    traj = np.asarray(traj_cyl)
    rho, phi, z = traj[:, 0], traj[:, 1], traj[:, 2]
    v_rho, v_phi, v_z = traj[:, 3], traj[:, 4], traj[:, 5]

    fig = plt.figure(figsize=(14, 5))

    # 3D plot of (rho, phi, z) in Cartesian coordinates
    ax1 = fig.add_subplot(121, projection='3d')
    # Convert to Cartesian for 3D visualization
    x_cyl = rho * np.cos(phi)
    y_cyl = rho * np.sin(phi)
    ax1.plot(x_cyl, y_cyl, z, 'b-', linewidth=2)
    ax1.scatter(x_cyl[0], y_cyl[0], z[0], c='g', s=80, label='Start')
    ax1.scatter(x_cyl[-1], y_cyl[-1], z[-1], c='r', s=80, label='End')
    ax1.quiver(x_cyl[::2], y_cyl[::2], z[::2],
               v_rho[::2] * np.cos(phi[::2]) - v_phi[::2] * np.sin(phi[::2]),
               v_rho[::2] * np.sin(phi[::2]) + v_phi[::2] * np.cos(phi[::2]),
               v_z[::2], length=2, normalize=False, color='k', alpha=0.5)
    ax1.set_xlabel('X (m)')
    ax1.set_ylabel('Y (m)')
    ax1.set_zlabel('Altitude (m)')
    ax1.set_title(title + ' (3D, Cartesian projection)')
    ax1.legend()
    # Normalize 3D axes scale
    x_range = np.ptp(x_cyl)
    y_range = np.ptp(y_cyl)
    z_range = np.ptp(z)
    ax1.set_box_aspect((x_range, y_range, z_range))

    # Polar plot (phi, rho)
    ax2 = fig.add_subplot(122, projection='polar')
    ax2.set_theta_offset(np.pi / 2)  # rotate plot 90° to the left
    ax2.plot(phi, rho, 'b-', linewidth=2)
    ax2.scatter(phi[0], rho[0], c='g', s=80, label='Start')
    ax2.scatter(phi[-1], rho[-1], c='r', s=80, label='End')
    # Add velocity components: radial arrows on polar plot?
    # Better to skip for simplicity.
    ax2.set_title(title + ' (polar: φ vs ρ)')
    ax2.legend(loc='upper right')

    plt.tight_layout()
    plt.show()


def plot_figures(traj_cart, traj_cyl,
                 title_cart="Cartesian", title_cyl="Cylindrical"):
    """
    Create two figures:
      Figure 1: 3D Cartesian + 3D Cylindrical (Cartesian projection)
      Figure 2: 2D Cartesian + 2D Cylindrical (polar)

    Parameters
    ----------
    traj_cart : np.ndarray or pandas.DataFrame
        Array of shape (N, 6) with columns [x, y, alt, vx, vy, vz].
    traj_cyl : np.ndarray or pandas.DataFrame
        Array of shape (N, 6) with columns [rho, phi, z, v_rho, v_phi, v_z].
    title_cart : str
        Title prefix for Cartesian plots.
    title_cyl : str
        Title prefix for Cylindrical plots.
    """
    traj_cart = np.asarray(traj_cart)
    traj_cyl = np.asarray(traj_cyl)

    x, y, alt = traj_cart[:, 0], traj_cart[:, 1], traj_cart[:, 2]
    vx, vy, vz = traj_cart[:, 3], traj_cart[:, 4], traj_cart[:, 5]

    rho, phi, z = traj_cyl[:, 0], traj_cyl[:, 1], traj_cyl[:, 2]
    v_rho, v_phi, v_z = traj_cyl[:, 3], traj_cyl[:, 4], traj_cyl[:, 5]

    # Figure 1: 3D Cartesian + 3D Cylindrical
    fig1 = plt.figure(figsize=(14, 5))

    ax1 = fig1.add_subplot(121, projection='3d')
    ax1.plot(x, y, alt, 'b-', linewidth=2, label='Trajectory')
    ax1.scatter(x[0], y[0], alt[0], c='g', s=80, label='Start')
    ax1.scatter(x[-1], y[-1], alt[-1], c='r', s=80, label='End')
    skip = 2
    ax1.quiver(x[::skip], y[::skip], alt[::skip],
               vx[::skip]/5, vy[::skip]/5, vz[::skip]/5,
               length=10, normalize=False, color='k', alpha=0.5)
    ax1.set_xlabel('X (m)')
    ax1.set_ylabel('Y (m)')
    ax1.set_zlabel('Altitude (m)')
    ax1.set_title(title_cart + ' (3D)')
    ax1.legend()
    x_range = np.ptp(x)
    y_range = np.ptp(y)
    z_range = np.ptp(alt)
    ax1.set_box_aspect((x_range, y_range, z_range))

    ax2 = fig1.add_subplot(122, projection='3d')
    x_cyl = rho * np.cos(phi)
    y_cyl = rho * np.sin(phi)
    ax2.plot(x_cyl, y_cyl, z, 'b-', linewidth=2)
    ax2.scatter(x_cyl[0], y_cyl[0], z[0], c='g', s=80, label='Start')
    ax2.scatter(x_cyl[-1], y_cyl[-1], z[-1], c='r', s=80, label='End')
    ax2.quiver(x_cyl[::2], y_cyl[::2], z[::2],
               v_rho[::2] * np.cos(phi[::2]) - v_phi[::2] * np.sin(phi[::2]),
               v_rho[::2] * np.sin(phi[::2]) + v_phi[::2] * np.cos(phi[::2]),
               v_z[::2], length=2, normalize=False, color='k', alpha=0.5)
    ax2.set_xlabel('X (m)')
    ax2.set_ylabel('Y (m)')
    ax2.set_zlabel('Altitude (m)')
    ax2.set_title(title_cyl + ' (3D, Cartesian projection)')
    ax2.legend()
    x_range = np.ptp(x_cyl)
    y_range = np.ptp(y_cyl)
    z_range = np.ptp(z)
    ax2.set_box_aspect((x_range, y_range, z_range))

    fig1.tight_layout()

    # Figure 2: 2D Cartesian + 2D Cylindrical
    fig2 = plt.figure(figsize=(14, 5))

    ax3 = fig2.add_subplot(121)
    ax3.plot(x, y, 'b-', linewidth=2)
    ax3.scatter(x[0], y[0], c='g', s=80, label='Start')
    ax3.scatter(x[-1], y[-1], c='r', s=80, label='End')
    ax3.quiver(x[::skip], y[::skip], vx[::skip], vy[::skip],
               scale=1, scale_units='xy', angles='xy', color='k', alpha=0.5)
    ax3.set_xlabel('X (m)')
    ax3.set_ylabel('Y (m)')
    ax3.set_title(title_cart + ' (2D plan view)')
    ax3.axis('equal')
    ax3.legend()
    ax3.grid(True)

    ax4 = fig2.add_subplot(122, projection='polar')
    ax4.set_theta_offset(np.pi / 2)  # rotate plot 90° to the left
    ax4.plot(phi, rho, 'b-', linewidth=2)
    ax4.scatter(phi[0], rho[0], c='g', s=80, label='Start')
    ax4.scatter(phi[-1], rho[-1], c='r', s=80, label='End')
    ax4.set_title(title_cyl + ' (polar: φ vs ρ)')
    ax4.legend(loc='upper right')

    fig2.tight_layout()
    plt.show()


# ----------------------------------------------------------------------
# Main demonstration
# ----------------------------------------------------------------------
def main():
    """
    Generate a sample trajectory, apply Cartesian and cylindrical
    transformations, and visualize the results.
    """
    # 1. Generate sample data
    print("Generating sample trajectory...")
    df, bbox = generate_sample_trajectory(20)
    lon_min, lon_max, lat_min, lat_max = bbox
    print(f"Bounding box: lon [{lon_min}, {lon_max}], lat [{lat_min}, {lat_max}]")

    # 2. Transform to Cartesian
    print("Transforming to Cartesian coordinates...")
    cart_df = cartesian_transform_trajectory(df, lon_min, lon_max, lat_min, lat_max)
    print("Cartesian trajectory (first 5 rows):")
    print(cart_df.head())

    # 3. Transform to cylindrical coordinates
    print("Transforming to cylindrical coordinates...")
    cylindrical = cylindrical_transform(cart_df.values)
    cyl_df = pd.DataFrame(cylindrical,
                          columns=['rho', 'phi', 'z', 'v_rho', 'v_phi', 'v_z'])
    print("Cylindrical trajectory (first 5 rows):")
    print(cyl_df.head())

    # 4. Visualize
    print("Plotting figures...")
    plot_figures(cart_df.values, cylindrical,
                 title_cart="Sample trajectory - Cartesian",
                 title_cyl="Sample trajectory - Cylindrical")

    print("Done.")


if __name__ == "__main__":
    main()