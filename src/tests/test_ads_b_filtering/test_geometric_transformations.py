import numpy as np
import pandas as pd
import pytest

from joint_embedding_dataset.ads_b_filtering.geometric_transformations import (
    transform_trajectory_segment,
    velocity_to_cartesian,
)


def make_segment() -> pd.DataFrame:
    point_count = 15
    return pd.DataFrame(
        {
            "callsign": ["AFR123"] * point_count,
            "icao24": ["icao-a"] * point_count,
            "timestamp": list(range(point_count)),
            "longitude": [2.0 + index * 0.001 for index in range(point_count)],
            "latitude": [48.0] * point_count,
            "geo_altitude": [1000.0 + index * 10.0 for index in range(point_count)],
            "velocity": [120.0] * point_count,
            "true_track": [90.0] * point_count,
            "vertical_rate": [5.0] * point_count,
        }
    )


def test_velocity_to_cartesian_matches_expected_axes() -> None:
    vx_north, vy_north, vz_north = velocity_to_cartesian(250.0, 0.0, -3.0)
    vx_east, vy_east, vz_east = velocity_to_cartesian(180.0, 90.0, 2.5)

    assert vx_north == pytest.approx(0.0, abs=1e-9)
    assert vy_north == pytest.approx(250.0)
    assert vz_north == pytest.approx(-3.0)
    assert vx_east == pytest.approx(180.0)
    assert vy_east == pytest.approx(0.0, abs=1e-9)
    assert vz_east == pytest.approx(2.5)


def test_transform_trajectory_segment_requires_exactly_fifteen_rows() -> None:
    segment = make_segment().iloc[:14]

    with pytest.raises(ValueError, match="exactly 15"):
        transform_trajectory_segment(segment)


def test_transform_trajectory_segment_centers_and_rotates_reference_point() -> None:
    segment = make_segment()

    result = transform_trajectory_segment(segment, ref_index=7)

    assert len(result) == 15
    assert result.loc[7, "x"] == pytest.approx(0.0, abs=1e-9)
    assert result.loc[7, "y"] == pytest.approx(0.0, abs=1e-9)
    assert result.loc[7, "z"] == pytest.approx(0.0, abs=1e-9)
    assert result.loc[7, "vx"] == pytest.approx(120.0)
    assert result.loc[7, "vy"] == pytest.approx(0.0, abs=1e-9)
    assert result.loc[7, "vz"] == pytest.approx(5.0)
    assert result["y"].to_numpy() == pytest.approx(np.zeros(15), abs=1e-9)
    assert result["timestamp"].tolist() == list(range(15))
    assert result["callsign"].unique().tolist() == ["AFR123"]
    assert result["icao24"].unique().tolist() == ["icao-a"]
    assert result["ref_angle"].unique().tolist() == pytest.approx([0.0], abs=1e-9)


def test_transform_trajectory_segment_preserves_linear_altitude_offsets() -> None:
    segment = make_segment()

    result = transform_trajectory_segment(segment, ref_index=3)

    expected_z = np.array([-30.0, -20.0, -10.0, 0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0, 110.0])
    assert result["z"].to_numpy() == pytest.approx(expected_z)