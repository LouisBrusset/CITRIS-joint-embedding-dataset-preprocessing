from pathlib import Path

import pandas as pd
import pytest

from joint_embedding_dataset.ads_b_filtering import filter_ads_b


def make_adsb_rows(timestamps: list[int | str]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "callsign": ["AFR123"] * len(timestamps),
            "icao24": ["icao-a"] * len(timestamps),
            "timestamp": timestamps,
            "longitude": [2.0 + index * 0.001 for index, _ in enumerate(timestamps)],
            "latitude": [48.0] * len(timestamps),
            "geo_altitude": [1000.0 + index * 10.0 for index, _ in enumerate(timestamps)],
            "velocity": [150.0] * len(timestamps),
            "true_track": [90.0] * len(timestamps),
            "vertical_rate": [0.0] * len(timestamps),
        }
    )


def test_build_dataset_converts_timestamps_and_forwards_arguments(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    input_csv = tmp_path / "input.csv"
    output_csv = tmp_path / "output.csv"
    source_df = make_adsb_rows([f"2026-01-01 00:00:{second:02d}" for second in range(15)])
    source_df.to_csv(input_csv, index=False)
    expected_output = pd.DataFrame({"feature": [1, 2], "value": [3.5, 4.5]})
    captured: dict[str, object] = {}

    def fake_extract_all_trajectories(df: pd.DataFrame, **kwargs: object) -> pd.DataFrame:
        captured["timestamps_are_numeric"] = pd.api.types.is_numeric_dtype(df["timestamp"])
        captured.update(kwargs)
        return expected_output.copy()

    monkeypatch.setattr(filter_ads_b, "extract_all_trajectories", fake_extract_all_trajectories)

    filter_ads_b.build_dataset(
        input_csv=str(input_csv),
        output_csv=str(output_csv),
        id_type="icao24",
        offset=2,
        t=1234.0,
        max_gap_seconds=42.0,
        ref_index=9,
    )

    written_df = pd.read_csv(output_csv)

    pd.testing.assert_frame_equal(written_df, expected_output)
    assert captured == {
        "timestamps_are_numeric": True,
        "id_type": "icao24",
        "offset": 2,
        "t": 1234.0,
        "max_gap_seconds": 42.0,
        "transform_func": filter_ads_b.transform_trajectory_segment,
        "ref_index": 9,
    }


def test_build_dataset_runs_end_to_end_and_writes_transformed_segments(tmp_path: Path) -> None:
    input_csv = tmp_path / "input.csv"
    output_csv = tmp_path / "output.csv"
    make_adsb_rows(list(range(15))).to_csv(input_csv, index=False)

    filter_ads_b.build_dataset(
        input_csv=str(input_csv),
        output_csv=str(output_csv),
        ref_index=3,
    )

    result = pd.read_csv(output_csv)

    assert len(result) == 15
    assert {"x", "y", "z", "vx", "vy", "vz", "ref_lon", "ref_lat", "ref_alt", "ref_angle"}.issubset(result.columns)
    assert result.loc[3, "x"] == pytest.approx(0.0, abs=1e-9)
    assert result.loc[3, "y"] == pytest.approx(0.0, abs=1e-9)
    assert result.loc[3, "z"] == pytest.approx(0.0, abs=1e-9)