import pandas as pd
import pytest

from joint_embedding_dataset.ads_b_filtering.ads_b_points_selection import (
    count_max_segments_for_aircraft,
    extract_all_trajectories,
)


def make_adsb_rows(callsign: str, icao24: str, timestamps: list[int]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "callsign": [callsign] * len(timestamps),
            "icao24": [icao24] * len(timestamps),
            "timestamp": timestamps,
            "longitude": [2.0 + index * 0.001 for index, _ in enumerate(timestamps)],
            "latitude": [48.0] * len(timestamps),
            "geo_altitude": [1000.0 + index * 10.0 for index, _ in enumerate(timestamps)],
            "velocity": [200.0] * len(timestamps),
            "true_track": [90.0] * len(timestamps),
            "vertical_rate": [0.0] * len(timestamps),
        }
    )


def test_count_max_segments_for_aircraft_rejects_invalid_identifier() -> None:
    df = make_adsb_rows("AFR123", "icao-a", list(range(20)))

    with pytest.raises(ValueError, match="id_type"):
        count_max_segments_for_aircraft(df, aircraft_id="AFR123", id_type="tail")


def test_count_max_segments_for_aircraft_handles_gaps_and_offset() -> None:
    df = pd.concat(
        [
            make_adsb_rows("AFR123", "icao-a", list(range(20))),
            make_adsb_rows("AFR123", "icao-a", list(range(400, 415))),
            make_adsb_rows("BAW999", "icao-b", list(range(10))),
        ],
        ignore_index=True,
    )

    segment_count = count_max_segments_for_aircraft(
        df,
        aircraft_id="AFR123",
        id_type="callsign",
        offset=2,
        max_gap_seconds=300.0,
    )

    assert segment_count == 4


def test_count_max_segments_for_aircraft_applies_time_filter() -> None:
    df = make_adsb_rows("AFR123", "icao-a", list(range(18)))

    segment_count = count_max_segments_for_aircraft(
        df,
        aircraft_id="AFR123",
        t=14,
    )

    assert segment_count == 1


def test_extract_all_trajectories_rejects_invalid_identifier() -> None:
    df = make_adsb_rows("AFR123", "icao-a", list(range(20)))

    with pytest.raises(ValueError, match="id_type"):
        extract_all_trajectories(df, id_type="tail")


def test_extract_all_trajectories_returns_overlapping_raw_windows() -> None:
    df = pd.concat(
        [
            make_adsb_rows("AFR123", "icao-a", list(range(16))),
            make_adsb_rows("BAW999", "icao-b", list(range(14))),
        ],
        ignore_index=True,
    )

    result = extract_all_trajectories(df, id_type="callsign", offset=1)

    assert len(result) == 30
    assert "segment_id" not in result.columns
    assert result.iloc[:15]["timestamp"].tolist() == list(range(15))
    assert result.iloc[15:]["timestamp"].tolist() == list(range(1, 16))


def test_extract_all_trajectories_applies_transform_per_segment() -> None:
    df = pd.concat(
        [
            make_adsb_rows("AFR123", "icao-a", list(range(15))),
            make_adsb_rows("AFR123", "icao-a", list(range(400, 415))),
        ],
        ignore_index=True,
    )
    seen_segments: list[tuple[int, str]] = []

    def transform(segment: pd.DataFrame, label: str) -> pd.DataFrame:
        seen_segments.append((int(segment["timestamp"].min()), label))
        return pd.DataFrame(
            {
                "segment_start": [int(segment["timestamp"].min())],
                "row_count": [len(segment)],
                "label": [label],
            }
        )

    result = extract_all_trajectories(
        df,
        transform_func=transform,
        label="transformed",
    )

    assert seen_segments == [(0, "transformed"), (400, "transformed")]
    assert result.to_dict("records") == [
        {"segment_start": 0, "row_count": 15, "label": "transformed"},
        {"segment_start": 400, "row_count": 15, "label": "transformed"},
    ]


def test_extract_all_trajectories_applies_global_time_filter() -> None:
    df = make_adsb_rows("AFR123", "icao-a", list(range(17)))

    result = extract_all_trajectories(df, t=14)

    assert len(result) == 15
    assert result["timestamp"].tolist() == list(range(15))