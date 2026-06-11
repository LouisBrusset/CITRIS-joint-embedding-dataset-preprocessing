"""Inspect processed ADS-B NetCDF trajectory data for DiT experiments.

The default file is the processed trajectory dataset currently stored on the
CITRIS-ATC external volume. The script prints the schema, global timestamp
coverage, basic trajectory statistics, and a few readable samples.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import netCDF4 as nc
import numpy as np
import pandas as pd


DEFAULT_NC_PATH = Path("/Volumes/CITRIS-ATC-/NCprocessed/trajectories_adsblol_seq86_stage2.nc")
DEFAULT_FEATURE_NAMES = [
    "longitude",
    "latitude",
    "geo_altitude",
    "velocity",
    "true_track",
    "vertical_rate",
]


def _decode_value(value) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def _format_ts(seconds: float) -> str:
    if not np.isfinite(seconds) or seconds <= 0:
        return "NA"
    return pd.to_datetime(float(seconds), unit="s", utc=True).isoformat()


def _iter_chunks(n: int, chunk_size: int) -> Iterable[slice]:
    for start in range(0, n, chunk_size):
        yield slice(start, min(start + chunk_size, n))


def _feature_names(ds: nc.Dataset, n_features: int) -> list[str]:
    raw = getattr(ds.variables["trajectory"], "feature_names", None)
    if raw:
        names = [part.strip() for part in str(raw).split(",") if part.strip()]
    else:
        names = DEFAULT_FEATURE_NAMES[:n_features]
    if len(names) != n_features:
        names = [f"feature_{i}" for i in range(n_features)]
    return names


def summarize_netcdf(path: Path, sample_count: int, chunk_size: int) -> None:
    if not path.exists():
        raise FileNotFoundError(f"NetCDF file does not exist: {path}")

    with nc.Dataset(path, "r") as ds:
        print(f"File: {path}")

        print("\nDimensions")
        for name, dim in ds.dimensions.items():
            print(f"  {name}: {len(dim)}")

        print("\nVariables")
        for name, var in ds.variables.items():
            print(f"  {name}: shape={var.shape} dtype={var.dtype} dims={var.dimensions}")

        print("\nGlobal Attributes")
        for attr_name in ds.ncattrs():
            print(f"  {attr_name}: {getattr(ds, attr_name)}")

        trajectory = ds.variables["trajectory"]
        timestamps = ds.variables["timestamps"]
        icao24 = ds.variables["icao24"]
        callsign = ds.variables["callsign"]

        n_samples, seq_len, n_features = trajectory.shape
        names = _feature_names(ds, n_features)
        print("\nInterpreted Schema")
        print(f"  samples: {n_samples}")
        print(f"  sequence length: {seq_len}")
        print(f"  features: {names}")

        first_ts_min = np.inf
        first_ts_max = -np.inf
        last_ts_min = np.inf
        last_ts_max = -np.inf
        all_ts_min = np.inf
        all_ts_max = -np.inf
        observed_callsigns: set[str] = set()
        observed_icao24: set[str] = set()

        for chunk in _iter_chunks(n_samples, chunk_size):
            ts = np.asarray(timestamps[chunk, :], dtype=np.float64)
            positive_ts = ts[ts > 0]
            if positive_ts.size:
                all_ts_min = min(all_ts_min, float(np.nanmin(positive_ts)))
                all_ts_max = max(all_ts_max, float(np.nanmax(positive_ts)))
            first_col = ts[:, 0]
            last_col = ts[:, -1]
            first_ts_min = min(first_ts_min, float(np.nanmin(first_col)))
            first_ts_max = max(first_ts_max, float(np.nanmax(first_col)))
            last_ts_min = min(last_ts_min, float(np.nanmin(last_col)))
            last_ts_max = max(last_ts_max, float(np.nanmax(last_col)))

            for value in callsign[chunk]:
                cleaned = _decode_value(value).strip()
                if cleaned:
                    observed_callsigns.add(cleaned)
            for value in icao24[chunk]:
                cleaned = _decode_value(value).strip()
                if cleaned:
                    observed_icao24.add(cleaned)

        print("\nTimestamp Coverage")
        print(f"  first step min/max: {_format_ts(first_ts_min)} -> {_format_ts(first_ts_max)}")
        print(f"  last step min/max:  {_format_ts(last_ts_min)} -> {_format_ts(last_ts_max)}")
        print(f"  any step min/max:   {_format_ts(all_ts_min)} -> {_format_ts(all_ts_max)}")

        print("\nIdentity Coverage")
        print(f"  unique callsigns: {len(observed_callsigns)}")
        print(f"  unique icao24: {len(observed_icao24)}")
        print(f"  sample callsigns: {sorted(observed_callsigns)[:15]}")

        probe_n = min(sample_count, n_samples)
        probe = np.asarray(trajectory[:probe_n, :, :], dtype=np.float32)
        print("\nFeature Stats From First", probe_n, "Samples")
        for idx, name in enumerate(names):
            vals = probe[:, :, idx]
            print(
                f"  {name}: min={np.nanmin(vals):.3f} "
                f"mean={np.nanmean(vals):.3f} max={np.nanmax(vals):.3f}"
            )

        print("\nExample Samples")
        example_indices = sorted({0, min(1, n_samples - 1), min(1000, n_samples - 1), n_samples - 1})
        for sample_idx in example_indices:
            sample_ts = np.asarray(timestamps[sample_idx, :], dtype=np.float64)
            sample_traj = np.asarray(trajectory[sample_idx, :, :], dtype=np.float32)
            print(f"\n  sample_index={sample_idx}")
            print(f"    icao24={_decode_value(icao24[sample_idx])}")
            print(f"    callsign={_decode_value(callsign[sample_idx])}")
            print(f"    window={_format_ts(sample_ts[0])} -> {_format_ts(sample_ts[-1])}")
            print(f"    first point={dict(zip(names, np.round(sample_traj[0], 3)))}")
            print(f"    last point={dict(zip(names, np.round(sample_traj[-1], 3)))}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", type=Path, default=DEFAULT_NC_PATH)
    parser.add_argument("--sample-count", type=int, default=10_000)
    parser.add_argument("--chunk-size", type=int, default=100_000)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    summarize_netcdf(args.path, sample_count=args.sample_count, chunk_size=args.chunk_size)
