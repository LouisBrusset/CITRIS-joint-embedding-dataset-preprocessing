"""Audit old per-tower voice embedding files and their dataset overlap.

The script inspects HDF5 embedding files under old_joint_data, summarizes the
metadata needed to correlate them with trajectory data, and compares their
timestamp/callsign coverage with the current source dataset.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd

from joint_embedding_dataset.paths import DATASET_ROOT


DEFAULT_EMBEDDING_DIR = Path("/Volumes/CITRIS-ATC-/old_joint_data/joint_dataset_voice_embedding")
DEFAULT_OLD_JOINT_DIR = Path("/Volumes/CITRIS-ATC-/old_joint_data/joint_dataset_voice_traj_v2")
EMBEDDING_RE = re.compile(r"(?P<tower>.+)_embeddings_(?P<model>.+)_meanpooled\.h5$")


def _decode_h5_json(value: Any) -> dict:
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="replace")
    return json.loads(value)


def _parse_iso(value: str) -> pd.Timestamp:
    return pd.to_datetime(value, utc=True)


def _parse_mp3_timestamp(path: Path) -> pd.Timestamp | None:
    parts = path.stem.rsplit("_", 2)
    if len(parts) < 3:
        return None
    try:
        dt = datetime.strptime(parts[-2] + parts[-1], "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
    except ValueError:
        return None
    return pd.Timestamp(dt)


def _min_max(values: list[pd.Timestamp]) -> tuple[str | None, str | None]:
    if not values:
        return None, None
    return min(values).isoformat(), max(values).isoformat()


def _summarize_audio_folder(tower: str) -> dict:
    tower_dir = DATASET_ROOT / tower
    timestamps = [
        ts for ts in (_parse_mp3_timestamp(p) for p in sorted(tower_dir.glob("*.mp3")))
        if ts is not None
    ]
    start, end = _min_max(timestamps)
    return {
        "path": str(tower_dir),
        "exists": tower_dir.exists(),
        "mp3_count": len(timestamps),
        "start": start,
        "end": end,
    }


def _summarize_current_match_json(tower: str) -> dict:
    path = DATASET_ROOT / "transcript_callsign_detections" / tower / f"callsign_matches_{tower}_postprocessed.json"
    if not path.exists():
        return {"path": str(path), "exists": False}

    phrase_starts: list[pd.Timestamp] = []
    callsigns: set[str] = set()
    match_count = 0
    with open(path, encoding="utf-8") as fh:
        records = json.load(fh)

    for flight in records:
        if flight.get("callsign_adsb"):
            callsigns.add(str(flight["callsign_adsb"]).strip())
        for matches in flight.get("regex_matches", {}).values():
            for match in matches:
                match_count += 1
                if match.get("phrase_start"):
                    phrase_starts.append(_parse_iso(match["phrase_start"]))

    start, end = _min_max(phrase_starts)
    return {
        "path": str(path),
        "exists": True,
        "flight_records": len(records),
        "match_count": match_count,
        "unique_callsigns": len(callsigns),
        "start": start,
        "end": end,
    }


def _old_joint_written_count(tower: str) -> int:
    count = 0
    for shard_path in sorted((DEFAULT_OLD_JOINT_DIR / tower).glob("shard_*.h5")):
        with h5py.File(shard_path, "r") as f:
            if "sample_indices" in f:
                count += int(np.sum(np.asarray(f["sample_indices"][:]) >= 0))
    return count


def _embedding_file_parts(path: Path) -> tuple[str, str]:
    match = EMBEDDING_RE.match(path.name)
    if not match:
        return path.stem, "unknown"
    return match.group("tower"), match.group("model")


def summarize_embedding_file(
    path: Path,
    include_examples: int,
    include_match_json: bool,
    include_old_joint_count: bool,
) -> dict:
    tower, model = _embedding_file_parts(path)
    with h5py.File(path, "r") as f:
        embeddings = f["embeddings"]
        embedding_shape = tuple(int(v) for v in embeddings.shape)
        embedding_dtype = str(embeddings.dtype)
        metadata = f["metadata_json"]
        sample_indices = np.asarray(f["sample_indices"][:]) if "sample_indices" in f else None

        phrase_starts: list[pd.Timestamp] = []
        phrase_ends: list[pd.Timestamp] = []
        callsigns: set[str] = set()
        icao24s: set[str] = set()
        source_frequencies: set[str] = set()
        sample_index_values: list[int] = []
        examples: list[dict] = []

        metadata_values = metadata[:]

        for idx, raw_metadata in enumerate(metadata_values):
            item = _decode_h5_json(raw_metadata)
            if item.get("phrase_start"):
                phrase_starts.append(_parse_iso(item["phrase_start"]))
            if item.get("phrase_end"):
                phrase_ends.append(_parse_iso(item["phrase_end"]))
            if item.get("callsign"):
                callsigns.add(str(item["callsign"]).strip())
            if item.get("icao24"):
                icao24s.add(str(item["icao24"]).strip())
            if item.get("source_frequency"):
                source_frequencies.add(str(item["source_frequency"]).strip())
            if item.get("sample_index") is not None:
                sample_index_values.append(int(item["sample_index"]))
            if len(examples) < include_examples:
                examples.append(
                    {
                        "row": idx,
                        "sample_index": item.get("sample_index"),
                        "callsign": item.get("callsign"),
                        "icao24": item.get("icao24"),
                        "phrase_start": item.get("phrase_start"),
                        "phrase_end": item.get("phrase_end"),
                        "text": item.get("transcription_text"),
                    }
                )

        start, end = _min_max(phrase_starts)
        end_start, end_end = _min_max(phrase_ends)
        attrs = {key: str(value) for key, value in f.attrs.items()}

    audio_summary = _summarize_audio_folder(tower)
    match_summary = (
        _summarize_current_match_json(tower)
        if include_match_json
        else {"path": str(DATASET_ROOT / "transcript_callsign_detections" / tower), "exists": None}
    )

    return {
        "path": str(path),
        "tower": tower,
        "model": model,
        "attrs": attrs,
        "embedding_shape": embedding_shape,
        "embedding_dtype": embedding_dtype,
        "metadata_rows": len(metadata),
        "sample_indices_min": int(np.min(sample_indices)) if sample_indices is not None and sample_indices.size else None,
        "sample_indices_max": int(np.max(sample_indices)) if sample_indices is not None and sample_indices.size else None,
        "sample_indices_unique": int(len(set(sample_indices.tolist()))) if sample_indices is not None else None,
        "metadata_sample_index_min": min(sample_index_values) if sample_index_values else None,
        "metadata_sample_index_max": max(sample_index_values) if sample_index_values else None,
        "phrase_start_min": start,
        "phrase_start_max": end,
        "phrase_end_min": end_start,
        "phrase_end_max": end_end,
        "unique_callsigns": len(callsigns),
        "unique_icao24": len(icao24s),
        "source_frequencies": sorted(source_frequencies),
        "sample_callsigns": sorted(callsigns)[:15],
        "current_audio": audio_summary,
        "current_match_json": match_summary,
        "old_joint_written_samples": (
            _old_joint_written_count(tower) if include_old_joint_count else None
        ),
        "examples": examples,
    }


def print_summary(summary: dict) -> None:
    print(f"\n{summary['tower']} | {summary['model']}")
    print(f"  file: {summary['path']}")
    print(f"  embeddings: shape={summary['embedding_shape']} dtype={summary['embedding_dtype']}")
    print(f"  metadata rows: {summary['metadata_rows']}")
    print(f"  phrase_start: {summary['phrase_start_min']} -> {summary['phrase_start_max']}")
    print(f"  unique callsigns/icao24: {summary['unique_callsigns']} / {summary['unique_icao24']}")
    print(f"  source frequencies: {summary['source_frequencies']}")
    print(
        "  sample indices: "
        f"h5={summary['sample_indices_min']}..{summary['sample_indices_max']} "
        f"metadata={summary['metadata_sample_index_min']}..{summary['metadata_sample_index_max']}"
    )

    audio = summary["current_audio"]
    print(
        "  current audio folder: "
        f"exists={audio['exists']} mp3s={audio['mp3_count']} "
        f"{audio['start']} -> {audio['end']}"
    )

    match = summary["current_match_json"]
    if match["exists"] is True:
        print(
            "  current match JSON: "
            f"records={match['flight_records']} matches={match['match_count']} "
            f"{match['start']} -> {match['end']}"
        )
    elif match["exists"] is None:
        print("  current match JSON: not scanned (pass --include-match-json)")
    else:
        print(f"  current match JSON: missing ({match['path']})")

    if summary["old_joint_written_samples"] is None:
        print("  old joint written samples: not scanned (pass --include-old-joint-count)")
    else:
        print(f"  old joint written samples: {summary['old_joint_written_samples']}")
    if summary["examples"]:
        example = summary["examples"][0]
        text = str(example.get("text") or "")
        if len(text) > 100:
            text = text[:97] + "..."
        print(
            "  example: "
            f"row={example['row']} sample={example['sample_index']} "
            f"{example['callsign']} {example['phrase_start']} text={text!r}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embedding-dir", type=Path, default=DEFAULT_EMBEDDING_DIR)
    parser.add_argument("--model", choices=["wav2vec2", "whisper", "all"], default="wav2vec2")
    parser.add_argument("--json-output", type=Path, default=None)
    parser.add_argument("--examples", type=int, default=1)
    parser.add_argument("--tower", default=None, help="Only inspect one tower/feed.")
    parser.add_argument(
        "--include-match-json",
        action="store_true",
        help="Also scan current postprocessed match JSONs. This can be slow.",
    )
    parser.add_argument(
        "--include-old-joint-count",
        action="store_true",
        help="Also scan old joint HDF5 shard sample_indices counts.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.embedding_dir.exists():
        raise FileNotFoundError(f"Embedding directory does not exist: {args.embedding_dir}")

    paths = sorted(args.embedding_dir.glob("*_meanpooled.h5"))
    if args.model != "all":
        paths = [p for p in paths if f"_embeddings_{args.model}_meanpooled.h5" in p.name]
    if args.tower:
        paths = [p for p in paths if p.name.startswith(f"{args.tower}_embeddings_")]

    summaries = []
    for path in paths:
        summary = summarize_embedding_file(
            path,
            include_examples=args.examples,
            include_match_json=args.include_match_json,
            include_old_joint_count=args.include_old_joint_count,
        )
        summaries.append(summary)
        print_summary(summary)

    by_tower: dict[str, dict[str, Any]] = defaultdict(dict)
    for summary in summaries:
        by_tower[summary["tower"]][summary["model"]] = summary["embedding_shape"]

    print("\nTower/model coverage")
    for tower in sorted(by_tower):
        print(f"  {tower}: {by_tower[tower]}")

    if args.json_output:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        with open(args.json_output, "w", encoding="utf-8") as fh:
            json.dump(summaries, fh, indent=2)
        print(f"\nWrote JSON summary: {args.json_output}")


if __name__ == "__main__":
    main()
