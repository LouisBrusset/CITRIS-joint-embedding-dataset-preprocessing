"""Shared filesystem locations for the local dataset pipeline."""

from __future__ import annotations

import os
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[2]

DATASET_ROOT = Path(
    os.environ.get("CITRIS_DATASET_ROOT", ROOT_DIR / "dataset_joint_voice_trajectory_v1")
).expanduser()

JOINT_DATASET_ROOT = Path(
    os.environ.get("CITRIS_JOINT_DATASET_ROOT", ROOT_DIR / "joint_dataset_voice_traj_v2")
).expanduser()

DEFAULT_TOWER_NAME = os.environ.get("TOWER_NAME", "ksfo_koak_norcal_dep")


def tower_audio_dir(tower_name: str) -> Path:
    return DATASET_ROOT / tower_name
