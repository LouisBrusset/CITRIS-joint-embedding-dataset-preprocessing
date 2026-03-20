import json

import pytest

from joint_embedding_dataset.audio_transcription import transcript0_utils
from joint_embedding_dataset.audio_transcription.transcript0_config import config


def test_save_intermediate_creates_file():
    """save_intermediate writes a JSON file in TEMP_DIR and returns its path."""
    data = {"key": "value", "numbers": [1, 2, 3]}
    filename = "test_save_intermediate.json"
    output_path = transcript0_utils.save_intermediate(data, filename)
    assert output_path == config.TEMP_DIR / filename
    assert output_path.exists()

    with open(output_path) as f:
        loaded = json.load(f)
    assert loaded == data
    output_path.unlink()  # clean up


def test_cleanup_temp_removes_files():
    """cleanup_temp deletes files inside TEMP_DIR when keep_intermediate=False."""
    dummy_file = config.TEMP_DIR / "dummy.txt"
    dummy_file.write_text("temporary content")
    assert dummy_file.exists()

    transcript0_utils.cleanup_temp(keep_intermediate=False)
    assert not dummy_file.exists()
    assert config.TEMP_DIR.exists()  # directory itself is recreated


def test_cleanup_temp_keeps_files_when_flag_is_true():
    """cleanup_temp leaves TEMP_DIR untouched when keep_intermediate=True."""
    dummy_file = config.TEMP_DIR / "keeper.txt"
    dummy_file.write_text("should survive")
    assert dummy_file.exists()

    transcript0_utils.cleanup_temp(keep_intermediate=True)
    assert dummy_file.exists()
    dummy_file.unlink()  # clean up


@pytest.mark.parametrize("seconds, expected", [
    (0.0,       "00:00:00,000"),
    (1.5,       "00:00:01,500"),
    (59.999,    "00:00:59,999"),
    (60.0,      "00:01:00,000"),
    (3661.123,  "01:01:01,123"),
    (7322.0,    "02:02:02,000"),
])
def test_format_timestamp(seconds, expected):
    assert transcript0_utils.format_timestamp(seconds) == expected



if __name__ == "__main__":
    test_save_intermediate_creates_file()
    test_cleanup_temp_removes_files()
    test_cleanup_temp_keeps_files_when_flag_is_true()
    test_format_timestamp()
    print("All tests passed!")