import json

from joint_embedding_dataset.audio_transcription import transcript0_utils


def test_ensure_dirs_creates_required_directories(tmp_path, monkeypatch):
    temp_dir = tmp_path / "temp"
    output_dir = tmp_path / "out"

    monkeypatch.setattr(transcript0_utils.config, "TEMP_DIR", temp_dir)
    monkeypatch.setattr(transcript0_utils.config, "OUTPUT_DIR", output_dir)

    transcript0_utils.ensure_dirs()

    assert temp_dir.exists()
    assert output_dir.exists()


def test_cleanup_temp_deletes_and_recreates_temp_directory(tmp_path, monkeypatch):
    temp_dir = tmp_path / "temp"
    temp_dir.mkdir(parents=True)
    (temp_dir / "artifact.txt").write_text("to remove", encoding="utf-8")

    monkeypatch.setattr(transcript0_utils.config, "TEMP_DIR", temp_dir)

    transcript0_utils.cleanup_temp(keep_intermediate=False)

    assert temp_dir.exists()
    assert not (temp_dir / "artifact.txt").exists()


def test_format_timestamp_returns_srt_style_timestamp():
    assert transcript0_utils.format_timestamp(3661.125) == "01:01:01,125"


def test_save_intermediate_writes_json_file(tmp_path, monkeypatch):
    temp_dir = tmp_path / "temp"
    temp_dir.mkdir(parents=True)
    monkeypatch.setattr(transcript0_utils.config, "TEMP_DIR", temp_dir)

    payload = {"segments": [{"start": 0.0, "end": 1.0}]}
    output_path = transcript0_utils.save_intermediate(payload, "debug.json")

    assert output_path.exists()
    assert json.loads(output_path.read_text(encoding="utf-8")) == payload
