import numpy as np
import pytest

pytest.importorskip("asteroid.models")

from joint_embedding_dataset.audio_transcription.transcript4_source_separator import SourceSeparator


def test_separate_segment_saves_each_source(tmp_path, monkeypatch):
    separator = SourceSeparator.__new__(SourceSeparator)

    audio = np.arange(0, 32000, dtype=np.float32)
    monkeypatch.setattr(
        "joint_embedding_dataset.audio_transcription.transcript4_source_separator.librosa.load",
        lambda audio_path, sr, mono: (audio, 16000),
    )

    captured = []

    def fake_write(path, source, sr):
        captured.append((path, len(source), sr))

    monkeypatch.setattr(
        "joint_embedding_dataset.audio_transcription.transcript4_source_separator.sf.write",
        fake_write,
    )
    monkeypatch.setattr(
        separator,
        "separate",
        lambda segment, sr, n_sources: [
            np.ones(100, dtype=np.float32),
            np.zeros(120, dtype=np.float32),
        ],
    )

    output_files = separator.separate_segment(
        "input.wav",
        start_time=0.5,
        end_time=1.5,
        output_dir=tmp_path,
        n_sources=2,
    )

    assert len(output_files) == 2
    assert "overlap_0.5s_source_0.wav" in output_files[0]
    assert "overlap_0.5s_source_1.wav" in output_files[1]
    assert captured[0][2] == 16000
    assert captured[1][2] == 16000
