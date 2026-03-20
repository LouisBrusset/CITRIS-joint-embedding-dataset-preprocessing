import pytest

from joint_embedding_dataset.audio_transcription.transcript6_srt_generator import SRTGenerator, write_absolute_srt


def test_add_segment_adds_label_and_increments_index():
    generator = SRTGenerator()

    generator.add_segment("hello", 0.2, 1.0, speaker_label="ATC")
    generator.add_segment("world", 1.5, 2.2)

    assert len(generator.subs) == 2
    assert generator.subs[0].index == 1
    assert generator.subs[1].index == 2
    assert generator.subs[0].text == "[ATC] hello"
    assert generator.subs[1].text == "world"


def test_save_writes_srt_file(tmp_path):
    generator = SRTGenerator()
    output_path = tmp_path / "sample.srt"
    generator.add_segment("test", 0.0, 0.5)

    generator.save(str(output_path))

    assert output_path.exists()
    content = output_path.read_text(encoding="utf-8")
    assert "test" in content


def test_merge_segments_merges_close_segments_with_same_speaker():
    generator = SRTGenerator()
    segments = [
        {"start": 0.0, "end": 1.0, "text": "alpha", "speaker": "A"},
        {"start": 1.4, "end": 2.0, "text": "beta", "speaker": "A"},
        {"start": 4.0, "end": 4.5, "text": "gamma", "speaker": "B"},
    ]

    merged = generator.merge_segments(segments, min_gap=0.5)

    assert len(merged) == 2
    assert merged[0]["text"] == "alpha beta"
    assert merged[0]["start"] == 0.0
    assert merged[0]["end"] == 2.0


def test_write_absolute_srt_writes_iso_timestamps(tmp_path):
    output_path = tmp_path / "absolute.srt"
    segments = [
        {"start": 1.25, "end": 2.5, "text": "first"},
        {"start": 3.0, "end": 4.0, "text": "second"},
    ]

    write_absolute_srt(
        segments=segments,
        recording_start_iso="2026-01-09T21:03:37Z",
        output_path=str(output_path),
    )

    content = output_path.read_text(encoding="utf-8")
    assert "2026-01-09T21:03:38.250+00:00 --> 2026-01-09T21:03:39.500+00:00" in content
    assert "first" in content
    assert "second" in content


def test_write_absolute_srt_raises_with_missing_start_time(tmp_path):
    output_path = tmp_path / "absolute.srt"

    with pytest.raises(ValueError):
        write_absolute_srt(
            segments=[{"start": 0.0, "end": 1.0, "text": "x"}],
            recording_start_iso="",
            output_path=str(output_path),
        )
