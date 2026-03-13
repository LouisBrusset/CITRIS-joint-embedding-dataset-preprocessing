import pytest

pytest.importorskip("pyannote.audio")

from joint_embedding_dataset.audio_transcription.transcript3_overlap_detector import OverlapDetector


class FakeInferenceResult:
    def __init__(self, tracks):
        self._tracks = tracks

    def itertracks(self, yield_label=True):
        return iter(self._tracks)


class FakeSegment:
    def __init__(self, start, end):
        self.start = start
        self.end = end


class FakePipeline:
    def __init__(self, tracks):
        self._tracks = tracks

    def __call__(self, audio_path):
        return FakeInferenceResult(self._tracks)


def test_detect_returns_single_and_overlap_segments():
    detector = OverlapDetector.__new__(OverlapDetector)
    detector.vad_pipeline = FakePipeline(
        [
            (FakeSegment(0.0, 2.0), "track_a", "SPEECH"),
            (FakeSegment(0.5, 2.5), "track_b", "SPEECH"),
            (FakeSegment(3.0, 4.0), "track_c", "SPEECH"),
        ]
    )
    detector.overlap_pipeline = FakePipeline(
        [
            (FakeSegment(0.6, 1.9), "ov1", "SPEECH"),
            (FakeSegment(5.0, 6.0), "ov2", "NOISE"),
        ]
    )

    result = detector.detect("audio.wav", min_overlap_duration=0.1)

    assert len(result["segments"]) == 3
    assert len(result["overlaps"]) == 1
    assert result["overlaps"][0]["start"] == 0.6
    assert result["segments"][0]["type"] == "overlap"
    assert result["segments"][1]["type"] == "overlap"
    assert result["segments"][2]["type"] == "single"
