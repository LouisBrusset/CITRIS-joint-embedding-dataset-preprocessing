import importlib
import sys
import types

import pytest


def test_main_exits_when_input_file_is_missing(tmp_path, monkeypatch, capsys):
    module_name = "joint_embedding_dataset.audio_transcription.transcribe_atc"
    sys.modules.pop(module_name, None)

    fake_config_module = types.ModuleType(
        "joint_embedding_dataset.audio_transcription.transcript0_config"
    )
    fake_config_module.config = types.SimpleNamespace(
        INPUT_DIR=tmp_path / "input",
        OUTPUT_DIR=tmp_path / "output",
        TEMP_DIR=tmp_path / "temp",
        WHISPER_MODEL="small",
        DENOISE=False,
        DENOISE_METHOD="spectral",
        DEVICE="cpu",
        SAVE_INTERMEDIATE=True,
    )

    def _dummy_class(name):
        return type(name, (), {})

    fake_audio_processor = types.ModuleType(
        "joint_embedding_dataset.audio_transcription.transcript1_audio_processor"
    )
    fake_audio_processor.AudioProcessor = _dummy_class("AudioProcessor")

    fake_audio_denoiser = types.ModuleType(
        "joint_embedding_dataset.audio_transcription.transcript2_audio_denoiser"
    )
    fake_audio_denoiser.AudioDenoiser = _dummy_class("AudioDenoiser")

    fake_overlap_detector = types.ModuleType(
        "joint_embedding_dataset.audio_transcription.transcript3_overlap_detector"
    )
    fake_overlap_detector.OverlapDetector = _dummy_class("OverlapDetector")

    fake_source_separator = types.ModuleType(
        "joint_embedding_dataset.audio_transcription.transcript4_source_separator"
    )
    fake_source_separator.SourceSeparator = _dummy_class("SourceSeparator")

    fake_audio_transcriber = types.ModuleType(
        "joint_embedding_dataset.audio_transcription.transcript5_audio_transcriber"
    )
    fake_audio_transcriber.WhisperTranscriber = _dummy_class("WhisperTranscriber")

    fake_srt_generator = types.ModuleType(
        "joint_embedding_dataset.audio_transcription.transcript6_srt_generator"
    )
    fake_srt_generator.SRTGenerator = _dummy_class("SRTGenerator")

    fake_utils = types.ModuleType(
        "joint_embedding_dataset.audio_transcription.transcript0_utils"
    )
    fake_utils.ensure_dirs = lambda: None
    fake_utils.cleanup_temp = lambda: None
    fake_utils.save_intermediate = lambda data, filename: tmp_path / filename

    monkeypatch.setitem(
        sys.modules,
        "joint_embedding_dataset.audio_transcription.transcript0_config",
        fake_config_module,
    )
    monkeypatch.setitem(
        sys.modules,
        "joint_embedding_dataset.audio_transcription.transcript1_audio_processor",
        fake_audio_processor,
    )
    monkeypatch.setitem(
        sys.modules,
        "joint_embedding_dataset.audio_transcription.transcript2_audio_denoiser",
        fake_audio_denoiser,
    )
    monkeypatch.setitem(
        sys.modules,
        "joint_embedding_dataset.audio_transcription.transcript3_overlap_detector",
        fake_overlap_detector,
    )
    monkeypatch.setitem(
        sys.modules,
        "joint_embedding_dataset.audio_transcription.transcript4_source_separator",
        fake_source_separator,
    )
    monkeypatch.setitem(
        sys.modules,
        "joint_embedding_dataset.audio_transcription.transcript5_audio_transcriber",
        fake_audio_transcriber,
    )
    monkeypatch.setitem(
        sys.modules,
        "joint_embedding_dataset.audio_transcription.transcript6_srt_generator",
        fake_srt_generator,
    )
    monkeypatch.setitem(
        sys.modules,
        "joint_embedding_dataset.audio_transcription.transcript0_utils",
        fake_utils,
    )

    transcribe_atc = importlib.import_module(module_name)
    transcribe_atc.INPUT_FILE = tmp_path / "missing_file.mp3"

    with pytest.raises(SystemExit) as exc_info:
        transcribe_atc.main()

    assert exc_info.value.code == 1
    assert "File not found" in capsys.readouterr().out
