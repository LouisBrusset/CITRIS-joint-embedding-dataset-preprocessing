from joint_embedding_dataset.audio_transcription import transcript0_config


def test_normalize_device_returns_torch_device_for_string():
    result = transcript0_config._normalize_device("cpu")

    assert hasattr(result, "type")
    assert result.type == "cpu"


def test_get_available_device_uses_force_device(monkeypatch):
    monkeypatch.setattr(
        transcript0_config,
        "_normalize_device",
        lambda value: f"normalized:{value}",
    )

    result = transcript0_config.get_available_device(force_device="cuda")

    assert result == "normalized:cuda"
