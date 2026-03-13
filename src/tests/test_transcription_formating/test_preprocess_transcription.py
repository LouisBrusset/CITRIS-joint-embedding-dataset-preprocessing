from joint_embedding_dataset.transcription_formating.preprocess_transcription import (
    extract_callsign,
    normalize_phonetic,
)


def test_normalize_phonetic_converts_mixed_case_sequence() -> None:
    text = "The aircraft charlie Bravo six one three four is climbing"

    normalized = normalize_phonetic(text)

    assert normalized == "The aircraft CB6134 is climbing"


def test_normalize_phonetic_preserves_punctuation_spacing() -> None:
    text = "Contact, charlie bravo six one three four, on frequency."

    normalized = normalize_phonetic(text)

    assert normalized == "Contact, CB6134, on frequency."


def test_normalize_phonetic_supports_aviation_variants() -> None:
    text = "xray niner fife"

    normalized = normalize_phonetic(text)

    assert normalized == "X95"


def test_normalize_phonetic_keeps_non_phonetic_words_unchanged() -> None:
    text = "maintain heading due weather"

    normalized = normalize_phonetic(text)

    assert normalized == "maintain heading due weather"


def test_extract_callsign_finds_callsign_from_phonetic_sequence() -> None:
    text = "tower, aircraft charlie bravo six one three four, report established"

    callsign = extract_callsign(text)

    assert callsign == "CB6134"


def test_extract_callsign_returns_uppercase_when_input_is_lowercase() -> None:
    text = "aircraft ba123 ready for departure"

    callsign = extract_callsign(text)

    assert callsign == "BA123"


def test_extract_callsign_supports_custom_pattern() -> None:
    text = "callsign speedbird"

    callsign = extract_callsign(text, patterns=[r"\bspeedbird\b"])

    assert callsign == "SPEEDBIRD"


def test_extract_callsign_returns_none_when_no_match_found() -> None:
    text = "maintain current heading and altitude"

    callsign = extract_callsign(text)

    assert callsign is None
