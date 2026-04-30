"""Link ADS-B flights to possible matching transcription excerpts.

This module inverts the classic transcription-first approach:
1. Start from known ADS-B callsigns and timestamps.
2. Restrict transcription search to a time window around each flight event.
3. Normalize transcription text with existing mappings.
4. Search each line and each consecutive line pair with flexible regex patterns.
5. Save structured matches for downstream analysis.
"""

# Standard library imports
import json
import re
from dataclasses import dataclass
from datetime import datetime, timedelta
from functools import lru_cache
from pathlib import Path

# Third-party imports
import pandas as pd
import tqdm

# Local imports
from joint_embedding_dataset.multimodal_linking.link_transcription_to_flight import format_transcription
from joint_embedding_dataset.multimodal_linking.srt_config import config


with open(Path(__file__).parent / "vocabulary_mapping/telephony_to_3ltr.json", "r", encoding="utf-8") as telephony_mapping_file:
    TELEPHONY_TO_3LTR = json.load(telephony_mapping_file)

with open(Path(__file__).parent / "vocabulary_mapping/3ltr_to_telephony.json", "r", encoding="utf-8") as ltr3_mapping_file:
    LTR3_TO_TELEPHONY: dict[str, str] = json.load(ltr3_mapping_file)

TELEPHONY_REPLACEMENTS = [
    (str(name).upper(), str(code).upper())
    for name, code in sorted(TELEPHONY_TO_3LTR.items(), key=lambda kv: len(str(kv[0])), reverse=True)
]


@dataclass
class SrtBlock:
    """Container for a parsed SRT block."""

    start_str: str
    end_str: str
    start_dt: datetime
    end_dt: datetime
    text: str
    text_normalized: str


def _parse_iso_datetime(ts: str) -> datetime:
    """Parse SRT/CSV timestamp to timezone-aware datetime."""
    return datetime.fromisoformat(ts.strip().replace("Z", "+00:00"))


def _to_compact_alnum(text: str) -> str:
    """Keep only alphanumeric characters and uppercase result."""
    return re.sub(r"[^A-Z0-9]", "", text.upper())


def _to_spaced_upper(text: str) -> str:
    """Normalize text for regex matching while keeping token boundaries."""
    return re.sub(r"\s+", " ", re.sub(r"[^A-Z0-9]", " ", text.upper())).strip()


def _normalize_search_text(text: str) -> str:
    """Normalize text for matching while being robust to punctuation and separators."""
    return _to_spaced_upper(text)


def _replace_telephony_names(text: str) -> str:
    """Replace airline telephony names with their 3-letter designator."""
    replaced_text = text.upper()
    for company_name, designator in TELEPHONY_REPLACEMENTS:
        replaced_text = replaced_text.replace(company_name, designator)
        if "-" in company_name:
            replaced_text = replaced_text.replace(company_name.replace("-", " "), designator)
        if " " in company_name:
            replaced_text = replaced_text.replace(company_name.replace(" ", "-"), designator)
    return replaced_text


def parse_srt_blocks(
    srt_content: str,
    normalize_text: bool = True,
    replace_telephony_names: bool = True,
) -> list[SrtBlock]:
    """Parse SRT content into structured blocks.

    Args:
        srt_content: Raw or preprocessed SRT content.
        normalize_text: If True, apply compact uppercase normalization to each text.

    Returns:
        Parsed list of SrtBlock objects.
    """
    blocks = re.split(r"\n\s*\n", srt_content.strip())
    parsed: list[SrtBlock] = []

    for block in blocks:
        lines = [line.strip() for line in block.splitlines() if line.strip()]
        if len(lines) < 3 or "-->" not in lines[1]:
            continue

        start_str, end_str = [part.strip() for part in lines[1].split("-->", 1)]
        raw_text = " ".join(lines[2:])
        working_text = _replace_telephony_names(raw_text) if replace_telephony_names else raw_text
        text_normalized = _to_spaced_upper(working_text) if normalize_text else working_text

        parsed.append(
            SrtBlock(
                start_str=start_str,
                end_str=end_str,
                start_dt=_parse_iso_datetime(start_str),
                end_dt=_parse_iso_datetime(end_str),
                text=raw_text,
                text_normalized=text_normalized,
            )
        )

    return parsed


@lru_cache(maxsize=4096)
def _build_callsign_patterns(
    callsign: str,
    min_suffix_chars: int,
    max_suffix_chars: int,
) -> dict[str, re.Pattern[str]]:
    """Build regex patterns for full and partial callsign detection.

    The function handles both commercial callsigns (3-letter + suffix)
    and GA registrations starting with N.
    """
    callsign_clean = _to_compact_alnum(callsign)
    if not callsign_clean:
        return {}

    patterns: dict[str, re.Pattern[str]] = {}

    # Full callsign with optional separators between characters.
    char_chain = r"[\s\-]*".join(re.escape(ch) for ch in callsign_clean)
    patterns["full_callsign"] = re.compile(rf"\b{char_chain}\b", re.IGNORECASE)

    if len(callsign_clean) >= 4 and callsign_clean[:3].isalpha() and any(ch.isdigit() for ch in callsign_clean[3:]):
        prefix = callsign_clean[:3]
        suffix = callsign_clean[3:]

        suffix_chain = r"[\s\-]*".join(re.escape(ch) for ch in suffix)
        patterns["suffix_only_full"] = re.compile(rf"\b{suffix_chain}\b", re.IGNORECASE)

        upper_partial_len = min(max_suffix_chars, len(suffix))
        for partial_len in range(min_suffix_chars, upper_partial_len + 1):
            partial = suffix[:partial_len]
            partial_chain = r"[\s\-]*".join(re.escape(ch) for ch in partial)
            patterns[f"suffix_prefix_{partial_len}"] = re.compile(rf"\b{partial_chain}\b", re.IGNORECASE)

        prefix_chain = r"[\s\-]*".join(re.escape(ch) for ch in prefix)
        patterns["company_prefix_only"] = re.compile(rf"\b{prefix_chain}\b", re.IGNORECASE)

    elif callsign_clean.startswith("N") and len(callsign_clean) > 1:
        ga_suffix = callsign_clean[1:]
        ga_suffix_chain = r"[\s\-]*".join(re.escape(ch) for ch in ga_suffix)
        patterns["ga_suffix_only"] = re.compile(rf"\b{ga_suffix_chain}\b", re.IGNORECASE)

        upper_partial_len = min(max_suffix_chars, len(ga_suffix))
        for partial_len in range(min_suffix_chars, upper_partial_len + 1):
            partial = ga_suffix[:partial_len]
            partial_chain = r"[\s\-]*".join(re.escape(ch) for ch in partial)
            patterns[f"ga_suffix_prefix_{partial_len}"] = re.compile(rf"\b{partial_chain}\b", re.IGNORECASE)

    return patterns


@lru_cache(maxsize=4096)
def _build_telephony_patterns(callsign: str) -> dict[str, re.Pattern[str]]:
    """Build regex patterns matching the telephony name for commercial callsigns.

    For AFR1234: looks up AFR -> "AIR FRANCE" and builds:
    - "telephony_with_suffix": matches "AIR FRANCE 1234"
    - "telephony_name": matches "AIR FRANCE" alone

    These patterns are meant to run against raw (non-telephony-replaced) transcription text.
    """
    callsign_clean = _to_compact_alnum(callsign)
    if len(callsign_clean) < 4 or not callsign_clean[:3].isalpha():
        return {}

    prefix = callsign_clean[:3]
    suffix = callsign_clean[3:]

    telephony_name = LTR3_TO_TELEPHONY.get(prefix.upper())
    if not telephony_name:
        return {}

    patterns: dict[str, re.Pattern[str]] = {}

    words = telephony_name.upper().split()
    word_chain = r"[\s\-]+".join(re.escape(w) for w in words)
    suffix_chain = r"[\s\-]*".join(re.escape(ch) for ch in suffix)

    patterns["telephony_with_suffix"] = re.compile(rf"\b{word_chain}[\s\-]*{suffix_chain}\b", re.IGNORECASE)
    patterns["telephony_name"] = re.compile(rf"\b{word_chain}\b", re.IGNORECASE)

    return patterns


def _search_telephony_in_units(
    raw_search_units: list[dict[str, str]],
    callsign: str,
) -> dict[str, list[dict[str, str]]]:
    """Search telephony name patterns against raw (non-replaced) transcription units."""
    patterns = _build_telephony_patterns(callsign)
    if not patterns:
        return {}

    match_results: dict[str, list[dict[str, str]]] = {key: [] for key in patterns}
    seen = set()

    for unit in raw_search_units:
        for pattern_name, pattern in patterns.items():
            for match in pattern.finditer(unit["text"]):
                detected = _to_compact_alnum(match.group(0))
                if not detected:
                    continue

                key = (pattern_name, detected, unit["start"], unit["end"], unit["unit_type"])
                if key in seen:
                    continue
                seen.add(key)

                match_results[pattern_name].append(
                    {
                        "detected_callsign": detected,
                        "phrase_start": unit["start"],
                        "phrase_end": unit["end"],
                        "unit_type": unit["unit_type"],
                        "transcription_text": unit["transcription_text"],
                    }
                )

    return {k: v for k, v in match_results.items() if v}


def _iter_search_units(blocks: list[SrtBlock], include_pairs: bool) -> list[dict[str, str]]:
    """Create units to search: each block and optional consecutive block pairs."""
    units: list[dict[str, str]] = []

    for block in blocks:
        unit_text = _normalize_search_text(block.text_normalized)
        units.append(
            {
                "start": block.start_str,
                "end": block.end_str,
                "text": unit_text,
                "transcription_text": block.text,
                "unit_type": "single",
            }
        )

    if include_pairs:
        for i in range(len(blocks) - 1):
            left = blocks[i]
            right = blocks[i + 1]
            pair_text = _normalize_search_text(f"{left.text_normalized} {right.text_normalized}")
            units.append(
                {
                    "start": left.start_str,
                    "end": right.end_str,
                    "text": pair_text,
                    "transcription_text": f"{left.text} {right.text}".strip(),
                    "unit_type": "pair",
                }
            )

    return units


def _search_callsign_in_units(
    search_units: list[dict[str, str]],
    callsign: str,
    min_suffix_chars: int,
    max_suffix_chars: int,
) -> dict[str, list[dict[str, str]]]:
    """Search all regex variants for one ADS-B callsign in prepared units."""
    patterns = _build_callsign_patterns(
        callsign=callsign,
        min_suffix_chars=min_suffix_chars,
        max_suffix_chars=max_suffix_chars,
    )

    match_results: dict[str, list[dict[str, str]]] = {key: [] for key in patterns}
    seen = set()

    for unit in search_units:
        for pattern_name, pattern in patterns.items():
            for match in pattern.finditer(unit["text"]):
                detected = _to_compact_alnum(match.group(0))
                if not detected:
                    continue

                key = (pattern_name, detected, unit["start"], unit["end"], unit["unit_type"])
                if key in seen:
                    continue
                seen.add(key)

                match_results[pattern_name].append(
                    {
                        "detected_callsign": detected,
                        "phrase_start": unit["start"],
                        "phrase_end": unit["end"],
                        "unit_type": unit["unit_type"],
                        "transcription_text": unit["transcription_text"],
                    }
                )

    return {k: v for k, v in match_results.items() if v}


def link_flights_to_transcription(
    flights_csv_path: Path,
    transcription_srt_path: Path,
    search_before_start_minutes: int = config.SEARCH_WINDOW_BEFORE_START_MINUTES,
    search_after_end_minutes: int = config.SEARCH_WINDOW_AFTER_END_MINUTES,
    include_consecutive_pairs: bool = config.ENABLE_CONSECUTIVE_PAIR_SEARCH,
    min_suffix_chars_for_partial: int = config.MIN_SUFFIX_CHARS_FOR_PARTIAL,
    max_suffix_chars_for_partial: int = config.MAX_SUFFIX_CHARS_FOR_PARTIAL,
    save_intermediate: bool = config.SAVE_INTERMEDIATE,
) -> list[dict]:
    """Match ADS-B flight rows with probable SRT callsign mentions.

    Args:
        flights_csv_path: CSV containing at least 'callsign', 'timestamp_start', and
            'timestamp_end' columns.
        transcription_srt_path: SRT file to search.
        search_before_start_minutes: Minutes before timestamp_start to include in search.
        search_after_end_minutes: Minutes after timestamp_end to include in search.
        include_consecutive_pairs: If True, search in concatenated consecutive SRT lines.
        min_suffix_chars_for_partial: Minimum prefix length for partial suffix regex.
        max_suffix_chars_for_partial: Maximum prefix length for partial suffix regex.
        save_intermediate: If True, save normalized SRT text to temp folder.

    Returns:
        List of dictionaries with one entry per flight row.
    """
    flights_df = pd.read_csv(flights_csv_path)
    flights_df = flights_df.dropna(subset=["callsign", "timestamp_start", "timestamp_end"]).copy()
    if "icao24" not in flights_df.columns:
        flights_df["icao24"] = None

    with open(transcription_srt_path, "r", encoding="utf-8") as raw_transcription_file:
        raw_srt = raw_transcription_file.read()

    # Reuse the existing normalization pipeline to apply mapping replacements.
    normalized_srt = format_transcription(raw_srt)
    parsed_blocks = parse_srt_blocks(normalized_srt, normalize_text=True)
    raw_blocks = parse_srt_blocks(raw_srt, normalize_text=False, replace_telephony_names=False)

    if save_intermediate:
        normalized_path = config.TEMP_DIR / f"{Path(transcription_srt_path).stem}_normalized_for_linking.srt"
        with open(normalized_path, "w", encoding="utf-8") as normalized_output_file:
            normalized_output_file.write(normalized_srt)

    flight_row_matches: list[dict] = []

    for _, flight in tqdm.tqdm(flights_df.iterrows(), total=len(flights_df), desc="Linking flights"):
        adsb_callsign = _to_compact_alnum(str(flight["callsign"]))
        icao24 = str(flight["icao24"]) if flight["icao24"] is not None else None
        flight_start = _parse_iso_datetime(str(flight["timestamp_start"]))
        flight_end = _parse_iso_datetime(str(flight["timestamp_end"]))

        window_start = flight_start - timedelta(minutes=search_before_start_minutes)
        window_end = flight_end + timedelta(minutes=search_after_end_minutes)

        blocks_in_window = [
            block
            for block in parsed_blocks
            if block.end_dt >= window_start and block.start_dt <= window_end
        ]

        raw_blocks_in_window = [
            block
            for block in raw_blocks
            if block.end_dt >= window_start and block.start_dt <= window_end
        ]

        if not blocks_in_window:
            flight_row_matches.append(
                {
                    "icao24": icao24,
                    "callsign_adsb": adsb_callsign,
                    "flight_start": flight_start.isoformat(),
                    "flight_end": flight_end.isoformat(),
                    "transcription_search_window": {
                        "start": window_start.isoformat(),
                        "end": window_end.isoformat(),
                    },
                    "regex_matches": {},
                }
            )
            continue

        search_units = _iter_search_units(blocks_in_window, include_pairs=include_consecutive_pairs)
        raw_search_units = _iter_search_units(raw_blocks_in_window, include_pairs=include_consecutive_pairs)
        regex_matches = _search_callsign_in_units(
            search_units=search_units,
            callsign=adsb_callsign,
            min_suffix_chars=min_suffix_chars_for_partial,
            max_suffix_chars=max_suffix_chars_for_partial,
        )
        telephony_matches = _search_telephony_in_units(
            raw_search_units=raw_search_units,
            callsign=adsb_callsign,
        )
        regex_matches.update(telephony_matches)

        raw_units_by_key = {
            (unit["start"], unit["end"], unit["unit_type"]): unit["transcription_text"]
            for unit in raw_search_units
        }

        for match_list in regex_matches.values():
            for match_item in match_list:
                raw_text = raw_units_by_key.get(
                    (match_item["phrase_start"], match_item["phrase_end"], match_item["unit_type"])
                )
                if raw_text is not None:
                    match_item["transcription_text"] = raw_text

        flight_row_matches.append(
            {
                "icao24": icao24,
                "callsign_adsb": adsb_callsign,
                "flight_start": flight_start.isoformat(),
                "flight_end": flight_end.isoformat(),
                "transcription_search_window": {
                    "start": window_start.isoformat(),
                    "end": window_end.isoformat(),
                },
                "regex_matches": regex_matches,
            }
        )

    return flight_row_matches


def save_results(linking_records: list[dict], output_path: Path) -> None:
    """Save linking results to JSON file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as results_output_file:
        json.dump(linking_records, results_output_file, indent=2, ensure_ascii=False)


def _pattern_priority(pattern_name: str) -> int:
    """Return a priority score for a pattern name (higher = more specific).

    Priority order (descending):
      full_callsign > telephony_with_suffix > suffix_only_full / ga_suffix_only
      > telephony_name > suffix_prefix_N / ga_suffix_prefix_N (larger N wins)
      > company_prefix_only
    """
    if pattern_name == "full_callsign":
        return 1000
    if pattern_name == "telephony_with_suffix":
        return 950
    if pattern_name in ("suffix_only_full", "ga_suffix_only"):
        return 900
    if pattern_name == "telephony_name":
        return 50
    if pattern_name == "company_prefix_only":
        return 0
    # suffix_prefix_N  or  ga_suffix_prefix_N  → priority = N
    for prefix in ("suffix_prefix_", "ga_suffix_prefix_"):
        if pattern_name.startswith(prefix):
            try:
                return int(pattern_name[len(prefix):])
            except ValueError:
                pass
    return -1


def _deduplicate_matches(regex_matches: dict[str, list[dict]]) -> dict[str, list[dict]]:
    """Remove phrases already claimed by a higher-priority pattern.

    A phrase is identified by (phrase_start, phrase_end, unit_type). When the same
    phrase appears under multiple pattern types, it is kept only under the most
    specific one (highest _pattern_priority score).
    """
    # Sort pattern names from most to least specific.
    sorted_patterns = sorted(regex_matches.keys(), key=_pattern_priority, reverse=True)

    claimed: set[tuple[str, str, str]] = set()
    deduplicated: dict[str, list[dict]] = {}

    for pattern_name in sorted_patterns:
        filtered = []
        for match in regex_matches[pattern_name]:
            phrase_key = (match["phrase_start"], match["phrase_end"], match["unit_type"])
            if phrase_key not in claimed:
                claimed.add(phrase_key)
                filtered.append(match)
        if filtered:
            deduplicated[pattern_name] = filtered

    return deduplicated


def postprocess_results(
    linking_records: list[dict],
    require_nonempty_matches: bool = True,
    allowed_match_types: dict[str, bool] | None = None,
    deduplicate_subsumed: bool = True,
) -> list[dict]:
    """Filter and deduplicate linking records.

    Args:
        linking_records: Raw linking records from link_flights_to_transcription.
        require_nonempty_matches: If True, remove entries that have no regex matches at all.
        allowed_match_types: Optional dict mapping pattern names to booleans (e.g.
            {"full_callsign": True, "suffix_only_full": True, "suffix_prefix_2": False}).
            When provided, a record is kept only if it contains at least one match whose
            pattern name maps to True. Keys not present in the dict are treated as False.
        deduplicate_subsumed: If True, for each flight record remove phrases that were
            already found by a more specific pattern (same phrase_start/phrase_end/unit_type).
            A partial suffix match that covers the same phrase as a full callsign match is
            redundant and will be dropped.

    Returns:
        Filtered list of linking records.
    """
    records = linking_records

    if deduplicate_subsumed:
        deduped_records = []
        for item in records:
            if not item.get("regex_matches"):
                deduped_records.append(item)
                continue
            deduped_matches = _deduplicate_matches(item["regex_matches"])
            deduped_records.append({**item, "regex_matches": deduped_matches})
        records = deduped_records

    if require_nonempty_matches:
        records = [item for item in records if item.get("regex_matches")]

    if allowed_match_types is not None:
        enabled_types = {k for k, v in allowed_match_types.items() if v}
        filtered_records = []
        for item in records:
            filtered_matches = {
                k: v for k, v in item.get("regex_matches", {}).items()
                if k in enabled_types
            }
            if filtered_matches:
                filtered_records.append({**item, "regex_matches": filtered_matches})
        records = filtered_records

    return records


def save_postprocessed_results(linking_records: list[dict], output_path: Path) -> None:
    """Save already-postprocessed linking records to a JSON file."""
    with open(output_path, "w", encoding="utf-8") as postprocessed_output_file:
        json.dump(linking_records, postprocessed_output_file, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    flight_matches = link_flights_to_transcription(
        flights_csv_path=config.DEFAULT_FLIGHTS_FILE,
        transcription_srt_path=config.DEFAULT_TRANSCRIPTION_FILE,
    )
    save_results(flight_matches, config.DEFAULT_LINKING_RESULTS_FILE)
    postprocessed_output = config.DEFAULT_LINKING_RESULTS_FILE.with_name(
        f"{config.DEFAULT_LINKING_RESULTS_FILE.stem}_postprocessed.json"
    )
    allowed_types = {
        # --- 3LTR-based patterns (search on telephony-replaced text) ---
        "full_callsign": True,            # e.g. AFR1234
        "suffix_only_full": True,         # e.g. 1234 (commercial suffix without prefix)
        "suffix_prefix_3": False,         # e.g. 123  (first 3 chars of suffix)
        "suffix_prefix_4": False,         # e.g. 1234 (first 4 chars of suffix)
        "suffix_prefix_5": False,         # e.g. 12345 (first 5 chars of suffix)
        "ga_suffix_only": True,           # e.g. 8245A (GA without leading N)
        "ga_suffix_prefix_3": False,      # e.g. 824   (first 3 chars of GA suffix)
        "ga_suffix_prefix_4": False,      # e.g. 8245  (first 4 chars of GA suffix)
        "ga_suffix_prefix_5": False,      # e.g. 8245A (first 5 chars of GA suffix)
        "company_prefix_only": False,     # e.g. AFR   (very noisy, prefix alone)
        # --- Telephony-based patterns (search on raw text) ---
        "telephony_with_suffix": True,    # e.g. AIR FRANCE 1234
        "telephony_name": False,          # e.g. AIR FRANCE alone (noisy, no suffix)
    }
    postprocessed_matches = postprocess_results(flight_matches, require_nonempty_matches=True, allowed_match_types=allowed_types, deduplicate_subsumed=True)
    save_postprocessed_results(postprocessed_matches, postprocessed_output)

