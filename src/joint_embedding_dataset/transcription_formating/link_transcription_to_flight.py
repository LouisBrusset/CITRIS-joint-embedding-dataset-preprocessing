# Standard library imports
import re
import json
from pathlib import Path
from datetime import datetime
from typing import Optional

# Local imports
from joint_embedding_dataset.transcription_formating.srt_config import config 



# Mapping of phonetic words (case-insensitive) to their letter/digit equivalents
# Also, mapping of telephony words to 3-letter codes (from FAA data)
with open(Path(__file__).parent / "vocabulary_mapping/phonetic_to_alphanumeric.json", 'r', encoding='utf-8') as f:
    PHONETIC_MAP = json.load(f)
with open(Path(__file__).parent / "vocabulary_mapping/telephony_to_3ltr.json", 'r', encoding='utf-8') as f:
    CALLSIGN_MAP = json.load(f)

# Set of phonetic words for fast lookup (lowercase)
AEROALPHABET_WORDS = set(PHONETIC_MAP.keys())
TELEPHONY_WORDS = set(CALLSIGN_MAP.values())
COMPANY_REPLACEMENTS = [
    (str(name).upper(), str(code).upper())
    for name, code in sorted(CALLSIGN_MAP.items(), key=lambda kv: len(str(kv[0])), reverse=True)
]



def normalize_phonetic(text: str) -> str:
    """
    Replace phonetic words with their alphanumeric equivalent and merge contiguous
    mapped terms into one token (e.g. "charlie bravo six one" -> "CB61").
    """
    token_pattern = re.compile(r"[A-Za-z]+|[^A-Za-z]+")
    tokens = token_pattern.findall(text)

    result = []
    compacted = []

    for token in tokens:
        if token.isalpha():
            mapped = PHONETIC_MAP.get(token.lower())
            if mapped is not None:
                compacted.append(str(mapped).upper())
                continue

        if compacted:
            result.append("".join(compacted))
            compacted = []
        result.append(token)

    if compacted:
        result.append("".join(compacted))

    return "".join(result)


def extract_callsign(text, patterns=None):
    """
    Extract the first likely callsign or ICAO code from the given text.
    First normalizes the text with normalize_phonetic(), then searches for
    common callsign patterns.

    Default patterns (can be overridden):
    - 2-4 letters followed by 1-4 digits (e.g., "BA123", "DLH456")
    - 1 letter followed by 3-5 digits (e.g., "N12345")
    - 2 letters, 1-4 digits, optional trailing letter (e.g., "AB123C")

    Returns the first match as a string, or None if none found.
    """
    if patterns is None:
        patterns = [
            r'\b[A-Z]{2,4}\d{1,4}\b',                           # e.g., BA123, DLH4567
            r'\bN(?=[A-Z0-9]{1,5}\b)[A-Z0-9]*\d[A-Z0-9]*\b',    # e.g., N12345 (must contain at least one digit)
            r'\b[A-Z]{2}\d{1,4}[A-Z]?\b',                       # e.g., AB123C
        ]

    normalized = normalize_phonetic(text)
    for pattern in patterns:
        match = re.search(pattern, normalized, re.IGNORECASE)
        if match:
            return match.group(0).upper()  # return uppercase for consistency
    return None






def joint_cut_sentences(content: str, time_diff: float = 0.1) -> str:
    """
    In some cases, the transcription may have been cut into multiple sentences due to pauses or other artifacts.
    This function can be used to join sentences that likely belong together based on certain heuristics
    (e.g., if they share a callsign or if they are very short or if the end/beginning of the sentence is likely to be a continuation based on time differences).
    
    Args:
    content (str): the full transcription text
    time_diff (float): the time difference between the sentences (if available, otherwise can be set to a default value)

    Returns:
    str: the modified transcription with sentences joined where appropriate
    """
    def _parse_time_to_seconds(ts: str) -> float:
        ts = ts.strip()
        if "T" in ts:
            iso = ts.replace("Z", "+00:00")
            return datetime.fromisoformat(iso).timestamp()
        ts = ts.replace(",", ".")
        h, m, s = ts.split(":")
        return int(h) * 3600 + int(m) * 60 + float(s)

    blocks = re.split(r'\n\s*\n', content.strip())
    parsed_blocks = []

    for block in blocks:
        lines = [line for line in block.splitlines() if line.strip() != ""]
        if len(lines) < 3:
            continue

        timestamp_line = lines[1].strip()
        if "-->" not in timestamp_line:
            continue

        start_str, end_str = [part.strip() for part in timestamp_line.split("-->", 1)]
        text = " ".join(lines[2:]).strip()

        parsed_blocks.append({
            "start_str": start_str,
            "end_str": end_str,
            "start_sec": _parse_time_to_seconds(start_str),
            "end_sec": _parse_time_to_seconds(end_str),
            "text": text,
        })

    if not parsed_blocks:
        return content

    merged = [parsed_blocks[0]]
    for current in parsed_blocks[1:]:
        prev = merged[-1]
        gap = current["start_sec"] - prev["end_sec"]

        if gap <= time_diff:
            prev["end_str"] = current["end_str"]
            prev["end_sec"] = current["end_sec"]
            if prev["text"] and current["text"]:
                prev["text"] = f"{prev['text']}, {current['text']}"
            elif current["text"]:
                prev["text"] = current["text"]
        else:
            merged.append(current)

    output_blocks = []
    for idx, block in enumerate(merged, start=1):
        output_blocks.append(
            f"{idx}\n{block['start_str']} --> {block['end_str']}\n{block['text']}"
        )

    return "\n\n".join(output_blocks)




def format_transcription(content: str) -> str:
    """
    Input: SRT file with transcriptions that may contain phonetic words (e.g., "charlie", "six", "one")
    Output: SRT file with phonetic words replaced by their alphanumeric equivalents (e.g., "C 61")

    Also delete ',' and '-' characters between numbers, as they are often artifacts of transcription (due to pauses) and not part of the actual callsign.
    """
    def _replace_phonetic_words(text: str) -> str:
        # Replace isolated words using the phonetic map (case-insensitive).
        def repl(match: re.Match) -> str:
            word = match.group(0)
            return PHONETIC_MAP.get(word.lower(), word)

        return re.sub(r"\b[a-zA-Z]+\b", repl, text)

    def _format_numbers(text: str) -> str:
        # If comma separates digits with no spaces (e.g. 3,000), drop the comma.
        text = re.sub(r"(?<=\d),(?=\d)", "", text)

        # Handle decimal marker written with 'point', e.g. 18-3-point-2 -> 183.2.
        point_pattern = re.compile(r"\b(\d(?:[-\s]\d)*)[-\s]*point[-\s]*(\d(?:[-\s]\d)*)\b", re.IGNORECASE)

        def point_repl(match: re.Match) -> str:
            left = re.sub(r"[-\s]", "", match.group(1))
            right = re.sub(r"[-\s]", "", match.group(2))
            return f"{left}.{right}"

        text = point_pattern.sub(point_repl, text)

        # Remove hyphens inside numeric chains, e.g. 4-1-8-0 -> 4180.
        text = re.sub(r"\b\d+(?:-\d+)+\b", lambda m: m.group(0).replace("-", ""), text)

        # For headings, keep the first 3 digits as heading and split any extra digits.
        # Example: "heading 312078" -> "heading 312 078".
        def heading_repl(match: re.Match) -> str:
            value = match.group(1)
            return f"heading {value[:3]} {value[3:]}"

        text = re.sub(r"\bheading\s+(\d{4,})\b", heading_repl, text, flags=re.IGNORECASE)

        return text

    blocks = re.split(r'\n\s*\n', content.strip())
    formatted_blocks = []

    for block in blocks:
        lines = block.splitlines()
        if len(lines) >= 3 and "-->" in lines[1]:
            index = lines[0].strip()
            timestamp = lines[1].strip()
            text = " ".join(line.strip() for line in lines[2:] if line.strip())
            text = _replace_phonetic_words(text)
            text = _format_numbers(text)
            formatted_blocks.append(f"{index}\n{timestamp}\n{text}")
        else:
            formatted_blocks.append(block)

    return "\n\n".join(formatted_blocks)



def detect_callsigns(content: str, temporary_saving: bool = False) -> list:
    """
    Detects commercial airline callsigns and general aviation (GA) aircraft registrations from transcription content.
    
    Commercial callsigns: 3-letter IATA/ICAO code (from TELEPHONY_WORDS) + 1-4 alphanumeric characters.
    GA callsigns: N (November) optional + patterns:
        - 1-5 digits (e.g., "N12345")
        - 1-4 digits + 1 letter (e.g., "N1234A")
        - 1-3 digits + 2 letters (e.g., "N123AB")
    
    Process: Parse SRT blocks, clean text while preserving token boundaries,
    process each block and consecutive pairs, search for callsign patterns,
    and return detected callsigns with timestamps.
    
    Args:
        content (str): SRT file content with transcriptions.
        temporary_saving (bool): If True, save intermediate cleaned content to TEMP_DIR.
    
    Returns:
        list: List of dicts with keys:
            - 'start': start timestamp of the phrase
            - 'end': end timestamp of the phrase
            - 'callsign': detected callsign (uppercase)
    """
    def _parse_time_to_seconds(ts: str) -> float:
        ts = ts.strip()
        if "T" in ts:
            iso = ts.replace("Z", "+00:00")
            return datetime.fromisoformat(iso).timestamp()
        ts = ts.replace(",", ".")
        h, m, s = ts.split(":")
        return int(h) * 3600 + int(m) * 60 + float(s)

    def _replace_telephony_company_names(text: str) -> str:
        """Replace full commercial telephony names by their mapped code before pattern search."""
        replaced_text = text.upper()

        # Longest names first to avoid partial replacements inside longer company names.
        # String replacement is much faster than compiling/executing hundreds of regexes per block.
        for company_name, mapped_code in COMPANY_REPLACEMENTS:
            replaced_text = replaced_text.replace(company_name, mapped_code)

            # Handle space/hyphen variants for the same company name.
            if "-" in company_name:
                replaced_text = replaced_text.replace(company_name.replace("-", " "), mapped_code)
            if " " in company_name:
                replaced_text = replaced_text.replace(company_name.replace(" ", "-"), mapped_code)

        return replaced_text

    def _tokenize_for_callsigns(text: str) -> list[str]:
        """Keep alphanumeric chunks only to avoid accidental cross-word matches."""
        return re.findall(r"[A-Z0-9]+", text.upper())

    def _is_valid_suffix_char_group(token: str) -> bool:
        """Allowed suffix chunks: numbers or single letters (ATC spelling style)."""
        return token.isdigit() or (len(token) == 1 and token.isalpha())

    def _extract_commercial_candidates(tokens: list[str], telephony_codes: set[str]) -> set[str]:
        candidates = set()

        for idx, token in enumerate(tokens):
            # Compact form, e.g. AAL123 or DAL45A.
            if len(token) >= 4 and token[:3] in telephony_codes and token.isalnum():
                suffix = token[3:]
                if 1 <= len(suffix) <= 4 and any(ch.isdigit() for ch in suffix):
                    candidates.add(token[:3] + suffix)

            # Split form, e.g. AAL 123 or AAL 1 2 3 A.
            if len(token) == 3 and token in telephony_codes:
                if idx + 1 < len(tokens):
                    next_token = tokens[idx + 1]
                    if next_token.isalnum() and 1 <= len(next_token) <= 4 and any(ch.isdigit() for ch in next_token):
                        candidates.add(token + next_token)

                suffix_parts = []
                look_ahead_idx = idx + 1
                while look_ahead_idx < len(tokens) and len("".join(suffix_parts)) < 4:
                    part = tokens[look_ahead_idx]
                    if not _is_valid_suffix_char_group(part):
                        break
                    if len("".join(suffix_parts)) + len(part) > 4:
                        break
                    suffix_parts.append(part)
                    look_ahead_idx += 1

                suffix_joined = "".join(suffix_parts)
                if suffix_joined and any(ch.isdigit() for ch in suffix_joined):
                    candidates.add(token + suffix_joined)

        return candidates

    def _extract_ga_candidates(tokens: list[str]) -> set[str]:
        candidates = set()

        # Compact form, e.g. N12345, N1234A, N123AB.
        compact_pattern = re.compile(r"^N(?:[0-9]{1,5}|[0-9]{1,4}[A-Z]|[0-9]{1,3}[A-Z]{2})$")
        for token in tokens:
            if compact_pattern.match(token):
                candidates.add(token)

        # Split form, e.g. N 123AB.
        split_suffix_pattern = re.compile(r"^(?:[0-9]{1,5}|[0-9]{1,4}[A-Z]|[0-9]{1,3}[A-Z]{2})$")
        for idx, token in enumerate(tokens[:-1]):
            if token == "N" and split_suffix_pattern.match(tokens[idx + 1]):
                candidates.add("N" + tokens[idx + 1])

        return candidates

    # Step 1: Parse SRT blocks
    blocks = re.split(r'\n\s*\n', content.strip())
    parsed_blocks = []

    for block in blocks:
        lines = [line for line in block.splitlines() if line.strip() != ""]
        if len(lines) < 3:
            continue

        timestamp_line = lines[1].strip()
        if "-->" not in timestamp_line:
            continue

        start_str, end_str = [part.strip() for part in timestamp_line.split("-->", 1)]
        text = " ".join(lines[2:]).strip()
        text = _replace_telephony_company_names(text)

        parsed_blocks.append({
            "start_str": start_str,
            "end_str": end_str,
            "start_sec": _parse_time_to_seconds(start_str),
            "end_sec": _parse_time_to_seconds(end_str),
            "text": text,
        })

    if not parsed_blocks:
        return []

    # Step 1 (continued): Keep only alnum and spaces to preserve token boundaries.
    for block in parsed_blocks:
        block["text_cleaned"] = re.sub(r'[^A-Z0-9\s]', ' ', block["text"]).upper()

    if temporary_saving:
        temp_content = "\n\n".join(
            f"{i+1}\n{b['start_str']} --> {b['end_str']}\n{b['text_cleaned']}"
            for i, b in enumerate(parsed_blocks)
        )
        temp_path = config.TEMP_DIR / "callsigns_step1_cleaned.srt"
        with open(temp_path, 'w', encoding='utf-8') as f:
            f.write(temp_content)

    # Step 2: Build patterns and process each block + consecutive pairs.
    # Commercial airlines: 3-letter code + 1-4 alphanumeric characters (max 7 chars total)
    # with at least one digit in suffix to avoid lexical false positives.
    telephony_codes = {code.upper() for code in TELEPHONY_WORDS if len(str(code)) == 3}

    detected_callsigns = []
    seen_callsigns = set()  # For deduplication

    def _push_candidate(callsign: str, call_type: str, start_str: str, end_str: str) -> None:
        if callsign in seen_callsigns:
            return
        detected_callsigns.append({
            'start': start_str,
            'end': end_str,
            'callsign': callsign,
            'type': call_type,
        })
        seen_callsigns.add(callsign)

    # Evaluate each block alone first.
    for block in parsed_blocks:
        tokens = _tokenize_for_callsigns(block["text_cleaned"])
        for callsign in _extract_commercial_candidates(tokens, telephony_codes):
            _push_candidate(callsign, 'commercial', block["start_str"], block["end_str"])
        for callsign in _extract_ga_candidates(tokens):
            _push_candidate(callsign, 'ga', block["start_str"], block["end_str"])

    # Process consecutive pairs of blocks
    for i in range(len(parsed_blocks) - 1):
        prev_block = parsed_blocks[i]
        curr_block = parsed_blocks[i + 1]

        # Keep a separator between blocks to preserve boundaries.
        combined_text = f"{prev_block['text_cleaned']} {curr_block['text_cleaned']}"
        tokens = _tokenize_for_callsigns(combined_text)

        for callsign in _extract_commercial_candidates(tokens, telephony_codes):
            _push_candidate(callsign, 'commercial', prev_block["start_str"], curr_block["end_str"])

        for callsign in _extract_ga_candidates(tokens):
            _push_candidate(callsign, 'ga', prev_block["start_str"], curr_block["end_str"])

    # Sort by start time
    detected_callsigns.sort(key=lambda x: x['start'])

    return detected_callsigns



def format_callsigns(detected_callsigns: list) -> list:
    """
    Formats detected callsigns by converting ATC telephony callsigns to their 3-letter equivalents.
    
    For commercial airlines: looks up the telephony code in CALLSIGN_MAP to get the ICAO/IATA code.
    For GA: keeps N-number format as-is.
    
    Args:
        detected_callsigns (list): List of dicts from detect_callsigns() with 'callsign' and 'type' keys.
    
    Returns:
        list: List of dicts with same structure, but 'callsign' mapped to standard format.
              Adds 'icao_code' key for commercial airlines if mapping found.
    """
    formatted = []
    
    for item in detected_callsigns:
        callsign = item['callsign']
        call_type = item.get('type', 'unknown')
        
        mapped_item = item.copy()
        
        if call_type == 'commercial':
            # Extract the 3-letter code from the callsign
            # Callsign format: 3-letter code + 1-4 digits/letters
            code_part = callsign[:3].upper()
            fleet_part = callsign[3:]
            
            # Look up in CALLSIGN_MAP for ICAO code
            if code_part in CALLSIGN_MAP:
                icao_code = CALLSIGN_MAP[code_part]
                mapped_item['icao_code'] = icao_code
                # Formatted callsign: ICAOCODE + fleet number (e.g., "AAL123")
                mapped_item['callsign_formatted'] = icao_code + fleet_part
            else:
                mapped_item['callsign_formatted'] = callsign
        else:
            # GA callsigns remain as-is (N + pattern)
            mapped_item['callsign_formatted'] = callsign
        
        formatted.append(mapped_item)
    
    return formatted



def postprocess_srt_file(file_path: str, output_path: Optional[str] = None, temporary_saving: bool = False) -> None:
    """
    Post-processes an SRT file to clean up transcription artifacts.
    Applies joint_cut_sentences, format_transcription, and optionally detects/formats callsigns.
    
    Args:
        file_path (str): Path to input SRT file.
        output_path (str, optional): Path to save the output. If None, overwrites input file.
        temporary_saving (bool): If True, saves intermediate results to TEMP_DIR.
    """
    if output_path is None:
        output_path = file_path

    with open(file_path, 'r', encoding='utf-8') as file_obj:
        content = file_obj.read()

    # Step 1: Joint cut sentences that are likely to belong together
    content = joint_cut_sentences(content, time_diff=0.1)
    if temporary_saving:
        temp_path = config.TEMP_DIR / (Path(file_path).stem + "_temp1_merged.srt")
        with open(temp_path, 'w', encoding='utf-8') as file_obj:
            file_obj.write(content)

    # Step 2: Format transcription numbers and phonetic words
    content = format_transcription(content)
    if temporary_saving:
        temp_path = config.TEMP_DIR / (Path(file_path).stem + "_temp2_formatted.srt")
        with open(temp_path, 'w', encoding='utf-8') as file_obj:
            file_obj.write(content)

    # Step 3: Detect callsigns and format them
    detected = detect_callsigns(content, temporary_saving=temporary_saving)
    formatted_callsigns = format_callsigns(detected)
    if temporary_saving and formatted_callsigns:
        callsigns_path = config.TEMP_DIR / (Path(file_path).stem + "_callsigns.json")
        with open(callsigns_path, 'w', encoding='utf-8') as file_obj:
            json.dump(formatted_callsigns, file_obj, indent=2, ensure_ascii=False)

    # Write final output
    with open(output_path, 'w', encoding='utf-8') as file_obj:
        file_obj.write(content)
    



if __name__ == "__main__":
    file_path = config.INPUT_DIR / "transcript_20260206_054142__20260207_204454.srt"
    output_path = config.OUTPUT_DIR / "transcript_20260206_054142__20260207_204454_normalized.srt"
    postprocess_srt_file(file_path, output_path, temporary_saving=config.SAVE_INTERMEDIATE)