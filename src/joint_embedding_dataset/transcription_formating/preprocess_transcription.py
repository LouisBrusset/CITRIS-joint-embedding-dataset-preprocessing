import re

# Mapping of phonetic words (case-insensitive) to their letter/digit equivalents
PHONETIC_MAP = {
    # Letters (NATO phonetic alphabet with common variants)
    "alfa": "A", "alpha": "A",
    "bravo": "B",
    "charlie": "C",
    "delta": "D",
    "echo": "E",
    "foxtrot": "F",
    "golf": "G",
    "hotel": "H",
    "india": "I",
    "juliett": "J", "juliet": "J",
    "kilo": "K",
    "lima": "L",
    "mike": "M",
    "november": "N",
    "oscar": "O",
    "papa": "P",
    "quebec": "Q",
    "romeo": "R",
    "sierra": "S",
    "tango": "T",
    "uniform": "U",
    "victor": "V",
    "whiskey": "W", "whisky": "W",
    "xray": "X", "x-ray": "X",
    "yankee": "Y",
    "zulu": "Z",
    # Numbers (standard and aviation variants)
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "niner": "9",   # aviation "nine"
    "tree": "3",    # sometimes used for clarity
    "fower": "4",   # variant
    "fife": "5",    # variant
    "eleven": "11",
    "twelve": "12",
    "elevan": "11", # sometimes used for 11
    "twelv": "12",  # sometimes used for 12
    "thirteen": "13", # sometimes used for 13
    "fourteen": "14", # sometimes used for 14
    "fifteen": "15", # sometimes used for 15
    "sixteen": "16", # sometimes used for 16
    "seventeen": "17", # sometimes used for 17
    "eighteen": "18", # sometimes used for 18
    "nineteen": "19", # sometimes used for 19
    "twenty": "20", # sometimes used for 20
    "thirty": "30", # sometimes used for 30
    "forty": "40",  # sometimes used for 40
    "fifty": "50",  # sometimes used for 50
    "sixty": "60",  # sometimes used for 60
    "seventy": "70", # sometimes used for 70
    "eighty": "80",  # sometimes used for 80
    "ninety": "90",  # sometimes used for 90
    "hundred": "100", # sometimes used for 100
    "thousand": "1000", # sometimes used for 1000
}

# Set of phonetic words for fast lookup (lowercase)
PHONETIC_WORDS = set(PHONETIC_MAP.keys())

def normalize_phonetic(text):
    """
    Replace sequences of spoken phonetic alphabet words and number words
    with their concatenated alphanumeric representation.

    Example:
    >>> normalize_phonetic("the aircraft charlie Bravo six one three four is climbing")
    "the aircraft CB6134 is climbing"
    """
    # Tokenize: split into words (alphanumeric sequences) and non-word punctuation
    # This regex captures words as sequences of letters/digits, and punctuation as separate tokens.
    tokens = re.findall(r"\w+|[^\w\s]", text)

    result_tokens = []
    i = 0
    while i < len(tokens):
        token = tokens[i]
        # Check if current token is a phonetic word (case-insensitive)
        if token.lower() in PHONETIC_WORDS:
            # Start of a potential phonetic sequence
            seq_tokens = []
            while i < len(tokens) and tokens[i].lower() in PHONETIC_WORDS:
                seq_tokens.append(tokens[i])
                i += 1
            # Convert the sequence to a single alphanumeric string
            combined = ''.join(PHONETIC_MAP[tok.lower()] for tok in seq_tokens)
            result_tokens.append(combined)
        else:
            # Not a phonetic word, keep as is
            result_tokens.append(token)
            i += 1

    # Join tokens back into a string. We need to insert spaces between words
    # but not before punctuation. A simple heuristic: add space before tokens
    # that are alphanumeric and not preceded by punctuation, etc.
    # For simplicity, we join with a space and then clean up extra spaces around punctuation.
    joined = ' '.join(result_tokens)
    # Remove spaces before punctuation (e.g., "word ," -> "word,")
    joined = re.sub(r'\s+([^\w\s])', r'\1', joined)
    return joined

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
            r'\b[A-Z]{2,4}\d{1,4}\b',           # e.g., BA123, DLH4567
            r'\b[A-Z]\d{3,5}\b',                 # e.g., N12345
            r'\b[A-Z]{2}\d{1,4}[A-Z]?\b',        # e.g., AB123C
        ]

    normalized = normalize_phonetic(text)
    for pattern in patterns:
        match = re.search(pattern, normalized, re.IGNORECASE)
        if match:
            return match.group(0).upper()  # return uppercase for consistency
    return None

# Example usage
if __name__ == "__main__":
    # Test the functions
    sample_text = "the aircraft charlie Bravo six one three four is climbing to flight level three two zero"
    print("Original:", sample_text)
    normalized = normalize_phonetic(sample_text)
    print("Normalized:", normalized)
    callsign = extract_callsign(sample_text)
    print("Extracted callsign:", callsign)

    # Another example with punctuation
    sample2 = "Contact, charlie bravo six one three four, on frequency one two three point four five."
    print("\nOriginal:", sample2)
    normalized2 = normalize_phonetic(sample2)
    print("Normalized:", normalized2)
    callsign2 = extract_callsign(sample2)
    print("Extracted callsign:", callsign2)