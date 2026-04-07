"""Invert telephony_to_3ltr.json mapping to create 3ltr_to_telephony.json."""

import json
from pathlib import Path

# Load the original mapping
mapping_path = Path(__file__).parent / "telephony_to_3ltr.json"
with open(mapping_path, "r", encoding="utf-8") as f:
    mapping = json.load(f)

# Invert keys and values
inverted = {v: k for k, v in mapping.items()}

# Save the inverted mapping with alphabetical sorting
output_path = Path(__file__).parent / "3ltr_to_telephony.json"
with open(output_path, "w", encoding="utf-8") as f:
    json.dump(inverted, f, indent=2, ensure_ascii=False, sort_keys=True)

print(f"Inverted mapping saved to: {output_path}")
print(f"Total entries: {len(inverted)}")
