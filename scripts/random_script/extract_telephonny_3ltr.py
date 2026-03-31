"""
Script to extract Telephony → 3LTR mapping from FAA's Aircraft Company/Telephony/Three-Letter Designator page.
The data is scraped from the HTML tables on the page, one per letter (and one for digits).
Output is a JSON file with the structure: { "telephony": "3LTR", ... }

Note:
- Sometime a compagnies has no 3LTR code, in that case we skip it. But most of the time, in those cases, there is another telephony that corresponds to the same compagny.
"""
import json
import sys
from pathlib import Path

import requests
from bs4 import BeautifulSoup


URL = "https://www.faa.gov/air_traffic/publications/atpubs/cnt_html/chap3_section_1.html"
OUTPUT_FILE = Path(__file__).parent / "data" / "telephony_to_3ltr.json"

def fetch_page(url):
    """Fetch the HTML content of the page."""
    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        return response.text
    except requests.exceptions.RequestException as e:
        print(f"Error fetching page: {e}")
        sys.exit(1)

def parse_tables(html):
    """Parse all tables on the page and return a dictionary mapping telephony to 3LTR."""
    soup = BeautifulSoup(html, 'html.parser')
    tables = soup.find_all('table')

    mapping = {}
    for table in tables:
        # Find header row: look for th or td that contains "Telephony" and "3Ltr"
        header_row = None
        rows = table.find_all('tr')
        for row in rows:
            cells = row.find_all(['th', 'td'])
            cell_texts = [cell.get_text(strip=True) for cell in cells]
            if "Telephony" in cell_texts and "3Ltr" in cell_texts:
                header_row = row
                break
        if not header_row:
            continue  # table without expected headers, skip

        # Determine indices of Telephony and 3Ltr columns
        header_cells = header_row.find_all(['th', 'td'])
        telephony_idx = None
        ltr_idx = None
        for i, cell in enumerate(header_cells):
            text = cell.get_text(strip=True)
            if text == "Telephony":
                telephony_idx = i
            elif text == "3Ltr":
                ltr_idx = i
        if telephony_idx is None or ltr_idx is None:
            continue

        # Process data rows
        for row in rows:
            # Skip header row itself
            if row == header_row:
                continue
            cells = row.find_all('td')
            if len(cells) <= max(telephony_idx, ltr_idx):
                continue  # row doesn't have enough cells, likely a separator
            telephony = cells[telephony_idx].get_text(strip=True)
            ltr = cells[ltr_idx].get_text(strip=True)
            if not telephony or not ltr:
                continue  # skip empty cells
            # Simple mapping: if duplicate telephony, warn and keep first
            if telephony in mapping:
                print(f"Warning: duplicate telephony '{telephony}' (existing 3LTR '{mapping[telephony]}', new '{ltr}'). Keeping first.")
            else:
                mapping[telephony] = ltr

    return mapping

def save_json(data, filename):
    """Save the mapping to a JSON file."""
    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"Saved {len(data)} entries to {filename}")

def main():
    html = fetch_page(URL)
    mapping = parse_tables(html)
    save_json(mapping, OUTPUT_FILE)

if __name__ == "__main__":
    main()