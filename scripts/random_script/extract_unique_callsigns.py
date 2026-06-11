# Stadard library imports
from pathlib import Path
import sys

# Third-party imports
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from joint_embedding_dataset.paths import DATASET_ROOT

def find_unique_callsigns_one_csv(path):
    df = pd.read_csv(path)
    return set(df['callsign'].unique())

def find_unique_callsigns(paths):
    unique_callsigns = set()
    for path in paths:
        callsigns = find_unique_callsigns_one_csv(path)
        unique_callsigns.update(callsigns)
    return unique_callsigns


if __name__ == "__main__":

    dir = DATASET_ROOT / "adsb"
    paths = [
        dir / f"flight_log-{i}.csv"
        for i in range(0, 9)
    ]

    unique_callsigns = find_unique_callsigns(paths)
    print(unique_callsigns)
    print(f"Unique callsigns: {len(unique_callsigns)}")

    # store the unique callsigns in a text file
    with open(Path(__file__).parent / "data/unique_callsigns.txt", 'w') as f:
        i = 0
        for callsign in list(unique_callsigns):
            if type(callsign) is not float:  # ignore NaN values
                #print(callsign)
                # delete space in callsign
                callsign = callsign.replace(" ", "")
                f.write(f"{callsign}\n")
                i += 1
    print(f"Unique callsigns written to file: {i}")
    print(f"Normal if number of unique callsigns is the same as number of lines in the file plus 1: {i} == {len(unique_callsigns)} - 1")
    print(f"Because there is one NaN value in the unique callsigns set, which is ignored when writing to file.")
