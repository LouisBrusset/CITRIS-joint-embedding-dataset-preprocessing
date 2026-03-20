from pathlib import Path

import pandas as pd

path = Path(__file__).parent.parent.parent / "data" / "raw_trajectory" / "flight_log-0.csv"

df = pd.read_csv(path)
callsigns = df["callsign"].unique()
print("Unique callsigns in the dataset:")
for callsign in callsigns:
    print(callsign)