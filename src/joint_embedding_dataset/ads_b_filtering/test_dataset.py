import numpy as np
import netCDF4 as nc

from joint_embedding_dataset.ads_b_filtering.ads_b_config import config

# Dataset analysis
with nc.Dataset(config.OUTPUT_DIR / "trajectories_test.nc", 'r') as ds:
    
    # for the 1st sample, print all variables and their values
    #for sample_index in [0, 500]:
        #print(f"Sample {sample_index}")
        #print(f"ICAO24: {ds['icao24'][sample_index]}")
        #print(f"Callsign: {ds['callsign'][sample_index]}")
        #print(f"Trajectory data shape: {ds['trajectory'][sample_index].shape}")
        #print(f"Trajectory data: {ds['trajectory'][sample_index]}")
        #print(f"Timestamps: {ds['timestamps'][sample_index]}")
    
    data = ds['trajectory'][:]
    print(f"Data shape: {data.shape}")
    print(f"Feature names: {ds['trajectory'].feature_names}")
    print(f"ICAO24 codes: {ds['icao24'][:]}")
    print(f"Callsigns: {ds['callsign'][:]}")
    print(f"Timestamps: {ds['timestamps'][:]}")
    print(f"Offset: {ds.offset}")
    print(f"Description: {ds.description}")

