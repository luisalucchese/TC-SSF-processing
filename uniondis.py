# -*- coding: utf-8 -*-
"""
Created on Thu Mar 20 09:20:50 2025

Unite csv files for discharge

@author: Luisa Lucchese
"""

import glob
import pandas as pd

# Adjust this pattern if needed (e.g., if your files are in a subfolder or have a specific naming pattern)
csv_files = glob.glob("D:/Luisa/data/TC_stations_2025_03_19/usgs_stations_*.csv")

print(f"Found {len(csv_files)} CSV files.")

# Read and merge all CSV files
dfs = []
for file in csv_files:
    df = pd.read_csv(file)
    dfs.append(df)
    
# Combine all dataframes into one big dataframe
combined_df = pd.concat(dfs, ignore_index=True)
print(f"Total rows before deduplication: {combined_df.shape[0]}")

# Remove duplicates based on the 'station_id' column (adjust the column name if needed)
combined_df = combined_df.drop_duplicates(subset=["station_id"])
print(f"Total rows after deduplication: {combined_df.shape[0]}")

# Save the combined data to a new CSV file
combined_df.to_csv("D:/Luisa/data/TC_stations_2025_03_19/combined_stations.csv", index=False)
print("Combined CSV saved as 'combined_stations.csv'")


