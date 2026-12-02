# -*- coding: utf-8 -*-
"""
Created on Fri Mar 21 08:28:26 2025

Create the json with the links, new matchup version.
Also save the point coordinates to a csv file
and to a json 


@author: Luisa Lucchese
"""

import pandas as pd
import json
import os
from datetime import datetime, timedelta

#
path_outp = 'D:\Luisa\data\deployment_htc_2025_feb\swot_discharge\mgrs\sa\joined_csv'#'D:/Luisa/data/TC_stations_2025_03_19/HLS_links/'

# Define the output folder for the coordinates (CSV and JSON)
save_csv = r"D:\Luisa\data\globalrun_2025_03_11\coords\csv"
save_json = r"D:\Luisa\data\globalrun_2025_03_11\coords\json"

# Construct file paths
csv_file = os.path.join(path_outp, "sa_hlslinks.csv") 
json_folder = os.path.join(path_outp, "filtered_json")
filename='HLSlinks_sa.json'

# Define the station id to filter by
#station_id = 2035000
# loop through all

# Create the output folder if it doesn't exist
#os.makedirs(json_folder, exist_ok=True)

# Read the CSV into a DataFrame
df = pd.read_csv(csv_file)

# Function to convert timestamp-like values into a datetime object
swot_ts = datetime(2000, 1, 1)
def convert_time(timestamp):
    try:
        timestamp = int(timestamp)  # Ensure it's an integer
        dt = swot_ts + timedelta(seconds=timestamp)  # Convert to datetime
        return dt
    except:
        return None  # Handle errors gracefully
# ensure date columns are datetimes
df["datetime"] =df["time"].apply(convert_time)
df['Date_pddt'] = pd.to_datetime(df['datetime'])
def doytime(fname):
    part = fname.split('.')[3]     #
    yyyydoy = part[:7]             
    date_obj = datetime.strptime(yyyydoy, "%Y%j").date()
    #print(date_obj)  
    return pd.Timestamp(date_obj)

df['hls_date']  = df['hls_name'].apply(doytime)

# sort so that .iloc[0] really is your “first” preference
# you can add other sort keys here if you have a timestamp or priority column
df = df.sort_values(by=['x', 'y', 'Date_pddt', 'hls_date'])

def pick_one(group):
    # find rows with exact match between hls_date and Date_pddt
    same_day = group[group['hls_date'] == group.name[1]]
    if not same_day.empty:
        return same_day.iloc[0]
    # otherwise just take the first row in this group
    return group.iloc[0]

# apply and drop the group indices
result = (
    df
    .groupby(['x', 'y', 'Date_pddt'], group_keys=False)
    .apply(pick_one)
    .reset_index(drop=True)
)



# Drop duplicate rows based on hls_name
df_unique_names = df.drop_duplicates(subset='hls_name')

# Drop duplicate rows based on hls_date (if there are multiple observations in the same day)
df_final = df.drop_duplicates(subset='hls_date')

# Extract the remaining HLS URLs into a list (ignoring missing values)
hls_links = df_final['hls_url'].dropna().tolist()

output_file = os.path.join(json_folder, filename)
    
# Save the list of URLs to the JSON file
with open(output_file, 'w') as f:
    json.dump(hls_links, f, indent=4)
print(f"Filtered HLS links saved to {output_file}")

# Extract unique coordinates from the filtered station dataframe (df_station from the previous code)
coords_df = df[['y', 'x']].drop_duplicates()
coords_df = coords_df.rename(columns={'y': 'lat', 'x': 'lon'})

# Define the output file paths
filename = f"coords_sa.csv"
csv_coords_file = os.path.join(save_csv, filename)
filename = f"coords_sa.json"
json_coords_file = os.path.join(save_json, filename)

# Save the coordinates to a CSV file with columns "lat" and "lon"
coords_df.to_csv(csv_coords_file, index=False)
print(f"Coordinates CSV saved to: {csv_coords_file}")

# Convert each row into the string format "lat,lon" and collect them into a list
coords_list = coords_df.apply(lambda row: f"{row['lat']},{row['lon']}", axis=1).tolist()

# Save the list of coordinate strings to a JSON file
with open(json_coords_file, 'w') as json_file:
    json.dump(coords_list, json_file, indent=4)
print(f"Coordinates JSON saved to: {json_coords_file}")
    
    # list to use in bash 
    #print(" ".join(map(lambda x: str(int(x)).zfill(8), df_unique_stationids)))



