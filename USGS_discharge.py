# -*- coding: utf-8 -*-
"""
Created on Wed Mar 19 10:57:32 2025

Consult USGS API to get data from each station with daily discharge,
and save the discharge data.

@author: Luisa Lucchese
"""

import requests
import pandas as pd
from datetime import datetime
import numpy as np

# --- Parameters ---
parameter_code = "00060"  # USGS parameter code for discharge

# Date range to check for available daily discharge values
#values for station retrieval only
start_date_mock = "2023-01-01"
end_date_mock   = "2023-01-02"
#values for discharge retrieval
start_date_ret = "2013-01-01"
end_date_ret   = "2025-03-18"
# basic path where to save stuff
basic_path_save='D:/Luisa/data/TC_stations_2025_03_19/'


#state_loop='NC'
# Define a bounding box: "minLon,minLat,maxLon,maxLat"
#bbox = "-125,24,-66,50"  
#bbox = "-94,24,-66,50"  #nothing I want is west of Missouri

#states_loopthorugh=["VA","WV","MD","NJ","NY","CT","RI","MA","VT","NH","ME","PA"]

#states_loopthorugh=["AL","LA","MS","TN","KY","OH"]
#states_loopthrough = ["TX", "MO", "OK", "AR", "KS", "IL", "IN", "MI", "IA", "WI", "MN"]
states_loopthrough = [
    "AL", "LA", "MS", "TN", "KY", "OH", "FL", "GA", "SC", "NC", "VA", "WV",
    "DE", "MD", "NJ", "NY", "CT", "RI", "MA", "VT", "NH", "ME", "PA", "TX",
    "MO", "OK", "AR", "KS", "IL", "IN", "MI", "IA", "WI", "MN"
]


# --------------------------
# Florida bounding boxes:
# Florida roughly spans:
#   Longitude: -87.63 (west) to -80.03 (east)
#   Latitude:  24.396308 (south) to 31.0 (north)
# We need to restrict the width to ~1.1 degrees per box.

# Florida bounding boxes:
fl_bboxes = [
    "-87.63,24.396308,-86.53,31.0",
    "-86.53,24.396308,-85.43,31.0",
    "-85.43,24.396308,-84.33,31.0",
    "-84.33,24.396308,-83.23,31.0",
    "-83.23,24.396308,-82.13,31.0",
    "-82.13,24.396308,-81.03,31.0",
    "-81.03,24.396308,-80.03,31.0"
]

# Georgia bounding boxes:
ga_bboxes = [
    "-85.61,30.36,-84.51,35.0",
    "-84.51,30.36,-83.41,35.0",
    "-83.41,30.36,-82.31,35.0",
    "-82.31,30.36,-81.21,35.0",
    "-81.21,30.36,-80.84,35.0"
]

# South Carolina bounding boxes:
sc_bboxes = [
    "-83.36,32.03,-82.26,35.21",
    "-82.26,32.03,-81.16,35.21",
    "-81.16,32.03,-80.06,35.21",
    "-80.06,32.03,-78.96,35.21",
    "-78.96,32.03,-78.54,35.21"
]

# North Carolina bounding boxes:
nc_bboxes = [
    "-84.32,33.84,-83.22,36.59",
    "-83.22,33.84,-82.12,36.59",
    "-82.12,33.84,-81.02,36.59",
    "-81.02,33.84,-79.92,36.59",
    "-79.92,33.84,-78.82,36.59",
    "-78.82,33.84,-77.72,36.59",
    "-77.72,33.84,-76.62,36.59",
    "-76.62,33.84,-75.52,36.59",
    "-75.52,33.84,-75.46,36.59"
]

# Virginia bounding boxes:
va_bboxes = [
    "-83.67,36.54,-82.57,39.47",
    "-82.57,36.54,-81.47,39.47",
    "-81.47,36.54,-80.37,39.47",
    "-80.37,36.54,-79.27,39.47",
    "-79.27,36.54,-78.17,39.47",
    "-78.17,36.54,-77.07,39.47",
    "-77.07,36.54,-75.97,39.47",
    "-75.97,36.54,-75.24,39.47"
]

# West Virginia bounding boxes:
wv_bboxes = [
    "-82.64,37.2,-81.54,40.64",
    "-81.54,37.2,-80.44,40.64",
    "-80.44,37.2,-79.34,40.64",
    "-79.34,37.2,-78.24,40.64",
    "-78.24,37.2,-77.72,40.64"
]

# Delaware bounding boxes:
de_bboxes = [
    "-75.79,38.45,-75.05,39.84"
]

# Maryland bounding boxes:
md_bboxes = [
    "-79.49,37.91,-78.39,39.72",
    "-78.39,37.91,-77.29,39.72",
    "-77.29,37.91,-76.19,39.72",
    "-76.19,37.91,-75.09,39.72",
    "-75.09,37.91,-74.04,39.72"
]

# New Jersey bounding boxes:
nj_bboxes = [
    "-75.56,38.93,-74.46,41.36",
    "-74.46,38.93,-73.92,41.36"
]

# New York bounding boxes:
ny_bboxes = [
    "-79.76,40.49,-78.66,45.01",
    "-78.66,40.49,-77.56,45.01",
    "-77.56,40.49,-76.46,45.01",
    "-76.46,40.49,-75.36,45.01",
    "-75.36,40.49,-74.26,45.01",
    "-74.26,40.49,-73.16,45.01",
    "-73.16,40.49,-72.06,45.01",
    "-72.06,40.49,-71.85,45.01"
]

# Connecticut bounding boxes:
ct_bboxes = [
    "-73.73,40.98,-72.63,42.05",
    "-72.63,40.98,-71.79,42.05"
]

# Rhode Island bounding boxes:
ri_bboxes = [
    "-71.91,41.1463,-71.12,42.0188"
]

# Massachusetts bounding boxes:
ma_bboxes = [
    "-73.50,41.24,-72.40,42.88",
    "-72.40,41.24,-71.30,42.88",
    "-71.30,41.24,-70.20,42.88",
    "-70.20,41.24,-69.92,42.88"
]

# Vermont bounding boxes:
vt_bboxes = [
    "-73.44,42.73,-72.34,45.01",
    "-72.34,42.73,-71.46,45.01"
]

# New Hampshire bounding boxes:
nh_bboxes = [
    "-72.56,42.7,-71.46,45.31",
    "-71.46,42.7,-70.55,45.31"
]

# Maine bounding boxes:
me_bboxes = [
    "-71.08,42.96,-69.98,47.46",
    "-69.98,42.96,-68.88,47.46",
    "-68.88,42.96,-67.78,47.46",
    "-67.78,42.96,-66.95,47.46"
]

# Pennsylvania bounding boxes:
pa_bboxes = [
    "-80.52,39.72,-79.42,42.27",
    "-79.42,39.72,-78.32,42.27",
    "-78.32,39.72,-77.22,42.27",
    "-77.22,39.72,-76.12,42.27",
    "-76.12,39.72,-75.02,42.27",
    "-75.02,39.72,-74.70,42.27"
]


# states a little more to the west
# Alabama bounding boxes:
al_bboxes = [
    "-88.47,30.14,-87.37,35.0",
    "-87.37,30.14,-86.27,35.0",
    "-86.27,30.14,-85.17,35.0",
    "-85.17,30.14,-84.89,35.0"
]

# Louisiana bounding boxes:
la_bboxes = [
    "-94.04,28.93,-92.94,33.02",
    "-92.94,28.93,-91.84,33.02",
    "-91.84,28.93,-90.74,33.02",
    "-90.74,28.93,-89.64,33.02",
    "-89.64,28.93,-88.81,33.02"
]

# Mississippi bounding boxes:
ms_bboxes = [
    "-91.65,30.17,-90.55,34.99",
    "-90.55,30.17,-89.45,34.99",
    "-89.45,30.17,-88.35,34.99",
    "-88.35,30.17,-88.10,34.99"
]

# Tennessee bounding boxes:
tn_bboxes = [
    "-90.31,34.98,-89.21,36.68",
    "-89.21,34.98,-88.11,36.68",
    "-88.11,34.98,-87.01,36.68",
    "-87.01,34.98,-85.91,36.68",
    "-85.91,34.98,-84.81,36.68",
    "-84.81,34.98,-83.71,36.68",
    "-83.71,34.98,-82.61,36.68",
    "-82.61,34.98,-81.65,36.68"
]

# Kentucky bounding boxes:
ky_bboxes = [
    "-89.57,36.5,-88.47,39.15",
    "-88.47,36.5,-87.37,39.15",
    "-87.37,36.5,-86.27,39.15",
    "-86.27,36.5,-85.17,39.15",
    "-85.17,36.5,-84.07,39.15",
    "-84.07,36.5,-82.97,39.15",
    "-82.97,36.5,-81.96,39.15"
]

# Ohio bounding boxes:
oh_bboxes = [
    "-84.82,38.4,-83.72,41.98",
    "-83.72,38.4,-82.62,41.98",
    "-82.62,38.4,-81.52,41.98",
    "-81.52,38.4,-80.52,41.98"
]


# Texas bounding boxes:
tx_bboxes = [
    "-106.65,25.84,-105.55,36.5",
    "-105.55,25.84,-104.45,36.5",
    "-104.45,25.84,-103.35,36.5",
    "-103.35,25.84,-102.25,36.5",
    "-102.25,25.84,-101.15,36.5",
    "-101.15,25.84,-100.05,36.5",
    "-100.05,25.84,-98.95,36.5",
    "-98.95,25.84,-97.85,36.5",
    "-97.85,25.84,-96.75,36.5",
    "-96.75,25.84,-95.65,36.5",
    "-95.65,25.84,-94.55,36.5",
    "-94.55,25.84,-93.51,36.5"
]

# Missouri bounding boxes:
mo_bboxes = [
    "-95.77,36.0,-94.67,40.61",
    "-94.67,36.0,-93.57,40.61",
    "-93.57,36.0,-92.47,40.61",
    "-92.47,36.0,-91.37,40.61",
    "-91.37,36.0,-90.27,40.61",
    "-90.27,36.0,-89.17,40.61",
    "-89.17,36.0,-89.09,40.61"
]

# Oklahoma bounding boxes:
ok_bboxes = [
    "-103.0,33.62,-101.9,37.0",
    "-101.9,33.62,-100.8,37.0",
    "-100.8,33.62,-99.7,37.0",
    "-99.7,33.62,-98.6,37.0",
    "-98.6,33.62,-97.5,37.0",
    "-97.5,33.62,-96.4,37.0",
    "-96.4,33.62,-95.3,37.0",
    "-95.3,33.62,-94.43,37.0"
]

# Arkansas bounding boxes:
ar_bboxes = [
    "-94.62,33.0,-93.52,36.5",
    "-93.52,33.0,-92.42,36.5",
    "-92.42,33.0,-91.32,36.5",
    "-91.32,33.0,-90.22,36.5",
    "-90.22,33.0,-89.64,36.5"
]

# Kansas bounding boxes:
ks_bboxes = [
    "-102.05,36.99,-100.95,40.0",
    "-100.95,36.99,-99.85,40.0",
    "-99.85,36.99,-98.75,40.0",
    "-98.75,36.99,-97.65,40.0",
    "-97.65,36.99,-96.55,40.0",
    "-96.55,36.99,-95.45,40.0",
    "-95.45,36.99,-94.61,40.0"
]

# Illinois bounding boxes:
il_bboxes = [
    "-91.51,36.98,-90.41,42.5",
    "-90.41,36.98,-89.31,42.5",
    "-89.31,36.98,-88.21,42.5",
    "-88.21,36.98,-87.5,42.5"
]

# Indiana bounding boxes:
in_bboxes = [
    "-88.1,37.77,-87.0,41.76",
    "-87.0,37.77,-85.9,41.76",
    "-85.9,37.77,-84.78,41.76"
]

# Michigan bounding boxes (Lower Peninsula):
mi_bboxes = [
    "-90.42,41.7,-89.32,45.0",
    "-89.32,41.7,-88.22,45.0",
    "-88.22,41.7,-87.12,45.0",
    "-87.12,41.7,-86.02,45.0",
    "-86.02,41.7,-84.92,45.0",
    "-84.92,41.7,-83.82,45.0",
    "-83.82,41.7,-82.72,45.0",
    "-82.72,41.7,-82.41,45.0"
]

# Iowa bounding boxes:
ia_bboxes = [
    "-96.64,40.38,-95.54,43.5",
    "-95.54,40.38,-94.44,43.5",
    "-94.44,40.38,-93.34,43.5",
    "-93.34,40.38,-92.24,43.5",
    "-92.24,40.38,-91.14,43.5",
    "-91.14,40.38,-90.14,43.5"
]

# Wisconsin bounding boxes:
wi_bboxes = [
    "-92.89,42.49,-91.79,47.08",
    "-91.79,42.49,-90.69,47.08",
    "-90.69,42.49,-89.59,47.08",
    "-89.59,42.49,-88.49,47.08",
    "-88.49,42.49,-87.47,47.08"
]

# Minnesota bounding boxes:
mn_bboxes = [
    "-97.24,43.5,-96.14,49.38",
    "-96.14,43.5,-95.04,49.38",
    "-95.04,43.5,-93.94,49.38",
    "-93.94,43.5,-92.84,49.38",
    "-92.84,43.5,-91.74,49.38",
    "-91.74,43.5,-90.64,49.38",
    "-90.64,43.5,-89.48,49.38"
]

# Construct the dictionary with state initials as keys and lists of bounding box strings as values
bbox_dict = {
    "AL": al_bboxes,
    "LA": la_bboxes,
    "MS": ms_bboxes,
    "TN": tn_bboxes,
    "KY": ky_bboxes,
    "OH": oh_bboxes,
    "FL": fl_bboxes,
    "GA": ga_bboxes,
    "SC": sc_bboxes,
    "NC": nc_bboxes,
    "VA": va_bboxes,
    "WV": wv_bboxes,
    "DE": de_bboxes,
    "MD": md_bboxes,
    "NJ": nj_bboxes,
    "NY": ny_bboxes,
    "CT": ct_bboxes,
    "RI": ri_bboxes,
    "MA": ma_bboxes,
    "VT": vt_bboxes,
    "NH": nh_bboxes,
    "ME": me_bboxes,
    "PA": pa_bboxes,
    "TX": tx_bboxes,
    "MO": mo_bboxes,
    "OK": ok_bboxes,
    "AR": ar_bboxes,
    "KS": ks_bboxes,
    "IL": il_bboxes,
    "IN": in_bboxes,
    "MI": mi_bboxes,
    "IA": ia_bboxes,
    "WI": wi_bboxes,
    "MN": mn_bboxes
}

# Create a DataFrame with each state as a column; each row contains one bounding box string.
bbox_df = pd.DataFrame({state: pd.Series(boxes) for state, boxes in bbox_dict.items()})
#print(bbox_df)

#print(bbox_df)

for state_loop in states_loopthrough:
    print(state_loop)

    state_bboxes=bbox_df[state_loop]
    #bbox=fl_bboxes[0]
    
    # --- Function to get station metadata ---
    def get_station_list(start_date, end_date, bbox, parameter_code):
        base_url = "https://waterservices.usgs.gov/nwis/dv/"
        params = {
            "format": "json",
            "startDT": start_date,
            "endDT": end_date,
            "parameterCd": parameter_code,
            "bBox": bbox,
            "siteStatus": "all",
            "siteType": "ST"
        }
        print("Requesting station metadata...")
        response = requests.get(base_url, params=params)
        if response.status_code == 200:
            data_json = response.json()
            station_list = []
            # Loop through each time series in the JSON response
            for ts in data_json.get("value", {}).get("timeSeries", []):
                # Extract station id (from the first siteCode entry)
                site_codes = ts.get("sourceInfo", {}).get("siteCode", [])
                station_id = site_codes[0].get("value") if site_codes else None
                # Extract geographic coordinates
                geog = ts.get("sourceInfo", {}).get("geoLocation", {}).get("geogLocation", {})
                lat = geog.get("latitude")
                lon = geog.get("longitude")
                if station_id and lat and lon:
                    station_list.append({
                        "station_id": station_id,
                        "latitude": lat,
                        "longitude": lon
                    })
            print(f"Found {len(station_list)} stations with daily discharge data.")
            return station_list
        else:
            print(f"Error retrieving station metadata: HTTP {response.status_code}")
            return response
    
    # --- Function to get discharge data for a given station ---
    def get_discharge_data(station_id, start_date, end_date, parameter_code):
        base_url = "https://waterservices.usgs.gov/nwis/dv/"
        params = {
            "format": "json",
            "sites": station_id,
            "startDT": start_date,
            "endDT": end_date,
            "parameterCd": parameter_code,
            "siteStatus": "all",
            "siteType": "ST"
        }
        response = requests.get(base_url, params=params)
        if response.status_code == 200:
            data_json = response.json()
            data_list = []
            time_series = data_json.get("value", {}).get("timeSeries", [])
            for ts in time_series:
                # Get unit info (if available)
                unit = ts.get("variable", {}).get("unit", {}).get("unitCode")
                # Sometimes the "values" list may be empty or not in the expected position
                try:
                    values = ts.get("values", [])[0].get("value", [])
                except (IndexError, AttributeError):
                    values = []
                for val in values:
                    date = val.get("dateTime")
                    value = val.get("value")
                    data_list.append({
                        "date": date,
                        "discharge": value,
                        "unit": unit
                    })
            return data_list
        else:
            print(f"Error retrieving data for station {station_id}: HTTP {response.status_code}")
            return []
    
    # --- Main Script ---
    if __name__ == "__main__":
        # Step 1: Retrieve station metadata
        #uncomment below for discharge 
# =============================================================================
#         stations_df=pd.DataFrame(columns=['station_id','latitude','longitude'])
#         for bbox in state_bboxes:
#             if isinstance(bbox, str):
#                 
#                 stations = get_station_list(start_date_mock, end_date_mock, bbox, parameter_code)
#              
#                 # Save station metadata to CSV
#                 if not stations: # in case there are no stations in the area
#                     pass
#                 else:
#                     stations_df_loop = pd.DataFrame(stations)
#                     stations_df=pd.merge(stations_df, stations_df_loop,on=['station_id','latitude','longitude'], how='outer')
#                     #stations_metadata_file = basic_path_save+"usgs_stations_"+state_loop+".csv"
#                     
#                     #Download discharge data for each station
#                     for station in stations:
#                         station_id = station["station_id"]
#                         print(f"\nProcessing station: {station_id}")
#                         discharge_data = get_discharge_data(station_id, start_date_ret, end_date_ret, parameter_code)
#                         if discharge_data:
#                             df = pd.DataFrame(discharge_data)
#                             filename = basic_path_save+'discharge/'+f"{station_id}.csv"
#                             df.to_csv(filename, index=False)
#                             print(f"Saved discharge data for {station_id} to {filename}")
#                         else:
#                             print(f"No discharge data found for station {station_id}")
#             
#         stations_metadata_file = basic_path_save+"usgs_stations_"+state_loop+".csv"
#         stations_df.to_csv(stations_metadata_file, index=False)
#         print(f"Saved station metadata to {stations_metadata_file}")
# =============================================================================
    
        
        #below is turbidity retrieval
        turb_stations_df=pd.DataFrame(columns=['station_id','latitude','longitude'])
        for bbox in state_bboxes:
            if isinstance(bbox, str):
                turb_param="63680"
                turbidity_stations = get_station_list(start_date_mock, end_date_mock, bbox, turb_param)
                if not turbidity_stations: # in case there are no stations in the area
                      pass
                else:
                     turb_stations_df_loop = pd.DataFrame(turbidity_stations)
                     turb_stations_df=pd.merge(turb_stations_df, turb_stations_df_loop,on=['station_id','latitude','longitude'], how='outer')
                     #Download discharge data for each station
                     for tstation in turbidity_stations:
                         station_id = tstation["station_id"]
                         print(f"\nProcessing turb station: {station_id}")
                         turb_data = get_discharge_data(station_id, start_date_ret, end_date_ret, turb_param)
                         if turb_data:
                             dft = pd.DataFrame(turb_data)
                             filename = basic_path_save+'turbidity/bystation/'+f"{station_id}.csv"
                             dft.to_csv(filename, index=False)
                             print(f"Saved turb data for {station_id} to {filename}")
                         else:
                             print(f"No turb data found for station {station_id}")        
        turb_stations_metadata_file = basic_path_save+"/turbidity/usgs_turb_stations_"+state_loop+".csv"
        turb_stations_df.to_csv(turb_stations_metadata_file, index=False)
        print(f"Saved turbidity station metadata to {turb_stations_metadata_file}")
    
