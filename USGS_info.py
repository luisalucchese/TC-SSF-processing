# -*- coding: utf-8 -*-
"""
Created on Thu Mar 20 09:42:59 2025

Get more information about specific stations

@author: Luisa Lucchese
"""


import requests
import pandas as pd
from datetime import datetime
import numpy as np


#mock data for test
#station_id="2428400"
start_date = "2023-01-01"
end_date   = "2023-01-02"
basic_path_save='D:/Luisa/data/TC_stations_2025_03_19/match_stations/'
parameter_code = "00060"  # USGS parameter code for discharge
#str_test = "Alabama River"
csv_filename =basic_path_save+'stations_005deg_sword.csv'
df = pd.read_csv(csv_filename) 

base_url = "https://waterservices.usgs.gov/nwis/dv/"

df_matches=pd.DataFrame()
df_notmatches=pd.DataFrame()

for irow,row in df.iterrows():
    station_id=str(int(row['station_id'])).zfill(8)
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
            # Get unit info (if available) #sourceInfo, siteName, inside of  timeSeries, 0
            sitename = ts.get("sourceInfo", {}).get("siteName")
            
            # Get HUC info (sub-basin, 8 digits)
            siteprop=ts.get("sourceInfo", {}).get("siteProperty",{})
            #siteprop[1]['value']
            if siteprop[1]['name'] == 'hucCd':
                row['huc8']=siteprop[1]['value']
            else:
                print('huc problems')
            
            first_word_1 = sitename.split()[0].lower()
            first_word_2 = row["river_name"].split()[0].lower()
            if first_word_1 == first_word_2:
                # we save the station
                df_matches = pd.concat([df_matches, row.to_frame().T], ignore_index=True)
                print(first_word_2)
            else:
                df_notmatches = pd.concat([df_notmatches, row.to_frame().T], ignore_index=True)
    
    else:
        print(response.status_code)

file_matches = basic_path_save+"matched_by_name"+".csv"
df_matches.to_csv(file_matches, index=False)

file_notmatches = basic_path_save+"NOTmatched_by_name"+".csv"
df_notmatches.to_csv(file_notmatches, index=False)



