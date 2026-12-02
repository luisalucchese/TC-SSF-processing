# -*- coding: utf-8 -*-
"""
Created on Thu Mar 20 11:23:20 2025

Filter the stations in the same river by dist_out
The shorter the distance to the outlet, the more I keep it

@author: Luisa Lucchese
"""
import pandas as pd

basic_path_save='D:/Luisa/data/TC_stations_2025_03_19/match_stations/'
csv_filename =basic_path_save+"matched_by_name"+".csv"
df = pd.read_csv(csv_filename) 

# filter out the lakes
# lakeflag=1

df = df.loc[df["lakeflag"] != 1]

df['lowercase_name'] = df["river_name"].str.split().str[0].str.lower()

file_nolake = basic_path_save+"nolakes"+".csv"
df.to_csv(file_nolake, index=False)

#maximum distance for each river

df_min = df.loc[df.groupby("lowercase_name")["dist_out"].idxmin()]

file_dmin = basic_path_save+"dist_out_min"+".csv"
df_min.to_csv(file_dmin, index=False)
#back to QGIS, we have to check because some rivers are affluent of others 
#and we don't want to count things twice.

#filter by facc, minimum 10000 km2

# df_facc = df_min.loc[df_min["facc"] > 10000]
# file_facc = basic_path_save+"fac10000_dist_out_min"+".csv"
# df_facc.to_csv(file_facc, index=False)


# still a lot of small rivers. let's filter by HUC 4.

df_min['huc4'] = df_min["huc8"].astype(str).str[:4]


df_min_huc4 = df_min.loc[df_min.groupby("huc4")["dist_out"].idxmin()]

file_dmin = basic_path_save+"huc4_dist_out_min"+".csv"
df_min_huc4 .to_csv(file_dmin, index=False)

# max facc

df_maxf_huc4 = df_min.loc[df_min.groupby("huc4")["facc"].idxmax()]

file_fmax = basic_path_save+"huc4_facc_max"+".csv"
df_maxf_huc4 .to_csv(file_fmax, index=False)

# within those, eliminate points over 500 km distance from outlet

df_500km = df_maxf_huc4.loc[df_maxf_huc4["dist_out"] < 500000]
file_500 = basic_path_save+"huc4_facc_max_500km"+".csv"
df_500km .to_csv(file_500, index=False)
# outlets only - I like this one

# something in between

# filter by huc2 - no, too filtery

df_min['huc2'] = df_min["huc8"].astype(str).str[:2]


df_min_huc2 = df_min.loc[df_min.groupby("huc2")["dist_out"].idxmin()]

file_dmin = basic_path_save+"huc2_dist_out_min"+".csv"
df_min_huc2 .to_csv(file_dmin, index=False)


