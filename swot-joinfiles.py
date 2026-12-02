# -*- coding: utf-8 -*-
"""
Created on Mon Apr 21 14:18:38 2025

after processing the continent pairing, join all files into one

@author: Luisa Lucchese
"""

import os
import pandas as pd
from glob import glob


cont='sa'
input_folder = 'D:/Luisa/data/deployment_htc_2025_feb/swot_discharge/mgrs/'+cont   #
output_file  = 'D:/Luisa/data/deployment_htc_2025_feb/swot_discharge/mgrs/'+cont +'/joined_csv/'+cont+'_hlslinks.csv'    

# 2. COLLECT ALL CSV PATHS
csv_files = glob(os.path.join(input_folder, '*.csv'))

# 3. DISCOVER THE FULL SET OF COLUMNS
contfiles=0
all_cols = set()
for f in csv_files:
    try:
        contfiles=contfiles+1
        print(str(contfiles))
        print(f)
        # read only header row
        df0 = pd.read_csv(f, nrows=0)
        all_cols.update(df0.columns.tolist())
    except pd.errors.EmptyDataError:
        # skip totally empty files
        continue

# decide on a stable column order (you can re‐order here if you like)
all_cols = list(all_cols)

# 4. WRITE HEADER ROW TO OUTPUT
pd.DataFrame(columns=all_cols).to_csv(output_file, index=False)

print('first phase ok')

# 5. STREAM EACH FILE AND APPEND
contfiles2=0
for f in csv_files:
    try:
        print('reading file...')
        print(f)
        contfiles2=contfiles2+1
        print(str(contfiles2))
        df = pd.read_csv(f)
        if df.empty:
            continue   # nothing but header in this file
        # reindex so every file has exactly the same columns in the same order
        df = df.reindex(columns=all_cols)
        # append without writing the header row again
        df.to_csv(output_file, mode='a', header=False, index=False)
    except Exception as e:
        print(f"Skipped {os.path.basename(f)} due to: {e}")


