# -*- coding: utf-8 -*-
"""
Adapted to compare TC vs Non-TC precipitation and sediment yield per cluster.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from station_clusters import scatter_per_cluster_nolines_2data

# ═══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION — update these paths to match your machine
# ═══════════════════════════════════════════════════════════════════════════════
csvfilepath_area   = "D:/TC_project/data/TC_prec_2025_10_14/basin_data/basinareas.csv"
csvfilepath_precnon = "D:/TC_project/data/TC_prec_2025_10_14/nontcs_QSSCpred_yield/nontc_eventsstations.csv"
csvfilepath_prectc  = "D:/TC_project/data/TC_prec_2025_10_14/tcs_QSSCpred_yield/tc_eventsstations.csv"

plot_folder = "D:/TC_project/data/TC_prec_2025_10_14/figs/general-excess-fix-nolines"

# ═══════════════════════════════════════════════════════════════════════════════
# COLUMN-NAME MAP
# ═══════════════════════════════════════════════════════════════════════════════
COL_YIELDTC      = 'tcyield'
COL_YIELDNON     = 'nontcyield'
COL_TOTALYIELD   = 'totalyield'
COL_PREC_MM      = 'precsumkm2'
COL_PREC_XKM2    = 'prec_xkm2'
COL_YIELD_KM2    = 'yield_divkm2'   # Standardized column name for both datasets

# ═══════════════════════════════════════════════════════════════════════════════
# HELPER: Load, merge, and clean a dataset (TC or Non-TC)
# ═══════════════════════════════════════════════════════════════════════════════
def load_and_prep(csv_path, df_areas, yield_col):
    df_prec = pd.read_csv(csv_path)
    df = df_areas.merge(df_prec, on='station_id', how='inner')
    
    # Filter low yields
    df = df[df[COL_TOTALYIELD] > 0.1]
    df = df[df[yield_col] > 0.1]
    
    # Derived columns
    df[COL_PREC_XKM2] = df['area_km2_x'] * df[COL_PREC_MM]
    df[COL_YIELD_KM2] = df[yield_col] / df['area_km2_x']
    
    # Remove extreme outliers
    df = df[df[COL_YIELD_KM2] < 100]
    df = df[df['station_id'] != 2313250]
    return df

# ═══════════════════════════════════════════════════════════════════════════════
# LOAD & MERGE BOTH DATASETS
# ═══════════════════════════════════════════════════════════════════════════════
os.makedirs(plot_folder, exist_ok=True)

df_areas_km2 = pd.read_csv(csvfilepath_area)
df_areas_km2['station_id_str'] = df_areas_km2['layer'].astype(str).str.slice(-8)
df_areas_km2['station_id'] = df_areas_km2['station_id_str'].astype(int)

df_nontc = load_and_prep(csvfilepath_precnon, df_areas_km2, COL_YIELDNON)
df_tc    = load_and_prep(csvfilepath_prectc,  df_areas_km2, COL_YIELDTC)

# ═══════════════════════════════════════════════════════════════════════════════
# COMPARISON PLOT — Per-Cluster Scatter (TC vs. Non-TC)
# ═══════════════════════════════════════════════════════════════════════════════
fig, axes = scatter_per_cluster_nolines_2data(
    df1=df_nontc,
    df2=df_tc,
    xcol=COL_PREC_MM,
    ycol=COL_YIELD_KM2,
    labels=('Non-TC', 'TC'),
    colors=('#1f77b4', '#ff7f0e'),   # Blue for Non-TC, Orange for TC
    xlabel='Precipitation (mm/km²)',
    ylabel='Excess Sediment Yield (tons/km²)',
    suptitle='TC vs. Non-TC: Precipitation vs. Sediment Yield by Region',
)

plt.savefig(
    os.path.join(plot_folder, 'tc_vs_nontc_syield_per_cluster-adapt.png'),
    dpi=300,
    bbox_inches='tight'
)
plt.show()