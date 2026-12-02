# -*- coding: utf-8 -*-
"""
Created on Fri Oct 17 11:18:15 2025

precipitation calculations for non-tc rainfall

@author: Luisa Lucchese
"""

# -*- coding: utf-8 -*-
"""
Adapted from prec_vs_sed_other.py for NON-TC rainfall events.

Reads the non-TC event windows file (produced by process_nontc_events.py),
merges with basin areas and sediment yield data, and generates the same
family of scatter plots as the TC version.

NOTE: You need a sediment-yield file for non-TC events with at least these
columns:  station_id, event_id, nontcyield, totalyield, precsumkm2,
          best_lag_by_abs, best_corr_by_abs
      (i.e. the non-TC analogue of tc_eventsstations.csv).
      Adjust column names below if yours differ.

@author: adapted by Claude from Luisa Lucchese's TC version
"""

import os
import glob
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import BoundaryNorm, ListedColormap
from pathlib import Path
from station_clusters import scatter_by_cluster
from station_clusters import scatter_per_cluster
from station_clusters import scatter_per_cluster_best
from station_clusters import scatter_per_cluster_nolines

# ═══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION — update these paths to match your machine
# ═══════════════════════════════════════════════════════════════════════════════
csvfilepath_area  = "D:/TC_project/data/TC_prec_2025_10_14/basin_data/basinareas.csv"

# This should be your non-TC sediment-yield-per-event file (the analogue of
# tc_eventsstations.csv).  It must contain at minimum:
#   station_id, event_id, precsumkm2, nontcyield, totalyield,
#   best_lag_by_abs, best_corr_by_abs
#csvfilepath_prec  = "D:/Luisa/data/TC_prec_2025_10_14/nontcs_QSSCpred_yield/nontc_eventsstations.csv" #"D:\Luisa\data\TC_prec_2025_10_14\nontcs_QSSCpred_yield\nontc_eventsstations.csv"

#csvfilepath_prec  = "D:/TC_project/data/TC_prec_2025_10_14/nontcs_QSSCpred_yield/tc_eventsstations_fixed_20260626.csv" #
#csvfilepath_prec="D:/TC_project/data/TC_prec_2025_10_14/nontcs_QSSCpred_yield/nontc_eventsstations.csv"
#csvfilepath_prec  = "D:/TC_project/data/TC_prec_2025_10_14/tcs_QSSCpred_yield/tc_eventsstations_fixed_20260624.csv" 
csvfilepath_prec="D:/TC_project/data/TC_prec_2025_10_14/tcs_QSSCpred_yield/tc_eventsstations.csv"


plot_folder       = "D:/TC_project/data/TC_prec_2025_10_14/figs/general-excess-fix-nolines"
#path_save_results = "D:/Luisa/data/TC_prec_2025_10_14/nontcs_QSSCpred_yield-totalyield/"
basepath_prec     = "D:/TC_project/data/TC_prec_2025_10_14/"

curvefit=False #set as true to fit curves

stations_list = [
    '02313000',
    '01017000', '01059000', '01066000', '01100000', '01184000',
    '01205500', '08030500', '08041780', '08067000', '08114000',
    '08162500', '01358000', '01463500', '01578310',
    '01642190', '02035000', '02080500', '02084000', '02105769',
    '02129000', '02171500', '02198500', '02226160', '02236125',
    '02292900', '02323592', '02330150', '02359170',
    '02366500', '02428400', '02469761', '02479000', '02489500',
    '04260500', '04290500', '07374525',
]


# clusters to use by color
# atlantic_cluster=[1463500
# 1578310
# 1642190
# 2035000
# 2080500
# 2084000
# 2105769
# 2129000
# 2171500
# 2198500
# ]
# gulf_cluster=[8030500
# 8041780
# 8067000
# 8114000
# 8162500
# 2330150
# 2359170
# 2366500
# 2428400
# 2469761
# 2479000
# 2489500
# 7374525
# ]
# newengland_cluster=[1017000
# 1059000
# 1066000
# 1100000
# 1184000
# 1205500
# 1358000
# 4260500
# 4290500
# ]
# peninsula_cluster=[2226160
# 2236125
# 2292900
# 2313250
# 2323592
# ]


# ═══════════════════════════════════════════════════════════════════════════════
# COLUMN-NAME MAP — change here if your non-TC yield file uses different names
# ═══════════════════════════════════════════════════════════════════════════════
# In the TC version these were:  tcyield, tcyield_divkm2, IBTRaCS
# For non-TC we expect:
#COL_YIELD      = 'totalyield'#
COL_YIELD='tcyield'        # non-TC sediment yield (tons)
#COL_YIELD_KM2  = 'totalyield_divkm2'#
COL_YIELD_KM2='tcyield_divkm2' # yield / area  (computed below)
COL_TOTALYIELD = 'totalyield'         # total yield incl. baseflow
COL_PREC_MM    = 'precsumkm2'         # event precipitation (mm/km2)
COL_PREC_XKM2  = 'prec_xkm2'         # precipitation × area

# ═══════════════════════════════════════════════════════════════════════════════
# HELPER: robust OLS with MAD-based outlier trimming
# ═══════════════════════════════════════════════════════════════════════════════

def robust_fit_mad_trim(x, y, k=3.5):
    x = pd.to_numeric(x, errors='coerce')
    y = pd.to_numeric(y, errors='coerce')
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m].to_numpy(), y[m].to_numpy()
    x=np.log10(x)
    if x.size < 2:
        return np.nan, np.nan, np.ones_like(x, dtype=bool)
    a0, b0 = np.polyfit(x, y, 1)
    r0 = y - (a0 * x + b0)
    mad = np.median(np.abs(r0 - np.median(r0))) or 0.0
    s = 1.4826 * mad if mad > 0 else (np.std(r0) if x.size > 2 else 1.0)
    keep = np.abs(r0) <= k * s
    if keep.sum() >= 2:
        a, b = np.polyfit(x[keep], y[keep], 1)
    else:
        a, b = a0, b0
    return a, b, keep


# ═══════════════════════════════════════════════════════════════════════════════
# LOAD & MERGE
# ═══════════════════════════════════════════════════════════════════════════════
os.makedirs(plot_folder, exist_ok=True)

df_areas_km2 = pd.read_csv(csvfilepath_area)
df_areas_km2['station_id_str'] = df_areas_km2['layer'].astype(str).str.slice(-8)
df_areas_km2['station_id'] = df_areas_km2['station_id_str'].astype(int)

df_nontcprec = pd.read_csv(csvfilepath_prec)

df_areas_prec = df_areas_km2.merge(df_nontcprec, on='station_id', how='inner')
df_areas_prec = df_areas_prec[df_areas_prec[COL_TOTALYIELD] > 0.1]
df_areas_prec = df_areas_prec[df_areas_prec[COL_YIELD] > 0.1]

# Derived columns
df_areas_prec[COL_PREC_XKM2]  = df_areas_prec['area_km2_x'] * df_areas_prec[COL_PREC_MM]
df_areas_prec[COL_YIELD_KM2]  = df_areas_prec[COL_YIELD] / df_areas_prec['area_km2_x']

# Remove extreme outliers
df_areas_prec = df_areas_prec[df_areas_prec[COL_YIELD_KM2] < 100]
df_areas_prec = df_areas_prec[df_areas_prec['station_id'] != 2313250]

# ═══════════════════════════════════════════════════════════════════════════════
# PLOT 1 — Sediment Flux vs Precipitation (mm×km²)
# ═══════════════════════════════════════════════════════════════════════════════
column_name_p  = COL_PREC_XKM2
column_name_y  = COL_YIELD

x = df_areas_prec[column_name_p]
y = df_areas_prec[column_name_y]

fig, axs = plt.subplots(1, 1, figsize=(7, 3))
axs.plot(x, y, linestyle='', color='black', marker='o', markersize=3)
axs.set_ylabel("Integrated Sed. Flux – non-TC (tons)", fontsize=12)

if x.size > 1:
    #x=np.log10(x)
    a, b = np.polyfit(x, y, 1)
    y_hat = a * x + b
    ss_res = np.sum((y - y_hat) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    r2 = 1 - ss_res / ss_tot
    #x_line = np.logspace(np.log10(x.min()), np.log10(x.max()), 200)#
    x_line=np.linspace(x.min(), x.max(), 200)
    axs.plot(x_line, a * x_line + b, linewidth=2)
    axs.text(0.05, 0.95, f'y = {a:.3g}x + {b:.3g}\n$R^2$ = {r2:.3f}',
             transform=axs.transAxes, ha='left', va='top',
             bbox=dict(boxstyle='round,pad=0.3', fc='white', alpha=0.8))
    
# if x.size > 1:
#     logx = np.log(x)                     # keep x untouched
#     a, b = np.polyfit(logx, y, 1)
#     y_hat = a * logx + b
#     ss_res = np.sum((y - y_hat) ** 2)
#     ss_tot = np.sum((y - np.mean(y)) ** 2)
#     r2 = 1 - ss_res / ss_tot
#     x_line = np.logspace(np.log(x.min()), np.log(x.max()), 200)   # precip units
#     axs.plot(x_line, a * np.log(x_line) + b, linewidth=2)           # predict from log10
#     axs.set_xscale('log')      
#     axs.text(0.05, 0.95, f'y = {a:.3g}·log(x) + {b:.3g}\n$R^2$ = {r2:.3f}',
#                   transform=axs.transAxes, ha='left', va='top',
#                   bbox=dict(boxstyle='round,pad=0.3', fc='white', alpha=0.8))                                        # makes the curve look straight
#     #axs.text(..., f'y = {a:.3g}·log10(x) + {b:.3g}\n$R^2$ = {r2:.3f}', ...)

axs.grid(True)
axs.set_xlabel("Non-TC Precipitation (mm×km²)", fontsize=12)
plt.savefig(os.path.join(plot_folder, 'nontc_sf_vs_rain_km2.svg'), format='svg', dpi=300)
plt.savefig(os.path.join(plot_folder, 'nontc_sf_vs_rain_km2.png'), format='png', dpi=300)



# ═══════════════════════════════════════════════════════════════════════════════
# PLOT 2 — Sediment Flux vs Precipitation (mm/km²)
# ═══════════════════════════════════════════════════════════════════════════════
column_name_p  = COL_PREC_MM
column_name_y  = COL_YIELD

x = df_areas_prec[column_name_p]
y = df_areas_prec[column_name_y]

fig, axs = plt.subplots(1, 1, figsize=(7, 3))
axs.plot(x, y, linestyle='', color='black', marker='o', markersize=3)
axs.set_ylabel("Integrated Sed. Flux – non-TC (tons)", fontsize=12)

if x.size > 1:
    a, b = np.polyfit(x, y, 1)
    y_hat = a * x + b
    ss_res = np.sum((y - y_hat) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    r2 = 1 - ss_res / ss_tot
    x_line = np.linspace(x.min(), x.max(), 200)
    axs.plot(x_line, a * x_line + b, linewidth=2)
    axs.text(0.05, 0.95, f'y = {a:.3g}x + {b:.3g}\n$R^2$ = {r2:.3f}',
             transform=axs.transAxes, ha='left', va='top',
             bbox=dict(boxstyle='round,pad=0.3', fc='white', alpha=0.8))

axs.grid(True)
axs.set_xlabel("Non-TC Precipitation (mm/km²)", fontsize=12)
plt.savefig(os.path.join(plot_folder, 'nontc_sf_vs_rain-noline.svg'), format='svg', dpi=300)
plt.savefig(os.path.join(plot_folder, 'nontc_sf_vs_rain-noline.png'), format='png', dpi=300)


# ═══════════════════════════════════════════════════════════════════════════════
# PLOT 3 — Sed. Yield (tons/km²) vs Precipitation, colour-coded by station
# ═══════════════════════════════════════════════════════════════════════════════
column_name_p  = COL_PREC_MM
column_name_y  = COL_YIELD_KM2

# fig, axs = plt.subplots(1, 1, figsize=(7, 5))

# cats   = pd.Categorical(df_areas_prec['station_id'])
# codes  = cats.codes
# labels = cats.categories
# mask   = codes >= 0
# n = len(labels)

# base = np.vstack([plt.cm.tab20.colors, plt.cm.tab20b.colors, plt.cm.tab20c.colors])
# cmap = ListedColormap(base[:max(n, 1)])
# norm = BoundaryNorm(np.arange(-0.5, n + 0.5, 1), cmap.N)

# sc = axs.scatter(
#     df_areas_prec.loc[mask, column_name_p],
#     df_areas_prec.loc[mask, column_name_y],
#     c=codes[mask], s=37, cmap=cmap, norm=norm, alpha=0.9,
# )

# handles = [Line2D([], [], marker='o', linestyle='', color=cmap(i), label=str(lbl))
#            for i, lbl in enumerate(labels)]
# axs.legend(handles=handles, title='station_id',
#            bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=5)

# x = df_areas_prec[column_name_p]
# y = df_areas_prec[column_name_y]
# if x.size > 1:
#     a, b = np.polyfit(x, y, 1)
#     y_hat = a * x + b
#     ss_res = np.sum((y - y_hat) ** 2)
#     ss_tot = np.sum((y - np.mean(y)) ** 2)
#     r2 = 1 - ss_res / ss_tot
#     x_line = np.linspace(x.min(), x.max(), 200)
#     axs.plot(x_line, a * x_line + b, linewidth=1, alpha=0.5)
#     axs.text(0.05, 0.95, f'y = {a:.3g}x + {b:.3g}\n$R^2$ = {r2:.3f}',
#              transform=axs.transAxes, ha='left', va='top',
#              bbox=dict(boxstyle='round,pad=0.3', fc='white', alpha=0.8))

# axs.grid(True)
# fig.subplots_adjust(bottom=0.2, right=0.8)
# axs.set_xlabel("Non-TC Precipitation (mm/km²)", fontsize=12)
# axs.set_ylabel("Excess Sediment Yield – non-TC (tons/km²)", fontsize=12)
# plt.savefig(os.path.join(plot_folder, 'nontc_syield_vs_rain.svg'), format='svg', dpi=300)
# plt.savefig(os.path.join(plot_folder, 'nontc_syield_vs_rain.png'), format='png', dpi=300)




# fig, ax = scatter_by_cluster(
#     df_areas_prec,
#     xcol='precsumkm2',
#     ycol='nontcyield_divkm2',
#     xlabel='Non-TC Precipitation (mm/km²)',
#     ylabel='Excess Sediment Yield – non-TC (tons/km²)',
# )


# fig.subplots_adjust(bottom=0.2, right=0.85)
# plt.savefig(os.path.join(plot_folder, 'nontc_syield_vs_rain.png'), dpi=300)
# plt.savefig(os.path.join(plot_folder, 'nontc_syield_vs_rain.svg'), format='svg', dpi=300)



# basic — one color per cluster panel
if curvefit:
    fig, axes = scatter_per_cluster_best(
        df_areas_prec,
        xcol='precsumkm2',
        ycol='totalyield_divkm2',#'nontcyield_divkm2',
        xlabel='Non-TC Precipitation (mm/km²)',
        ylabel='Sed. Yield – non-TC (tons/km²)',
        suptitle='Non-TC: precipitation vs sediment yield by region',
    )
else:
    fig, axes = scatter_per_cluster_nolines(#best(
        df_areas_prec,
        xcol='precsumkm2',
        #ycol='totalyield_divkm2',#
        ycol='tcyield_divkm2',
        #xlabel='Non-TC Precipitation (mm/km²)',
        #ylabel='Sed. Yield – non-TC (tons/km²)',
        #suptitle='Non-TC: precipitation vs sediment yield by region',
        #xlabel='Non-TC Precipitation (mm/km²)',
        #ylabel='Sed. Yield – non-TC (tons/km²)',
        #suptitle='Non-TC: precipitation vs sediment yield by region',
        xlabel='TC Precipitation (mm/km²)',
        ylabel='Sed. Yield – TC (tons/km²)',
        suptitle='TC: precipitation vs sediment yield by region',
    )

plt.savefig(os.path.join(plot_folder,'tc_syield_per_cluster_allblacklarge.png'), dpi=300, bbox_inches='tight')

ooo

# ═══════════════════════════════════════════════════════════════════════════════
# PLOT 4 — Total Sed. Flux (with baseflow) vs Precipitation (mm×km²)
# ═══════════════════════════════════════════════════════════════════════════════
column_name_p  = COL_PREC_XKM2
column_name_y  = COL_TOTALYIELD

x = df_areas_prec[column_name_p]
y = df_areas_prec[column_name_y]

fig, axs = plt.subplots(1, 1, figsize=(7, 3))
axs.plot(x, y, linestyle='', color='black', marker='o', markersize=3)
axs.set_ylabel("Integrated Sed. Flux w/ baseflow – non-TC (tons)", fontsize=12)

if x.size > 1:
    a, b = np.polyfit(x, y, 1)
    y_hat = a * x + b
    ss_res = np.sum((y - y_hat) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    r2 = 1 - ss_res / ss_tot
    x_line = np.linspace(x.min(), x.max(), 200)
    axs.plot(x_line, a * x_line + b, linewidth=2)
    axs.text(0.05, 0.95, f'y = {a:.3g}x + {b:.3g}\n$R^2$ = {r2:.3f}',
             transform=axs.transAxes, ha='left', va='top',
             bbox=dict(boxstyle='round,pad=0.3', fc='white', alpha=0.8))

axs.grid(True)
axs.set_xlabel("Non-TC Precipitation (mm×km²)", fontsize=12)
plt.savefig(os.path.join(plot_folder, 'nontc_sftot_vs_rain_km2.svg'), format='svg', dpi=300)
plt.savefig(os.path.join(plot_folder, 'nontc_sftot_vs_rain_km2.png'), format='png', dpi=300)


# ═══════════════════════════════════════════════════════════════════════════════
# PLOT 5 — Total Sed. Flux (with baseflow) vs Precipitation (mm/km²)
# ═══════════════════════════════════════════════════════════════════════════════
column_name_p  = COL_PREC_MM
column_name_y  = COL_TOTALYIELD

x = df_areas_prec[column_name_p]
y = df_areas_prec[column_name_y]

fig, axs = plt.subplots(1, 1, figsize=(7, 3))
axs.plot(x, y, linestyle='', color='black', marker='o', markersize=3)
axs.set_ylabel("Integrated Sed. Flux w/ baseflow – non-TC (tons)", fontsize=12)

if x.size > 1:
    a, b = np.polyfit(x, y, 1)
    y_hat = a * x + b
    ss_res = np.sum((y - y_hat) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    r2 = 1 - ss_res / ss_tot
    x_line = np.linspace(x.min(), x.max(), 200)
    axs.plot(x_line, a * x_line + b, linewidth=2)
    #axs.text(0.05, 0.95, f'y = {a:.3g}x + {b:.3g}\n$R^2$ = {r2:.3f}',
    #         transform=axs.transAxes, ha='left', va='top',
    #         bbox=dict(boxstyle='round,pad=0.3', fc='white', alpha=0.8))

axs.grid(True)
axs.set_xlabel("Non-TC Precipitation (mm/km²)", fontsize=12)
plt.savefig(os.path.join(plot_folder, 'nontc_sftot_vs_rain-noline.svg'), format='svg', dpi=300)
plt.savefig(os.path.join(plot_folder, 'nontc_sftot_vs_rain-noline.png'), format='png', dpi=300)

oooo

# ═══════════════════════════════════════════════════════════════════════════════
# PER-STATION SCATTERPLOTS (individual PNGs)
# ═══════════════════════════════════════════════════════════════════════════════
column_name_p  = COL_PREC_MM
column_name_y  = COL_YIELD_KM2
OUTDIR = Path('nontc_station_scatterplots')
OUTDIR.mkdir(exist_ok=True)

df = df_areas_prec.copy()

minrows = 2
keep = df['station_id'].value_counts()
keep = keep[keep >= minrows].index
df = df[df['station_id'].isin(keep)].copy()

df[column_name_p]  = pd.to_numeric(df[column_name_p],  errors='coerce')
df[column_name_y]  = pd.to_numeric(df[column_name_y],  errors='coerce')
df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=[column_name_p, column_name_y])

for sid, g in df.groupby('station_id'):
    x = g[column_name_p].to_numpy()
    y = g[column_name_y].to_numpy()
    n = len(x)

    r2 = np.nan
    a = b = np.nan
    if n >= 2 and np.std(x, ddof=0) > 0 and np.std(y, ddof=0) > 0:
        a, b = np.polyfit(x, y, 1)
        y_hat = a * x + b
        ss_res = np.sum((y - y_hat) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        r2 = 1 - ss_res / ss_tot if ss_tot != 0 else np.nan

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(x, y, alpha=0.7, s=25)
    ax.set_xlabel("Non-TC Precipitation (mm/km²)")
    ax.set_ylabel("Sed. Yield – non-TC (tons/km²)")

    bestlag  = g['best_lag_by_abs'].iloc[0]
    bestcorr = g['best_corr_by_abs'].iloc[0]
    title_r2      = f", R²={r2:.3f}" if np.isfinite(r2) else ""
    title_lag     = f", lag={bestlag:.0f}"
    title_gencorr = f", Gen. R²={bestcorr:.3f}"
    ax.set_title(f"station_id={sid}  (n={n}{title_r2}{title_lag}{title_gencorr})")
    ax.grid(True, alpha=0.3)

    if np.isfinite(a) and np.isfinite(b):
        x_line = np.linspace(x.min(), x.max(), 200)
        ax.plot(x_line, a * x_line + b, linewidth=1, alpha=0.5)

    plt.tight_layout(rect=[0, 0, 0.90, 1])
    fig.savefig(OUTDIR / f'nontc_scatter_{sid}.png', dpi=600)
    plt.close(fig)


# ═══════════════════════════════════════════════════════════════════════════════
# ALL STATIONS — large-range grid (single figure)
# ═══════════════════════════════════════════════════════════════════════════════
groups = []
for sid, g in df.groupby('station_id'):
    x = g[column_name_p].to_numpy()
    y = g[column_name_y].to_numpy()
    if x.max() >= 100 and y.max() >= 1.0:
        groups.append((sid, x, y, g))

n_plots = len(groups)
if n_plots > 0:
    ncols = 4
    nrows = math.ceil(n_plots / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows))
    axes = axes.flatten()

    for i, (sid, x, y, g) in enumerate(groups):
        ax = axes[i]
        n = len(x)
        r2 = np.nan
        a = b = np.nan
        if n >= 2 and np.std(x, ddof=0) > 0 and np.std(y, ddof=0) > 0:
            a, b = np.polyfit(x, y, 1)
            y_hat = a * x + b
            ss_res = np.sum((y - y_hat) ** 2)
            ss_tot = np.sum((y - np.mean(y)) ** 2)
            r2 = 1 - ss_res / ss_tot if ss_tot != 0 else np.nan

        bestlag  = g['best_lag_by_abs'].iloc[0]
        bestcorr = g['best_corr_by_abs'].iloc[0]
        title_r2      = f", R²={r2:.3f}" if np.isfinite(r2) else ""
        title_lag     = f", lag={bestlag:.0f}"
        title_gencorr = f", Gen. R²={bestcorr:.3f}"

        ax.scatter(x, y, alpha=0.7, s=25)
        ax.set_xlabel(column_name_p)
        ax.set_ylabel(column_name_y)
        ax.set_title(f"station_id={sid}  (n={n}{title_r2}{title_lag}{title_gencorr})", fontsize=9)
        ax.grid(True, alpha=0.3)

        if np.isfinite(a) and np.isfinite(b):
            x_line = np.linspace(x.min(), x.max(), 200)
            ax.plot(x_line, a * x_line + b, linewidth=1, alpha=0.5)

    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("Non-TC Events — Stations, large-range events", fontsize=14, y=1.01)
    plt.tight_layout(rect=[0, 0, 0.90, 1])
    fig.savefig(OUTDIR / 'nontc_scatter_all_largerange_stations.png', dpi=300, bbox_inches='tight')
    plt.show()