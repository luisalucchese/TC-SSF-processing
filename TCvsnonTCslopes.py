# -*- coding: utf-8 -*-
"""
Created on Wed May 13 15:31:05 2026

@author: luv14
"""

# -*- coding: utf-8 -*-
"""
Per-station TC vs non-TC linear slope comparison.

For each station:
  1. Fit  yield_per_area = α · precipitation + β  on non-TC events.
  2. Fit the same model on TC events.
  3. Keep stations where BOTH fits achieve R² >= R2_MIN.

Then plot non-TC slope (α_nontc, x-axis) vs TC slope (α_tc, y-axis),
one point per station, with a 1:1 reference line and an OLS fit through
the points.  A CSV with the per-station slopes/intercepts/R² values is
also written.

@author: adapted from per-station logistic-vs-linear scripts
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Optional cluster coloring — falls back to single colour if unavailable
try:
    from station_clusters import add_cluster_column
    HAVE_CLUSTERS = True
except ImportError:
    HAVE_CLUSTERS = False

# ═══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION — update paths to match your machine
# ═══════════════════════════════════════════════════════════════════════════════
csvfilepath_area  = "D:/TC_project/data/TC_prec_2025_10_14/basin_data/basinareas.csv"
#totalyield
csvfilepath_nontc = "D:/TC_project/data/TC_prec_2025_10_14/nontcs_QSSCpred_yield/tc_eventsstations_fixed_20260626.csv"
csvfilepath_tc    = "D:/TC_project/data/TC_prec_2025_10_14/tcs_QSSCpred_yield/tc_eventsstations_fixed_20260624.csv"
#separated yield
#csvfilepath_nontc = "D:/TC_project/data/TC_prec_2025_10_14/nontcs_QSSCpred_yield/nontc_eventsstations.csv"
#csvfilepath_tc    = "D:/TC_project/data/TC_prec_2025_10_14/tcs_QSSCpred_yield/tc_eventsstations.csv"

# dailydef (linear interpolation)
#csvfilepath_nontc = "D:/TC_project/data/TC_prec_2025_10_14/nontcs_dailydef_yield/nontc_eventsstations.csv"
#csvfilepath_tc    = "D:/TC_project/data/TC_prec_2025_10_14/tcs_dailydef_yield/tc_eventsstations.csv"



OUTDIR = Path('slope_comparison_tc_vs_nontc_total')

# R² threshold a station's fit must clear (BOTH must clear it) to be plotted
R2_MIN   = 0.01 #for total
#R2_MIN   = 0.1 #for separated

# Minimum number of events per station to attempt a fit
MIN_ROWS = 5

# ═══════════════════════════════════════════════════════════════════════════════
# COLUMN-NAME MAPS
# ═══════════════════════════════════════════════════════════════════════════════
COL_PREC_MM     = 'precsumkm2'
COL_TOTALYIELD  = 'totalyield'

# for excess yield
#non-TC
# NONTC_YIELD     = 'nontcyield'
# NONTC_YIELD_KM2 = 'nontcyield_divkm2'
# # TC
# TC_YIELD        = 'tcyield'
# TC_YIELD_KM2    = 'tcyield_divkm2'

# for total yield
# non-TC
NONTC_YIELD     = 'totalyield'
NONTC_YIELD_KM2 = 'totalyield_divkm2'
# TC
TC_YIELD        = 'totalyield'
TC_YIELD_KM2    = 'totalyield_divkm2'

# Plot styling
ONE_TO_ONE_COLOR = 'grey'
LABEL_FONTSIZE   = 7

CLUSTER_COLORS = {
    'Mid-Atlantic': '#8d5a99',
    'Gulf':         '#becf50',
    'New England':  '#e77148',
    'Peninsula':    '#339f2c',
}

# CLUSTER_COLORS = {
#     'Mid-Atlantic': '#1f77b4',
#     'Gulf':         '#d62728',
#     'New England':  '#2ca02c',
#     'Peninsula':    '#9467bd',
# }

# ═══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════════════════════════════════════════
def r2_of(y, y_hat):
    ss_res = np.sum((y - y_hat) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    return 1 - ss_res / ss_tot if ss_tot != 0 else np.nan


def linear_fit_per_station(df, x_col, y_col, station_col='station_id'):
    """
    OLS  y = a*x + b  per station.
    Returns a DataFrame with: station_id, n, slope, intercept, r2.
    Stations with too few points or zero-variance x get NaN.
    """
    rows = []
    for sid, g in df.groupby(station_col):
        x = pd.to_numeric(g[x_col], errors='coerce').to_numpy()
        y = pd.to_numeric(g[y_col], errors='coerce').to_numpy()
        m = np.isfinite(x) & np.isfinite(y)
        x, y = x[m], y[m]
        n = len(x)
        if n < MIN_ROWS or np.std(x) == 0:
            rows.append({station_col: sid, 'n': n,
                         'slope': np.nan, 'intercept': np.nan, 'r2': np.nan})
            continue
        a, b = np.polyfit(x, y, 1)
        rows.append({station_col: sid, 'n': n,
                     'slope': a, 'intercept': b,
                     'r2': r2_of(y, a * x + b)})
    return pd.DataFrame(rows)


def load_and_prepare(path, yield_col, yield_km2_col):
    """Load an events file, merge with areas, derive yield/area, filter."""
    df = pd.read_csv(path)
    df = df_areas.merge(df, on='station_id', how='inner')
    df = df[df[COL_TOTALYIELD] > 0.1]
    df = df[df[yield_col]      > 0.1]
    df[yield_km2_col] = df[yield_col] / df['area_km2_x']
    df = df[df[yield_km2_col] < 100]
    df = df[df['station_id'] != 2313250]
    return df


# ═══════════════════════════════════════════════════════════════════════════════
# LOAD AREAS (shared across TC and non-TC)
# ═══════════════════════════════════════════════════════════════════════════════
df_areas = pd.read_csv(csvfilepath_area)
df_areas['station_id_str'] = df_areas['layer'].astype(str).str.slice(-8)
df_areas['station_id']     = df_areas['station_id_str'].astype(int)

# ═══════════════════════════════════════════════════════════════════════════════
# PER-STATION LINEAR FITS — non-TC & TC
# ═══════════════════════════════════════════════════════════════════════════════
df_nontc   = load_and_prepare(csvfilepath_nontc, NONTC_YIELD, NONTC_YIELD_KM2)
#df_nontc
fits_nontc = linear_fit_per_station(df_nontc, COL_PREC_MM, NONTC_YIELD_KM2)
fits_nontc = fits_nontc.rename(columns={'n':         'n_nontc',
                                        'slope':     'slope_nontc',
                                        'intercept': 'intercept_nontc',
                                        'r2':        'r2_nontc'})

df_tc   = load_and_prepare(csvfilepath_tc, TC_YIELD, TC_YIELD_KM2)
fits_tc = linear_fit_per_station(df_tc, COL_PREC_MM, TC_YIELD_KM2)
fits_tc = fits_tc.rename(columns={'n':         'n_tc',
                                  'slope':     'slope_tc',
                                  'intercept': 'intercept_tc',
                                  'r2':        'r2_tc'})

# ═══════════════════════════════════════════════════════════════════════════════
# MERGE & FILTER
# ═══════════════════════════════════════════════════════════════════════════════
merged = fits_nontc.merge(fits_tc, on='station_id', how='outer')

if HAVE_CLUSTERS:
    merged = add_cluster_column(merged, station_col='station_id')

OUTDIR.mkdir(exist_ok=True)
merged.to_csv(OUTDIR / 'slopes_per_station_all.csv', index=False)

keep = (merged['r2_nontc'] >= R2_MIN) & (merged['r2_tc'] >= R2_MIN)
plot_df = merged[keep].copy()
plot_df.to_csv(OUTDIR / 'slopes_per_station_filtered.csv', index=False)

n_have_both = merged.dropna(subset=['r2_nontc', 'r2_tc']).shape[0]
print(f"Stations with both fits: {n_have_both}")
print(f"Stations passing R² ≥ {R2_MIN} on both: {len(plot_df)}")

# ═══════════════════════════════════════════════════════════════════════════════
# PLOT — non-TC slope (x) vs TC slope (y)
# ═══════════════════════════════════════════════════════════════════════════════
# ═══════════════════════════════════════════════════════════════════════════════
# PLOT — non-TC slope (x) vs TC slope (y)
# ═══════════════════════════════════════════════════════════════════════════════
AXIS_LO, AXIS_HI = 0.0, 0.07
#AXIS_LO, AXIS_HI = 0.0, 0.02

fig, ax = plt.subplots(figsize=(7.5, 7.5))

if HAVE_CLUSTERS and 'cluster' in plot_df.columns:
    for cluster_name, color in CLUSTER_COLORS.items():
        sub = plot_df[plot_df['cluster'] == cluster_name]
        if not sub.empty:
            ax.scatter(sub['slope_nontc'], sub['slope_tc'],
                       c=color, s=100, alpha=0.85,
                       edgecolors='black', linewidths=0.5,
                       label=cluster_name)
    other = plot_df[~plot_df['cluster'].isin(CLUSTER_COLORS)]
    if not other.empty:
        ax.scatter(other['slope_nontc'], other['slope_tc'],
                   c='grey', s=55, alpha=0.85,
                   edgecolors='black', linewidths=0.5,
                   label='other')
else:
    ax.scatter(plot_df['slope_nontc'], plot_df['slope_tc'],
               c='steelblue', s=55, alpha=0.85,
               edgecolors='black', linewidths=0.5)

# station-id annotations
# for _, row in plot_df.iterrows():
#     ax.annotate(f"{int(row['station_id']):08d}",
#                 xy=(row['slope_nontc'], row['slope_tc']),
#                 xytext=(3, 3), textcoords='offset points',
#                 fontsize=LABEL_FONTSIZE, alpha=0.7)

# 1:1 reference line — points above this have TC > non-TC slope
ax.plot([AXIS_LO, AXIS_HI], [AXIS_LO, AXIS_HI],
        color=ONE_TO_ONE_COLOR, linestyle='--', linewidth=1.2,
        label='1:1')

# # OLS through the points (TC slope as a function of non-TC slope)
# if len(plot_df) >= 2:
#     a, b = np.polyfit(plot_df['slope_nontc'], plot_df['slope_tc'], 1)
#     y_hat = a * plot_df['slope_nontc'] + b
#     r2 = r2_of(plot_df['slope_tc'].to_numpy(), y_hat.to_numpy())
#     x_line = np.linspace(AXIS_LO, AXIS_HI, 100)
#     ax.plot(x_line, a * x_line + b,
#             color='black', linewidth=1.2, alpha=0.6,
#             label=f'OLS: y={a:.3g}·x+{b:.3g},  $R^2$={r2:.3f}')

ax.set_xlim(AXIS_LO, AXIS_HI)
ax.set_ylim(AXIS_LO, AXIS_HI)
ax.set_xlabel(r'Non-TC slope  $\alpha_{nontc}$', fontsize=11)
ax.set_ylabel(r'TC slope  $\alpha_{tc}$',        fontsize=11)
ax.set_title(f'Precipitation-sediment response slope: TC vs non-TC\n'
             f'(both fits R² ≥ {R2_MIN};  n = {len(plot_df)} stations)',
             fontsize=11)
ax.grid(True, alpha=0.3)
ax.legend(loc='best', fontsize=9, framealpha=0.85)
ax.set_aspect('equal', adjustable='box')

plt.tight_layout()

fig.savefig(OUTDIR / 'slope_tc_vs_nontc-newcolors.png', dpi=300)
fig.savefig(OUTDIR / 'slope_tc_vs_nontc-newcolors.svg', format='svg', dpi=300)
plt.show()

print(f"Saved figure and CSVs to '{OUTDIR}/'")


