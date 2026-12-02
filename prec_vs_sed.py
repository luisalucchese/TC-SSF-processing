# -*- coding: utf-8 -*-
"""
Created on Fri Oct 17 11:18:15 2025

reads the drainage areas for each station and does precipitation calculations

@author: Luisa Lucchese
"""

import os
import glob
import pandas as pd
import matplotlib.pyplot as plt
#import matplotlib.dates as mdates
from datetime import datetime, timedelta
import numpy as np
from sklearn.linear_model import RANSACRegressor, LinearRegression
from sklearn.metrics import r2_score

csvfilepath_area="D:/Luisa/data/TC_prec_2025_10_14/basin_data/basinareas.csv"
csvfilepath_prec="D:/Luisa/data/TC_prec_2025_10_14/tcs_QSSC_yield/tc_eventsstations.csv"
#csvfilepath_prec="D:/Luisa/data/TC_prec_2025_10_14/tcs_dailydef_yield/tc_eventsstations.csv"
#csvfilepath_prec="D:/Luisa/data/TC_prec_2025_10_14/tcs_bydate_yield/tc_eventsstations.csv"
plot_folder="D:/Luisa/data/TC_prec_2025_10_14/figs_interpQSSC/general"
#plot_folder="D:/Luisa/data/TC_prec_2025_10_14/figs_bydate/general"
path_save_results= 'D:/Luisa/data/TC_prec_2025_10_14/tcs_QSSC_yield/' #tcs_dailydef'+'_yield/'
#path_save_results= 'D:/Luisa/data/TC_prec_2025_10_14/tcs_bydate'+'_yield/'
basepath_prec="D:/Luisa/data/TC_prec_2025_10_14/"
#stations_list= [ '02129000']
stations_list= [ '02313000', \
                 '01017000', '01059000', '01066000', '01100000', '01184000', \
                 '01205500', '08030500', '08041780', '08067000', '08114000',\
                 '08162500',  '01358000', '01463500', '01578310',\
                 '01642190', '02035000', '02080500', '02084000', '02105769',\
                 '02129000', '02171500', '02198500', '02226160', '02236125',\
                 '02292900',  '02323592', '02330150', '02359170',\
                 '02366500', '02428400', '02469761', '02479000', '02489500',\
                 '04260500', '04290500', '07374525']
    #'02313250', old withlacoochee

df_areas_km2 = pd.read_csv(csvfilepath_area)

# make station names

df_areas_km2['station_id_str'] = df_areas_km2['layer'].astype(str).str.slice(-8, )
df_areas_km2['station_id']=df_areas_km2['station_id_str'].astype(int)

df_tcprec = pd.read_csv(csvfilepath_prec)

df_areas_prec = df_areas_km2.merge(df_tcprec, on='station_id', how='inner')
df_areas_prec=df_areas_prec[df_areas_prec['totalyield']>0.1]
df_areas_prec=df_areas_prec[df_areas_prec['tcyield']>0.1]

#df_areas_prec=df_areas_prec[df_areas_prec['SSC_n_obs']>0.5] #if at least 1 observation
# prec multiplied by area

df_areas_prec['prec_xkm2']=df_areas_prec['area_km2_x']*df_areas_prec['precsumkm2']

df_areas_prec['tcyield_divkm2']=df_areas_prec['tcyield']/df_areas_prec['area_km2_x']

# eliminate points without yield at all

df_areas_prec=df_areas_prec[df_areas_prec['tcyield_divkm2']<100]


def robust_fit_mad_trim(x, y, k=3.5):
    # keep only finite
    x = pd.to_numeric(x, errors='coerce')
    y = pd.to_numeric(y, errors='coerce')
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m].to_numpy(), y[m].to_numpy()
    if x.size < 2:
        return np.nan, np.nan, np.ones_like(x, dtype=bool)

    # initial OLS
    a0, b0 = np.polyfit(x, y, 1)
    r0 = y - (a0*x + b0)

    # robust scale via MAD
    mad = np.median(np.abs(r0 - np.median(r0))) or 0.0
    # 1.4826 makes MAD consistent with std under normality
    s = 1.4826 * mad if mad > 0 else (np.std(r0) if x.size > 2 else 1.0)

    # trim out large residuals
    keep = np.abs(r0) <= k * s
    if keep.sum() >= 2:
        a, b = np.polyfit(x[keep], y[keep], 1)
    else:
        a, b = a0, b0
    return a, b, keep


# sedflux vs prec plots

column_name_p='prec_xkm2'
column_name_tc='tcyield'

#df_areas_prec=df_areas_prec[df_areas_prec[column_name_p]<1e6]
#	station_id
#6	2313250
df_areas_prec=df_areas_prec[df_areas_prec['station_id']!=2313250]
#df_areas_prec=df_areas_prec[df_areas_prec['best_corr_by_abs']>0.2]

x=df_areas_prec[column_name_p]
y=df_areas_prec[column_name_tc]

fig, axs = plt.subplots(1, 1, figsize=(7, 3), sharex=True) # 
axs.plot(df_areas_prec[column_name_p], df_areas_prec[column_name_tc], linestyle='', color='black',
            marker='o', markersize=3)
axs.set_ylabel("Integrated Sed. Flux (tons)", fontsize=12)
# ---- fit y = a*x + b
# eliminate outliers

if x.size>1:
    a, b = np.polyfit(x, y, 1)
    y_hat = a * x + b

    # ---- R^2
    ss_res = np.sum((y - y_hat)**2)
    ss_tot = np.sum((y - np.mean(y))**2)
    r2 = 1 - ss_res / ss_tot
    
    # ---- plot
    #fig, ax = plt.subplots(figsize=(6,4))
    #ax.scatter(x, y, alpha=0.6, s=20)
    
    # line over the x-range
    x_line = np.linspace(x.min(), x.max(), 200)
    axs.plot(x_line, a*x_line + b, linewidth=2)
    
    # annotate
    axs.text(
        0.05, 0.95,
        f'y = {a:.3g}x + {b:.3g}\n$R^2$ = {r2:.3f}',
        transform=axs.transAxes, ha='left', va='top',
        bbox=dict(boxstyle='round,pad=0.3', fc='white', alpha=0.8)
    )
    
# if np.isfinite(x).sum() > 1 and np.isfinite(y).sum() > 1:
#     a, b, keep = robust_fit_mad_trim(x, y, k=3.5)

#     y_hat = a * x + b
#     ss_res = np.sum((y - y_hat)**2)
#     ss_tot = np.sum((y - np.mean(y))**2)
#     r2 = 1 - ss_res / ss_tot if ss_tot != 0 else np.nan

#     x_line = np.linspace(np.nanmin(x), np.nanmax(x), 200)
#     axs.plot(x_line, a*x_line + b, linewidth=2)
#     axs.text(
#         0.05, 0.95,
#         f'Robust (MAD trim)\ny = {a:.3g}x + {b:.3g}\n'
#         f'$R^2$ = {r2:.3f}\nkept: {keep.sum()}/{keep.size}',
#         transform=axs.transAxes, ha='right', va='top',
#         bbox=dict(boxstyle='round,pad=0.3', fc='white', alpha=0.8)
#     )
#plt.tight_layout()
axs.grid(True)
  
# Improve the x-axis date formatting for all subplots.
axs.set_xlabel("Precipitation (mm*km2)", fontsize=12)
    
# Save the combined plot in SVG and PNG formats.
plt.savefig(os.path.join(plot_folder, 'sf_vs_rain_km2.svg'), format='svg', dpi=300)
plt.savefig(os.path.join(plot_folder, 'sf_vs_rain_km2.png'), format='png', dpi=300)


column_name_p='precsumkm2'
column_name_tc='tcyield'

fig, axs = plt.subplots(1, 1, figsize=(7, 3), sharex=True) # 
axs.plot(df_areas_prec[column_name_p], df_areas_prec[column_name_tc], linestyle='', color='black',
            marker='o', markersize=3)
axs.set_ylabel("Integrated Sed. Flux (tons)", fontsize=12)
# ---- fit y = a*x + b
x=df_areas_prec[column_name_p]
y=df_areas_prec[column_name_tc]
#ooo
if x.size>1:
    a, b = np.polyfit(x, y, 1)
    y_hat = a * x + b

    # ---- R^2
    ss_res = np.sum((y - y_hat)**2)
    ss_tot = np.sum((y - np.mean(y))**2)
    r2 = 1 - ss_res / ss_tot
    
    # ---- plot
    #fig, ax = plt.subplots(figsize=(6,4))
    #ax.scatter(x, y, alpha=0.6, s=20)
    
    # line over the x-range
    x_line = np.linspace(x.min(), x.max(), 200)
    axs.plot(x_line, a*x_line + b, linewidth=2)
    
    # annotate
    axs.text(
        0.05, 0.95,
        f'y = {a:.3g}x + {b:.3g}\n$R^2$ = {r2:.3f}',
        transform=axs.transAxes, ha='left', va='top',
        bbox=dict(boxstyle='round,pad=0.3', fc='white', alpha=0.8)
    )
# if np.isfinite(x).sum() > 1 and np.isfinite(y).sum() > 1:
#     a, b, keep = robust_fit_mad_trim(x, y, k=3.5)

#     y_hat = a * x + b
#     ss_res = np.sum((y - y_hat)**2)
#     ss_tot = np.sum((y - np.mean(y))**2)
#     r2 = 1 - ss_res / ss_tot if ss_tot != 0 else np.nan

#     x_line = np.linspace(np.nanmin(x), np.nanmax(x), 200)
#     axs.plot(x_line, a*x_line + b, linewidth=2)
#     axs.text(
#         0.05, 0.95,
#         f'Robust (MAD trim)\ny = {a:.3g}x + {b:.3g}\n'
#         f'$R^2$ = {r2:.3f}\nkept: {keep.sum()}/{keep.size}',
#         transform=axs.transAxes, ha='right', va='top',
#         bbox=dict(boxstyle='round,pad=0.3', fc='white', alpha=0.8)
#     )
#plt.tight_layout()
axs.grid(True)
  
# Improve the x-axis date formatting for all subplots.
axs.set_xlabel("Precipitation (mm)", fontsize=12)
    
# Save the combined plot in SVG and PNG formats.
plt.savefig(os.path.join(plot_folder, 'sf_vs_rain.svg'), format='svg', dpi=300)
plt.savefig(os.path.join(plot_folder, 'sf_vs_rain.png'), format='png', dpi=300)


column_name_p='precsumkm2'
column_name_tc='tcyield_divkm2'
from matplotlib.lines import Line2D
from matplotlib.colors import BoundaryNorm, ListedColormap
fig, axs = plt.subplots(1, 1, figsize=(7, 5), sharex=True) # 
#axs.plot(df_areas_prec[column_name_p], df_areas_prec[column_name_tc], linestyle='', color='black',
#            marker='o', markersize=3)
# codes, labels = pd.factorize(df_areas_prec['station_id'])
# sc = axs.scatter(
#     df_areas_prec[column_name_p], df_areas_prec[column_name_tc],
#     c=codes, s=37, cmap='tab20', alpha=0.9
# )

# handles = [Line2D([], [], marker='o', linestyle='', 
#                   color=sc.cmap(sc.norm(i)), label=str(lbl))
#            for i, lbl in enumerate(labels)]
# axs.legend(handles=handles, title='station_id', bbox_to_anchor=(1.02, 1), loc='upper left')
# axs.set_ylabel("Sed. Yield (tons/km2)", fontsize=12)

cats   = pd.Categorical(df_areas_prec['station_id'])
codes  = cats.codes              # -1 for NaNs
labels = cats.categories
mask   = codes >= 0              # drop NaNs for coloring

n = len(labels)

# --- pick a palette with enough distinct colors ---
# Option A: tab20 only (good up to 20)
# cmap = plt.cm.get_cmap('tab20', n)

# Option B: stitch tab20, tab20b, tab20c to get up to 60 distinct colors
base = np.vstack([plt.cm.tab20.colors, plt.cm.tab20b.colors, plt.cm.tab20c.colors])
cmap = ListedColormap(base[:max(n, 1)])   # ensure at least 1

# Discrete bins so each integer gets one color
norm = BoundaryNorm(np.arange(-0.5, n + 0.5, 1), cmap.N)

sc = axs.scatter(
    df_areas_prec.loc[mask, column_name_p],
    df_areas_prec.loc[mask, column_name_tc],
    c=codes[mask],
    s=37, cmap=cmap, norm=norm, alpha=0.9
)

# Legend with matching colors
handles = [Line2D([], [], marker='o', linestyle='', color=cmap(i), label=str(lbl))
           for i, lbl in enumerate(labels)]
axs.legend(handles=handles, title='station_id', bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=5)
# ---- fit y = a*x + b
x=df_areas_prec[column_name_p]
y=df_areas_prec[column_name_tc]
if x.size>1:
    a, b = np.polyfit(x, y, 1)
    y_hat = a * x + b

    # ---- R^2
    ss_res = np.sum((y - y_hat)**2)
    ss_tot = np.sum((y - np.mean(y))**2)
    r2 = 1 - ss_res / ss_tot
    
    # ---- plot
    #fig, ax = plt.subplots(figsize=(6,4))
    #ax.scatter(x, y, alpha=0.6, s=20)
    
    # line over the x-range
    x_line = np.linspace(x.min(), x.max(), 200)
    axs.plot(x_line, a*x_line + b, linewidth=1, alpha=0.5)
    
    # annotate
    axs.text(
        0.05, 0.95,
        f'y = {a:.3g}x + {b:.3g}\n$R^2$ = {r2:.3f}',
        transform=axs.transAxes, ha='left', va='top',
        bbox=dict(boxstyle='round,pad=0.3', fc='white', alpha=0.8)
    )
# if np.isfinite(x).sum() > 1 and np.isfinite(y).sum() > 1:
#     a, b, keep = robust_fit_mad_trim(x, y, k=3.5)

#     y_hat = a * x + b
#     ss_res = np.sum((y - y_hat)**2)
#     ss_tot = np.sum((y - np.mean(y))**2)
#     r2 = 1 - ss_res / ss_tot if ss_tot != 0 else np.nan

#     x_line = np.linspace(np.nanmin(x), np.nanmax(x), 200)
#     axs.plot(x_line, a*x_line + b, linewidth=2)
#     axs.text(
#         0.05, 0.95,
#         f'Robust (MAD trim)\ny = {a:.3g}x + {b:.3g}\n'
#         f'$R^2$ = {r2:.3f}\nkept: {keep.sum()}/{keep.size}',
#         transform=axs.transAxes, ha='right', va='top',
#         bbox=dict(boxstyle='round,pad=0.3', fc='white', alpha=0.8)
#     )
#plt.tight_layout()
axs.grid(True)
fig.subplots_adjust(bottom=0.2, right=0.8) 
# Improve the x-axis date formatting for all subplots.
axs.set_xlabel("Precipitation (mm)", fontsize=12)
axs.set_ylabel("Excess Sediment Yield (tons/km2)", fontsize=12)
    
# Save the combined plot in SVG and PNG formats.
plt.savefig(os.path.join(plot_folder, 'syield_vs_rain.svg'), format='svg', dpi=300)
plt.savefig(os.path.join(plot_folder, 'syield_vs_rain.png'), format='png', dpi=300)

column_name_p='prec_xkm2'
column_name_tc='totalyield'

fig, axs = plt.subplots(1, 1, figsize=(7, 3), sharex=True) # 
axs.plot(df_areas_prec[column_name_p], df_areas_prec[column_name_tc], linestyle='', color='black',
            marker='o', markersize=3)
axs.set_ylabel("Integrated Sed. Flux with baseflow (tons)", fontsize=12)
# ---- fit y = a*x + b
x=df_areas_prec[column_name_p]
y=df_areas_prec[column_name_tc]
if x.size>1:
    a, b = np.polyfit(x, y, 1)
    y_hat = a * x + b

    # ---- R^2
    ss_res = np.sum((y - y_hat)**2)
    ss_tot = np.sum((y - np.mean(y))**2)
    r2 = 1 - ss_res / ss_tot
    
    # ---- plot
    #fig, ax = plt.subplots(figsize=(6,4))
    #ax.scatter(x, y, alpha=0.6, s=20)
    
    # line over the x-range
    x_line = np.linspace(x.min(), x.max(), 200)
    axs.plot(x_line, a*x_line + b, linewidth=2)
    
    # annotate
    axs.text(
        0.05, 0.95,
        f'y = {a:.3g}x + {b:.3g}\n$R^2$ = {r2:.3f}',
        transform=axs.transAxes, ha='left', va='top',
        bbox=dict(boxstyle='round,pad=0.3', fc='white', alpha=0.8)
    )
# if np.isfinite(x).sum() > 1 and np.isfinite(y).sum() > 1:
#     a, b, keep = robust_fit_mad_trim(x, y, k=3.5)

#     y_hat = a * x + b
#     ss_res = np.sum((y - y_hat)**2)
#     ss_tot = np.sum((y - np.mean(y))**2)
#     r2 = 1 - ss_res / ss_tot if ss_tot != 0 else np.nan

#     x_line = np.linspace(np.nanmin(x), np.nanmax(x), 200)
#     axs.plot(x_line, a*x_line + b, linewidth=2)
#     axs.text(
#         0.05, 0.95,
#         f'Robust (MAD trim)\ny = {a:.3g}x + {b:.3g}\n'
#         f'$R^2$ = {r2:.3f}\nkept: {keep.sum()}/{keep.size}',
#         transform=axs.transAxes, ha='right', va='top',
#         bbox=dict(boxstyle='round,pad=0.3', fc='white', alpha=0.8)
#     )
#plt.tight_layout()
axs.grid(True)
  
# Improve the x-axis date formatting for all subplots.
axs.set_xlabel("Precipitation (mm*km2)", fontsize=12)
    
# Save the combined plot in SVG and PNG formats.
plt.savefig(os.path.join(plot_folder, 'sftot_vs_rain_km2.svg'), format='svg', dpi=300)
plt.savefig(os.path.join(plot_folder, 'sftot_vs_rain_km2.png'), format='png', dpi=300)


column_name_p='precsumkm2'
column_name_tc='totalyield'

fig, axs = plt.subplots(1, 1, figsize=(7, 3), sharex=True) # 
axs.plot(df_areas_prec[column_name_p], df_areas_prec[column_name_tc], linestyle='', color='black',
            marker='o', markersize=3)
axs.set_ylabel("Integrated Sed. Flux with baseflow (tons)", fontsize=12)
# ---- fit y = a*x + b
x=df_areas_prec[column_name_p]
y=df_areas_prec[column_name_tc]
if x.size>1:
    a, b = np.polyfit(x, y, 1)
    y_hat = a * x + b

    # ---- R^2
    ss_res = np.sum((y - y_hat)**2)
    ss_tot = np.sum((y - np.mean(y))**2)
    r2 = 1 - ss_res / ss_tot
    
    # ---- plot
    #fig, ax = plt.subplots(figsize=(6,4))
    #ax.scatter(x, y, alpha=0.6, s=20)
    
    # line over the x-range
    x_line = np.linspace(x.min(), x.max(), 200)
    axs.plot(x_line, a*x_line + b, linewidth=2)
    
    # annotate
    axs.text(
        0.05, 0.95,
        f'y = {a:.3g}x + {b:.3g}\n$R^2$ = {r2:.3f}',
        transform=axs.transAxes, ha='left', va='top',
        bbox=dict(boxstyle='round,pad=0.3', fc='white', alpha=0.8)
    )
    
# if np.isfinite(x).sum() > 1 and np.isfinite(y).sum() > 1:
#     a, b, keep = robust_fit_mad_trim(x, y, k=3.5)

#     y_hat = a * x + b
#     ss_res = np.sum((y - y_hat)**2)
#     ss_tot = np.sum((y - np.mean(y))**2)
#     r2 = 1 - ss_res / ss_tot if ss_tot != 0 else np.nan

#     x_line = np.linspace(np.nanmin(x), np.nanmax(x), 200)
#     axs.plot(x_line, a*x_line + b, linewidth=2)
#     axs.text(
#         0.05, 0.95,
#         f'Robust (MAD trim)\ny = {a:.3g}x + {b:.3g}\n'
#         f'$R^2$ = {r2:.3f}\nkept: {keep.sum()}/{keep.size}',
#         transform=axs.transAxes, ha='right', va='top',
#         bbox=dict(boxstyle='round,pad=0.3', fc='white', alpha=0.8)
#     )
#plt.tight_layout()
axs.grid(True)
  
# Improve the x-axis date formatting for all subplots.
axs.set_xlabel("Precipitation (mm)", fontsize=12)
    
# Save the combined plot in SVG and PNG formats.
plt.savefig(os.path.join(plot_folder, 'sftot_vs_rain.svg'), format='svg', dpi=300)
plt.savefig(os.path.join(plot_folder, 'sftot_vs_rain.png'), format='png', dpi=300)

# for each station with n>5
from pathlib import Path
column_name_p='precsumkm2'
column_name_tc='tcyield_divkm2'
OUTDIR = Path('station_scatterplots')  # folder to save individual PNGs (optional)
OUTDIR.mkdir(exist_ok=True)

df = df_areas_prec.copy()

# 1) keep only stations with >= minrows rows
minrows=2
keep = df['station_id'].value_counts()
keep = keep[keep >= minrows].index
df = df[df['station_id'].isin(keep)].copy()

# 2) ensure numeric + drop NAs/inf for plotting
df[column_name_p]  = pd.to_numeric(df[column_name_p], errors='coerce')
df[column_name_tc] = pd.to_numeric(df[column_name_tc], errors='coerce')
df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=[column_name_p, column_name_tc])

# 3) loop and plot one figure per station
for sid, g in df.groupby('station_id'):
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(g[column_name_p], g[column_name_tc], alpha=0.7, s=25)
    ax.set_title(f'station_id = {sid}  (n={len(g)})')
    ax.set_xlabel(column_name_p)
    ax.set_ylabel(column_name_tc)
    ax.grid(True, alpha=0.3)

    # optional: least-squares trend (skip if <2 points)
    if len(g) >= 2 and g[column_name_p].std(ddof=0) > 0:
        a, b = np.polyfit(g[column_name_p], g[column_name_tc], 1)
        x_line = np.linspace(g[column_name_p].min(), g[column_name_p].max(), 200)
        #ax.plot(x_line, a*x_line + b, linewidth=1, alpha=0.5)

    n = len(g)

    r2 = np.nan
    a = b = np.nan
    if n >= 2 and np.std(x, ddof=0) > 0 and np.std(y, ddof=0) > 0:
        # OLS line
        x = g[column_name_p].to_numpy()
        y = g[column_name_tc].to_numpy()
        a, b = np.polyfit(x, y, 1)
        y_hat = a * x + b
        ss_res = np.sum((y - y_hat) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        r2 = 1 - ss_res / ss_tot if ss_tot != 0 else np.nan

    # plot
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(x, y, alpha=0.7, s=25)
    ax.set_xlabel(column_name_p)
    ax.set_ylabel(column_name_tc)
    bestlag=g['best_lag_by_abs'].iloc[0]
    bestcorr=g['best_corr_by_abs'].iloc[0]
    title_r2 = f", R²={r2:.3f}" if np.isfinite(r2) else ""
    title_lag= f", lag={bestlag:.0f}" 
    title_gencorr= f", Gen. R²={bestcorr:.3f}"
    ax.set_title(f"station_id={sid}  (n={n}{title_r2}{title_lag}{title_gencorr})")
    ax.grid(True, alpha=0.3)

    # trend line if slope/intercept are valid
    if np.isfinite(a) and np.isfinite(b):
        x_line = np.linspace(x.min(), x.max(), 200)
        ax.plot(x_line, a * x_line + b, linewidth=1, alpha=0.5)
    # save each plot (optional)
    fig.tight_layout()
    fig.savefig(OUTDIR / f'scatter_fineline_{sid}.png', dpi=150)
    plt.close(fig)   # close to avoid too many open figures


# for each event, all stations
column_name_p='precsumkm2'
column_name_tc='tcyield_divkm2'
#from pathlib import Path
#column_name_p='prec_xkm2'
#column_name_tc='tcyield'
OUTDIR = Path('event_scatterplots')  # folder to save individual PNGs (optional)
OUTDIR.mkdir(exist_ok=True)

df = df_areas_prec.copy()

# 1) keep only stations with >= minrows rows
minrows=2
keep = df['IBTRaCS'].value_counts()
keep = keep[keep >= minrows].index
df = df[df['IBTRaCS'].isin(keep)].copy()

# 2) ensure numeric + drop NAs/inf for plotting
df[column_name_p]  = pd.to_numeric(df[column_name_p], errors='coerce')
df[column_name_tc] = pd.to_numeric(df[column_name_tc], errors='coerce')
df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=[column_name_p, column_name_tc])

# 3) loop and plot one figure per IBTRaCS
for sid, g in df.groupby('IBTRaCS'):
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(g[column_name_p], g[column_name_tc], alpha=0.7, s=25)
    ax.set_title(f'IBTRaCS = {sid}  (n={len(g)})')
    ax.set_xlabel(column_name_p)
    ax.set_ylabel(column_name_tc)
    ax.grid(True, alpha=0.3)

    # optional: least-squares trend (skip if <2 points)
    if len(g) >= 2 and g[column_name_p].std(ddof=0) > 0:
        a, b = np.polyfit(g[column_name_p], g[column_name_tc], 1)
        x_line = np.linspace(g[column_name_p].min(), g[column_name_p].max(), 200)
        ax.plot(x_line, a*x_line + b, linewidth=1, alpha=0.5)

    n = len(g)

    r2 = np.nan
    a = b = np.nan
    if n >= 2 and np.std(x, ddof=0) > 0 and np.std(y, ddof=0) > 0:
        # OLS line
        x = g[column_name_p].to_numpy()
        y = g[column_name_tc].to_numpy()
        a, b = np.polyfit(x, y, 1)
        y_hat = a * x + b
        ss_res = np.sum((y - y_hat) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        r2 = 1 - ss_res / ss_tot if ss_tot != 0 else np.nan

    # plot
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(x, y, alpha=0.7, s=25)
    ax.set_xlabel(column_name_p)
    ax.set_ylabel(column_name_tc)
    bestlag=np.mean(g['best_lag_by_abs'])
    bestcorr=np.mean(g['best_corr_by_abs'])
    title_r2 = f", R²={r2:.3f}" if np.isfinite(r2) else ""
    title_lag= f", lag={bestlag:.1f}" 
    title_gencorr= f", Gen. R²={bestcorr:.3f}"
    ax.set_title(f"IBTRaCS={sid}  (n={n}{title_r2}{title_lag}{title_gencorr})")
    ax.grid(True, alpha=0.3)

    # trend line if slope/intercept are valid
    if np.isfinite(a) and np.isfinite(b):
        x_line = np.linspace(x.min(), x.max(), 200)
        ax.plot(x_line, a * x_line + b, linewidth=1, alpha=0.5)
    # save each plot (optional)
    fig.tight_layout()
    fig.savefig(OUTDIR / f'scatter_fineline_{sid}.png', dpi=150)
    plt.close(fig)   # close to avoid too many open figures

#correlation of rainfall and sed flux

rows = []
results = []
for station_id in stations_list:
    print(station_id)
    folder_path = "D:/Luisa/data/TC_stations_2025_03_19/ssc/ANNrun/"+station_id  #
    rainfallcsv=basepath_prec+'TC-FLUX/'+station_id+'_hourly_mm_per_km2_2002_2024.csv'
    rainfall_df=pd.read_csv(rainfallcsv)
    makecsvname=(path_save_results+station_id+'_ssf_df'+'.csv')#
    merged_df=pd.read_csv(makecsvname)

    # s1, s2 are pandas Series with DatetimeIndex (irregular)
    # choose a resolution that makes sense for both (e.g., daily)
    rainfall_df['timestamp'] = pd.to_datetime(rainfall_df['timestamp_utc'], errors='coerce')  # add unit=... or format=... if needed
    merged_df['timestamp'] = pd.to_datetime(merged_df['date'], errors='coerce')
    rainfall_df = rainfall_df.dropna(subset=['timestamp']).set_index('timestamp').sort_index()
    merged_df = merged_df.dropna(subset=['timestamp']).set_index('timestamp').sort_index()
    s1r = rainfall_df['total_mm_per_km2'].resample('D').mean()          # or .sum(), .median(), etc.
    s2r = merged_df['sediment_flux'].resample('D').mean()
    # align on overlapping timestamps only
    aligned = pd.concat([s1r, s2r], axis=1, keys=['x','y']).dropna()
    corrd = aligned['x'].corr(aligned['y'], method='spearman')  # or 'spearman'
    #print(corr)
    
    #resample monthly
    s1r = rainfall_df['total_mm_per_km2'].resample('M').mean()          # or .sum(), .median(), etc.
    s2r = merged_df['sediment_flux'].resample('M').mean()
    # align on overlapping timestamps only
    aligned = pd.concat([s1r, s2r], axis=1, keys=['x','y']).dropna()
    corrm = aligned['x'].corr(aligned['y'], method='spearman')  # or 'spearman'
    #print(corr)

    #resample weekly
    s1r = rainfall_df['total_mm_per_km2'].resample('W').mean()          # or .sum(), .median(), etc.
    s2r = merged_df['sediment_flux'].resample('W').mean()
    # align on overlapping timestamps only
    aligned = pd.concat([s1r, s2r], axis=1, keys=['x','y']).dropna()
    corrw = aligned['x'].corr(aligned['y'], method='spearman')  # or 'spearman'
    #print(corr)
    
    rows.append({
        'station_id': station_id,
        'corr_p_ssf_daily':   corrd,
        'corr_p_ssf_weekly':  corrw,
        'corr_p_ssf_monthly': corrm,
    })
    
    # you already build these per-station:
    # merged_df: ['timestamp','sediment_flux']
    # rainfall_df: ['timestamp','tropicalcyclone_mm_per_km2']
    # (no station_id column needed if each df is already filtered to a single station)
    rainfall_df['timestamp'] = pd.to_datetime(rainfall_df['timestamp_utc'], errors='coerce')  # add unit=... or format=... if needed
    merged_df['timestamp'] = pd.to_datetime(merged_df['date'], errors='coerce')
    m = merged_df.copy()
    r = rainfall_df.copy()

    # timestamps -> datetime
    m['timestamp'] = pd.to_datetime(m['timestamp'], errors='coerce')
    r['timestamp'] = pd.to_datetime(r['timestamp'], errors='coerce')

    m = m.dropna(subset=['timestamp', 'sediment_flux'])
    r = r.dropna(subset=['timestamp', 'tropicalcyclone_mm_per_km2'])

    # year columns
    m['year'] = m['timestamp'].dt.year
    r['year'] = r['timestamp'].dt.year

    # yearly peak sediment flux (max)
    peak_flux = (
        m.groupby('year', as_index=False)['sediment_flux']
         .max()
         .rename(columns={'sediment_flux': 'peak_flux'})
    )

    # yearly TC rainfall (sum)
    tc_rain_year = (
        r.groupby('year', as_index=False)['tropicalcyclone_mm_per_km2']
         .sum(min_count=1)
         .rename(columns={'tropicalcyclone_mm_per_km2': 'tc_rain_year'})
    )

    # align: peak at year Y with rainfall from year Y-1
    prev = tc_rain_year.copy()
    prev['year'] = prev['year'] + 1
    prev = prev.rename(columns={'tc_rain_year': 'tc_rain_prev'})

    pairs = peak_flux.merge(prev, on='year', how='left').dropna(subset=['peak_flux','tc_rain_prev'])

    if len(pairs) >= 2:
        corr_val = pairs['peak_flux'].corr(pairs['tc_rain_prev'], method='spearman')  # or method='spearman'
    else:
        corr_val = np.nan

    results.append({'station_id': station_id, 'corr_peakflux_vs_prevTC': corr_val})

# make the summary table and save
corr_by_station = pd.DataFrame(results, columns=['station_id', 'corr_peakflux_vs_prevTC'])
corr_by_station.to_csv(path_save_results+'corr_peakflux_vs_prevTC_by_station.csv', index=False)
print(corr_by_station.head())

corr_df = pd.DataFrame(rows, columns=[
    'station_id', 'corr_p_ssf_daily', 'corr_p_ssf_weekly', 'corr_p_ssf_monthly'
])

# ---- save to file ----
corr_df.to_csv(path_save_results+'corr_by_station.csv', index=False)
    


# -----------------------------
#import numpy as np
#import pandas as pd

# ---- tweak these if your column names differ ----
FLUX_COL   = 'sediment_flux'
RAIN_COL   = 'total_mm_per_km2'
TS_FLUX    = 'timestamp'        # e.g., 'datetime_start' if that's your column
TS_RAIN    = 'timestamp'        # e.g., 'date' if that's your column
MAX_LAG    = 15                 # days
OUTFILE    = 'precip_vs_sedflux_xcorr_0_15d_by_station.csv'

def station_lag_corr(merged_df, rainfall_df, ts_flux=TS_FLUX, ts_rain=TS_RAIN,
                     flux_col=FLUX_COL, rain_col=RAIN_COL, max_lag=15, 
                     min_n=3):
    """Return dict {corr_lag0, ..., corr_lagN} for one station."""
    # copy + ensure datetime
    m = merged_df[[ts_flux, flux_col]].copy()
    r = rainfall_df[[ts_rain, rain_col]].copy()

    m[ts_flux] = pd.to_datetime(m[ts_flux], errors='coerce')
    r[ts_rain] = pd.to_datetime(r[ts_rain], errors='coerce')
    #m = m.set_index(ts_flux, drop=True)
    #if ts_flux in m.columns: m = m.drop(columns=[ts_flux])    #
    #r = r.set_index(ts_rain, drop=True)
    #if ts_rain in r.columns: r = r.drop(columns=[ts_rain])    # 
    m = m.dropna(subset=[ts_flux, flux_col]).sort_values(ts_flux)
    r = r.dropna(subset=[ts_rain, rain_col]).sort_values(ts_rain)

    fx_daily = m.resample('D', on=ts_flux)[flux_col].mean()   # 
    #fx_daily = fx_daily.interpolate(method='time', limit=365)
    pr_daily = r.resample('D', on=ts_rain)[rain_col].sum()    # 


    # align on date index
    df = pd.concat([pr_daily.rename('p'), fx_daily.rename('ssf')], axis=1)

   # compute correlations & counts for lags 0..max_lag
    corr_out, n_out = {}, {}
    for lag in range(max_lag + 1):
        d = pd.DataFrame({
            'p': df['p'],
            'ssf_lag': df['ssf'].shift(-lag)  # precip(t) vs sed(t+lag)
        }).dropna()
        n = len(d)
        n_out[f'n_lag{lag}'] = n
        if n >= min_n and d['p'].std(ddof=0) > 0 and d['ssf_lag'].std(ddof=0) > 0:
            corr_out[f'corr_lag{lag}'] = d['p'].corr(d['ssf_lag'],method='pearson')
        else:
            corr_out[f'corr_lag{lag}'] = np.nan
    # return both correlations and counts
    return df, corr_out, n_out

# ===== In your existing per-station loop =====
results = []

for sid in stations_list:
    station_id=sid
    print(station_id)
    folder_path = "D:/Luisa/data/TC_stations_2025_03_19/ssc/ANNrun/"+station_id  #
    rainfallcsv=basepath_prec+'TC-FLUX/'+station_id+'_hourly_mm_per_km2_2002_2024.csv'
    rainfall_df=pd.read_csv(rainfallcsv)
    makecsvname=(path_save_results+station_id+'_ssf_df'+'.csv')#
    merged_df=pd.read_csv(makecsvname)

    # s1, s2 are pandas Series with DatetimeIndex (irregular)
    # choose a resolution that makes sense for both (e.g., daily)
    rainfall_df['timestamp'] = pd.to_datetime(rainfall_df['timestamp_utc'], errors='coerce')  # add unit=... or format=... if needed
    merged_df['timestamp'] = pd.to_datetime(merged_df['date'], errors='coerce')
    #rainfall_df = rainfall_df.dropna(subset=['timestamp']).set_index('timestamp').sort_index()
    #merged_df = merged_df.dropna(subset=['timestamp']).set_index('timestamp').sort_index()
    # you already have per-station frames:
    # merged_df (sediment) and rainfall_df (precip) for this sid
    df, corrs, counts = station_lag_corr(merged_df, rainfall_df,
                             ts_flux=TS_FLUX, ts_rain=TS_RAIN,
                             flux_col=FLUX_COL, rain_col=RAIN_COL,
                             max_lag=MAX_LAG)
    row = {'station_id': sid}
    row.update(corrs)
    #results.append(row)
    row.update(counts)
    results.append(row)

# make table & save
corr_table = pd.DataFrame(results, columns=['station_id'] + [f'corr_lag{k}' for k in range(MAX_LAG+1)] +[f'n_lag{k}'    for k in range(MAX_LAG + 1)])
corr_table.to_csv(OUTFILE, index=False)
print(corr_table.head())

# (Optional) also record the best lag per station

lagcols = [f'corr_lag{k}' for k in range(MAX_LAG + 1)]
vals = corr_table[lagcols].to_numpy()
#absvals = vals

# handle rows that are all-NaN to avoid nanargmax issues
all_nan = np.isnan(vals).all(axis=1)
absvals_f = np.where(np.isnan(vals), -np.inf, vals)

idx = absvals_f.argmax(axis=1)  # column index of max corr per row
best_corr = vals[np.arange(len(vals)), idx]

# parse lag number from column names
lags = np.array([int(c.split('corr_lag')[1]) for c in lagcols], dtype='int64')
best_lag = lags[idx].astype('float')  # make room for NaN
best_lag[all_nan] = np.nan
best_corr[all_nan] = np.nan

corr_table['best_lag_by_abs'] = best_lag
corr_table['best_corr_by_abs'] = best_corr

corr_table_2 = df_areas_km2.merge(corr_table, left_on='station_id_str', right_on='station_id', how='inner')

corr_table_2.to_csv(OUTFILE, index=False)

corr_table_3=corr_table_2[corr_table_2['best_corr_by_abs']>0.2]
c_area_pSSF=corr_table_2['area_km2'].corr(corr_table_2['best_lag_by_abs'], method='pearson')
# no filters
# pearson - 0.233

corr_table_3['area_km2'].corr(corr_table_3['best_lag_by_abs'], method='spearman')
# no filters
# pearson - 0.357
# spearman - 0.355


# correlation of Q and SSC
# ---- tweak these if your column names differ ----
FLUX_COL   = 'SSC'
RAIN_COL   = 'discharge_m3/s'
TS_FLUX    = 'timestamp'        # e.g., 'datetime_start' if that's your column
TS_RAIN    = 'timestamp'        # e.g., 'date' if that's your column
MAX_LAG    = 15                 # days
OUTFILE    = 'Q_vs_SSC_xcorr_0_15d_by_station.csv'

def station_lag_corr_ssc(merged_df, rainfall_df, ts_flux=TS_FLUX, ts_rain=TS_RAIN,
                     flux_col=FLUX_COL, rain_col=RAIN_COL, max_lag=15, 
                     min_n=3):
    """Return dict {corr_lag0, ..., corr_lagN} for one station."""
    # copy + ensure datetime
    m = merged_df[[ts_flux, flux_col]].copy()
    r = rainfall_df[[ts_rain, rain_col]].copy()

    m[ts_flux] = pd.to_datetime(m[ts_flux], errors='coerce')
    r[ts_rain] = pd.to_datetime(r[ts_rain], errors='coerce')
    #m = m.set_index(ts_flux, drop=True)
    #if ts_flux in m.columns: m = m.drop(columns=[ts_flux])    #
    #r = r.set_index(ts_rain, drop=True)
    #if ts_rain in r.columns: r = r.drop(columns=[ts_rain])    # 
    m = m.dropna(subset=[ts_flux, flux_col]).sort_values(ts_flux)
    r = r.dropna(subset=[ts_rain, rain_col]).sort_values(ts_rain)

    fx_daily = m.resample('D', on=ts_flux)[flux_col].mean()   # 
    #fx_daily = fx_daily.interpolate(method='time', limit=365)
    pr_daily = r.resample('D', on=ts_rain)[rain_col].mean()    # 


    # align on date index
    df = pd.concat([pr_daily.rename('p'), fx_daily.rename('ssf')], axis=1)

   # compute correlations & counts for lags 0..max_lag
    corr_out, n_out = {}, {}
    for lag in range(max_lag + 1):
        d = pd.DataFrame({
            'p': df['p'],
            'ssf_lag': df['ssf'].shift(-lag)  # precip(t) vs sed(t+lag)
        }).dropna()
        n = len(d)
        n_out[f'n_lag{lag}'] = n
        if n >= min_n and d['p'].std(ddof=0) > 0 and d['ssf_lag'].std(ddof=0) > 0:
            corr_out[f'corr_lag{lag}'] = d['p'].corr(d['ssf_lag'], method='pearson')
        else:
            corr_out[f'corr_lag{lag}'] = np.nan
    # return both correlations and counts
    return corr_out, n_out

# ===== In your existing per-station loop =====
results = []

for sid in stations_list:
    station_id=sid
    print(station_id)
    folder_path = "D:/Luisa/data/TC_stations_2025_03_19/ssc/ANNrun/"+station_id  #
    
    discharge_file ="D:/Luisa/data/TC_stations_2025_03_19/discharge/"+station_id+'.csv'  #"D:/Luisa/projects/hurricane_ssc/case_proposal/newriver_WV/discharge_m3s.csv"
    discharge_df = pd.read_csv(discharge_file)
    discharge_df['date'] = pd.to_datetime(discharge_df['date'], errors='coerce')
    
    for irow,row in discharge_df.iterrows():
        if row['discharge']<0:
            discharge_df.loc[irow, 'discharge']=0.0
            #discharge_df['discharge'][irow]=0.0
    
    # transform discharge units
    discharge_df['discharge_m3/s']=discharge_df['discharge'].astype(float)
    for irow,row in discharge_df.iterrows():
        if row['unit']=='m3/s':
            #discharge_df['discharge_m3/s'][irow]=row['discharge']
            discharge_df.loc[irow, 'discharge_m3/s']=row['discharge']
        elif row['unit']=='ft3/s':
            discharge_df.loc[irow, 'discharge_m3/s']=row['discharge']*0.0283168
            
    makecsvname=(path_save_results+station_id+'_ssf_df'+'.csv')#
    merged_df=pd.read_csv(makecsvname)

    # s1, s2 are pandas Series with DatetimeIndex (irregular)
    # choose a resolution that makes sense for both (e.g., daily)
    discharge_df['timestamp'] = pd.to_datetime(discharge_df['date'], errors='coerce')  # add unit=... or format=... if needed
    discharge_df = discharge_df.sort_values('timestamp', ascending=True, na_position='last')
    merged_df['timestamp'] = pd.to_datetime(merged_df['date'], errors='coerce')
    merged_df = merged_df.sort_values('timestamp', ascending=True, na_position='last')
    #rainfall_df = rainfall_df.dropna(subset=['timestamp']).set_index('timestamp').sort_index()
    #merged_df = merged_df.dropna(subset=['timestamp']).set_index('timestamp').sort_index()
    # you already have per-station frames:
    # merged_df (sediment) and rainfall_df (precip) for this sid
    corrs, counts = station_lag_corr_ssc(merged_df, discharge_df,
                             ts_flux=TS_FLUX, ts_rain=TS_RAIN,
                             flux_col=FLUX_COL, rain_col=RAIN_COL,
                             max_lag=MAX_LAG)
    row = {'station_id': sid}
    row.update(corrs)
    #results.append(row)
    row.update(counts)
    results.append(row)

# make table & save
corr_table = pd.DataFrame(results, columns=['station_id'] + [f'corr_lag{k}' for k in range(MAX_LAG+1)] +[f'n_lag{k}'    for k in range(MAX_LAG + 1)])
corr_table.to_csv(OUTFILE, index=False)
print(corr_table.head())

# (Optional) also record the best lag per station

lagcols = [f'corr_lag{k}' for k in range(MAX_LAG + 1)]
vals = corr_table[lagcols].to_numpy()
#absvals = vals

# handle rows that are all-NaN to avoid nanargmax issues
all_nan = np.isnan(vals).all(axis=1)
absvals_f = np.where(np.isnan(vals), -np.inf, vals)

idx = absvals_f.argmax(axis=1)  # column index of max corr per row
best_corr = vals[np.arange(len(vals)), idx]

# parse lag number from column names
lags = np.array([int(c.split('corr_lag')[1]) for c in lagcols], dtype='int64')
best_lag = lags[idx].astype('float')  # make room for NaN
best_lag[all_nan] = np.nan
best_corr[all_nan] = np.nan

corr_table['best_lag_by_abs'] = best_lag
corr_table['best_corr_by_abs'] = best_corr

corr_table_2 = df_areas_km2.merge(corr_table, left_on='station_id_str', right_on='station_id', how='inner')

corr_table_2.to_csv(OUTFILE, index=False)

corr_table_3=corr_table_2[corr_table_2['best_corr_by_abs']>0.2]
c_area_QSSC=corr_table_2['area_km2'].corr(corr_table_2['best_lag_by_abs'], method='pearson')
# no filters
# -0.08


#corr_table_3['area_km2'].corr(corr_table_3['best_lag_by_abs'], method='spearman')
# no filters



# rainfall and Q
FLUX_COL   = 'discharge_m3/s'
RAIN_COL   = 'total_mm_per_km2'
TS_FLUX    = 'timestamp'        # e.g., 'datetime_start' if that's your column
TS_RAIN    = 'timestamp'        # e.g., 'date' if that's your column
MAX_LAG    = 15                 # days
OUTFILE    = 'p_vs_Q_xcorr_0_15d_by_station.csv'
results = []
for sid in stations_list:
    station_id=sid
    print(station_id)

    rainfallcsv=basepath_prec+'TC-FLUX/'+station_id+'_hourly_mm_per_km2_2002_2024.csv'
    rainfall_df=pd.read_csv(rainfallcsv)
    rainfall_df['timestamp'] = pd.to_datetime(rainfall_df['timestamp_utc'], errors='coerce')  # add unit=... or format=... if needed
    rainfall_df = rainfall_df.sort_values('timestamp', ascending=True, na_position='last')
    
    discharge_file ="D:/Luisa/data/TC_stations_2025_03_19/discharge/"+station_id+'.csv'  #"D:/Luisa/projects/hurricane_ssc/case_proposal/newriver_WV/discharge_m3s.csv"
    discharge_df = pd.read_csv(discharge_file)
    #discharge_df['date'] = pd.to_datetime(discharge_df['date'], errors='coerce')
    
    for irow,row in discharge_df.iterrows():
        if row['discharge']<0:
            discharge_df.loc[irow, 'discharge']=0.0
            #discharge_df['discharge'][irow]=0.0
    
    # transform discharge units
    discharge_df['discharge_m3/s']=discharge_df['discharge'].astype(float)
    for irow,row in discharge_df.iterrows():
        if row['unit']=='m3/s':
            #discharge_df['discharge_m3/s'][irow]=row['discharge']
            discharge_df.loc[irow, 'discharge_m3/s']=row['discharge']
        elif row['unit']=='ft3/s':
            discharge_df.loc[irow, 'discharge_m3/s']=row['discharge']*0.0283168

    # s1, s2 are pandas Series with DatetimeIndex (irregular)
    # choose a resolution that makes sense for both (e.g., daily)
    discharge_df['timestamp'] = pd.to_datetime(discharge_df['date'], errors='coerce')  # add unit=... or format=... if needed
    discharge_df = discharge_df.sort_values('timestamp', ascending=True, na_position='last')    

    df, corrs, counts = station_lag_corr(discharge_df, rainfall_df,
                             ts_flux=TS_FLUX, ts_rain=TS_RAIN,
                             flux_col=FLUX_COL, rain_col=RAIN_COL,
                             max_lag=MAX_LAG)
    row = {'station_id': sid}
    row.update(corrs)
    #results.append(row)
    row.update(counts)
    results.append(row)

# make table & save
corr_table = pd.DataFrame(results, columns=['station_id'] + [f'corr_lag{k}' for k in range(MAX_LAG+1)] +[f'n_lag{k}'    for k in range(MAX_LAG + 1)])
corr_table.to_csv(OUTFILE, index=False)
print(corr_table.head())

# (Optional) also record the best lag per station

lagcols = [f'corr_lag{k}' for k in range(MAX_LAG + 1)]
vals = corr_table[lagcols].to_numpy()
#absvals = vals

# handle rows that are all-NaN to avoid nanargmax issues
all_nan = np.isnan(vals).all(axis=1)
absvals_f = np.where(np.isnan(vals), -np.inf, vals)

idx = absvals_f.argmax(axis=1)  # column index of max corr per row
best_corr = vals[np.arange(len(vals)), idx]

# parse lag number from column names
lags = np.array([int(c.split('corr_lag')[1]) for c in lagcols], dtype='int64')
best_lag = lags[idx].astype('float')  # make room for NaN
best_lag[all_nan] = np.nan
best_corr[all_nan] = np.nan

corr_table['best_lag_by_abs'] = best_lag
corr_table['best_corr_by_abs'] = best_corr

corr_table_2 = df_areas_km2.merge(corr_table, left_on='station_id_str', right_on='station_id', how='inner')

corr_table_2.to_csv(OUTFILE, index=False)

corr_table_3=corr_table_2[corr_table_2['best_corr_by_abs']>0.2]
corr_table_2['area_km2'].corr(corr_table_2['best_lag_by_abs'], method='pearson')
# no filters
# pearson - 0.3457
# spearman - 0.4322

corr_table_3['area_km2'].corr(corr_table_3['best_lag_by_abs'], method='spearman')


