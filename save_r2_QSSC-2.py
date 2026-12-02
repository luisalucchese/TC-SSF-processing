# -*- coding: utf-8 -*-
"""
Script to pair 10 real TC and Non-TC rainfall events within the SAME STATION:
  Matching Criteria:
    - Same Station ID
    - Minimum Total Precipitation threshold >= 5.0 mm/km²
    - Parameters used for distance matching: Total Precipitation & Duration

Plots their real daily sediment flux response hydrographs (kg/s) on the same
relative time axis, with river names in titles and event dates/stats in legends.

@author: Luisa Lucchese 
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.spatial.distance import cdist

# ═══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION & PATHS
# ═══════════════════════════════════════════════════════════════════════════════
basepath        = "D:/TC_project/data/TC_prec_2025_10_14/"
nontc_yield_dir = basepath + "nontcs_QSSCpred_yield/"
tc_yield_dir    = basepath + "tcs_QSSCpred_yield/"
ssf_dir         = basepath + "nontcs_QSSCpred_yield/"   # non-TC _ssf_df files
tc_ssf_dir      = basepath + "tcs_QSSCpred_yield/"      # TC _ssf_df files
plot_dir        = basepath + "figs_paired_same_station_min5mm/"

MIN_PRECIP_THRESHOLD = 5.0  # Filter events under 5 mm/km²

os.makedirs(plot_dir, exist_ok=True)

stations_list = [
    '02313000',
    '01642190', '02035000', '02080500', '02084000', '02105769',
    '02129000', '02171500', '02198500', '02226160', '02236125',
    '02292900', '02323592', '02330150', '02359170',
    '02366500', '02428400', '02469761', '02479000', '02489500',
    '04260500', '04290500', '07374525',
    '01017000', '01059000', '01066000', '01100000', '01184000',
    '01205500', '08030500', '08041780', '08067000', '08114000',
    '08162500', '01358000', '01463500', '01578310',
]

# USGS Station ID to River / Station Name mapping
STATION_NAMES = {
    '01017000': 'Aroostook River at Washburn, ME',
    '01059000': 'Androscoggin River near Auburn, ME',
    '01066000': 'Saco River at Cornish, ME',
    '01100000': 'Merrimack River bl Concord River at Lowell, MA',
    '01184000': 'Connecticut River at Thompsonville, CT',
    '01205500': 'Housatonic River at Stevenson, CT',
    '01358000': 'Hudson River at Green Island, NY',
    '01463500': 'Delaware River at Trenton, NJ',
    '01578310': 'Susquehanna River at Conowingo, MD',
    '01642190': 'Monocacy River at Reichs Ford Bridge, MD',
    '02035000': 'James River at Cartersville, VA',
    '02080500': 'Roanoke River at Roanoke Rapids, NC',
    '02084000': 'Tar River at Greenville, NC',
    '02105769': 'Cape Fear River at Lock #1 near Kelly, NC',
    '02129000': 'Pee Dee River near Rockingham, NC',
    '02171500': 'Santee River near Pineville, SC',
    '02198500': 'Savannah River near Clyo, GA',
    '02226160': 'Altamaha River at Everett City, GA',
    '02236125': 'St. Johns River near De Land, FL',
    '02292900': 'Caloosahatchee River at S-79 near Olga, FL',
    '02313000': 'Withlacoochee River near Holder, FL',
    '02323592': 'Suwannee River ab Gopher River near Suwannee, FL',
    '02330150': 'Ochlockonee River near Smith Creek, FL',
    '02359170': 'Apalachicola River near Sumatra, FL',
    '02366500': 'Choctawhatchee River near Bruce, FL',
    '02428400': 'Alabama River at Claiborne L&D, AL',
    '02469761': 'Tombigbee River at Coffeeville L&D, AL',
    '02479000': 'Pascagoula River at Merrill, MS',
    '02489500': 'Pearl River near Bogalusa, LA',
    '04260500': 'Black River at Watertown, NY',
    '04290500': 'Winooski River near Essex Junction, VT',
    '07374525': 'Mississippi River at Belle Chasse, LA',
    '08030500': 'Sabine River near Ruliff, TX',
    '08041780': 'Neches River Saltwater Barrier at Beaumont, TX',
    '08067000': 'Trinity River at Liberty, TX',
    '08114000': 'Brazos River at Richmond, TX',
    '08162500': 'Colorado River near Bay City, TX',
}


# -------------------------------------------------------------------------------
# 1. LOAD ALL TC AND NON-TC EVENTS (WITH >= 5mm THRESHOLD FILTER)
# -------------------------------------------------------------------------------
def load_all_event_summaries():
    all_tc = []
    all_nontc = []

    for st in stations_list:
        st_str = str(st).zfill(8)
        nontc_csv = os.path.join(nontc_yield_dir, f"{st_str}_yield_fixed_20260626.csv")
        tc_csv    = os.path.join(tc_yield_dir,    f"{st_str}_yield_fixed_20260624.csv")

        # Read Non-TC
        if os.path.exists(nontc_csv):
            df_nt = pd.read_csv(nontc_csv)
            df_nt['station_id'] = st_str
            p_col = 'total_nontc_mm_per_km2' if 'total_nontc_mm_per_km2' in df_nt.columns else 'precsumkm2'
            if p_col in df_nt.columns and 'totalyield' in df_nt.columns:
                df_nt['precip'] = df_nt[p_col]
                df_nt['yield']  = df_nt['totalyield']
                all_nontc.append(df_nt)

        # Read TC
        if os.path.exists(tc_csv):
            df_tc = pd.read_csv(tc_csv)
            df_tc['station_id'] = st_str
            if 'precsumkm2' in df_tc.columns and 'totalyield' in df_tc.columns:
                df_tc['precip'] = df_tc['precsumkm2']
                df_tc['yield']  = df_tc['totalyield']
                all_tc.append(df_tc)

    df_tc_all    = pd.concat(all_tc, ignore_index=True) if all_tc else pd.DataFrame()
    df_nontc_all = pd.concat(all_nontc, ignore_index=True) if all_nontc else pd.DataFrame()

    # Calculate duration and filter events under threshold
    for df in [df_tc_all, df_nontc_all]:
        if not df.empty:
            df['datetime_start'] = pd.to_datetime(df['datetime_start'])
            df['datetime_end_expand'] = pd.to_datetime(df['datetime_end_expand'])
            df['duration_days'] = (
                (df['datetime_end_expand'] - df['datetime_start']).dt.total_seconds() / 86400.0
            ).clip(lower=1.0)

    # Filter precip >= 5 mm
    df_tc_all    = df_tc_all[df_tc_all['precip'] >= MIN_PRECIP_THRESHOLD].copy()
    df_nontc_all = df_nontc_all[df_nontc_all['precip'] >= MIN_PRECIP_THRESHOLD].copy()

    return df_tc_all, df_nontc_all


# -------------------------------------------------------------------------------
# 2. MATCH REAL TC AND NON-TC EVENTS WITHIN THE SAME STATION ONLY
# -------------------------------------------------------------------------------
def find_matched_event_pairs_same_station(df_tc: pd.DataFrame, df_nontc: pd.DataFrame, top_n: int = 10):
    features = ['precip', 'duration_days']
    
    tc_clean    = df_tc.dropna(subset=features + ['datetime_start', 'datetime_end_expand', 'station_id']).copy()
    nontc_clean = df_nontc.dropna(subset=features + ['datetime_start', 'datetime_end_expand', 'station_id']).copy()

    # Normalize globally across both datasets to maintain distance comparability
    combined = pd.concat([tc_clean[features], nontc_clean[features]], axis=0)
    means = combined.mean()
    stds  = combined.std().replace(0, 1.0)

    tc_clean[['norm_precip', 'norm_dur']]    = (tc_clean[features] - means) / stds
    nontc_clean[['norm_precip', 'norm_dur']] = (nontc_clean[features] - means) / stds

    matched_pairs = []

    # Iterate station by station to guarantee intra-station matching
    for station in stations_list:
        st_id = str(station).zfill(8)
        st_tc    = tc_clean[tc_clean['station_id'] == st_id].copy()
        st_nontc = nontc_clean[nontc_clean['station_id'] == st_id].copy()

        if st_tc.empty or st_nontc.empty:
            continue

        # Check if CSV already carries a station/river name column, otherwise use dictionary
        station_name = STATION_NAMES.get(st_id, f"Station {st_id}")
        for name_col in ['station_name', 'site_no_name', 'river_name', 'NAME']:
            if name_col in st_tc.columns and pd.notna(st_tc[name_col].iloc[0]):
                station_name = str(st_tc[name_col].iloc[0])
                break

        tc_feats    = st_tc[['norm_precip', 'norm_dur']].values
        nontc_feats = st_nontc[['norm_precip', 'norm_dur']].values

        # Pairwise distance matrix for events at this station
        dist_mat = cdist(tc_feats, nontc_feats, metric='euclidean')

        used_nontc_idx = set()
        for i in range(len(st_tc)):
            sorted_indices = np.argsort(dist_mat[i, :])
            for j in sorted_indices:
                if j not in used_nontc_idx:
                    used_nontc_idx.add(j)
                    tc_row    = st_tc.iloc[i]
                    nontc_row = st_nontc.iloc[j]

                    matched_pairs.append({
                        'station_id':     st_id,
                        'station_name':   station_name,
                        'tc_start':       tc_row['datetime_start'],
                        'tc_end':         tc_row['datetime_end_expand'],
                        'tc_precip':      tc_row['precip'],
                        'tc_duration':    tc_row['duration_days'],
                        'tc_yield':       tc_row['yield'],

                        'nontc_start':    nontc_row['datetime_start'],
                        'nontc_end':      nontc_row['datetime_end_expand'],
                        'nontc_precip':   nontc_row['precip'],
                        'nontc_duration': nontc_row['duration_days'],
                        'nontc_yield':    nontc_row['yield'],

                        'distance':       dist_mat[i, j]
                    })
                    break

    pairs_df = pd.DataFrame(matched_pairs).sort_values(by='distance').reset_index(drop=True)
    return pairs_df.head(top_n)


# -------------------------------------------------------------------------------
# 3. PLOT MATCHED SAME-STATION HYDROGRAPHS
# -------------------------------------------------------------------------------
def plot_top_matched_pairs(pairs_df: pd.DataFrame):
    fig, axes = plt.subplots(5, 2, figsize=(15, 20), sharex=False, sharey=False)
    axes = axes.flatten()

    for idx, row in pairs_df.iterrows():
        ax = axes[idx]
        st_id   = row['station_id']
        st_name = row['station_name']

        # Paths for daily time series
        tc_ssf_file    = os.path.join(tc_ssf_dir, f"{st_id}_ssf_df_fixed_20260624.csv")
        nontc_ssf_file = os.path.join(ssf_dir,    f"{st_id}_ssf_df_fixed_20260626.csv")

        sub_tc = pd.DataFrame()
        sub_nontc = pd.DataFrame()

        if os.path.exists(tc_ssf_file):
            df_tc_ssf = pd.read_csv(tc_ssf_file, parse_dates=['date'])
            mask_tc = (df_tc_ssf['date'] >= row['tc_start']) & (df_tc_ssf['date'] <= row['tc_end'])
            sub_tc = df_tc_ssf.loc[mask_tc].copy()
            if not sub_tc.empty:
                sub_tc['rel_days'] = (sub_tc['date'] - sub_tc['date'].iloc[0]).dt.total_seconds() / 86400.0

        if os.path.exists(nontc_ssf_file):
            df_nontc_ssf = pd.read_csv(nontc_ssf_file, parse_dates=['date'])
            mask_nontc = (df_nontc_ssf['date'] >= row['nontc_start']) & (df_nontc_ssf['date'] <= row['nontc_end'])
            sub_nontc = df_nontc_ssf.loc[mask_nontc].copy()
            if not sub_nontc.empty:
                sub_nontc['rel_days'] = (sub_nontc['date'] - sub_nontc['date'].iloc[0]).dt.total_seconds() / 86400.0

        flux_col = 'sediment_flux'

        # Format start dates like "15 January 2016"
        nontc_date_str = pd.to_datetime(row['nontc_start']).strftime('%d %B %Y')
        tc_date_str    = pd.to_datetime(row['tc_start']).strftime('%d %B %Y')

        # Non-TC plot with start date, precip, and duration in legend
        if not sub_nontc.empty and flux_col in sub_nontc.columns:
            nontc_label = (
                f"Non-TC ({nontc_date_str} | "
                f"{row['nontc_precip']:.1f} mm, {row['nontc_duration']:.1f} d)"
            )
            ax.plot(sub_nontc['rel_days'], sub_nontc[flux_col], color='#378ADD', linewidth=2.0, 
                    marker='o', markersize=4, label=nontc_label)
            ax.fill_between(sub_nontc['rel_days'], sub_nontc[flux_col], color='#378ADD', alpha=0.15)

        # TC plot with start date, precip, and duration in legend
        if not sub_tc.empty and flux_col in sub_tc.columns:
            tc_label = (
                f"TC ({tc_date_str} | "
                f"{row['tc_precip']:.1f} mm, {row['tc_duration']:.1f} d)"
            )
            ax.plot(sub_tc['rel_days'], sub_tc[flux_col], color='#D85A30', linewidth=2.0, 
                    marker='s', markersize=4, label=tc_label)
            ax.fill_between(sub_tc['rel_days'], sub_tc[flux_col], color='#D85A30', alpha=0.15)

        ax.set_title(f"Pair #{idx+1} — {st_name} ({st_id})", fontsize=10, fontweight='bold')
        ax.set_xlabel("Days from Event Start", fontsize=9)
        ax.set_ylabel("Sediment Flux (kg/s)", fontsize=9)
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=7.5, loc='upper right', framealpha=0.9)

    plt.tight_layout()
    plot_file = os.path.join(plot_dir, "matched_tc_vs_nontc_same_station.png")
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    plt.savefig(plot_file.replace('.png', '.svg'), format='svg', bbox_inches='tight')
    plt.close()
    print(f"Plot successfully saved → {plot_file}")


# -------------------------------------------------------------------------------
# MAIN EXECUTION
# -------------------------------------------------------------------------------
if __name__ == '__main__':
    print("Loading event summaries (filtering >= 5.0 mm)...")
    df_tc_all, df_nontc_all = load_all_event_summaries()

    if not df_tc_all.empty and not df_nontc_all.empty:
        print(f"Filtered dataset: {len(df_tc_all)} TC events and {len(df_nontc_all)} Non-TC events.")
        print("Finding top 10 matched pairs within the same station...")
        top_10_pairs = find_matched_event_pairs_same_station(df_tc_all, df_nontc_all, top_n=10)
        
        if not top_10_pairs.empty:
            summary_csv = os.path.join(plot_dir, "matched_same_station_pairs_summary.csv")
            top_10_pairs.to_csv(summary_csv, index=False)
            print(f"Matched pairs metadata saved → {summary_csv}")

            print("Plotting matched hydrographs...")
            plot_top_matched_pairs(top_10_pairs)
        else:
            print("No matching pairs found under current thresholds.")
    else:
        print("Error: Could not find valid TC or Non-TC events meeting criteria.")
        
        