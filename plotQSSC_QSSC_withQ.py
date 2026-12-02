# -*- coding: utf-8 -*-
"""
Created on Tue Apr 14 12:03:27 2026

@author: LUV14
"""

# -*- coding: utf-8 -*-
"""
Created on Thu Mar  6 13:01:40 2025

Plot SSC in the whole time series - based on rainfall dates
dailydef - define sedflux daily based on a linear estimation of SSC + daily discharge

@author: Luisa Lucchese
"""

import os
import glob
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime, timedelta
import numpy as np

trapmanual=False

# ---- added settings ----
MIN_DAYS_PER_YEAR = 360      # keep a calendar year only if it has >= this many valid flux days
OUTPUT_SUFFIX = '_fixed_20260624'     # appended to every output filename so old results stay for comparison
import integrate.basin_sediment_flux as bsf   # total-sediment integrator (keep this .py in the same folder)

# C:/ProgramData/anaconda3/envs/osgeo2/pythonw.exe
# run on tensorflow - C:/ProgramData/anaconda3/envs/tensorflow/pythonw.exe

# Define the directory containing the CSV files.
#folder_path = "D:/Luisa/data/deployment_htc_2025_feb/NSF_points_HLSs/USGS_station_pt/ANNrun"  # <-- update this with your folder path
basepath_prec="D:/Luisa/data/TC_prec_2025_10_14/"
#prec_dates=basepath_prec+"FLUX_times/tc_event_windows_by_huc_merged_v2.csv" #without withlacoochee
prec_dates=basepath_prec+"TC-FLUX_times/tc_event_windows_by_huc_merged_ibtracs.csv"
csvfilepath_area="D:/Luisa/data/TC_prec_2025_10_14/basin_data/basinareas.csv"
#distance_km='300' #'+distance_km+'

#rainfallcsv='D:/Luisa/data/TC_stations_2025_03_19/rainfall/nsf_daily_tc_flux_huc8_02080205.csv'
plotrain=True
joinwithibtracs=False

path_save_results= 'D:/Luisa/data/TC_prec_2025_10_14/tcs_QSSCpred'+'_yield/'

path_csv_lag="D:/Luisa/data/TC_prec_2025_10_14/tcs_bydate_yield/precip_vs_sedflux_xcorr_0_15d_by_station.csv"

#stations_list= ['02129000']
stations_list= [ '02313000',\
                '01642190', '02035000', '02080500', '02084000', '02105769',\
                '02129000', '02171500', '02198500', '02226160', '02236125',\
                '02292900',  '02323592', '02330150', '02359170',\
                '02366500', '02428400', '02469761', '02479000', '02489500',\
                '04260500', '04290500', '07374525',\
                '01017000', \
                    '01059000', '01066000', '01100000', '01184000', \
                    '01205500', '08030500', '08041780', '08067000', '08114000',\
                    '08162500',  '01358000', '01463500', '01578310']#, \
                        #'02313000'] #new withlacoochee
#'08407500' - no tc_200km (no tc near) '05133500',  '05102500' same

#stations_list=['02035000'] #James River only
# '02313250' old withlacoochee


df_sedyield=pd.DataFrame(columns=['stationid', 'tcyield'])

#load areas
df_areas_km2 = pd.read_csv(csvfilepath_area)
df_areas_km2['station_id_str'] = df_areas_km2['layer'].astype(str).str.slice(-8, )
df_areas_km2['station_id']=df_areas_km2['station_id_str'].astype(int)

#load lags
df_lags = pd.read_csv(path_csv_lag)
df_lags['station_id_str']=df_lags['station_id_str'].astype(int).astype(str)
df_lags['station_id_str']=df_lags['station_id_str'].str.zfill(8)

df_prec_dates = pd.read_csv(prec_dates)
# Convert the 'date' column to datetime objects.
df_prec_dates ['datetime_start'] = pd.to_datetime(df_prec_dates['TC_start_date'], errors='coerce')
df_prec_dates ['datetime_end'] = pd.to_datetime(df_prec_dates['TC_end_date'], errors='coerce')
df_prec_dates ['station_id']=(df_prec_dates['HUC_ID']).astype("Int64").astype("string").str.zfill(8)

df_prec_dates_2 = df_lags.merge(df_prec_dates, left_on='station_id_str', right_on='station_id', how='inner')

df_prec_dates_2['datetime_end_expand'] = (
    df_prec_dates_2['datetime_end']
    + pd.to_timedelta(df_prec_dates_2['best_lag_by_abs']*2.0, unit='D')) #*2 assumes the same rate the tail end of the Q event
tc_positive=pd.DataFrame()
tc_eventsstations=pd.DataFrame()

df_prec_dates=df_prec_dates_2
#station_id=stations_list[5]#'01017000'#'02035000'


#function definition

# -----------------------------
# Helpers
# -----------------------------
def _to_datetime(series):
    s = pd.to_datetime(series)
    # force to midnight for daily
    return s.dt.floor('D')

def _decimal_year(dt_index):
    # convert Timestamp index to decimal year floats
    year = dt_index.year
    start = pd.to_datetime(year.astype(str) + '-01-01')
    next_start = pd.to_datetime((year + 1).astype(str) + '-01-01')
    return year + (dt_index - start) / (next_start - start)

def _doy(dt_index):
    return dt_index.dayofyear.astype(int)

def _season_dist(doy_a, doy_b):
    # circular distance on [1..365]
    diff = np.abs(doy_a - doy_b)
    return np.minimum(diff, 365 - diff)

def _safe_wls(X, y, w, ridge=1e-6):
    """
    Weighted least squares with tiny ridge to stabilize.
    X: (n, p), y: (n,), w: (n,)
    returns beta (p,)
    """
    # Filter positive weights
    m = w > 0
    if m.sum() < X.shape[1]:
        return None  # not enough information
    Xw = X[m] * np.sqrt(w[m])[:, None]
    yw = y[m] * np.sqrt(w[m])
    # Normal equations with ridge
    XtX = Xw.T @ Xw + ridge * np.eye(X.shape[1])
    Xty = Xw.T @ yw
    try:
        beta = np.linalg.solve(XtX, Xty)
        return beta
    except np.linalg.LinAlgError:
        return None

# -----------------------------
# Main interpolation function
# -----------------------------




def powerlaw_q_to_ssc_interpolate(
    ssc_samples: pd.DataFrame,
    q_daily: pd.DataFrame,
    date_col: str = "date",
    ssc_col: str = "SSC",
    q_col: str = "discharge_m3/s",
    group_cols=None,                 # e.g., "station_id" or ["station_id"]
    min_effective_n: int = 5,
    compute_flux: bool = True,
    return_fit_params: bool = True
) -> pd.DataFrame:
    """
    Fit SSC = a * Q^b using sample-day SSC and the day's Q (from q_daily),
    then predict SSC for all daily Q rows. If observed SSC exists on a date,
    keep it as 'ssc_obs' and prefer it over predictions in 'ssc_used'.

    Units for flux (if compute_flux=True): SSC [mg/L], Q [m^3/s] => tonnes/day.
    """
    # --- normalize group_cols to list ---
    if group_cols is None:
        group_cols = []
    if isinstance(group_cols, str):
        group_cols = [group_cols]

    # --- light copies & dtype cleanup ---
    ssc_df = ssc_samples[[date_col, ssc_col] + group_cols].copy()
    q_df   = q_daily[[date_col, q_col] + group_cols].copy()

    ssc_df[date_col] = pd.to_datetime(ssc_df[date_col])
    q_df[date_col]   = pd.to_datetime(q_df[date_col])

    # reduce any duplicate (date, group) rows in daily Q by mean
    merge_keys = [date_col] + group_cols
    q_daily_reduced = (
        q_df.groupby(merge_keys, dropna=False, as_index=False)[q_col]
            .mean()
    )

    # attach Q to sample rows for fitting
    samples_for_fit = ssc_df.merge(q_daily_reduced, on=merge_keys, how="left")

    if samples_for_fit[q_col].isna().all():
        raise ValueError(
            "No discharge values matched the sample dates. "
            "Check that dates and any group_cols align between ssc_samples and q_daily."
        )

    # positive-only for log fit
    samples_for_fit = samples_for_fit.replace([np.inf, -np.inf], np.nan)
    samples_for_fit = samples_for_fit.dropna(subset=[ssc_col, q_col])
    samples_for_fit = samples_for_fit[(samples_for_fit[ssc_col] > 0) & (samples_for_fit[q_col] > 0)].copy()

    def _fit_group(g):
        n = len(g)
        if n < min_effective_n:
            return pd.Series({"n_fit": n, "a": np.nan, "b": np.nan, "beta0": np.nan, "beta1": np.nan})
        x = np.log(g[q_col].to_numpy())
        y = np.log(g[ssc_col].to_numpy())
        beta1, beta0 = np.polyfit(x, y, 1)   # y = beta0 + beta1*x
        return pd.Series({"n_fit": n, "a": np.exp(beta0), "b": beta1, "beta0": beta0, "beta1": beta1})

    if group_cols:
        fit_params = samples_for_fit.groupby(group_cols, dropna=False).apply(_fit_group).reset_index()
    else:
        # global fit
        fit_params = _fit_group(samples_for_fit).to_frame().T

    # --- Build output on full daily series ---
    if group_cols:
        out = q_daily_reduced.merge(
            ssc_df.rename(columns={ssc_col: "ssc_obs"}),
            on=merge_keys, how="left"
        ).merge(
            fit_params, on=group_cols, how="left"
        )
    else:
        out = q_daily_reduced.merge(
            ssc_df.rename(columns={ssc_col: "ssc_obs"}),
            on=[date_col], how="left"
        )
        # broadcast global params
        fp = fit_params.iloc[0]
        for k in ("n_fit", "a", "b", "beta0", "beta1"):
            out[k] = fp[k]

    # predict: SSC = a * Q^b (only when params present and Q>0)
    out["ssc_pred"] = np.nan
    mask_pred = out["a"].notna() & out["b"].notna() & (out[q_col] > 0)
    out.loc[mask_pred, "ssc_pred"] = out.loc[mask_pred, "a"] * (out.loc[mask_pred, q_col] ** out.loc[mask_pred, "b"])

    # prefer observed over predicted
    out["ssc_used"] = out["ssc_obs"].where(out["ssc_obs"].notna(), out["ssc_pred"])

    # flux (tonnes/day) if requested
    if compute_flux:
        K = 0.0864
        pos_q = out[q_col] > 0
        out["flux_obs_tpd"]  = np.where(out["ssc_obs"].notna() & pos_q,  out["ssc_obs"] * out[q_col] * K, np.nan)
        out["flux_pred_tpd"] = np.where(out["ssc_pred"].notna() & pos_q, out["ssc_pred"] * out[q_col] * K, np.nan)
        out["flux_used_tpd"] = out["flux_obs_tpd"].where(out["flux_obs_tpd"].notna(), out["flux_pred_tpd"])

    # tidy columns
    cols = ([date_col] + group_cols + [q_col, "n_fit", "a", "b", "beta0", "beta1",
                                       "ssc_obs", "ssc_pred", "ssc_used"])
    if compute_flux:
        cols += ["flux_obs_tpd", "flux_pred_tpd", "flux_used_tpd"]
    if not return_fit_params:
        cols = [c for c in cols if c not in ("n_fit", "a", "b", "beta0", "beta1")]

    return out[cols].sort_values(group_cols + [date_col] if group_cols else [date_col]).reset_index(drop=True)







def wrtds_like_interpolate(
    ssc_samples: pd.DataFrame,
    q_daily: pd.DataFrame,
    date_col='date',
    ssc_col='ssc',
    q_col='Q',
    # bandwidths:
    bw_time_days=365,      # influence window in time (~1 year)
    bw_logq=0.5,           # influence window in log(Q)
    bw_season_days=45,     # influence window in season (~1.5 months)
    min_effective_n=20,    # require at least this many "effectively weighted" samples
    ridge=1e-6,            # tiny regularization for stability
    compute_flux=False,    # set True to compute SSC*Q (units up to you)
):
    """
    ssc_samples: DataFrame with sparse SSC samples (must include date and either Q on sample day or joinable to q_daily)
    q_daily:     DataFrame with daily discharge for the full period of interest

    Returns: DataFrame indexed by daily date with columns:
       ['Q', 'ssc_pred', 'ssc_pred_log', ('flux' if compute_flux)]
    """

    # --- Prepare daily Q timebase
    qd = q_daily.copy()
    qd[date_col] = _to_datetime(qd[date_col])
    qd = qd.sort_values(date_col).drop_duplicates(subset=[date_col])
    qd = qd.set_index(date_col)
    if q_col not in qd.columns:
        raise ValueError(f"q_daily must contain column '{q_col}'")

    # --- Prepare SSC samples (merge Q if not present)
    ss = ssc_samples.copy()
    ss[date_col] = _to_datetime(ss[date_col])

    if q_col not in ss.columns:
        # left join to add Q on sample days
        ss = ss.merge(qd[[q_col]].reset_index(), on=date_col, how='left')

    # drop rows without SSC or Q
    ss = ss.dropna(subset=[ssc_col, q_col]).copy()
    #return ss

    # Add engineered features for samples
    ss = ss.sort_values(date_col)
    ss = ss.set_index(date_col)
    ss['logQ'] = np.log(ss[q_col].clip(lower=1e-9))
    ss['time_yr'] = _decimal_year(ss.index)
    ss['doy'] = _doy(ss.index)
    ss['sin'] = np.sin(2 * np.pi * ss['doy'] / 365.0)
    ss['cos'] = np.cos(2 * np.pi * ss['doy'] / 365.0)
    ss['logSSC'] = np.log(ss[ssc_col].clip(lower=1e-12))

    # Prepack sample arrays for speed
    samp_time = ss['time_yr'].to_numpy()
    samp_logq = ss['logQ'].to_numpy()
    samp_doy  = ss['doy'].to_numpy()
    samp_sin  = ss['sin'].to_numpy()
    samp_cos  = ss['cos'].to_numpy()
    samp_y    = ss['logSSC'].to_numpy()
    samp_dates = ss.index

    # Prepare target features for every daily date
    out = qd.copy()
    out['logQ'] = np.log(out[q_col].clip(lower=1e-9))
    out['time_yr'] = _decimal_year(out.index)
    out['doy'] = _doy(out.index)
    out['sin'] = np.sin(2 * np.pi * out['doy'] / 365.0)
    out['cos'] = np.cos(2 * np.pi * out['doy'] / 365.0)

    # Containers for predictions
    pred_logSSC = np.full(len(out), np.nan, dtype=float)

    # Convert bandwidths to floats
    ht = float(bw_time_days) / 365.0  # convert days to years for time kernel
    hq = float(bw_logq)
    hs = float(bw_season_days)

    # Precompute sample date in years for time distance
    # (We already have samp_time in decimal years)

    # Loop over each day to predict
    tgt_time = out['time_yr'].to_numpy()
    tgt_logq = out['logQ'].to_numpy()
    tgt_doy  = out['doy'].to_numpy()
    tgt_sin  = out['sin'].to_numpy()
    tgt_cos  = out['cos'].to_numpy()

    n_samples = len(samp_y)
    if n_samples < 5:
        # Not enough data overall
        print("low data")
        out['ssc_pred_log'] = np.nan
        out['ssc_pred'] = np.nan
        if compute_flux:
            out['flux'] = np.nan
        return out

    for i in range(len(out)):
        ti = tgt_time[i]
        li = tgt_logq[i]
        di = tgt_doy[i]

        # Kernels:
        # time (years)
        wt = np.exp(-((samp_time - ti) ** 2) / (ht ** 2)) if ht > 0 else np.ones_like(samp_time)
        # logQ
        wq = np.exp(-((samp_logq - li) ** 2) / (hq ** 2)) if hq > 0 else np.ones_like(samp_logq)
        # season (days, circular)
        sd = _season_dist(samp_doy, np.int32(di)).astype(float)
        ws = np.exp(-(sd ** 2) / (hs ** 2)) if hs > 0 else np.ones_like(sd)

        w = wt * wq * ws
        #print(w)

        # "effective n" ~ sum of weights relative to max weight = 1
        if np.nansum(w) < max(min_effective_n, 1):
            print("low info")
            continue  # not enough local information

        # Local design matrix around current time (center time to improve conditioning)
        # Use centered time: (samp_time - ti)
        X = np.column_stack([
            np.ones(n_samples),
            (samp_time - ti),       # local linear trend around ti
            samp_logq,              # flow effect
            samp_sin,               # seasonality
            samp_cos
        ])

        beta = _safe_wls(X, samp_y, w, ridge=ridge)
        #if beta is None:
        #    continue

        # Predict at target (ti, li, sin_i, cos_i)
        Xi = np.array([1.0, 0.0, li, tgt_sin[i], tgt_cos[i]])  # (t - ti) = 0 at target
        pred_logSSC[i] = float(Xi @ beta)
        

    out['ssc_pred_log'] = pred_logSSC
    out['ssc_pred'] = np.exp(out['ssc_pred_log'])

    if compute_flux:
        # NOTE: Units are up to your inputs. e.g., if SSC=mg/L and Q=m^3/s,
        # you’d convert to tons/day etc. Here we just multiply as-is:
        out['flux'] = out['ssc_pred'] * out[q_col]

    return out


for station_id in stations_list:
    print(station_id)
    folder_path = "D:/Luisa/data/TC_stations_2025_03_19/ssc/ANNrun/"+station_id  # 
    
    # Use glob to list all CSV files in the directory.
    csv_files = glob.glob(os.path.join(folder_path, "*.csv"))
    
    # Read each CSV file, parse the 'date' column, and store in a list.
    df_list = []
    for file in csv_files:
        df = pd.read_csv(file)
        # Convert the 'date' column to datetime objects.
        df['date'] = pd.to_datetime(df['date'], errors='coerce')
        df_list.append(df)
    
    # Concatenate all DataFrames into one.
    combined_df = pd.concat(df_list, ignore_index=True)
    # Sort the DataFrame by date to ensure the time series is in order.
    combined_df.sort_values('date', inplace=True)
    
    
    # make sure folders exist
    os.makedirs("D:/Luisa/data/TC_stations_2025_03_19/ssc/ANNrun/"+station_id +'/combined/', exist_ok=True)
    
    
    # save the combined DataFrame to a new CSV file.
    combined_df.to_csv("D:/Luisa/data/TC_stations_2025_03_19/ssc/ANNrun/"+station_id +'/combined/combined_SSC.csv', index=False)
    
    # Plotting the time series.
    plt.figure(figsize=(10, 6))
    # Plot with brown dashed lines and circle markers (increase markersize for larger circles).
    plt.plot(combined_df['date'], combined_df['SSC'], linestyle='--', color='brown', marker='o', markersize=8)
    
    # Improve font sizes for readability.
    plt.xlabel("Date", fontsize=12)
    plt.ylabel("SSC", fontsize=12)
    #plt.title("Time Series of SSC", fontsize=14)
    
    # Format the x-axis to show dates nicely.
    ax = plt.gca()
    ax.xaxis.set_major_locator(mdates.AutoDateLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
    plt.xticks(rotation=45)  # Rotate date labels for clarity.
    
    plt.tight_layout()  # Adjust layout to prevent clipping of tick-labels
    
    # Save the plot with high resolution as SVG and PNG.
    #plt.savefig("D:/Luisa/data/TC_stations_2025_03_19/ssc/ANNrun/"+station_id +"/combined/timeseries_plot.svg", format='svg', dpi=300)
    #plt.savefig("D:/Luisa/data/TC_stations_2025_03_19/ssc/ANNrun/"+station_id +"/combined/timeseries_plot.png", format='png', dpi=300)
    plt.close('all') 
    # Display the plot.
    #plt.show()
    
    
    # -------------------------
    # Part 1: Read and combine SSC data
    # -------------------------
    folder_path = "D:/Luisa/data/TC_stations_2025_03_19/ssc/ANNrun/"+station_id +"/"
    
    # List all CSV files in the directory.
    csv_files = glob.glob(os.path.join(folder_path, "*.csv"))
    
    # Read each CSV file, convert the 'date' column, and store in a list.
    df_list = []
    for file in csv_files:
        df = pd.read_csv(file)
        df['date'] = pd.to_datetime(df['date'], errors='coerce')
        df_list.append(df)
    
    # Concatenate all SSC DataFrames into one.
    combined_df = pd.concat(df_list, ignore_index=True)
    combined_df.sort_values('date', inplace=True)
    
    # make a df thats daily interpolated based on combined_df
    combined_df['timestamp'] = pd.to_datetime(combined_df['date'], errors='coerce')  # add unit=... or format=... if needed
    combined_df = combined_df.dropna(subset=['timestamp']).set_index('timestamp').sort_index()
    combined_df_SSC = combined_df['SSC'].resample('D').mean() 
    combined_df_SSC = combined_df_SSC.interpolate(method='time', limit=365)
    # combined_df_SSC is a Series with a DatetimeIndex
    df_ssc = combined_df_SSC.rename('SSC').to_frame().reset_index()
    # Name the date column (was the index)
    df_ssc['date']=df_ssc['timestamp']
    #df_ssc = df_ssc.rename(columns={'index': 'date'})  # only needed if index had no name
    
    # Save the combined SSC data.
    #combined_csv_path = os.path.join(folder_path, "combined_SSC.csv")
    #combined_df.to_csv(combined_csv_path, index=False)
    
    # -------------------------
    # Part 2: Read discharge data
    # -------------------------
    discharge_file ="D:/Luisa/data/TC_stations_2025_03_19/discharge/"+station_id+'.csv'  #"D:/Luisa/projects/hurricane_ssc/case_proposal/newriver_WV/discharge_m3s.csv"
    discharge_df_old = pd.read_csv(discharge_file)
    for irow,row in discharge_df_old.iterrows():
        if row['discharge']<0:
            discharge_df_old.loc[irow, 'discharge']=0.0
            #discharge_df['discharge'][irow]=0.0
    
    # transform discharge units
    discharge_df_old['discharge_m3/s']=discharge_df_old['discharge']
    for irow,row in discharge_df_old.iterrows():
        if row['unit']=='m3/s':
            #discharge_df['discharge_m3/s'][irow]=row['discharge']
            discharge_df_old.loc[irow, 'discharge_m3/s']=row['discharge']
        elif row['unit']=='ft3/s':
            discharge_df_old.loc[irow, 'discharge_m3/s']=row['discharge']*0.0283168
    #discharge_df_old = discharge_df_old.sort_values(by='date').reset_index(drop=True)
    discharge_df_old['date'] = pd.to_datetime(discharge_df_old['date'], errors='coerce')
    discharge_df_old = discharge_df_old.sort_values(by='date').reset_index(drop=True)
    discharge_df_old['timestamp'] = pd.to_datetime(discharge_df_old['date'], errors='coerce')  # add unit=... or format=... if needed
    discharge_df_old = discharge_df_old.dropna(subset=['timestamp']).set_index('timestamp').sort_index()
    discharge_df_Q = discharge_df_old['discharge_m3/s'].resample('D').mean()
    #saveoldQ=discharge_df.copy()
    discharge_df = discharge_df_Q.rename('discharge_m3/s').to_frame().reset_index()
    # Name the date column (was the index)
    discharge_df['date']=discharge_df['timestamp']
    

            #discharge_df['discharge_m3/s'][irow]=row['discharge']*0.0283168
    
    # interpolate SSC by Q
    merged_df_withgaps = pd.merge(combined_df, discharge_df, on='date', how='inner')
    pearson_corrQ = merged_df_withgaps['discharge_m3/s'].corr(merged_df_withgaps['SSC'])
    print(f"Q SSC Pearson correlation: {pearson_corrQ:.3f}") #0.770
    spearman_corrQ = merged_df_withgaps['discharge_m3/s'].corr(merged_df_withgaps['SSC'], method='spearman')
    print(f"Q SSC Spearman correlation: {spearman_corrQ:.3f}") #0.670
    # Example structure:
    # ssc_samples: columns ['date','ssc'] (optionally 'Q'); dates are when SSC was sampled (sparse)
    # q_daily:     columns ['date','Q'] for every day (dense)
    #
    # Replace these with your real dataframes.
    # ssc_samples = pd.DataFrame({
    #     'date': pd.to_datetime(['2022-01-15','2022-02-10','2022-03-05','2022-04-20','2022-06-01',
    #                             '2022-08-15','2022-10-05','2022-12-12']),
    #     'ssc': [30, 45, 60, 35, 80, 75, 50, 40],
    #     # If you have measured Q on sample days, include it as 'Q'; otherwise it will be joined from q_daily
    # })

    # q_daily = pd.DataFrame({
    #     'date': pd.date_range('2022-01-01','2022-12-31', freq='D'),
    #     'Q': np.abs(np.sin(np.linspace(0, 6*np.pi, 365))) * 100 + 10  # dummy discharge
    # })

    # df_interp = wrtds_like_interpolate(
    #     ssc_samples=combined_df,
    #     q_daily=discharge_df,
    #     date_col='date',
    #     ssc_col='SSC',
    #     q_col='discharge_m3/s',
    #     bw_time_days=365,      # ~1-year time kernel
    #     bw_logq=0.5,           # logQ smoothing
    #     bw_season_days=92,     # ~1.5 months seasonal kernel
    #     min_effective_n=5,
    #     compute_flux=True
    # )
    # print(df_interp.head(10))
    #low number of points, not enough for wrtds
    df_interp = powerlaw_q_to_ssc_interpolate(
    ssc_samples=combined_df,     # has sample-day SSC and the day's Q
    q_daily=discharge_df,        # daily discharge time series
    date_col='date',
    ssc_col='SSC',
    q_col='discharge_m3/s',
    group_cols=None,             # or 'station_id' if you have multiple stations
    min_effective_n=5,
    compute_flux=True
    )

    #print(df_interp.head(10))

    # out[['Q','ssc_pred','flux']].plot(subplots=True, figsize=(10,6))
    
    # -------------------------
    # Part 3: Create merged data for sediment flux calculation
    # -------------------------
    # Merge the SSC and discharge data on the 'date' column (inner join to get matching dates).
    #merged_df = pd.merge(combined_df_SSC, discharge_df, on='date', how='inner')
    merged_df_interp = pd.merge(df_interp, discharge_df, on='date', how='inner')
    merged_df_interp['discharge_m3/s']=merged_df_interp['discharge_m3/s_x']
    merged_df_interp['SSC']=merged_df_interp['ssc_pred']#merged_df_interp['ssc_used'] #now using the predicted SSC
    merged_df_linear = pd.merge(df_ssc, discharge_df, on='date', how='inner')
    # Calculate sediment flux:
    # flux (kg/s) = discharge (m3/s) * SSC (mg/L) * 0.001
    merged_df_interp['sediment_flux'] = merged_df_interp['discharge_m3/s'] * merged_df_interp['SSC'] * 0.001
    merged_df_withgaps['sediment_flux'] = merged_df_withgaps['discharge_m3/s'] * merged_df_withgaps['SSC'] * 0.001
    merged_df_linear['sediment_flux'] = merged_df_linear['discharge_m3/s'] * merged_df_linear['SSC'] * 0.001
    
    merged_df=merged_df_interp
    #ooo
    # -------------------------
    # Part 4: Plotting
    # -------------------------
    # Create subplots: 3 rows, sharing the x-axis (dates)
    fig, axs = plt.subplots(3, 1, figsize=(12, 12), sharex=True)
    
    # Plot SSC (top subplot)
    axs[0].plot(combined_df['date'], combined_df['SSC'], linestyle='--', color='brown',
                marker='o', markersize=8)
    axs[0].set_ylabel("SSC (mg/L)", fontsize=12)
    #axs[0].set_title("SSC Time Series", fontsize=14)
    axs[0].grid(True)
    
    # Plot discharge (middle subplot)
    axs[1].plot(discharge_df['date'], discharge_df['discharge_m3/s'], linestyle='-', color='blue')
    axs[1].set_ylabel("Discharge (m³/s)", fontsize=12)
    #axs[1].set_title("Discharge Time Series", fontsize=14)
    axs[1].grid(True)
    
    # Plot sediment flux (bottom subplot)
    axs[2].plot(merged_df['date'], merged_df['sediment_flux'], linestyle='--', color='black')
    axs[2].plot(merged_df_withgaps['date'], merged_df_withgaps['sediment_flux'], linestyle='none', color='blue',
                marker='o', markersize=8)
    axs[2].set_ylabel("Sediment Flux (kg/s)", fontsize=12)
    #axs[2].set_title("Sediment Flux", fontsize=14)
    axs[2].grid(True)
    
    # Improve the x-axis date formatting for all subplots.
    axs[2].set_xlabel("Date", fontsize=12)
    locator = mdates.AutoDateLocator()
    formatter = mdates.DateFormatter('%Y')
    axs[2].xaxis.set_major_locator(locator)
    axs[2].xaxis.set_major_formatter(formatter)
    axs[2].xaxis.set_major_locator(mdates.YearLocator())
    #plt.xticks(rotation=45)
    
    plt.tight_layout()
    
    # Save the combined plot in SVG and PNG formats.
    #plot_folder = "D:/Luisa/data/TC_stations_2025_03_19/figs/"+station_id
    plot_folder = "D:/Luisa/data/TC_prec_2025_10_14/figs_interpQSSCpred/"+station_id 
    os.makedirs(plot_folder, exist_ok=True)
    #plt.savefig(os.path.join(plot_folder, "combined_timeseries_plot.svg"), format='svg', dpi=300)
    #plt.savefig(os.path.join(plot_folder, "combined_timeseries_plot.png"), format='png', dpi=300)
    plt.close('all') 
    # Display the plot.
    #plt.show()
    
    # Calculate the mean sediment flux for various time slices from merged_df
    
    # Ensure the 'date' column is the datetime type in merged_df
    merged_df['date'] = pd.to_datetime(merged_df['date'], errors='coerce')

    
    #tc500csv='D:/Luisa/projects/hurricane_ssc/case_proposal/newriver_WV/TCs_newriver.csv'
    
    #tc_500km = pd.read_csv(tc500csv)
    tc_bydate=df_prec_dates[df_prec_dates['station_id']==station_id]
    if joinwithibtracs:
        distance_km='1000'
        tc_dist_csv='D:/Luisa/data/TC_stations_2025_03_19/tcs_'+distance_km+'km/tcs'+station_id+'.csv'#
        tc_bydist = pd.read_csv(tc_dist_csv)
        tc_bydist['min_date_dt']=pd.to_datetime(tc_bydist['min_date'])
        tc_bydist['max_date_dt']=pd.to_datetime(tc_bydist['max_date'])
        
        
        
        # merge by date and by dist
        # bydate start has to be within the minimum and maximum of bydist
        
        #for irow,row in tc_400km_bydist.iterrows():
        #    maskdate = tc_bydate["datetime_start"].between(row['min_date_dt'], row['max_date_dt'], inclusive="both")
        #    print(maskdate)
        
        
        # --- 1) We'll match per original left-row; create an id to dedupe later
        left = tc_bydate.reset_index().rename(columns={"index": "row_id"})
        
        # choose which right-side columns to carry over (keep interval bounds too if useful)
        right_cols = [c for c in tc_bydist.columns]  # or filter as you like
        
        # --- 2) Build all candidate matches (date ∈ [min, max]) with distance to end
        cands = []
        for r in tc_bydist.itertuples(index=False):
            mask = (left["datetime_start"] >= r.min_date_dt) & (left["datetime_start"] <= r.max_date_dt)
            if mask.any():
                tmp = left.loc[mask, ["row_id", "datetime_start"]].copy()
                # attach the interval's columns
                payload = {c: getattr(r, c) for c in right_cols}
                for k, v in payload.items():
                    tmp[k] = v
                # distance to the interval end; since within interval, this should be >= 0
                tmp["_dist_to_end"] = (tmp["max_date_dt"] - tmp["datetime_start"]).abs()
                cands.append(tmp)
        
        candidates = pd.concat(cands, ignore_index=True) if cands else pd.DataFrame()
        
        # --- 3) For each left row, keep the interval with the smallest distance to end
        # Tie-breakers (optional): prefer earlier end if equal distance, etc.
        if not candidates.empty:
            candidates = candidates.sort_values(
                by=["row_id", "_dist_to_end", "max_date_dt"]  # tie-break by earlier end
            )
            best = candidates.drop_duplicates(subset=["row_id"], keep="first").drop(columns=["_dist_to_end"])
        
            # --- 4) Final joined table: one interval per left date (or left rows with no match if desired)
            # If you want ONLY matched rows:
            joined = best.merge(left, on=["row_id", "datetime_start"], how="left", suffixes=("", "_leftdup"))
        
            # If you prefer to keep *all* left rows and mark unmatched ones, do:
            # joined = left.merge(best, on=["row_id", "datetime_start"], how="left")
        
        else:
            joined = pd.DataFrame()  # no overlaps found
        
        
        if joinwithibtracs:
            tc_bydate=joined
    
    # plot only sedflux and hurricanes
    fig, axs = plt.subplots(1, 1, figsize=(7, 3), sharex=True) # ONLY SEDFLUX
    axs.plot(merged_df['date'], merged_df['sediment_flux'], linestyle='--', color='black')
    axs.plot(merged_df_withgaps['date'], merged_df_withgaps['sediment_flux'], linestyle='none', color='blue',
                marker='o', markersize=3)
    axs.set_ylabel("Sediment Flux (kg/s)", fontsize=12)
    axs.grid(True)
    date_before=365 #10 days
    
    for irow,row in tc_bydate.iterrows():
            #print(row)
            min_date_loop = pd.to_datetime(row['datetime_start'])
            #lower_bound = min_date_loop - datetime.timedelta(days=date_before)
            upper_bound = min_date_loop + timedelta(days=date_before)
            for date in combined_df['date']:
                if min_date_loop < date < upper_bound:
                        axs.axvline((row['datetime_start']), color='red', linestyle='-', linewidth=1)
   
    
    # Improve the x-axis date formatting for all subplots.
    axs.set_xlabel("Date", fontsize=12)
    locator = mdates.AutoDateLocator()
    formatter = mdates.DateFormatter('%Y')
    axs.xaxis.set_major_locator(locator)
    axs.xaxis.set_major_formatter(formatter)
    axs.xaxis.set_major_locator(mdates.YearLocator())
    #plt.xticks(rotation=45)
    ax.grid(False, axis='x')
        
    plt.tight_layout()
    # Save the combined plot in SVG and PNG formats.
    
    # make sure folders exist
    os.makedirs(plot_folder, exist_ok=True)
    
    #plt.savefig(os.path.join(plot_folder, 'sedflux_QSSC'+'_tcs.svg'), format='svg', dpi=300)
    #plt.savefig(os.path.join(plot_folder, 'sedflux_QSSC'+'_tcs.png'), format='png', dpi=300)
    plt.close('all') 
    #plt.show()
    
    
    # create a figure that reads the rainfall and plots it too
    if plotrain:
        # plot only sedflux and hurricanes and tc rainfall
        fig, axs = plt.subplots(1, 1, figsize=(7, 3), sharex=True) # 
        
        date_before=365 #10 days
        
        #rainfall 
        rainfallcsv=basepath_prec+'TC-FLUX/'+station_id+'_hourly_mm_per_km2_2002_2024.csv'
        rainfall_df=pd.read_csv(rainfallcsv)
        #accumulate rainfall
        rainfall_df['accrain']=rainfall_df['tropicalcyclone_mm_per_km2']
        rainfall_df['accrain_m']=rainfall_df['tropicalcyclone_mm_per_km2']
        accprecm=0
        accprec=0
        for i in range(0,len(rainfall_df['tropicalcyclone_mm_per_km2'])):
            accprec=accprec+rainfall_df['tropicalcyclone_mm_per_km2'][i]
            #rainfall_df['accrain'].iloc[i]=accprec
            rainfall_df.at[i, 'accrain'] = accprec
            accprecm=accprecm+rainfall_df['tropicalcyclone_mm_per_km2'][i]/1000
            #rainfall_df['accrain_m'].iloc[i]=accprecm
            rainfall_df.at[i, 'accrain_m'] = accprecm
        factorAORC=1.0#4*4# 0.8*0.8 #AORC is 800m not 1km
        rainfall_df['accrain']=rainfall_df['accrain']*factorAORC#/2455 #2455 km2 in the HUC
        
        ax2 = axs.twinx()
        rainfall_df['datetime']=pd.to_datetime(rainfall_df['timestamp_utc'])
        ax2.plot(rainfall_df['datetime'], rainfall_df['accrain'], color="tab:blue", linewidth=0.8, label="Acc. Rainfall (m)")
        ax2.set_ylabel("Acc. Prec. due to TCs (mm)", color="tab:blue")
        ax2.tick_params(axis='y', labelcolor="tab:blue")
        
        #axs.plot(merged_df['date'], merged_df['sediment_flux'], linestyle='--', color='black',
        #            marker='o', markersize=3)
        axs.plot(merged_df['date'], merged_df['sediment_flux'], linestyle='--', color='black')
        axs.plot(merged_df_withgaps['date'], merged_df_withgaps['sediment_flux'], linestyle='none', color='black',
                    marker='o', markersize=3)
        axs.set_ylabel("Sediment Flux (kg/s)", fontsize=12)
        #axs[2].set_title("Sediment Flux (on matching dates)", fontsize=14)
        axs.grid(True)
        
        for irow,row in tc_bydate.iterrows():
                #print(row)
                min_date_loop = pd.to_datetime(row['datetime_start'])
                #lower_bound = min_date_loop - datetime.timedelta(days=date_before)
                upper_bound = min_date_loop + timedelta(days=date_before)
                for date in combined_df['date']:
                    if min_date_loop < date < upper_bound:
                            axs.axvline((row['datetime_start']), color='red', linestyle='-', linewidth=1)
       
        
        # Improve the x-axis date formatting for all subplots.
        axs.set_xlabel("Date", fontsize=12)
        locator = mdates.AutoDateLocator()
        formatter = mdates.DateFormatter('%Y')
        axs.xaxis.set_major_locator(locator)
        axs.xaxis.set_major_formatter(formatter)
        axs.xaxis.set_major_locator(mdates.YearLocator())
        #plt.xticks(rotation=45)
        ax.grid(False, axis='x')
            
        plt.tight_layout()
        # Save the combined plot in SVG and PNG formats.
        #plt.savefig(os.path.join(plot_folder, 'sf_rain_timeseries_plot_tc.svg'), format='svg', dpi=300)
        #plt.savefig(os.path.join(plot_folder, 'sf_rain_timeseries_plot_tc.png'), format='png', dpi=300)
        plt.close('all') 
    if plotrain:
        # plot integrated sedflux and hurricanes and total rainfall
        fig, axs = plt.subplots(1, 1, figsize=(7, 3), sharex=True) # 
        
        date_before=365 #10 days
        
        #accumulate rainfall
        rainfall_df['accraintot']=rainfall_df['total_mm_per_km2']
        rainfall_df['accraintot_m']=rainfall_df['total_mm_per_km2']
        accprecm=0
        accprec=0
        for i in range(0,len(rainfall_df['total_mm_per_km2'])):
            accprec=accprec+rainfall_df['total_mm_per_km2'].iloc[i]
            #rainfall_df['accraintot'].iloc[i]=accprec
            rainfall_df.at[i, 'accraintot'] = accprec
            accprecm=accprecm+rainfall_df['total_mm_per_km2'].iloc[i]/1000
            rainfall_df.at[i, 'accraintot_m'] = accprecm
            #rainfall_df['accraintot_m'].iloc[i]=accprecm
        factorAORC=1.0#4*4# 0.8*0.8 #AORC is 800m not 1km
        rainfall_df['accraintot']=rainfall_df['accraintot']*factorAORC
        
        #accumulate sedflux
        merged_df_withgaps['accsediment_flux']=merged_df_withgaps['sediment_flux']
        merged_df_withgaps['integrated_sediment_flux']=merged_df_withgaps['sediment_flux']
        accprecm=((0+merged_df_withgaps['sediment_flux'][0])/2)*1*86.4  #(supposes first sedflux is 1 day)
        accprec=merged_df_withgaps['sediment_flux'][0]*86.4 #(supposes all sedflux are only worth for 1 day)
        
        for i in range(1,len(merged_df_withgaps['sediment_flux'])):
            accprec=accprec+merged_df_withgaps['sediment_flux'][i]*86.4 
            #merged_df['accsediment_flux'].iloc[i]=accprec
            merged_df_withgaps.at[i, 'accsediment_flux'] = accprec
            #timeinterval=(merged_df['date'][i]-merged_df['date'][i-1])
            dt_days = (merged_df_withgaps['date'].iloc[i] - merged_df_withgaps['date'].iloc[i-1]).total_seconds() / 86400.0
            accprecm=accprecm+((merged_df_withgaps['sediment_flux'][i-1]*86.4 +merged_df_withgaps['sediment_flux'][i]*86.4)/2)*dt_days
            #merged_df['integrated_sediment_flux'][i]=accprecm
            merged_df_withgaps.at[i, 'integrated_sediment_flux'] = accprecm
            
        ax2 = axs.twinx()
        ax2.plot(rainfall_df['datetime'], rainfall_df['accraintot'], color="tab:blue", linewidth=0.8, label="Acc. Rainfall (m)")
        ax2.set_ylabel("Acc. Prec. (mm)", color="tab:blue")
        ax2.tick_params(axis='y', labelcolor="tab:blue")
        axs.plot(merged_df_withgaps['date'], merged_df_withgaps['integrated_sediment_flux'], linestyle='--', color='black',
                    marker='o', markersize=3) #*86.4 
        axs.set_ylabel("Integrated Sediment Flux (tons)", fontsize=12)
        #axs[2].set_title("Sediment Flux (on matching dates)", fontsize=14)
        axs.grid(True)
        
        for irow,row in tc_bydate.iterrows():
                #print(row)
                min_date_loop = pd.to_datetime(row['datetime_start'])
                #lower_bound = min_date_loop - datetime.timedelta(days=date_before)
                upper_bound = min_date_loop + timedelta(days=date_before)
                for date in combined_df['date']:
                    if min_date_loop < date < upper_bound:
                            axs.axvline((row['datetime_start']), color='red', linestyle='-', linewidth=1)
       
        
        # Improve the x-axis date formatting for all subplots.
        axs.set_xlabel("Date", fontsize=12)
        locator = mdates.AutoDateLocator()
        formatter = mdates.DateFormatter('%Y')
        axs.xaxis.set_major_locator(locator)
        axs.xaxis.set_major_formatter(formatter)
        axs.xaxis.set_major_locator(mdates.YearLocator())
        #plt.xticks(rotation=45)
        ax.grid(False, axis='x')
            
        plt.tight_layout()
        # Save the combined plot in SVG and PNG formats.
        #plt.savefig(os.path.join(plot_folder, 'sf_rain_timeseries_plot_tc_integ.svg'), format='svg', dpi=300)
        #plt.savefig(os.path.join(plot_folder, 'sf_rain_timeseries_plot_tc_integ.png'), format='png', dpi=300)
        plt.close('all') 
        fig, axs = plt.subplots(1, 1, figsize=(7, 3), sharex=True) #         
        ax2 = axs.twinx()
        ax2.plot(rainfall_df['datetime'], rainfall_df['accraintot'], color="tab:blue", linewidth=0.8, label="Acc. Rainfall (m)")
        ax2.set_ylabel("Acc. Prec. (mm)", color="tab:blue")
        ax2.tick_params(axis='y', labelcolor="tab:blue")
        axs.plot(merged_df_withgaps['date'], merged_df_withgaps['accsediment_flux'], linestyle='--', color='black',
                    marker='o', markersize=3) #*86.4 
        axs.set_ylabel("Int. Sed. Flux (tons) - days w/readings", fontsize=12)
        #axs[2].set_title("Sediment Flux (on matching dates)", fontsize=14)
        axs.grid(True)
        
        for irow,row in tc_bydate.iterrows():
                #print(row)
                min_date_loop = pd.to_datetime(row['datetime_start'])
                #lower_bound = min_date_loop - datetime.timedelta(days=date_before)
                upper_bound = min_date_loop + timedelta(days=date_before)
                for date in combined_df['date']:
                    if min_date_loop < date < upper_bound:
                            axs.axvline((row['datetime_start']), color='red', linestyle='-', linewidth=1)
       
        
        # Improve the x-axis date formatting for all subplots.
        axs.set_xlabel("Date", fontsize=12)
        locator = mdates.AutoDateLocator()
        formatter = mdates.DateFormatter('%Y')
        axs.xaxis.set_major_locator(locator)
        axs.xaxis.set_major_formatter(formatter)
        axs.xaxis.set_major_locator(mdates.YearLocator())
        #plt.xticks(rotation=45)
        ax.grid(False, axis='x')
            
        plt.tight_layout()
        # Save the combined plot in SVG and PNG formats.
        #plt.savefig(os.path.join(plot_folder, 'sf_rain_timeseries_plot_tc_integ_1d.svg'), format='svg', dpi=300)
        #plt.savefig(os.path.join(plot_folder, 'sf_rain_timeseries_plot_tc_integ_1d.png'), format='png', dpi=300)
        plt.close('all') 
        
    ################
    ################
    # Create a new figure with three subplots sharing the same x-axis.
    fig, axs = plt.subplots(3, 1, figsize=(12, 7), sharex=True) #COMBINED
    
    #fig, axs = plt.subplots(4, 1, figsize=(12, 7), sharex=True) 
    # adding turbidity to see
    
    # --- Top subplot: SSC Time Series ---
    #=============================================================================
    axs[0].plot(combined_df['date'], combined_df['SSC'], linestyle='--', color='brown',
                marker='o', markersize=4)

    axs[0].set_ylabel("SSC (mg/L)", fontsize=12)
    #axs[0].set_title("SSC Time Series", fontsize=14)
    axs[0].grid(True)
    
    # --- Middle subplot: Discharge Time Series ---
    axs[1].plot(discharge_df['date'], discharge_df['discharge_m3/s'], linestyle='-', color='blue')
    axs[1].set_ylabel("Discharge (m³/s)", fontsize=12)
    #axs[1].set_title("Discharge Time Series", fontsize=14)
    axs[1].grid(True)
    
    # --- Bottom subplot: Sediment Flux ---
    axs[2].plot(merged_df['date'], merged_df['sediment_flux'], linestyle='--', color='black')
    axs[2].plot(merged_df_withgaps['date'], merged_df_withgaps['sediment_flux'], linestyle='none', color='black',
                marker='o', markersize=3)
    axs[2].set_ylabel("Sediment Flux (kg/s)", fontsize=12)
    #axs[2].set_title("Sediment Flux (on matching dates)", fontsize=14)
    axs[2].grid(True)
    #=============================================================================
    
    
    #   
    
    # --- Bottom subplot: Sediment Flux ---
 
    

    
    date_before=15
    for ax in axs:
        for irow,row in tc_bydate.iterrows():
                #print(row)
                min_date_loop = pd.to_datetime(row['datetime_start'])
                #lower_bound = min_date_loop - datetime.timedelta(days=date_before)
                upper_bound = min_date_loop + timedelta(days=date_before)
                for date in combined_df['date']:
                    if min_date_loop < date < upper_bound:
                            ax.axvline((row['datetime_start']), color='red', linestyle='-', linewidth=1)
       
   
    # Improve the x-axis date formatting for all subplots.
    axs[2].set_xlabel("Date", fontsize=12)
    locator = mdates.AutoDateLocator()
    formatter = mdates.DateFormatter('%Y')
    axs[2].xaxis.set_major_locator(locator)
    axs[2].xaxis.set_major_formatter(formatter)
    axs[2].xaxis.set_major_locator(mdates.YearLocator())
    #plt.xticks(rotation=45)
    for ax in axs:
        ax.grid(False, axis='x')
        
    plt.tight_layout()
    # Save the combined plot in SVG and PNG formats.
    #plot_folder = "D:/Luisa/data/TC_stations_2025_03_19/figs/"+station_id 
    #plt.savefig(os.path.join(plot_folder, 'combined_timeseries_plot_tc_15d.svg'), format='svg', dpi=300)
    #plt.savefig(os.path.join(plot_folder, 'combined_timeseries_plot_tc_15d.png'), format='png', dpi=300)
    plt.close('all') 
    #plt.show()
    
    # plot just SSC and turbidity
    
    fig, axs = plt.subplots(1, 1, figsize=(12, 3), sharex=True)
    #fig, axs = plt.subplots(4, 1, figsize=(12, 7), sharex=True) 
    # adding turbidity to see
    
    # --- Top subplot: SSC Time Series ---
    
    # =============================================================================
    # turbidity_base_path='D:/Luisa/data/TC_stations_2025_03_19/turbidity/bystation/'
    # df_turbidity=pd.read_csv(turbidity_base_path+station_id+'.csv')
    # df_turbidity['date']=pd.to_datetime(df_turbidity['date'], errors='coerce')
    # ax2 = axs.twinx()
    # # #ax2.plot(x, y2, color='red', label='y2')
    # axs.set_ylabel('Turbidity (FNU)', color='grey')
    # axs.tick_params(axis='y', labelcolor='grey')
    # df_turbidity['turbidity']=df_turbidity['discharge']
    # df_turbidity.drop(columns='discharge', inplace=True)
    # axs.plot(df_turbidity['date'], df_turbidity['turbidity'], linestyle='-', color='grey',
    #              marker='o', markersize=1)
    # ax2.set_ylabel("SSC (mg/L)", fontsize=12)
    # ax2.plot(combined_df['date'], combined_df['SSC'], linestyle='none', color='brown',
    #             marker='o', markersize=1)
    # #axs[0].set_title("SSC Time Series", fontsize=14)
    # axs.grid(True)
    # 
    # plt.tight_layout()
    # plt.xlim(left=df_turbidity['date'][0])
    # # Save the combined plot in SVG and PNG formats.
    # plot_folder = "D:/Luisa/data/TC_stations_2025_03_19/figs/"+station_id 
    # plt.savefig(os.path.join(plot_folder, "turbssc.svg"), format='svg', dpi=300)
    # plt.savefig(os.path.join(plot_folder, "turbssc.png"), format='png', dpi=300)
    # 
    # plt.show()
    # =============================================================================
    
    #correlation
    # Merge on date
    # =============================================================================
    # df_mergedt = pd.merge(df_turbidity, combined_df, on='date', how='inner')
    # 
    # # Compute Pearson correlation using pandas
    # correlation = df_mergedt['turbidity'].corr(df_mergedt['SSC'])
    # print(f"turb SSC Pearson correlation: {correlation:.3f}") #0.717
    # spearman_corr = df_mergedt['turbidity'].corr(df_mergedt['SSC'], method='spearman')
    # print(f"turb SSC Spearman correlation: {spearman_corr:.3f}") #0.717, same value
    # =============================================================================
    
    # Same for discharge
    df_mergedd = pd.merge(combined_df, discharge_df, on='date', how='inner')
    correlationQ = df_mergedd['discharge_m3/s'].corr(df_mergedd['SSC'])
    print(f"Q SSC Pearson correlation: {correlationQ:.3f}") #0.770
    spearman_corrQ = df_mergedd['discharge_m3/s'].corr(df_mergedd['SSC'], method='spearman')
    print(f"Q SSC Spearman correlation: {spearman_corrQ:.3f}") #0.670
    
    #print(str(df_mergedd['SSC']))
    #print(str(df_mergedd['discharge_m3/s']))
    
    
    # plot discharge and ssc
    fig, axs = plt.subplots(1, 1, figsize=(12, 3), sharex=True)
    
    ax2 = axs.twinx()
    # #ax2.plot(x, y2, color='red', label='y2')
    axs.set_ylabel('Q (m3/s)', color='blue')
    axs.tick_params(axis='y', labelcolor='blue')
    
    axs.plot(discharge_df['date'], discharge_df['discharge_m3/s'], linestyle='-', color='blue',
                 marker='o', markersize=1)
    ax2.set_ylabel("SSC (mg/L)", fontsize=12)
    ax2.plot(combined_df['date'], combined_df['SSC'], linestyle='none', color='brown',
                marker='o', markersize=1)
    #axs[0].set_title("SSC Time Series", fontsize=14)
    axs.grid(True)
    
    plt.tight_layout()
    plt.xlim(left=combined_df['date'][0])#df_turbidity['date'][0])
    # Save the combined plot in SVG and PNG formats.
    #plot_folder = "D:/Luisa/data/TC_prec_2025_10_14/figs/"+station_id 
    plt.savefig(os.path.join(plot_folder, "Qssc_duo.svg"), format='svg', dpi=300)
    plt.savefig(os.path.join(plot_folder, "Qssc_duo.png"), format='png', dpi=300)
    
    
    # plot discharge and ssc
    fig, axs = plt.subplots(1, 1, figsize=(12, 3), sharex=True)
    
    ax2 = axs.twinx()
    # #ax2.plot(x, y2, color='red', label='y2')
    axs.set_ylabel('Q (m3/s)', color='blue')
    axs.tick_params(axis='y', labelcolor='blue')
    
    axs.plot(np.log(merged_df_withgaps['discharge_m3/s']), np.log(merged_df_withgaps['SSC']),linestyle='', color='blue',
                 marker='o', markersize=10)
    #ax2.set_ylabel("SSC (mg/L)", fontsize=12)
   # ax2.plot(combined_df['date'], combined_df['SSC'], linestyle='none', color='brown',
    #            marker='o', markersize=1)
    #axs[0].set_title("SSC Time Series", fontsize=14)
    axs.grid(True)
    
    plt.tight_layout()
    #plt.xlim(left=combined_df['date'][0])#df_turbidity['date'][0])
    # Save the combined plot in SVG and PNG formats.
    #plot_folder = "D:/Luisa/data/TC_prec_2025_10_14/figs/"+station_id 
    plt.savefig(os.path.join(plot_folder, "Qssc_scatter.svg"), format='svg', dpi=300)
    plt.savefig(os.path.join(plot_folder, "Qssc_scatter.png"), format='png', dpi=300)
    #ooo
    #plt.show()
    
    # Q to sedflux
    import numpy as np
    #merged_df['sediment_flux']
    # Extract the predictor and response from df_mergedd
    X = merged_df['discharge_m3/s'].values
    y = merged_df['sediment_flux'].values
    
    # coerce to float and drop non-finite
    X = pd.to_numeric(pd.Series(X), errors='coerce').to_numpy()
    y = pd.to_numeric(pd.Series(y), errors='coerce').to_numpy()
    mask = np.isfinite(X) & np.isfinite(y)
    X = X[mask]; y = y[mask]
    # Fit a linear model (degree 1 polynomial) using numpy.polyfit
    slope, intercept = np.polyfit(X, y, 1)
    #print("Intercept:", intercept)
    #print("Coefficient for discharge:", slope)
    
    # Generate predictions
    y_pred = slope * X + intercept
    
    # Plot the data and the fitted regression line
    plt.scatter(X, y, color='blue', label='Data points')
    plt.plot(X, y_pred, color='red', label='Regression line')
    plt.xlabel('Discharge (m3/s)')
    plt.ylabel('Sediment flux (kg/s)')
    plt.legend()
    #plt.show()
    
    # Calculate R² (coefficient of determination)
    SS_res = np.sum((y - y_pred) ** 2)            # Residual sum of squares
    SS_tot = np.sum((y - np.mean(y)) ** 2)          # Total sum of squares
    r2 = 1 - (SS_res / SS_tot)
    print("R²:", r2) #0.921
    
    
    # fill out values with linear model and plot the whole thing
    # Identify dates in discharge_df that are not present in df_mergedd
    missing_dates_df = discharge_df[~discharge_df['date'].isin(merged_df_withgaps['date'])].copy()
    
    # Apply the linear model to predict sediment flux for the missing dates
    missing_dates_df['sediment_flux'] = slope * missing_dates_df['discharge_m3/s'] + intercept
    
    # If you wish to keep only the relevant columns, you can do:
    #missing_dates_df = missing_dates_df[['date', 'discharge_m3/s', 'sediment_flux']]
    
    # Merge (concatenate) the predicted missing rows with the original merged dataframe
    final_df = pd.concat([merged_df_withgaps, missing_dates_df], ignore_index=True)
    
    # Optionally, sort the final dataframe by date
    final_df = final_df.sort_values(by='date').reset_index(drop=True)
    
    #print(final_df.head())
    
    # redo three panel plot with final_df
    # Create a new figure with three subplots sharing the same x-axis.
    fig, axs = plt.subplots(3, 1, figsize=(12, 7), sharex=True)
    #fig, axs = plt.subplots(4, 1, figsize=(12, 7), sharex=True) 
    # adding turbidity to see
    
    # --- Top subplot: SSC Time Series ---
    axs[0].plot(combined_df['date'], combined_df['SSC'], linestyle='--', color='brown',
                marker='o', markersize=4)
    # turbidity_base_path='D:/Luisa/data/TC_stations_2025_03_19/turbidity/bystation/'
    # df_turbidity=pd.read_csv(turbidity_base_path+station_id+'.csv')
    # df_turbidity['date']=pd.to_datetime(df_turbidity['date'], errors='coerce')
    # ax2 = axs[0].twinx()
    # #ax2.plot(x, y2, color='red', label='y2')
    # ax2.set_ylabel('Turbidity (FNU)', color='grey')
    # ax2.tick_params(axis='y', labelcolor='grey')
    # ax2.plot(df_turbidity['date'], df_turbidity['discharge'], linestyle='--', color='grey',
    #             marker='o', markersize=1)
    axs[0].set_ylabel("SSC (mg/L)", fontsize=12)
    #axs[0].set_title("SSC Time Series", fontsize=14)
    axs[0].grid(True)
    
    # --- Middle subplot: Discharge Time Series ---
    axs[1].plot(discharge_df['date'], discharge_df['discharge_m3/s'], linestyle='-', color='blue')
    axs[1].set_ylabel("Discharge (m³/s)", fontsize=12)
    #axs[1].set_title("Discharge Time Series", fontsize=14)
    axs[1].grid(True)
    
    # --- Bottom subplot: Sediment Flux ---
    axs[2].plot(final_df['date'], final_df['sediment_flux'], linestyle='-', color='black')
    axs[2].set_ylabel("Sediment Flux (kg/s) - filled by Q LR", fontsize=12)
    #axs[2].set_title("Sediment Flux (on matching dates)", fontsize=14)
    axs[2].grid(True)
    
# =============================================================================
#     for ax in axs:
#         for irow in tc_bydate.iterrows():
#             min_date_loop = pd.to_datetime(tc_bydate['min_date'][irow[0]])
#             #lower_bound = min_date_loop - datetime.timedelta(days=date_before)
#             #upper_bound = min_date_loop + datetime.timedelta(days=date_before)
#             upper_bound = pd.to_datetime(tc_bydate['max_date'][irow[0]])
#             # not close in date
#     # =============================================================================
#     #         if irow[1]['max_USA_SSHS'] ==-1:
#     #             # tropical depression
#     #             #ax.axvspan(pd.to_datetime(tc_bydate['min_date'][irow[0]]), pd.to_datetime(tc_bydate['max_date'][irow[0]]), color='green', alpha=0.3)
#     #             ax.axvline(pd.to_datetime(tc_bydate['min_date'][irow[0]]), color='green', linestyle='-', linewidth=1)
#     #         elif irow[1]['max_USA_SSHS']==0:
#     #             # tropical storm
#     #             ax.axvline(pd.to_datetime(tc_bydate['min_date'][irow[0]]), color='green', linestyle='-', linewidth=1)
#     #             #ax.axvspan(pd.to_datetime(tc_bydate['min_date'][irow[0]]), pd.to_datetime(tc_bydate['max_date'][irow[0]]), color='green', alpha=0.3)
#     #         elif irow[1]['max_USA_SSHS']==1 or irow[1]['max_USA_SSHS']==2:
#     #             #hurricane cat 1 or 2
#     #             ax.axvline(pd.to_datetime(tc_bydate['min_date'][irow[0]]), color='green', linestyle='-', linewidth=1)
#     #             #ax.axvspan(pd.to_datetime(tc_bydate['min_date'][irow[0]]), pd.to_datetime(tc_bydate['max_date'][irow[0]]), color='red', alpha=0.3)
#     #         elif irow[1]['max_USA_SSHS'] >2:
#     #             #major hurricane
#     #             ax.axvline(pd.to_datetime(tc_bydate['min_date'][irow[0]]), color='green', linestyle='-', linewidth=1)
#     #             #ax.axvspan(pd.to_datetime(tc_bydate['min_date'][irow[0]]), pd.to_datetime(tc_bydate['max_date'][irow[0]]), color='red', alpha=0.3)
#     #         else:
#     #             pass
#     # =============================================================================
#             for date in combined_df['date']:
#                 if min_date_loop < date < upper_bound:
#                 #if lower_bound < date < min_date_loop:
#                     #print(irow[1]['NAME'])
#                     #if lower_bound < combined_df['date'] < min_date_loop: #and (combined_df['date'] < min_date_loop).any():
#                     #pd.to_datetime(tc_bydate['min_date'][irow[0]]) - datetime.timedelta(days=10) < merged_df['date'] < pd.to_datetime(tc_bydate['min_date'][irow[0]]):
#                     if irow[1]['max_USA_SSHS'] ==-1:
#                         # tropical depression
#                         #ax.axvspan(pd.to_datetime(tc_bydate['min_date'][irow[0]]), pd.to_datetime(tc_bydate['max_date'][irow[0]]), color='green', alpha=0.3)
#                         ax.axvline(pd.to_datetime(tc_bydate['min_date'][irow[0]]), color='blue', linestyle='-', linewidth=1)
#                     elif irow[1]['max_USA_SSHS']==0:
#                         # tropical storm
#                         ax.axvline(pd.to_datetime(tc_bydate['min_date'][irow[0]]), color='green', linestyle='-', linewidth=1)
#                         #ax.axvspan(pd.to_datetime(tc_bydate['min_date'][irow[0]]), pd.to_datetime(tc_bydate['max_date'][irow[0]]), color='green', alpha=0.3)
#                     elif irow[1]['max_USA_SSHS']==1 or irow[1]['max_USA_SSHS']==2:
#                         #hurricane cat 1 or 2
#                         ax.axvline(pd.to_datetime(tc_bydate['min_date'][irow[0]]), color='yellow', linestyle='-', linewidth=1)
#                         #ax.axvspan(pd.to_datetime(tc_bydate['min_date'][irow[0]]), pd.to_datetime(tc_bydate['max_date'][irow[0]]), color='red', alpha=0.3)
#                     elif irow[1]['max_USA_SSHS'] >2:
#                         #major hurricane
#                         ax.axvline(pd.to_datetime(tc_bydate['min_date'][irow[0]]), color='red', linestyle='-', linewidth=1)
#                         #ax.axvspan(pd.to_datetime(tc_bydate['min_date'][irow[0]]), pd.to_datetime(tc_bydate['max_date'][irow[0]]), color='red', alpha=0.3)
#                     else:
#                         pass
#                         #ax.axvline(pd.to_datetime(tc_bydate['min_date'][irow[0]]), color='blue', linestyle='-', linewidth=1)
#     # =============================================================================
#     #     for irow in tc_200to500km.iterrows():
#     #         min_date_loop = pd.to_datetime(tc_200to500km['min_date'][irow[0]])
#     #         lower_bound = min_date_loop - datetime.timedelta(days=date_before)
#     #         for date in combined_df['date']:
#     #             if lower_bound < date < min_date_loop:
#     #                 #if lower_bound < combined_df['date'] < min_date_loop: #and (combined_df['date'] < min_date_loop).any():
#     #                 #pd.to_datetime(tc_200to500km['min_date'][irow[0]]) - datetime.timedelta(days=10) < merged_df['date'] < pd.to_datetime(tc_200to500km['min_date'][irow[0]]):
#     #                 if irow[1]['max_USA_SSHS'] ==-1:
#     #                     # tropical depression
#     #                     #ax.axvspan(pd.to_datetime(tc_200to500km['min_date'][irow[0]]), pd.to_datetime(tc_200to500km['max_date'][irow[0]]), color='green', alpha=0.3)
#     #                     ax.axvline(pd.to_datetime(tc_200to500km['min_date'][irow[0]]), color='blue', linestyle='-', linewidth=1)
#     #                 elif irow[1]['max_USA_SSHS']==0:
#     #                     # tropical storm
#     #                     ax.axvline(pd.to_datetime(tc_200to500km['min_date'][irow[0]]), color='blue', linestyle='-', linewidth=1)
#     #                     #ax.axvspan(pd.to_datetime(tc_200to500km['min_date'][irow[0]]), pd.to_datetime(tc_200to500km['max_date'][irow[0]]), color='green', alpha=0.3)
#     #                 elif irow[1]['max_USA_SSHS']==1 or irow[1]['max_USA_SSHS']==2:
#     #                     #hurricane cat 1 or 2
#     #                     ax.axvline(pd.to_datetime(tc_200to500km['min_date'][irow[0]]), color='blue', linestyle='-', linewidth=1)
#     #                     #ax.axvspan(pd.to_datetime(tc_200to500km['min_date'][irow[0]]), pd.to_datetime(tc_200to500km['max_date'][irow[0]]), color='red', alpha=0.3)
#     #                 elif irow[1]['max_USA_SSHS'] >2:
#     #                     #major hurricane
#     #                     ax.axvline(pd.to_datetime(tc_200to500km['min_date'][irow[0]]), color='blue', linestyle='-', linewidth=1)
#     #                     #ax.axvspan(pd.to_datetime(tc_200to500km['min_date'][irow[0]]), pd.to_datetime(tc_200to500km['max_date'][irow[0]]), color='red', alpha=0.3)
#     #                 else:
#     #                     pass
#     # =============================================================================
# =============================================================================
    
    #plt.show()
    
    
    
    # important - work on analyses, calculate the sediment yield after each event.
    
    # rudimentar approach - get the point observed up to 15 days after the TC. 
    # Get the points before and after that point and interpolate a line. 
    # Calculate are below those points 
    # Calculate area including the 15 day window.
    # Subtract one from the other.
    
    # which sediment flux to use
    # merged_df['sediment_flux'] #no interpolation done
    
    # flow separation

    from typing import Optional, Tuple

    MI2_PER_KM2 = 0.3861021585424458  # exact enough

    def hysep_window_days(
        drainage_area: float,
        area_units: str = "km2"
    ) -> int:
        """
        Compute the HYSEP window length (odd number of days) for sliding-interval method.
        N = A^0.2 (A in square miles). We then use an odd window length W ≈ 2N + 1.
        """
        if area_units.lower() not in {"km2", "mi2"}:
            raise ValueError("area_units must be 'km2' or 'mi2'")
        A_mi2 = drainage_area * (MI2_PER_KM2 if area_units.lower() == "km2" else 1.0)
        N = A_mi2 ** 0.2                      # in days
        W = int(round(2 * N))                 # ~2N
        if W % 2 == 0:                        # ensure odd width for centered window
            W += 1
        W = max(W, 3)                         # never smaller than 3 days
        return W
    
    def hysep_sliding(
        Q: pd.Series,
        drainage_area: Optional[float] = None,
        area_units: str = "km2",
        window_days: Optional[int] = None
    ) -> pd.DataFrame:
        """
        HYSEP sliding-interval baseflow separation for DAILY discharge.
    
        Parameters
        ----------
        Q : pd.Series
            Daily total discharge (e.g., m³/s or cfs). Index must be daily (DatetimeIndex).
        drainage_area : float, optional
            Drainage area; supply if you want HYSEP's area-based window computed for you.
        area_units : {'km2','mi2'}
            Units for drainage_area (ignored if window_days is provided).
        window_days : int, optional
            If you prefer to supply the window directly (must be odd). If None, computed from area.
    
        Returns
        -------
        pd.DataFrame with columns:
            - 'Q'  : observed total flow
            - 'B'  : HYSEP sliding-interval baseflow (rolling minimum)
            - 'QF' : quickflow = Q - B
            - 'BFI': baseflow index (B/Q, clipped to [0,1])
        """
        if not isinstance(Q.index, pd.DatetimeIndex):
            raise ValueError("Q must have a DatetimeIndex at daily frequency.")
        if window_days is None:
            if drainage_area is None:
                raise ValueError("Provide either window_days or drainage_area.")
            window_days = hysep_window_days(drainage_area, area_units)
    
        if window_days % 2 == 0:
            window_days += 1  # make odd, just in case
    
        # Centered rolling minimum as the sliding-interval estimate
        B = (
            Q.rolling(window=window_days, min_periods=1, center=True)
             .min()
             .clip(upper=Q)                 # enforce B <= Q
        )
    
        # Optional: very light post-processing to avoid negative quickflow from numerical quirks
        B = B.clip(lower=0)
    
        QF = (Q - B).clip(lower=0)
        BFI = (B / Q.replace(0, np.nan)).clip(0, 1)
    
        out = pd.DataFrame({"Q": Q, "B": B, "QF": QF, "BFI": BFI})
        return out
    
    # -------------------------
    # Example usage
    # -------------------------
    
    # Suppose df has daily discharge in column 'Q' and a daily DatetimeIndex
    # df = pd.read_csv("daily_discharge.csv", parse_dates=["date"], index_col="date")
    # Q = df["Q"]
    # Option A: let HYSEP compute the window from drainage area (e.g., 850 km²)
    #sedflux_definition=merged_df.copy()
    Q = (
    merged_df.assign(date=pd.to_datetime(merged_df["date"], errors="raise").dt.tz_localize(None))
      .set_index("date")["discharge_m3/s"]
      .asfreq("D")
      )
    
    areastation_inter=df_areas_km2[df_areas_km2['station_id_str']==station_id]
    areastation = float(areastation_inter['area_km2'].iloc[0])
    areastation=areastation_inter['area_km2']
    result = hysep_sliding(Q, drainage_area=areastation, area_units="km2")

    # Option B: specify the window directly (must be odd)
    # result = hysep_sliding(Q, window_days= nine_or_11_or_13 )

    # quick checks
    print("Window used (days):", hysep_window_days(850.0, "km2"))
    print("BFI (overall):", (result["B"].sum() / result["Q"].sum()).round(3))

    # plot baseflow
    fig, ax = plt.subplots(1, 1, figsize=(7, 3))
    ax = result[["Q", "B"]].plot(title="HYSEP (sliding-interval) — Daily")
    ax.set_ylabel("Discharge")
    namefig='hysep'
    plt.savefig(os.path.join(plot_folder, namefig+'.svg'), format='svg', dpi=300)
    plt.savefig(os.path.join(plot_folder, namefig+'.png'), format='png', dpi=300)
    
    #sedflux_definition['QF']=result['QF']
    sedflux_definition= pd.merge(merged_df, result, on='date', how='inner')
    
    sedflux_definition['sediment_flux_qf']=sedflux_definition['QF']*sedflux_definition['SSC']*0.001
    sedflux_definition['sediment_flux_bf']=sedflux_definition['B']*sedflux_definition['SSC']*0.001
    sedflux_definition['sediment_flux']=sedflux_definition['Q']*sedflux_definition['SSC']*0.001
    sedflux_definition['sediment_flux_bf_tonsday']=sedflux_definition['sediment_flux_bf']*86.4
    sedflux_definition['sediment_flux_qf_tonsday']=sedflux_definition['sediment_flux_qf']*86.4 
    sedflux_definition['sediment_flux_tonsday']=sedflux_definition['sediment_flux']*86.4 
    sedflux_definition.sort_values(by='date', inplace=True)
    
    sedflux_definition_bf = sedflux_definition[["date", 'sediment_flux_bf']].copy()
    
    sedflux_definition_withgaps=merged_df_withgaps.copy()
    sedflux_definition_withgaps= pd.merge(merged_df_withgaps, sedflux_definition_bf, on='date', how='inner')
    sedflux_definition_withgaps['sediment_flux_tonsday']=(sedflux_definition_withgaps['sediment_flux']-sedflux_definition_withgaps['sediment_flux_bf'])*86.4 
    sedflux_definition_withgaps.sort_values(by='date', inplace=True)
    # loop through TC events
    
    integral_tc=[]
    integral_at=[]
    integral_p=[]
    integral_are=[]
    integral_peak_ssf=[]   # peak sediment flux (tons/day) per event
    integral_peak_Q=[]     # peak total discharge (m³/s) per event
    integral_peak_QF=[]    # peak quickflow (m³/s) per event
    integral_total_QF=[]   # integrated quickflow volume (m³) per event
            # min_date_loop = pd.to_datetime(row['datetime_start'])
            # #lower_bound = min_date_loop - datetime.timedelta(days=date_before)
            # upper_bound = min_date_loop + timedelta(days=date_before)
            # for date in combined_df['date']:
            #     if min_date_loop < date < upper_bound:
            #             ax.axvline((row['datetime_start']), color='red', linestyle='-', linewidth=1)
            
            
            
            
            
    
    for irow,row in tc_bydate.iterrows():
            min_date_loop = pd.to_datetime(row['datetime_start'])
            upper_bound = pd.to_datetime(row['datetime_end_expand'])
            
            # plot just to see if we are getting it right
            
            fig, axs = plt.subplots(1, 1, figsize=(7, 3), sharex=True) # 
            date_before=365 #10 days
            #rainfall 
            rainfallcsv=basepath_prec+'TC-FLUX/'+station_id+'_hourly_mm_per_km2_2002_2024.csv'
            rainfall_df=pd.read_csv(rainfallcsv)
            #accumulate rainfall
            rainfall_df['accrain']=rainfall_df['tropicalcyclone_mm_per_km2']
            rainfall_df['accrain_m']=rainfall_df['tropicalcyclone_mm_per_km2']
            accprecm=0
            accprec=0
            for i in range(0,len(rainfall_df['tropicalcyclone_mm_per_km2'])):
                accprec=accprec+rainfall_df['tropicalcyclone_mm_per_km2'][i]
                #rainfall_df['accrain'].iloc[i]=accprec
                rainfall_df.at[i, 'accrain'] = accprec
                accprecm=accprecm+rainfall_df['tropicalcyclone_mm_per_km2'][i]/1000
                #rainfall_df['accrain_m'].iloc[i]=accprecm
                #print('dup index?', rainfall_df.index.has_duplicates, '| i =', i, '| i in index?', i in rainfall_df.index)
                rainfall_df.at[i, 'accrain_m'] = accprecm
            factorAORC=1.0#4*4# 0.8*0.8 #AORC is 800m not 1km
            rainfall_df['accrain']=rainfall_df['accrain']*factorAORC#/2455 #2455 km2 in the HUC
            
            ax2 = axs.twinx()
            rainfall_df['datetime']=pd.to_datetime(rainfall_df['timestamp_utc'])
            ax2.plot(rainfall_df['datetime'], rainfall_df['accrain'], color="tab:blue", linewidth=0.8, label="Acc. Rainfall (m)")
            ax2.set_ylabel("Acc. Prec. due to TCs (mm)", color="tab:blue")
            ax2.tick_params(axis='y', labelcolor="tab:blue")
            
            axs.plot(merged_df['date'], merged_df['sediment_flux'], linestyle='--', color='black')
            axs.plot(merged_df_withgaps['date'], merged_df_withgaps['sediment_flux'], linestyle='none', color='black',
                        marker='o', markersize=3)
            #sedflux_definition_bf
            axs.plot(sedflux_definition_bf['date'], sedflux_definition_bf['sediment_flux_bf'], linestyle='-', color='orange')
            
            axs.set_ylabel("Sediment Flux (kg/s)", fontsize=12)
            # third y-axis (second right-side axis)
            ax3 = axs.twinx()                         # shares x with ax
            ax3.spines['right'].set_position(('axes', 1.25))  # push it out a bit
            ax3.spines['right'].set_visible(True)
            ax3.patch.set_visible(False)             # don't block other plots
            ax3.set_frame_on(True)
            ax3.plot(discharge_df['date'], discharge_df['discharge_m3/s'], linestyle='-', color='blue')
            ax3.set_ylabel("Discharge (m3/s)", color="blue")
            #merged_df['discharge_m3/s']
            #axs[2].set_title("Sediment Flux (on matching dates)", fontsize=14)
            axs.grid(True)
            axs.axvspan(min_date_loop, upper_bound, color='red', alpha=0.2)
            pad = timedelta(days=30)
            axs.set_xlim(min_date_loop - pad, upper_bound + pad)
                                #axs.axvline((row['datetime_start']), color='red', linestyle='-', linewidth=1)
           
            # Improve the x-axis date formatting for all subplots.
            axs.set_xlabel("Date", fontsize=12)
            locator = mdates.AutoDateLocator()
            formatter = mdates.DateFormatter('%Y')
            axs.xaxis.set_major_locator(locator)
            axs.xaxis.set_major_formatter(formatter)
            axs.xaxis.set_major_locator(mdates.YearLocator())
            #plt.xticks(rotation=45)
            ax.grid(False, axis='x')
            plt.tight_layout()
            # Save the combined plot in SVG and PNG formats.
            namefig='sftimeseries_plot_intspan_wbf'+str(irow)
            plt.savefig(os.path.join(plot_folder, namefig+'.svg'), format='svg', dpi=1200)
            plt.savefig(os.path.join(plot_folder, namefig+'.png'), format='png', dpi=1200)

            # end of plot
            
            # precipitation integration
            total_rain=0
            mask = rainfall_df["datetime"].between(min_date_loop, upper_bound, inclusive="both")
            total_rain = rainfall_df.loc[mask, "tropicalcyclone_mm_per_km2"].sum(skipna=True)
            print(total_rain)
            
            #
            # record peak SSF, peak Q, and quickflow for this event window
            mask_event = sedflux_definition["date"].between(min_date_loop, upper_bound, inclusive="both")
            if mask_event.any():
                integral_peak_ssf.append(sedflux_definition.loc[mask_event, "sediment_flux_qf_tonsday"].max())
                integral_peak_Q.append(sedflux_definition.loc[mask_event, "Q"].max())
                integral_peak_QF.append(sedflux_definition.loc[mask_event, "QF"].max())
                # integrate quickflow over event: QF (m³/s) × days → × 86400 → m³
                sub_event = sedflux_definition.loc[mask_event].copy()
                if len(sub_event) > 1:
                    days_from_start = (sub_event['date'] - sub_event['date'].iloc[0]).dt.total_seconds() / 86400.0
                    integral_total_QF.append(np.trapz(sub_event['QF'].values, days_from_start.values) * 86400)
                else:
                    integral_total_QF.append(sub_event['QF'].iloc[0] * 86400)
            else:
                integral_peak_ssf.append(0.0)
                integral_peak_Q.append(0.0)
                integral_peak_QF.append(0.0)
                integral_total_QF.append(0.0)
            #
            
            
            integral_p.append(total_rain)
            if trapmanual==True:
                ok3=False
                ok4=False
                for index, date in enumerate(sedflux_definition['date']):
                    #print(f"Index: {index}, Date: {date}")
                    condition_start=min_date_loop > np.min(sedflux_definition['date'])
                    if (min_date_loop < date < upper_bound) & condition_start:
                        ok4=True #found a date
                        # integrate lower area
                        # get the first point before the min_date_loop
                        xintegrate=[]
                        yintegrate=[]
                        count1=0
                        irows_inner=[] #all rows between min_date_loop and upper_bound
                        irow_1=np.nan
                        irow_2=np.nan
                        ok1=False
                        ok2=False
                        while ok1==False:
                            irowiter=index-count1
                            date_analyzed=sedflux_definition['date'][irowiter]
                            if (date_analyzed) < min_date_loop:
                                irow_1=irowiter
                                ok1=True 
                            else:
                                count1=count1+1
                                irows_inner.append(irowiter)
                        # get the first point after the upper_bound
                        count2=0
                        while ok2==False:
                            irowiter=index+count2
                            date_analyzed=sedflux_definition['date'][irowiter]
                            if date_analyzed > upper_bound:
                                irow_2=irowiter
                                ok2=True
                            else:
                                count2=count2+1
                                irows_inner.append(irowiter)
                        while ok3==False:
                            if np.isnan(irow_1) or np.isnan(irow_2):
                                nulls=0
                                integral_tc.append(nulls)
                                integral_at.append(nulls)
                            else:
                                datebef=sedflux_definition['date'][irow_1]
                                dateaft=sedflux_definition['date'][irow_2]
                                sfbef=sedflux_definition['sediment_flux_qf_tonsday'][irow_1]
                                sfaft=sedflux_definition['sediment_flux_qf_tonsday'][irow_2]
                                deltat=(dateaft-datebef )/ pd.Timedelta('1 day')
                                rectangle=float(deltat)*sfbef
                                triangle=float(deltat)*(sfaft-sfbef)/2.0
                                baseyield=rectangle+triangle
                                #print(baseyield)
                                #all yield
                                xintegrate=[0]
                                irows_inner=sorted(irows_inner)
                                innerdates=sedflux_definition['date'][irows_inner]
                                for dateinner in innerdates:
                                    deltainner=(dateinner-sedflux_definition['date'][irow_1])/ pd.Timedelta('1 day')
                                    xintegrate.append(deltainner)
                                deltaouter=(sedflux_definition['date'][irow_2]-sedflux_definition['date'][irow_1])/ pd.Timedelta('1 day')
                                xintegrate.append(deltaouter)
                                #sedflux_definition['date'][irow_2]]
                                yintegrate=[sedflux_definition['sediment_flux_qf_tonsday'][irow_1]]
                                for sedff in sedflux_definition['sediment_flux_qf_tonsday'][irows_inner]:
                                    yintegrate.append(sedff)
                                yintegrate.append(sedflux_definition['sediment_flux_qf_tonsday'][irow_2])
                               # yintegrate=[sedflux_definition['sediment_flux_tonsday'][irow_1] sedflux_definition['sediment_flux_tonsday'][irows_inner] sedflux_definition['sediment_flux_tonsday'][irow_2]]
                                areatotal = np.trapz(yintegrate, xintegrate)
                                integral_at.append(areatotal)
                                #print(areatotal)
                                tccaused=areatotal-baseyield
                                if tccaused <0:
                                    tccaused=0
                                integral_tc.append(tccaused)
                                ok3=True
                if not ok4:
                    nulls=0
                    integral_tc.append(nulls)
                    integral_at.append(nulls)
            else:
                tccaused=0
                areatotal=0
                mask = sedflux_definition["date"].between(min_date_loop, upper_bound, inclusive="both")
                xint_step1=sedflux_definition.loc[mask, "date"]
                xint=(xint_step1-min_date_loop)/ pd.Timedelta('1 day')
                tccaused = np.trapz(sedflux_definition.loc[mask, "sediment_flux_qf_tonsday"],xint)
                #sedflux_definition.loc[mask, "sediment_flux_tonsday"].sum(skipna=True)
                areatotal=np.trapz((sedflux_definition.loc[mask, "sediment_flux_qf_tonsday"]+sedflux_definition.loc[mask, "sediment_flux_bf_tonsday"]),xint)#sedflux_definition.loc[mask, "sediment_flux_tonsday"].sum(skipna=True)+sedflux_definition.loc[mask, "sediment_flux_bf_tonsday"].sum(skipna=True)
                print(tccaused)
                integral_tc.append(tccaused)
                integral_at.append(areatotal)
                
                #are there any measurements of SSC in this event?
                maskarethere = sedflux_definition_withgaps["date"].between(min_date_loop, upper_bound, inclusive="both")
                integral_are.append(sum(maskarethere))
                            
                        

    
    
    
    #column name for dataframe
    column_name_at='totalyield'#_'+station_id
    column_name_tc='tcyield'#+station_id
    tc_bydate[column_name_at]=integral_at
    tc_bydate[column_name_tc]=integral_tc
    column_name_are='SSC_n_obs'#+station_id
    tc_bydate[column_name_are]=integral_are
    column_name_p='precsumkm2'#+station_id
    tc_bydate[column_name_p]=integral_p
    tc_bydate['peak_ssf_tpd']=integral_peak_ssf
    tc_bydate['peak_Q_m3s']=integral_peak_Q
    tc_bydate['peak_QF_m3s']=integral_peak_QF
    tc_bydate['total_QF_m3']=integral_total_QF
    
    #save to csv file
    makecsvname=(path_save_results+station_id+'_yield'+OUTPUT_SUFFIX+'.csv')#
    tc_bydate.to_csv(makecsvname)
    
    tc_eventsstations=pd.concat([tc_eventsstations, tc_bydate], ignore_index=True)
    
    # filter just the places with positive tc yield
    new_rows = tc_bydate.loc[tc_bydate[column_name_tc] > 0]
    # append to existing tc_positive (keep creating it if it's empty)
    tc_positive = pd.concat([tc_positive, new_rows], ignore_index=True)
    
    fig, axs = plt.subplots(1, 1, figsize=(7, 3), sharex=True) # 
    axs.plot(tc_positive[column_name_p], tc_positive[column_name_tc], linestyle='', color='black',
                marker='o', markersize=3)
    axs.set_ylabel("Integrated Sed. Flux (tons)", fontsize=12)
    # ---- fit y = a*x + b
    x=tc_positive[column_name_p]
    y= tc_positive[column_name_tc]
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
            transform=ax.transAxes, ha='left', va='top',
            bbox=dict(boxstyle='round,pad=0.3', fc='white', alpha=0.8)
        )
    
    #plt.tight_layout()
    axs.grid(True)
      
    # Improve the x-axis date formatting for all subplots.
    axs.set_xlabel("Precipitation (mm)", fontsize=12)
        
    #plt.tight_layout()
    # Save the combined plot in SVG and PNG formats.
    plt.savefig(os.path.join(plot_folder, 'sf_vs_rain.svg'), format='svg', dpi=300)
    plt.savefig(os.path.join(plot_folder, 'sf_vs_rain.png'), format='png', dpi=300)

    
    #sum whats needed
    tcyieldstation = np.sum(tc_bydate[column_name_tc]) #tons, just caused by tcs (baseflow separation)
    tottcyieldstation= np.sum(tc_bydate[column_name_at])
    
    #only those with at least 1 obs
    mask_1=tc_bydate[column_name_are]>0
    tcyieldstation_1 = tc_bydate.loc[mask_1, column_name_tc].sum(skipna=True)#np.sum(tc_bydate[column_name_tc]) #tons, just caused by tcs (baseflow separation)
    tottcyieldstation_1= tc_bydate.loc[mask_1, column_name_at].sum(skipna=True)#np.sum(tc_bydate[column_name_at])
    
    totprectc= np.sum(tc_bydate[column_name_p])
    try: 
        totprectc_1=tc_bydate.loc[mask_1, column_name_p].sum(skipna=True)
    except:
        totprectc_1=0.0
    
    # integrate total sediment flux in the station
    #sedfluxsta=sedflux_definition.dropna()
    sedfluxsta = sedflux_definition.dropna(subset=['sediment_flux_tonsday']).copy()
    sedfluxsta['xintegrate']=(sedfluxsta['date']-min(sedfluxsta['date']))/ pd.Timedelta('1 day')
    area_sedflux = np.trapz(sedfluxsta['sediment_flux_tonsday'], sedfluxsta['xintegrate'])
    # same for rainfall
    precxsta=rainfall_df.dropna()
    precxsta['xintegrate']=(precxsta['datetime']-min(precxsta['datetime']))/ pd.Timedelta('1 hour')
    totprec = np.trapz(precxsta['total_mm_per_km2'], precxsta['xintegrate'])
    
    # ---- added: total sediment mass + annual tcyield over complete years (>= MIN_DAYS_PER_YEAR) ----
    # total sediment (Q*SSC*0.0864), summed/averaged over near-complete calendar years only
    res_total, py_total = bsf.integrate_basin(
        sedflux_definition, date_col='date', q_col='Q', ssc_col='SSC',
        min_days=MIN_DAYS_PER_YEAR)
    total_sediment_mass  = res_total.get('total_tonnes', np.nan)   # tonnes, summed over complete years
    annual_sediment_mass = res_total.get('annual_tonnes', np.nan)  # tonnes/yr, mean of complete years
    n_complete_years     = res_total.get('n_years_kept', 0)

    # same complete-year set, used to annualize tcyield
    if py_total is not None and 'kept' in py_total:
        complete_years = set(py_total.loc[py_total['kept'], 'year'])
    else:
        complete_years = set()

    # annual tcyield = (tcyield from events in complete years) / number of complete years
    # complete years with no TC still count in the denominator (a real zero-yield year)
    ev_years = pd.to_datetime(tc_bydate['datetime_start'], errors='coerce').dt.year
    tcyield_complete = tc_bydate.loc[ev_years.isin(complete_years), column_name_tc].sum(skipna=True)
    annual_tcyield = tcyield_complete / n_complete_years if n_complete_years > 0 else np.nan

    #ooo
    new_idx_next = len(df_sedyield)
    
    # assign with .loc
    df_sedyield.loc[new_idx_next, 'stationid'] = station_id
    df_sedyield.loc[new_idx_next, 'tcyield']   = tcyieldstation
    df_sedyield.loc[new_idx_next, 'tottcyield']= tottcyieldstation
    df_sedyield.loc[new_idx_next, 'tcyield_1plus']   = tcyieldstation_1
    df_sedyield.loc[new_idx_next, 'tottcyield_1plus']= tottcyieldstation_1
    df_sedyield.loc[new_idx_next, 'totyield'] = area_sedflux
    df_sedyield.loc[new_idx_next, 'annual_tcyield'] = annual_tcyield
    df_sedyield.loc[new_idx_next, 'tcyield_complete_yrs'] = tcyield_complete
    df_sedyield.loc[new_idx_next, 'n_complete_years'] = n_complete_years
    df_sedyield.loc[new_idx_next, 'total_sediment_mass'] = total_sediment_mass
    df_sedyield.loc[new_idx_next, 'annual_sediment_mass'] = annual_sediment_mass
    df_sedyield.loc[new_idx_next, 'eventquantity']=len(tc_bydate)
    tc_bydate_nozeros=tc_bydate[tc_bydate[column_name_at]>0]
    if joinwithibtracs: tc_bydate_hurr=tc_bydate[tc_bydate['max_USA_SSHS']>0]
    if joinwithibtracs: df_sedyield.loc[new_idx_next, 'hurrquantity']=len(tc_bydate_hurr)
    if joinwithibtracs: 
        if len(tc_bydate)>0: df_sedyield.loc[new_idx_next, 'hurreventratio']=len(tc_bydate_hurr)/len(tc_bydate)
    df_sedyield.loc[new_idx_next, 'eventquantityvalid']=len(tc_bydate_nozeros)
    #df_sedyield.loc[new_idx_next, 'tcyieldpercent']=tcyieldstation/tottcyieldstation#area_sedflux
    df_sedyield.loc[new_idx_next, 'tcyieldpercent']=tcyield_complete / total_sediment_mass
    df_sedyield.loc[new_idx_next, 'tcyieper_annual']=annual_tcyield / annual_sediment_mass
    #annual_tcyield / annual_sediment_mass
    if len(tc_bydate)>0: df_sedyield.loc[new_idx_next, 'eventquantityvalidpercent']=len(tc_bydate_nozeros)/len(tc_bydate)
    if len(tc_bydate)>0: 
        projectedtcyield=(1-(len(tc_bydate_nozeros)/len(tc_bydate)))*tcyieldstation + tcyieldstation
    else:
        projectedtcyield=0 
    df_sedyield.loc[new_idx_next, 'projectedtcyield']=projectedtcyield
    df_sedyield.loc[new_idx_next, 'projectedtcyieldpercent']=projectedtcyield/area_sedflux
    if joinwithibtracs: df_sedyield.loc[new_idx_next, 'hurryield']=np.sum(tc_bydate_hurr[column_name_tc])
    if joinwithibtracs: df_sedyield.loc[new_idx_next, 'tothurryield']=np.sum(tc_bydate_hurr[column_name_at])
    if joinwithibtracs: df_sedyield.loc[new_idx_next, 'hurrtcratio']=np.sum(tc_bydate_hurr[column_name_tc])/np.sum(tc_bydate[column_name_tc])
    df_sedyield.loc[new_idx_next, 'totprectc'] = totprectc
    df_sedyield.loc[new_idx_next, 'totprectc_1plus'] = totprectc_1
    df_sedyield.loc[new_idx_next, 'totprec'] = totprec
    # rainfall reading and analyses
    
    makecsvname=(path_save_results+station_id+'_ssf_df'+OUTPUT_SUFFIX+'.csv')#
    merged_df.to_csv(makecsvname)
    
    
#save to csv file
makecsvname_general=(path_save_results+'allstations_yield'+OUTPUT_SUFFIX+'.csv')#
df_sedyield.to_csv(makecsvname_general)
    

makecsvname_general=(path_save_results+'tc_positive'+OUTPUT_SUFFIX+'.csv')#
tc_positive.to_csv(makecsvname_general)

makecsvname_general=(path_save_results+'tc_eventsstations'+OUTPUT_SUFFIX+'.csv')#
tc_eventsstations.to_csv(makecsvname_general)

print('all done')