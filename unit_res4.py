# -*- coding: utf-8 -*-
"""
Created on Wed Apr 15 15:07:52 2026

@author: LUV14
"""

# -*- coding: utf-8 -*-
"""
Created on Wed Apr 15 13:41:53 2026

@author: LUV14
"""


"""
compute_unit_response_all.py
============================
For each station, compute the "unit response" to a standard rainfall event
(default 5 mm/km²) for both TC and non-TC events, then plot the stylised
gamma-pulse comparison.

Inputs per station:
  - {nontc_yield_dir}/{station}_yield.csv   (non-TC event yield table)
  - {tc_yield_dir}/{station}_yield.csv      (TC event yield table)
  - {ssf_dir}/{station}_ssf_df.csv          (daily sediment-flux time series)

Outputs per station:
  - {plot_dir}/{station}/unit_response.png
  - {plot_dir}/{station}/unit_response.svg

Also produces:
  - {results_dir}/unit_response_summary.csv  (table of all stations)

@author: Luisa Lucchese / Claude
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from station_clusters import CLUSTERS, CLUSTER_COLORS, _STATION_TO_CLUSTER

# numpy ≥ 2.0 compatibility
_trapz = getattr(np, 'trapezoid', None) or np.trapz

# ═══════════════════════════════════════════════════════════════════════════════
# ALL PATHS — edit here only
# ═══════════════════════════════════════════════════════════════════════════════
basepath            = "D:/TC_project/data/TC_prec_2025_10_14/"

nontc_yield_dir     = basepath + "nontcs_QSSCpred_yield/"
tc_yield_dir        = basepath + "tcs_QSSCpred_yield/"
ssf_dir             = basepath + "nontcs_QSSCpred_yield/"   # _ssf_df files live here
tc_ssf_dir          = basepath + "tcs_QSSCpred_yield/"      # TC _ssf_df files (if separate)
plot_dir            = basepath + "figs_unit_response_totalyield/"
results_dir         = basepath + "unit_response_results_totalyield/"

REFERENCE_PREC      = 1.0       # mm/km² — the "standard event"
MIN_EVENT_PREC      = 0.5       # mm/km² — skip near-zero events
# ═══════════════════════════════════════════════════════════════════════════════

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


# ═══════════════════════════════════════════════════════════════════════════════
# RESPONSE CURVE — matches peak, total, AND duration exactly
# ═══════════════════════════════════════════════════════════════════════════════

def build_curve(peak_tpd, total, duration, peak_frac=0.35, npts=500):
    """
    Build a smooth response curve on [0, duration] such that:
      - max value  = peak_tpd   (tons/day)
      - ∫ f dt     = total      (tons)
      - base       = duration   (days)

    Uses f(t) = peak · (t/t_p)^a · ((D−t)/(D−t_p))^b
    with a/b = peak_frac/(1−peak_frac) so the peak sits at t_p.
    Solves for the exponent b so the area comes out right.
    """
    D = float(duration)
    p = peak_frac
    t_p = p * D
    r = p / (1.0 - p)          # a/b ratio — ensures max is at t_p

    if peak_tpd <= 0 or total <= 0 or D <= 0:
        t = np.linspace(0, max(D, 1), npts)
        return t, t * 0.0

    t = np.linspace(0, D, npts)
    F = total / (peak_tpd * D)  # fill factor
    F = np.clip(F, 0.01, 0.99)

    def _fill_for_b(b):
        a = r * b
        # f(t) = peak · (t/t_p)^a · ((D−t)/(D−t_p))^b
        ratio_rise = np.where(t > 0, t / t_p, 0.0)
        ratio_fall = np.where(t < D, (D - t) / (D - t_p), 0.0)
        g = ratio_rise ** a * ratio_fall ** b      # normalised: max = 1
        return _trapz(g, t) / D                    # fill factor

    # bisect: higher b → narrower curve → lower fill
    b_lo, b_hi = 0.01, 200.0
    for _ in range(80):
        b_mid = (b_lo + b_hi) / 2.0
        if _fill_for_b(b_mid) > F:
            b_lo = b_mid
        else:
            b_hi = b_mid
    b = (b_lo + b_hi) / 2.0
    a = r * b

    ratio_rise = np.where(t > 0, t / t_p, 0.0)
    ratio_fall = np.where(t < D, (D - t) / (D - t_p), 0.0)
    f = peak_tpd * ratio_rise ** a * ratio_fall ** b

    return t, f


# ═══════════════════════════════════════════════════════════════════════════════
# COMPUTE STATS FOR ONE STATION + ONE EVENT TYPE
# ═══════════════════════════════════════════════════════════════════════════════

def compute_station_stats(yield_csv, ssf_csv, yield_col, prec_col,
                          ref_prec=5.0, min_prec=0.5):
    """
    Read a yield file and a daily SSF file, compute normalised response.

    Parameters
    ----------
    yield_csv  : path to the *_yield.csv
    ssf_csv    : path to the *_ssf_df.csv
    yield_col  : 'nontcyield' or 'tcyield'
    prec_col   : column with event precipitation (usually 'precsumkm2'
                 for non-TC, or the TC-specific precip column)
    ref_prec   : reference precipitation to scale to
    min_prec   : minimum precip to keep an event

    Returns
    -------
    dict with keys: total, peak_tpd, duration, n_events
         or None if file missing / no valid events
    """
    if not os.path.isfile(yield_csv):
        return None
    if not os.path.isfile(ssf_csv):
        return None

    yld = pd.read_csv(yield_csv)
    ssf = pd.read_csv(ssf_csv, parse_dates=['date'])

    # choose the right precipitation column
    if prec_col not in yld.columns:
        # fallback: try total_nontc_mm_per_km2 for non-TC
        for fallback in ['total_nontc_mm_per_km2', 'precsumkm2']:
            if fallback in yld.columns:
                prec_col = fallback
                break

    if yield_col not in yld.columns or prec_col not in yld.columns:
        return None

    # filter
    valid = yld[yld[prec_col] > min_prec].copy()
    valid = valid[valid[yield_col] > 0].copy()
    if len(valid) < 2:
        return None

    # normalise yield by precip
    valid['yield_per_mm'] = valid[yield_col] / valid[prec_col]

    # peak SSF per event — use pre-computed column if available
    valid['datetime_start'] = pd.to_datetime(valid['datetime_start'])
    valid['datetime_end_expand'] = pd.to_datetime(valid['datetime_end_expand'])

    # compute duration if not already present
    if 'duration_days' not in valid.columns:
        valid['duration_days'] = (
            (valid['datetime_end_expand'] - valid['datetime_start'])
            .dt.total_seconds() / 86400.0
        ).clip(lower=1)

    if 'peak_ssf_tpd' in valid.columns:
        # already recorded in tons/day by plotQSSC — use directly
        valid['peak_tpd'] = valid['peak_ssf_tpd']
        valid['peakTPD_per_mm'] = valid['peak_tpd'] / valid[prec_col]
    else:
        # fall back: look up from daily ssf file (slower)
        peak_ssf_list = []
        for _, ev in valid.iterrows():
            mask = (ssf['date'] >= ev['datetime_start']) & \
                   (ssf['date'] <= ev['datetime_end_expand'])
            sub = ssf.loc[mask]
            if len(sub) > 0 and 'sediment_flux' in sub.columns:
                peak_ssf_list.append(sub['sediment_flux'].max())
            else:
                peak_ssf_list.append(np.nan)
        valid['peak_SSF_kgs'] = peak_ssf_list
        valid['peakTPD_per_mm'] = (valid['peak_SSF_kgs'] * 86.4) / valid[prec_col]

    # discharge per event — prefer quickflow (baseflow-separated) when available
    # Use discharge-specific event window if present
    if 'datetime_end_expand_Q' in valid.columns:
        valid['datetime_end_expand_Q'] = pd.to_datetime(valid['datetime_end_expand_Q'])
        valid['duration_Q_days'] = (
            (valid['datetime_end_expand_Q'] - valid['datetime_start'])
            .dt.total_seconds() / 86400.0
        ).clip(lower=1)
        q_end_col = 'datetime_end_expand_Q'
    else:
        valid['duration_Q_days'] = valid['duration_days']
        q_end_col = 'datetime_end_expand'

    if 'peak_QF_m3s' in valid.columns and 'total_QF_m3' in valid.columns:
        # best case: quickflow pre-computed with discharge-specific window
        valid['peakQ_per_mm']  = valid['peak_QF_m3s'] / valid[prec_col]
        valid['totalQ_per_mm'] = valid['total_QF_m3']  / valid[prec_col]
    else:
        # fall back: look up from daily ssf file using Q window
        q_col_ssf = None
        for qc in ['discharge_m3/s', 'discharge_m3/s_x']:
            if qc in ssf.columns:
                q_col_ssf = qc
                break
        if q_col_ssf:
            peakQ_list = []
            totalQ_list = []
            for _, ev in valid.iterrows():
                mask = (ssf['date'] >= ev['datetime_start']) & \
                       (ssf['date'] <= ev[q_end_col])
                sub = ssf.loc[mask]
                if len(sub) > 0:
                    peakQ_list.append(sub[q_col_ssf].max())
                    if len(sub) > 1:
                        days = (sub['date'] - sub['date'].iloc[0]).dt.total_seconds() / 86400.0
                        totalQ_list.append(_trapz(sub[q_col_ssf].values, days.values) * 86400)
                    else:
                        totalQ_list.append(sub[q_col_ssf].iloc[0] * 86400)
                else:
                    peakQ_list.append(np.nan)
                    totalQ_list.append(np.nan)
            valid['peakQ_per_mm']  = np.array(peakQ_list)  / valid[prec_col]
            valid['totalQ_per_mm'] = np.array(totalQ_list) / valid[prec_col]

    # median stats, scaled to reference
    total    = valid['yield_per_mm'].median() * ref_prec            # tons
    peak_tpd = valid['peakTPD_per_mm'].median() * ref_prec          # tons/day
    duration = valid['duration_days'].median()                       # days
    peak_frac_sed = 0.35  # default fallback
    if 'peak_frac_sed' in valid.columns:
        frac = valid['peak_frac_sed'].dropna()
        frac = frac[(frac > 0) & (frac < 1)]
        if len(frac) > 0:
            peak_frac_sed = float(frac.median())
    elif 'day_peak_sed' in valid.columns:
        frac = valid['day_peak_sed'] / valid['duration_days']
        frac = frac.dropna()
        frac = frac[(frac > 0) & (frac < 1)]
        if len(frac) > 0:
            peak_frac_sed = float(frac.median())

    # discharge stats (convert peak from m³/s to m³/day for consistency with x-axis in days)
    peak_Q     = np.nan
    total_Q    = np.nan
    duration_Q = valid['duration_Q_days'].median()                   # days
    peak_frac_Q = 0.35  # default fallback
    if 'day_peak_Q' in valid.columns:
        frac = valid['day_peak_Q'] / valid['duration_Q_days']
        frac = frac.dropna()
        frac = frac[(frac > 0) & (frac < 1)]
        if len(frac) > 0:
            peak_frac_Q = float(frac.median())
    if 'peakQ_per_mm' in valid.columns:
        peak_Q = valid['peakQ_per_mm'].median() * ref_prec * 86400  # m³/day
    if 'totalQ_per_mm' in valid.columns:
        total_Q = valid['totalQ_per_mm'].median() * ref_prec        # m³

    # catchment area (for cross-station normalisation)
    area_km2 = np.nan
    if 'area_km2' in yld.columns:
        area_km2 = yld['area_km2'].iloc[0]

    return {
        'total':          total,
        'peak_tpd':       peak_tpd,
        'duration':       duration,
        'peak_frac_sed':  peak_frac_sed,
        'peak_Q':         peak_Q,
        'total_Q':        total_Q,
        'duration_Q':     duration_Q,
        'peak_frac_Q':    peak_frac_Q,
        'n_events':       len(valid),
        'area_km2':       area_km2,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# ANNOTATION HELPER — keeps labels inside the axes
# ═══════════════════════════════════════════════════════════════════════════════

def _compute_label_pos(peak_tpd, total, t_arr, f_arr,
                       peak_unit='tons/day', total_unit='tons',
                       sci_notation=True):
    """
    Compute the natural centroid-based label position for a curve.
    Returns (x, y, text).
    """
    area = _trapz(f_arr, t_arr)
    if area > 0:
        x_ctr = _trapz(f_arr * t_arr, t_arr) / area
        y_ctr = _trapz(f_arr * f_arr, t_arr) / area
    else:
        x_ctr = t_arr[len(t_arr) // 2]
        y_ctr = peak_tpd * 0.3

    y_ctr = np.clip(y_ctr, peak_tpd * 0.15, peak_tpd * 0.55)

    if sci_notation:
        txt = f'Peak ≈ {peak_tpd:.2e} {peak_unit}\nTotal ≈ {total:.2e} {total_unit}'
    else:
        txt = f'Peak ≈ {peak_tpd:,.0f} {peak_unit}\nTotal ≈ {total:,.0f} {total_unit}'

    return x_ctr, y_ctr, txt


def _place_labels(ax, labels, fontsize=8):
    """
    Draw a list of label dicts on *ax*, nudging vertically when they overlap.

    Each entry: {'x': float, 'y': float, 'txt': str, 'color': str,
                 'peak': float}   (peak = curve maximum, used for nudge scaling)
    """
    if len(labels) < 2:
        for lb in labels:
            ax.text(lb['x'], lb['y'], lb['txt'],
                    fontsize=fontsize, color=lb['color'], ha='center', va='center',
                    bbox=dict(boxstyle='round,pad=0.3', fc='white', alpha=0.7))
        return

    # estimate label height in data coords (~3 text lines)
    y_max = max(lb['peak'] for lb in labels)
    label_h = y_max * 0.22  # approximate height of a 2-line label

    # check overlap: close in both x and y
    x_span = max(lb['x'] for lb in labels) - min(lb['x'] for lb in labels)
    y_span = abs(labels[0]['y'] - labels[1]['y'])
    x_close = x_span < (max(lb['x'] for lb in labels) + 1) * 0.35
    y_close = y_span < label_h * 1.2

    if x_close and y_close:
        # nudge apart: put the one with higher peak above, other below
        mid_y = (labels[0]['y'] + labels[1]['y']) / 2.0
        if labels[0]['peak'] >= labels[1]['peak']:
            labels[0]['y'] = mid_y + label_h * 0.7
            labels[1]['y'] = mid_y - label_h * 0.7
        else:
            labels[1]['y'] = mid_y + label_h * 0.7
            labels[0]['y'] = mid_y - label_h * 0.7

        # keep labels above zero
        for lb in labels:
            lb['y'] = max(lb['y'], y_max * 0.08)

    for lb in labels:
        ax.text(lb['x'], lb['y'], lb['txt'],
                fontsize=fontsize, color=lb['color'], ha='center', va='center',
                bbox=dict(boxstyle='round,pad=0.3', fc='white', alpha=0.7))


# ═══════════════════════════════════════════════════════════════════════════════
# PLOT HELPER — draw TC + non-TC curves on one axis
# ═══════════════════════════════════════════════════════════════════════════════

def _plot_panel(ax, nontc_vals, tc_vals, ylabel,
                peak_unit='tons/day', total_unit='tons',
                sci_notation=False, fontsize=8, show_legend=True):
    """
    Draw non-TC and TC response curves on *ax*.

    nontc_vals / tc_vals: dict with 'peak', 'total', 'duration'
                          and optionally 'peak_frac'.  Or None.
    Returns x_max.
    """
    legend_handles = []
    x_max = 1.0
    labels = []

    if nontc_vals is not None:
        pf_nt = nontc_vals.get('peak_frac', 0.35)
        t_nt, f_nt = build_curve(nontc_vals['peak'], nontc_vals['total'],
                                  nontc_vals['duration'], peak_frac=pf_nt)
        ax.fill_between(t_nt, f_nt, alpha=0.20, color='#378ADD')
        ln1, = ax.plot(t_nt, f_nt, color='#378ADD', linewidth=2.5, label='Non-TC')
        legend_handles.append(ln1)
        x_ctr, y_ctr, txt = _compute_label_pos(
            nontc_vals['peak'], nontc_vals['total'], t_nt, f_nt,
            peak_unit=peak_unit, total_unit=total_unit, sci_notation=sci_notation)
        labels.append({'x': x_ctr, 'y': y_ctr, 'txt': txt,
                       'color': '#185FA5', 'peak': nontc_vals['peak']})
        x_max = max(x_max, t_nt[-1] * 1.05)

    if tc_vals is not None:
        pf_tc = tc_vals.get('peak_frac', 0.35)
        t_tc, f_tc = build_curve(tc_vals['peak'], tc_vals['total'],
                                  tc_vals['duration'], peak_frac=pf_tc)
        ax.fill_between(t_tc, f_tc, alpha=0.20, color='#D85A30')
        ln2, = ax.plot(t_tc, f_tc, color='#D85A30', linewidth=2.5, label='TC')
        legend_handles.append(ln2)
        x_ctr, y_ctr, txt = _compute_label_pos(
            tc_vals['peak'], tc_vals['total'], t_tc, f_tc,
            peak_unit=peak_unit, total_unit=total_unit, sci_notation=sci_notation)
        labels.append({'x': x_ctr, 'y': y_ctr, 'txt': txt,
                       'color': '#993C1D', 'peak': tc_vals['peak']})
        x_max = max(x_max, t_tc[-1] * 1.05)

    _place_labels(ax, labels, fontsize=fontsize)

    ax.axhline(0, color='grey', linewidth=0.5)
    ax.set_ylabel(ylabel, fontsize=fontsize + 2)
    ax.set_xlim(0, x_max)
    ax.set_ylim(bottom=0)
    if sci_notation:
        ax.ticklabel_format(axis='y', style='scientific', scilimits=(0, 0))
    ax.grid(True, alpha=0.2)
    if show_legend and legend_handles:
        ax.legend(handles=legend_handles, fontsize=fontsize, framealpha=0.9)
    return x_max


# ═══════════════════════════════════════════════════════════════════════════════
# PLOT: TC vs non-TC — 2 panels (sediment + discharge)
# ═══════════════════════════════════════════════════════════════════════════════

def plot_dual_response(nontc, tc, station_id, ref_prec=5.0,
                       save_dir=None):
    """
    Two-panel figure: sediment flux (top) and discharge (bottom).
    Per-station: absolute values, no normalisation, no scientific notation.
    """
    fig, (ax_sed, ax_q) = plt.subplots(2, 1, figsize=(8, 7), sharex=False)

    # prepare value dicts for the helper
    def _sed(s):
        if s:
            return {'peak': s['peak_tpd'], 'total': s['total'], 'duration': s['duration'],
                    'peak_frac': s.get('peak_frac_sed', 0.35)}
        return None
    def _q(s):
        if s and np.isfinite(s.get('peak_Q', np.nan)) and np.isfinite(s.get('total_Q', np.nan)):
            return {'peak': s['peak_Q'], 'total': s['total_Q'], 'duration': s['duration_Q'],
                    'peak_frac': s.get('peak_frac_Q', 0.35)}
        return None

    # top panel — sediment
    _plot_panel(ax_sed, _sed(nontc), _sed(tc),
                ylabel='Sediment flux (tons/day)',
                peak_unit='tons/day', total_unit='tons', sci_notation=False)
    ax_sed.set_xlabel('Time (days)', fontsize=11)

    # bottom panel — discharge
    _plot_panel(ax_q, _q(nontc), _q(tc),
                ylabel='Quickflow (m³/day)',
                peak_unit='m³/day', total_unit='m³', sci_notation=False,
                show_legend=False)
    ax_q.set_xlabel('Time (days)', fontsize=11)

    fig.suptitle(f'Station {station_id} — response to {ref_prec} mm/km² event',
                 fontsize=13, y=0.98)
    fig.tight_layout()

    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        fig.savefig(os.path.join(save_dir, 'unit_response.png'),
                    dpi=300, bbox_inches='tight')
        fig.savefig(os.path.join(save_dir, 'unit_response.svg'),
                    format='svg', dpi=300, bbox_inches='tight')
    plt.close(fig)
    return fig


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN LOOP
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == '__main__':

    os.makedirs(results_dir, exist_ok=True)
    summary_rows = []

    for station_id in stations_list:
        print(f'\n── {station_id} ──')

        # ── file paths ──
        #originally
        # nontc_yield_csv = os.path.join(nontc_yield_dir, station_id + '_yield.csv')
        # tc_yield_csv    = os.path.join(tc_yield_dir,    station_id + '_yield.csv')
        # nontc_ssf_csv   = os.path.join(ssf_dir,         station_id + '_ssf_df.csv')
        # tc_ssf_csv      = os.path.join(tc_ssf_dir,      station_id + '_ssf_df.csv')
        # total yield after fixing
        nontc_yield_csv = os.path.join(nontc_yield_dir, station_id + '_yield_fixed_20260626.csv')
        tc_yield_csv    = os.path.join(tc_yield_dir,    station_id + '_yield_fixed_20260624.csv')
        nontc_ssf_csv   = os.path.join(ssf_dir,         station_id + '_ssf_df_fixed_20260626.csv')
        tc_ssf_csv      = os.path.join(tc_ssf_dir,      station_id + '_ssf_df_fixed_20260624.csv')

        # ── compute stats ──
        nontc = compute_station_stats(
            nontc_yield_csv, nontc_ssf_csv,
            yield_col='totalyield',#'nontcyield',
            prec_col='total_nontc_mm_per_km2',
            ref_prec=REFERENCE_PREC, min_prec=MIN_EVENT_PREC,
        )
        tc = compute_station_stats(
            tc_yield_csv, tc_ssf_csv,
            yield_col='totalyield',#'tcyield',
            prec_col='precsumkm2',
            ref_prec=REFERENCE_PREC, min_prec=MIN_EVENT_PREC,
        )

        if nontc:
            print(f'  Non-TC: {nontc["n_events"]} events → '
                  f'total={nontc["total"]:,.0f} t, '
                  f'peak={nontc["peak_tpd"]:,.0f} t/d, '
                  f'dur={nontc["duration"]:.1f} d')
        else:
            print('  Non-TC: no data')

        if tc:
            print(f'  TC:     {tc["n_events"]} events → '
                  f'total={tc["total"]:,.0f} t, '
                  f'peak={tc["peak_tpd"]:,.0f} t/d, '
                  f'dur={tc["duration"]:.1f} d')
        else:
            print('  TC:     no data')

        # ── plot ──
        station_plot_dir = os.path.join(plot_dir, station_id)
        plot_dual_response(nontc, tc, station_id,
                           ref_prec=REFERENCE_PREC,
                           save_dir=station_plot_dir)

        # ── collect summary row ──
        row = {'station_id': station_id}
        # get area from whichever source is available
        area = np.nan
        if nontc and np.isfinite(nontc.get('area_km2', np.nan)):
            area = nontc['area_km2']
        elif tc and np.isfinite(tc.get('area_km2', np.nan)):
            area = tc['area_km2']
        row['area_km2'] = area

        if nontc:
            row['nontc_total_tons']   = nontc['total']
            row['nontc_peak_tpd']     = nontc['peak_tpd']
            row['nontc_duration_d']   = nontc['duration']
            row['nontc_duration_Q_d'] = nontc['duration_Q']
            row['nontc_peak_Q']       = nontc['peak_Q']
            row['nontc_total_Q']      = nontc['total_Q']
            row['nontc_n_events']     = nontc['n_events']
            row['nontc_peak_frac_Q']   = nontc['peak_frac_Q']
            row['nontc_peak_frac_sed'] = nontc['peak_frac_sed']
            # area-normalised (per km²)
            if np.isfinite(area) and area > 0:
                row['nontc_total_per_km2']  = nontc['total']    / area
                row['nontc_peak_per_km2']   = nontc['peak_tpd'] / area
                row['nontc_peakQ_per_km2']  = nontc['peak_Q']   / area
                row['nontc_totalQ_per_km2'] = nontc['total_Q']  / area
        if tc:
            row['tc_total_tons']      = tc['total']
            row['tc_peak_tpd']        = tc['peak_tpd']
            row['tc_duration_d']      = tc['duration']
            row['tc_duration_Q_d']    = tc['duration_Q']
            row['tc_peak_Q']          = tc['peak_Q']
            row['tc_total_Q']         = tc['total_Q']
            row['tc_n_events']        = tc['n_events']
            row['tc_peak_frac_Q']      = tc['peak_frac_Q']
            row['tc_peak_frac_sed']    = tc['peak_frac_sed']
            if np.isfinite(area) and area > 0:
                row['tc_total_per_km2']     = tc['total']    / area
                row['tc_peak_per_km2']      = tc['peak_tpd'] / area
                row['tc_peakQ_per_km2']     = tc['peak_Q']   / area
                row['tc_totalQ_per_km2']    = tc['total_Q']  / area
        summary_rows.append(row)

    # ── save summary table ──
    summary = pd.DataFrame(summary_rows)
    summary_csv = os.path.join(results_dir, 'unit_response_summary.csv')
    summary.to_csv(summary_csv, index=False)
    print(f'\n\nSummary saved → {summary_csv}')
    print(summary.to_string(index=False))

    # ══════════════════════════════════════════════════════════════════════════
    # AGGREGATE PLOT — median across stations with ≥2 TC events
    # (so both curves use the exact same set of stations)
    # ══════════════════════════════════════════════════════════════════════════
    print('\n── Aggregate (stations with ≥2 TC events) ──')

    # keep only stations that have at least 2 TC events
    has_tc = summary[summary['tc_n_events'] >= 2].copy()
    n_sta = len(has_tc)
    print(f'  {n_sta} stations qualify (of {len(summary)} total)')
    if n_sta > 0:
        excluded = summary[~summary['station_id'].isin(has_tc['station_id'])]
        if len(excluded) > 0:
            print(f'  Excluded: {", ".join(excluded["station_id"].tolist())}')

    agg_nontc = None
    agg_tc    = None

    if has_tc['nontc_total_per_km2'].notna().sum() >= 1:
        agg_nontc = {
            'total':          has_tc['nontc_total_per_km2'].median(),
            'peak_tpd':       has_tc['nontc_peak_per_km2'].median(),
            'peak_Q':         has_tc['nontc_peakQ_per_km2'].median() * 86400,
            'total_Q':        has_tc['nontc_totalQ_per_km2'].median(),
            'duration':       has_tc['nontc_duration_d'].median(),
            'duration_Q':     has_tc['nontc_duration_Q_d'].median(),
            'peak_frac_sed':  has_tc['nontc_peak_frac_sed'].median() if 'nontc_peak_frac_sed' in has_tc.columns else 0.35,
            'peak_frac_Q':    has_tc['nontc_peak_frac_Q'].median() if 'nontc_peak_frac_Q' in has_tc.columns else 1,
            'n_events':       int(has_tc['nontc_n_events'].sum()),
        }
        n_sta_nt = has_tc['nontc_total_per_km2'].notna().sum()
        print(f'  Non-TC ({n_sta_nt} stations): '
              f'total={agg_nontc["total"]:.4f} t/km², '
              f'peak={agg_nontc["peak_tpd"]:.4f} t/d/km², '
              f'dur_sed={agg_nontc["duration"]:.1f} d, dur_Q={agg_nontc["duration_Q"]:.1f} d')

    if has_tc['tc_total_per_km2'].notna().sum() >= 1:
        agg_tc = {
            'total':          has_tc['tc_total_per_km2'].median(),
            'peak_tpd':       has_tc['tc_peak_per_km2'].median(),
            'peak_Q':         has_tc['tc_peakQ_per_km2'].median() * 86400,
            'total_Q':        has_tc['tc_totalQ_per_km2'].median(),
            'duration':       has_tc['tc_duration_d'].median(),
            'duration_Q':     has_tc['tc_duration_Q_d'].median(),
            'peak_frac_sed':  has_tc['tc_peak_frac_sed'].median() if 'tc_peak_frac_sed' in has_tc.columns else 0.35,
            'peak_frac_Q':    has_tc['tc_peak_frac_Q'].median() if 'tc_peak_frac_Q' in has_tc.columns else 1,
            'n_events':       int(has_tc['tc_n_events'].sum()),
        }
        n_sta_tc = has_tc['tc_total_per_km2'].notna().sum()
        print(f'  TC     ({n_sta_tc} stations): '
              f'total={agg_tc["total"]:.4f} t/km², '
              f'peak={agg_tc["peak_tpd"]:.4f} t/d/km², '
              f'dur_sed={agg_tc["duration"]:.1f} d, dur_Q={agg_tc["duration_Q"]:.1f} d')

    # ── plot aggregate (2 panels) ──
    def _agg_sed(s):
        if s:
            return {'peak': s['peak_tpd'], 'total': s['total'], 'duration': s['duration'],
                    'peak_frac': s.get('peak_frac_sed', 0.35)}
        return None
    def _agg_q(s):
        if s and np.isfinite(s.get('peak_Q', np.nan)) and np.isfinite(s.get('total_Q', np.nan)):
            return {'peak': s['peak_Q'], 'total': s['total_Q'], 'duration': s['duration_Q'],
                    'peak_frac': s.get('peak_frac_Q', 0.35)}
        return None

    fig, (ax_sed, ax_q) = plt.subplots(2, 1, figsize=(8, 7), sharex=False)

    nt_label = f'Non-TC ({n_sta_nt} sta.)' if agg_nontc else 'Non-TC'
    tc_label = f'TC ({n_sta_tc} sta.)' if agg_tc else 'TC'

    _plot_panel(ax_sed, _agg_sed(agg_nontc), _agg_sed(agg_tc),
                ylabel='Sediment flux (tons/day/km²)',
                peak_unit='tons/day/km²', total_unit='tons/km²', sci_notation=True)
    ax_sed.set_xlabel('Time (days)', fontsize=11)
    _plot_panel(ax_q, _agg_q(agg_nontc), _agg_q(agg_tc),
                ylabel='Quickflow (m³/day/km²)',
                peak_unit='m³/day/km²', total_unit='m³/km²', sci_notation=True,
                show_legend=False)
    ax_q.set_xlabel('Time (days)', fontsize=11)

    fig.suptitle(f'{n_sta} stations (≥2 TC events) — median response to {REFERENCE_PREC} mm/km²',
                 fontsize=13, y=0.98)
    fig.tight_layout()

    agg_dir = os.path.join(plot_dir, 'all_stations')
    os.makedirs(agg_dir, exist_ok=True)
    fig.savefig(os.path.join(agg_dir, 'unit_response_all_stations.png'),
                dpi=300, bbox_inches='tight')
    fig.savefig(os.path.join(agg_dir, 'unit_response_all_stations.svg'),
                format='svg', dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'  Aggregate plot saved → {agg_dir}/')

    # ══════════════════════════════════════════════════════════════════════════
    # PER-CLUSTER PLOTS (2×2 grid)
    # ══════════════════════════════════════════════════════════════════════════
    print('\n── Per-cluster unit response ──')

    # add cluster column to summary
    summary['cluster'] = summary['station_id'].apply(
        lambda s: _STATION_TO_CLUSTER.get(int(s), 'Other'))

    cluster_order = ['Mid-Atlantic', 'Gulf', 'New England', 'Peninsula']

    # 4 rows × 2 cols: each cluster gets a column pair (sed top, Q bottom)
    # Layout:  col 0          col 1
    # row 0:   Atlantic sed   Gulf sed
    # row 1:   Atlantic Q     Gulf Q
    # row 2:   NE sed         Peninsula sed
    # row 3:   NE Q           Peninsula Q
    fig, axes = plt.subplots(4, 2, figsize=(14, 16))
    cluster_positions = [(0, 0), (0, 1), (2, 0), (2, 1)]  # (sed_row, col) per cluster

    for idx, cname in enumerate(cluster_order):
        row_sed, col = cluster_positions[idx]
        row_q = row_sed + 1
        ax_sed = axes[row_sed, col]
        ax_q   = axes[row_q,   col]

        csub = summary[summary['cluster'] == cname].copy()
        csub = csub[csub['tc_n_events'] >= 2]

        if len(csub) == 0:
            for ax_empty in [ax_sed, ax_q]:
                ax_empty.set_title(cname, fontsize=11)
                ax_empty.text(0.5, 0.5, 'No qualifying stations',
                              ha='center', va='center', transform=ax_empty.transAxes,
                              color='grey')
                ax_empty.grid(True, alpha=0.2)
            continue

        # build cluster dicts
        nt_sed = nt_q = tc_sed = tc_q = None

        if csub['nontc_total_per_km2'].notna().sum() >= 1:
            nt_sed = {
                'peak': csub['nontc_peak_per_km2'].median(),
                'total': csub['nontc_total_per_km2'].median(),
                'duration': csub['nontc_duration_d'].median(),
                'peak_frac': csub['nontc_peak_frac_sed'].median() if 'nontc_peak_frac_sed' in csub.columns else 0.35,
            }
            if csub['nontc_peakQ_per_km2'].notna().sum() >= 1:
                nt_q = {
                    'peak': csub['nontc_peakQ_per_km2'].median() * 86400,
                    'total': csub['nontc_totalQ_per_km2'].median(),
                    'duration': csub['nontc_duration_Q_d'].median(),
                    'peak_frac': csub['nontc_peak_frac_Q'].median() if 'nontc_peak_frac_Q' in csub.columns else 1,
                }

        if csub['tc_total_per_km2'].notna().sum() >= 1:
            tc_sed = {
                'peak': csub['tc_peak_per_km2'].median(),
                'total': csub['tc_total_per_km2'].median(),
                'duration': csub['tc_duration_d'].median(),
                'peak_frac': csub['tc_peak_frac_sed'].median() if 'tc_peak_frac_sed' in csub.columns else 0.35,
            }
            if csub['tc_peakQ_per_km2'].notna().sum() >= 1:
                tc_q = {
                    'peak': csub['tc_peakQ_per_km2'].median() * 86400,
                    'total': csub['tc_totalQ_per_km2'].median(),
                    'duration': csub['tc_duration_Q_d'].median(),
                    'peak_frac': csub['tc_peak_frac_Q'].median() if 'tc_peak_frac_Q' in csub.columns else 1,
                }

        # sediment panel (top)
        _plot_panel(ax_sed, nt_sed, tc_sed,
                    ylabel='Sediment flux (tons/day/km²)',
                    peak_unit='tons/day/km²', total_unit='tons/km²',
                    sci_notation=True, fontsize=7)
        ax_sed.set_title(f'{cname}  ({len(csub)} stations)', fontsize=10)
        ax_sed.set_xlabel('Time (days)', fontsize=9)

        # quickflow panel (bottom)
        _plot_panel(ax_q, nt_q, tc_q,
                    ylabel='Quickflow (m³/day/km²)',
                    peak_unit='m³/day/km²', total_unit='m³/km²',
                    sci_notation=True, fontsize=7, show_legend=False)
        ax_q.set_xlabel('Time (days)', fontsize=9)

        print(f'  {cname}: {len(csub)} stations')

    fig.suptitle(f'Unit response to {REFERENCE_PREC} mm/km² by region',
                 fontsize=14, y=0.99)
    fig.tight_layout()

    cluster_dir = os.path.join(plot_dir, 'by_cluster')
    os.makedirs(cluster_dir, exist_ok=True)
    fig.savefig(os.path.join(cluster_dir, 'unit_response_by_cluster-fix.png'),
                dpi=300, bbox_inches='tight')
    fig.savefig(os.path.join(cluster_dir, 'unit_response_by_cluster-fix.svg'),
                format='svg', dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'  Cluster plot saved → {cluster_dir}/')

    print('\nAll done!')