#!/usr/bin/env python3
"""
Comprehensive Statistical, Spectral, Bayesian, and Biomechanical Re-Analysis
for the FreethrowEEG Methodological Calibration Manuscript:
"Toward Ecological Validity in Sport Neuroscience: Calibration of an Open-Source
Portable EEG and Markerless Pose Estimation System During Basketball Free-Throw Shooting"
Authors: Lukas Laskowski & Kyle E. Mathewson (University of Alberta)

CRITICAL NOTE:
Reads strictly from existing processed data files and vector PDF figures without
modifying analysis/session_stats.json or requiring git-ignored raw block files.
"""

import json
import math
import re
import zlib
from pathlib import Path
import numpy as np
from scipy import integrate, optimize, stats

ROOT = Path(__file__).resolve().parent.parent.parent
ANALYSIS_DIR = ROOT / "analysis"
FIG_PDF_DIR = ANALYSIS_DIR / "figures"
VIDEO_OUT_DIR = ANALYSIS_DIR / "video_output"
S1_DATA_PATH = ROOT / "data" / "session_Lukas_20250402_165214" / "session_data.json"
S2_STATS_PATH = ANALYSIS_DIR / "session_stats.json"
VIDEO_RESULTS_PATH = VIDEO_OUT_DIR / "video_analysis_results.json"

MANUSCRIPT_DIR = ROOT / "manuscript"
OUT_JSON_PATH = MANUSCRIPT_DIR / "analysis_results_complete.json"
OUT_MD_PATH = MANUSCRIPT_DIR / "statistical_summary_report.md"

BANDS = ["delta", "theta", "alpha", "beta", "gamma"]


# =============================================================================
# 1. Exact Rouder JZS Bayes Factor (Cauchy prior r = 0.70710678)
# =============================================================================
def jzs_bayes_factor_ind(t_val, n1, n2, r_scale=math.sqrt(2) / 2):
    """
    Compute Rouder et al. (2009) JZS Bayes Factor BF10 and BF01 for a two-sample
    t-statistic with sample sizes n1, n2 and Cauchy prior scale r_scale.
    """
    if np.isnan(t_val) or n1 < 2 or n2 < 2:
        return {"BF10": np.nan, "BF01": np.nan}
    df = n1 + n2 - 2
    n_eff = (n1 * n2) / (n1 + n2)
    t2 = float(t_val) ** 2

    # Null marginal likelihood proportional term
    log_num_0 = -0.5 * (df + 1.0) * math.log(1.0 + t2 / df)

    def integrand(g):
        if g <= 0:
            return 0.0
        v = 1.0 + n_eff * g
        log_term = (
            -0.5 * math.log(v)
            - 0.5 * (df + 1.0) * math.log(1.0 + t2 / (df * v))
            - 1.5 * math.log(g)
            - (r_scale ** 2) / (2.0 * g)
            + 0.5 * math.log((r_scale ** 2) / (2.0 * math.pi))
        )
        return math.exp(log_term - log_num_0)

    val, _ = integrate.quad(integrand, 0.0, np.inf, limit=200)
    bf10 = float(val)
    bf01 = 1.0 / bf10 if bf10 > 0 else np.inf
    return {"BF10": bf10, "BF01": bf01}


def jzs_bayes_factor_one_sample(t_val, n, r_scale=math.sqrt(2) / 2):
    """JZS Bayes factor for paired / one-sample t-test."""
    if np.isnan(t_val) or n < 2:
        return {"BF10": np.nan, "BF01": np.nan}
    df = n - 1
    n_eff = float(n)
    t2 = float(t_val) ** 2
    log_num_0 = -0.5 * (df + 1.0) * math.log(1.0 + t2 / df)

    def integrand(g):
        if g <= 0:
            return 0.0
        v = 1.0 + n_eff * g
        log_term = (
            -0.5 * math.log(v)
            - 0.5 * (df + 1.0) * math.log(1.0 + t2 / (df * v))
            - 1.5 * math.log(g)
            - (r_scale ** 2) / (2.0 * g)
            + 0.5 * math.log((r_scale ** 2) / (2.0 * math.pi))
        )
        return math.exp(log_term - log_num_0)

    val, _ = integrate.quad(integrand, 0.0, np.inf, limit=200)
    bf10 = float(val)
    bf01 = 1.0 / bf10 if bf10 > 0 else np.inf
    return {"BF10": bf10, "BF01": bf01}


# =============================================================================
# 2. Statistical Power & Sample Size Calibration Functions
# =============================================================================
def power_two_sample_t(d, n_per_group, alpha=0.05):
    """Exact two-tailed statistical power for independent two-sample t-test."""
    if n_per_group < 2 or d == 0:
        return alpha
    df = 2 * n_per_group - 2
    ncp = abs(d) * math.sqrt(n_per_group / 2.0)
    t_crit = stats.t.ppf(1.0 - alpha / 2.0, df)
    # Power = P(|T_nc| > t_crit)
    pwr = (1.0 - stats.nct.cdf(t_crit, df, ncp)) + stats.nct.cdf(-t_crit, df, ncp)
    return float(pwr)


def power_paired_t(d_z, n_pairs, alpha=0.05):
    """Exact two-tailed statistical power for paired/within-subject t-test."""
    if n_pairs < 2 or d_z == 0:
        return alpha
    df = n_pairs - 1
    ncp = abs(d_z) * math.sqrt(n_pairs)
    t_crit = stats.t.ppf(1.0 - alpha / 2.0, df)
    pwr = (1.0 - stats.nct.cdf(t_crit, df, ncp)) + stats.nct.cdf(-t_crit, df, ncp)
    return float(pwr)


def required_n_per_group(d, target_power=0.80, alpha=0.05):
    """Find exact integer N per condition (and fractional N) to achieve target_power."""
    f_obj = lambda n: power_two_sample_t(d, n, alpha) - target_power
    n_exact = optimize.brentq(f_obj, 2.1, 50000.0)
    return {"n_exact": float(n_exact), "n_ceil": int(math.ceil(n_exact)), "total_2n": 2 * int(math.ceil(n_exact))}


def required_n_paired(d_z, target_power=0.80, alpha=0.05):
    f_obj = lambda n: power_paired_t(d_z, n, alpha) - target_power
    n_exact = optimize.brentq(f_obj, 2.1, 50000.0)
    return {"n_exact": float(n_exact), "n_ceil": int(math.ceil(n_exact))}


# =============================================================================
# 3. Behavioral Psychophysics: Runs Test, Autocorrelation, Markov Hot-Hand
# =============================================================================
def analyze_behavioral_sequence(outcomes_bool, timestamps=None, block_shot_nums=None):
    """
    Compute accuracy, Wilson 95% CI, Wald-Wolfowitz runs test, lag-1 autocorrelation,
    conditional probabilities P(Make_t | Make_{t-1}) vs P(Make_t | Miss_{t-1}),
    Fisher's exact test, and inter-shot interval (ISI) statistics.
    """
    arr = np.asarray(outcomes_bool, dtype=bool)
    n = len(arr)
    n_made = int(np.sum(arr))
    n_missed = int(n - n_made)
    acc = float(n_made / n * 100.0) if n > 0 else np.nan

    # Wilson score 95% CI for proportion
    if n > 0:
        p_hat = n_made / n
        z = 1.959963984540054
        denom = 1.0 + z**2 / n
        center = (p_hat + z**2 / (2 * n)) / denom
        half = (z * math.sqrt((p_hat * (1 - p_hat) + z**2 / (4 * n)) / n)) / denom
        ci_low, ci_high = max(0.0, (center - half) * 100.0), min(100.0, (center + half) * 100.0)
    else:
        ci_low, ci_high = np.nan, np.nan

    # Streaks
    max_make_streak, max_miss_streak = 0, 0
    cur_make, cur_miss = 0, 0
    runs = 1 if n > 0 else 0
    for i, val in enumerate(arr):
        if val:
            cur_make += 1
            cur_miss = 0
            max_make_streak = max(max_make_streak, cur_make)
        else:
            cur_miss += 1
            cur_make = 0
            max_miss_streak = max(max_miss_streak, cur_miss)
        if i > 0 and arr[i] != arr[i - 1]:
            runs += 1

    # Wald-Wolfowitz runs test
    if n_made > 0 and n_missed > 0 and (n_made + n_missed) > 2:
        n1, n2 = float(n_made), float(n_missed)
        exp_runs = 1.0 + (2.0 * n1 * n2) / (n1 + n2)
        var_runs = (2.0 * n1 * n2 * (2.0 * n1 * n2 - n1 - n2)) / (((n1 + n2) ** 2) * (n1 + n2 - 1.0))
        sd_runs = math.sqrt(max(var_runs, 1e-12))
        z_runs = (runs - exp_runs) / sd_runs
        p_runs = float(2.0 * (1.0 - stats.norm.cdf(abs(z_runs))))
    else:
        exp_runs, sd_runs, z_runs, p_runs = np.nan, np.nan, np.nan, np.nan

    # Lag-1 autocorrelation
    x = arr.astype(float)
    if n > 2 and np.std(x) > 0:
        r1, p_r1 = stats.pearsonr(x[:-1], x[1:])
        r1, p_r1 = float(r1), float(p_r1)
    else:
        r1, p_r1 = np.nan, np.nan

    # Conditional probabilities ("Hot Hand" Markov transition matrix)
    # Transition from t-1 to t
    prev_make = arr[:-1] == True
    prev_miss = arr[:-1] == False
    next_out = arr[1:]

    mm = int(np.sum(prev_make & next_out))       # Make -> Make
    m_mi = int(np.sum(prev_make & (~next_out)))  # Make -> Miss
    mi_m = int(np.sum(prev_miss & next_out))     # Miss -> Make
    mi_mi = int(np.sum(prev_miss & (~next_out))) # Miss -> Miss

    p_make_given_make = float(mm / (mm + m_mi)) if (mm + m_mi) > 0 else np.nan
    p_make_given_miss = float(mi_m / (mi_m + mi_mi)) if (mi_m + mi_mi) > 0 else np.nan

    if (mm + m_mi) > 0 and (mi_m + mi_mi) > 0:
        odds_ratio, fisher_p = stats.fisher_exact([[mm, m_mi], [mi_m, mi_mi]])
        try:
            chi2, chi2_p, _, _ = stats.chi2_contingency([[mm, m_mi], [mi_m, mi_mi]], correction=False)
        except ValueError:
            chi2, chi2_p = np.nan, np.nan
    else:
        odds_ratio, fisher_p, chi2, chi2_p = np.nan, np.nan, np.nan, np.nan

    # Inter-shot interval (ISI) analysis
    isi_stats = {}
    if timestamps is not None and len(timestamps) > 1:
        ts_arr = np.asarray(timestamps, dtype=float)
        diffs_all = np.diff(ts_arr)
        isi_stats["all_intervals"] = {
            "n_intervals": int(len(diffs_all)),
            "mean_sec": float(np.mean(diffs_all)),
            "sd_sec": float(np.std(diffs_all, ddof=1)) if len(diffs_all) > 1 else 0.0,
            "median_sec": float(np.median(diffs_all)),
            "iqr_sec": float(np.percentile(diffs_all, 75) - np.percentile(diffs_all, 25)),
            "q25_sec": float(np.percentile(diffs_all, 25)),
            "q75_sec": float(np.percentile(diffs_all, 75)),
            "min_sec": float(np.min(diffs_all)),
            "max_sec": float(np.max(diffs_all)),
        }
        if block_shot_nums is not None:
            bsn = np.asarray(block_shot_nums, dtype=int)
            consec_mask = np.diff(bsn) == 1
            diffs_consec = diffs_all[consec_mask]
            if len(diffs_consec) > 0:
                isi_stats["consecutive_trials_only"] = {
                    "n_intervals": int(len(diffs_consec)),
                    "mean_sec": float(np.mean(diffs_consec)),
                    "sd_sec": float(np.std(diffs_consec, ddof=1)) if len(diffs_consec) > 1 else 0.0,
                    "median_sec": float(np.median(diffs_consec)),
                    "iqr_sec": float(np.percentile(diffs_consec, 75) - np.percentile(diffs_consec, 25)),
                    "q25_sec": float(np.percentile(diffs_consec, 25)),
                    "q75_sec": float(np.percentile(diffs_consec, 75)),
                    "min_sec": float(np.min(diffs_consec)),
                    "max_sec": float(np.max(diffs_consec)),
                }

    return {
        "n_trials": n,
        "n_made": n_made,
        "n_missed": n_missed,
        "accuracy_pct": acc,
        "accuracy_wilson_95ci": [float(ci_low), float(ci_high)],
        "max_make_streak": int(max_make_streak),
        "max_miss_streak": int(max_miss_streak),
        "observed_runs": int(runs),
        "expected_runs": float(exp_runs),
        "runs_sd": float(sd_runs),
        "runs_z": float(z_runs),
        "runs_p": float(p_runs),
        "lag1_autocorr_r": float(r1),
        "lag1_autocorr_p": float(p_r1),
        "p_make_given_prev_make": float(p_make_given_make),
        "p_make_given_prev_miss": float(p_make_given_miss),
        "transition_counts": {"make_to_make": mm, "make_to_miss": m_mi, "miss_to_make": mi_m, "miss_to_miss": mi_mi},
        "hot_hand_fisher_or": float(odds_ratio) if not np.isnan(odds_ratio) else None,
        "hot_hand_fisher_p": float(fisher_p) if not np.isnan(fisher_p) else None,
        "hot_hand_chi2": float(chi2) if not np.isnan(chi2) else None,
        "hot_hand_chi2_p": float(chi2_p) if not np.isnan(chi2_p) else None,
        "isi_stats": isi_stats,
    }


# =============================================================================
# 4. Vector PDF Extraction for Session 2 (78 Shots + Shot-Locked Trajectories)
# =============================================================================
def _extract_pdf_stream0(pdf_path):
    with open(pdf_path, "rb") as f:
        raw = f.read()
    streams = re.findall(b"stream\r?\n(.*?)\r?\nendstream", raw, re.DOTALL)
    return zlib.decompress(streams[0]).decode("latin1")


def _extract_polylines(dec_stream):
    lines = dec_stream.split("\n")
    paths, cur = [], []
    for line in lines:
        m = re.match(r"^([0-9.-]+)\s+([0-9.-]+)\s+([ml])$", line.strip())
        if m:
            x, y, op = float(m.group(1)), float(m.group(2)), m.group(3)
            if op == "m":
                if cur:
                    paths.append(cur)
                cur = [(x, y)]
            else:
                cur.append((x, y))
        else:
            if cur:
                paths.append(cur)
                cur = []
    if cur:
        paths.append(cur)
    return paths


def recover_session2_vector_data(s2_stats):
    """
    Recover from analysis/figures/*.pdf:
      1. Exact 78-shot pre-shot band power arrays for delta, theta, alpha, beta, gamma
         from fig_shot_progression.pdf (verified to 0.000000 error against session_stats.json).
      2. Exact 78-shot pre-shot theta/alpha ratio array (verified to 1e-8 error).
      3. Exact Execution and Post-Shot Means, SEMs, and SDs for Made (n=34) and Missed (n=44)
         from fig_phase_bars.pdf (verified to 0.0000 error on pre-shot SDs).
      4. Exact 80-point (-12s to +7.75s, dt=0.25s) shot-locked mean and SEM curves
         for All Shots (fig_shot_locked_average.pdf) and Made vs Missed (fig_success_vs_failure.pdf).
    """
    # 1. Order the 78 shots from session_stats.json
    shots_meta = []
    for b in ["1", "2", "3"]:
        for sh in s2_stats["block_info"][b]["shots"]:
            sh_copy = dict(sh)
            sh_copy["block"] = int(b)
            sh_copy["global_time_sec"] = sh["recording_start_local"] + s2_stats["block_info"][b]["time_offset"]
            shots_meta.append(sh_copy)
    shots_meta.sort(key=lambda s: s["global_shot_number"])
    success_mask = np.array([s["success"] for s in shots_meta], dtype=bool)

    # 2. Extract 78-point polylines from fig_shot_progression.pdf
    dec_prog = _extract_pdf_stream0(FIG_PDF_DIR / "fig_shot_progression.pdf")
    paths_prog = _extract_polylines(dec_prog)
    # Filter paths of length 78: every band has (data_path, polyfit_trend_path)
    paths_78 = [p for p in paths_prog if len(p) == 78]
    # Data paths are indices 0, 2, 4, 6, 8 of paths_78
    band_data_paths = [paths_78[0], paths_78[2], paths_78[4], paths_78[6], paths_78[8]]

    preshot_78 = {}
    for band, p in zip(BANDS, band_data_paths):
        y = np.array([pt[1] for pt in p], dtype=float)
        bs = s2_stats["band_stats"][band]
        a = bs["made_preshot_sd"] / np.std(y[success_mask], ddof=1)
        b = bs["made_preshot_mean"] - a * np.mean(y[success_mask])
        preshot_78[band] = a * y + b

    preshot_78["theta_alpha"] = preshot_78["theta"] / preshot_78["alpha"]

    # 3. Extract Phase Bars (Pre, Exec, Post Means & SDs) from fig_phase_bars.pdf
    dec_bars = _extract_pdf_stream0(FIG_PDF_DIR / "fig_phase_bars.pdf")
    rects = re.findall(
        r"([0-9.]+)\s+([0-9.]+)\s+m\n([0-9.]+)\s+([0-9.]+)\s+l\n([0-9.]+)\s+([0-9.]+)\s+l\n([0-9.]+)\s+([0-9.]+)\s+l\nh",
        dec_bars,
    )
    vlines = [
        (float(x), float(y1), float(y2))
        for x, y1, y2 in re.findall(r"([0-9.]+)\s+([0-9.]+)\s+m\n\1\s+([0-9.]+)\s+l", dec_bars)
    ]

    n_m, n_mi = int(np.sum(success_mask)), int(np.sum(~success_mask))
    phase_summary = {}
    for i, band in enumerate(BANDS):
        bs = s2_stats["band_stats"][band]
        r_made = [rects[2 + i * 7 + j] for j in range(3)]
        r_miss = [rects[5 + i * 7 + j] for j in range(3)]
        h_made = [abs(float(r[5]) - float(r[1])) for r in r_made]
        h_miss = [abs(float(r[5]) - float(r[1])) for r in r_miss]
        x_made = [(float(r[0]) + float(r[2])) / 2.0 for r in r_made]
        x_miss = [(float(r[0]) + float(r[2])) / 2.0 for r in r_miss]

        e_made = [next(abs(y2 - y1) / 2.0 for x, y1, y2 in vlines if abs(x - xm) < 0.05) for xm in x_made]
        e_miss = [next(abs(y2 - y1) / 2.0 for x, y1, y2 in vlines if abs(x - xm) < 0.05) for xm in x_miss]

        scale = bs["made_exec_mean"] / h_made[1]
        # In analyze_session.py line 331, sem = np.std(vals, ddof=0) / sqrt(n)
        # So sample SD (ddof=1) = sem_pdf * scale * n / sqrt(n - 1)
        sd_m = [e * scale * n_m / math.sqrt(n_m - 1) for e in e_made]
        sd_mi = [e * scale * n_mi / math.sqrt(n_mi - 1) for e in e_miss]
        mean_m = [h * scale for h in h_made]
        mean_mi = [h * scale for h in h_miss]

        phase_summary[band] = {
            "preShot": {"made_mean": mean_m[0], "made_sd": sd_m[0], "missed_mean": mean_mi[0], "missed_sd": sd_mi[0]},
            "recording": {"made_mean": mean_m[1], "made_sd": sd_m[1], "missed_mean": mean_mi[1], "missed_sd": sd_mi[1]},
            "postShot": {"made_mean": mean_m[2], "made_sd": sd_m[2], "missed_mean": mean_mi[2], "missed_sd": sd_mi[2]},
        }

    # 4. Extract 80-point shot-locked curves from fig_success_vs_failure.pdf & fig_shot_locked_average.pdf
    def _extract_shot_locked_pdf(pdf_file, is_split=True):
        dec = _extract_pdf_stream0(pdf_file)
        # Find y-ticks with labels
        tick_matches = re.findall(
            r"62\.475\s+([0-9.]+)\s+m\s*\n58\.975\s+\1\s+l\s*\n\s*\nB\s*\n1 w\s*\nq\s*\n1 0 -0 1 [0-9.]+\s+[0-9.]+\s+cm\s*\nBT\s*\n/F1 8 Tf\s*\n0 0 Td\s*\n\[\s*\(([0-9]+)\)\s*\]\s*TJ\s*\nET",
            dec,
        )
        # Group ticks by subplot (5 subplots from top y~650..790 down to y~35..175)
        subplot_bounds = [(640, 800), (490, 640), (335, 490), (180, 335), (25, 180)]
        calibrations = []
        for y_low, y_high in subplot_bounds:
            sub_ticks = [(float(y), float(val)) for y, val in tick_matches if y_low <= float(y) <= y_high]
            y0, v0 = sub_ticks[0]
            y1, v1 = sub_ticks[-1]
            slope = (v1 - v0) / (y1 - y0)
            calibrations.append((y0, v0, slope))

        paths = _extract_polylines(dec)
        paths_80 = [p for p in paths if len(p) == 80]
        paths_162 = [p for p in paths if len(p) == 162]

        common_t = np.arange(-12.0, 8.0, 0.25).tolist()
        out = {"timestamps": common_t, "bands": {}}
        for idx, band in enumerate(BANDS):
            y0, v0, slope = calibrations[idx]
            if is_split:
                p_m = paths_80[2 * idx]
                p_mi = paths_80[2 * idx + 1]
                poly_m = paths_162[2 * idx]
                poly_mi = paths_162[2 * idx + 1]
                mean_m = [v0 + (pt[1] - y0) * slope for pt in p_m]
                mean_mi = [v0 + (pt[1] - y0) * slope for pt in p_mi]
                # Polygon has 162 points: pt 0 is start, 1..80 is lower/upper, 81..160 is reverse
                sem_m = [abs((poly_m[k + 1][1] - p_m[k][1]) * slope) for k in range(80)]
                sem_mi = [abs((poly_mi[k + 1][1] - p_mi[k][1]) * slope) for k in range(80)]
                out["bands"][band] = {
                    "made_mean": mean_m,
                    "made_sem": sem_m,
                    "missed_mean": mean_mi,
                    "missed_sem": sem_mi,
                }
            else:
                p_all = paths_80[idx]
                poly_all = paths_162[idx]
                mean_all = [v0 + (pt[1] - y0) * slope for pt in p_all]
                sem_all = [abs((poly_all[k + 1][1] - p_all[k][1]) * slope) for k in range(80)]
                out["bands"][band] = {"all_mean": mean_all, "all_sem": sem_all}
        return out

    shot_locked_split = _extract_shot_locked_pdf(FIG_PDF_DIR / "fig_success_vs_failure.pdf", is_split=True)
    shot_locked_all = _extract_shot_locked_pdf(FIG_PDF_DIR / "fig_shot_locked_average.pdf", is_split=False)

    return {
        "shots_meta": shots_meta,
        "success_mask": success_mask,
        "preshot_78": preshot_78,
        "phase_summary": phase_summary,
        "shot_locked_split": shot_locked_split,
        "shot_locked_all": shot_locked_all,
    }


# =============================================================================
# 5. Two-Group Parametric, Non-Parametric, Permutation & Bayesian Comparison
# =============================================================================
def compare_two_groups_complete(made_vals, missed_vals, n_perm=10000, seed=42):
    """
    Compute complete frequentist (Welch t, Student t, Cohen d, Hedges g, 95% CI),
    non-parametric (Median, IQR, Mann-Whitney U, rank-biserial r_rb), exact permutation
    p-value, log-transformed comparison, and Rouder JZS Bayes Factors (BF01, BF10).
    """
    m = np.asarray(made_vals, dtype=float)
    mi = np.asarray(missed_vals, dtype=float)
    m = m[~np.isnan(m)]
    mi = mi[~np.isnan(mi)]
    n1, n2 = len(m), len(mi)
    if n1 < 2 or n2 < 2:
        return {}

    m_mean, m_sd = float(np.mean(m)), float(np.std(m, ddof=1))
    mi_mean, mi_sd = float(np.mean(mi)), float(np.std(mi, ddof=1))
    m_sem, mi_sem = m_sd / math.sqrt(n1), mi_sd / math.sqrt(n2)

    # Welch's t-test and Student's t-test
    t_welch, p_welch = stats.ttest_ind(m, mi, equal_var=False)
    t_student, p_student = stats.ttest_ind(m, mi, equal_var=True)

    # Welch-Satterthwaite df
    v1, v2 = (m_sd ** 2) / n1, (mi_sd ** 2) / n2
    df_welch = ((v1 + v2) ** 2) / ((v1 ** 2) / (n1 - 1) + (v2 ** 2) / (n2 - 1)) if (v1 + v2) > 0 else n1 + n2 - 2

    pooled_sd = math.sqrt(((n1 - 1) * (m_sd ** 2) + (n2 - 1) * (mi_sd ** 2)) / (n1 + n2 - 2))
    cohens_d = (m_mean - mi_mean) / pooled_sd if pooled_sd > 0 else 0.0
    # Hedges' g correction factor
    j_corr = 1.0 - 3.0 / (4.0 * (n1 + n2 - 2) - 1.0)
    hedges_g = cohens_d * j_corr
    se_d = math.sqrt((n1 + n2) / (n1 * n2) + (cohens_d ** 2) / (2.0 * (n1 + n2)))
    d_ci_low, d_ci_high = cohens_d - 1.96 * se_d, cohens_d + 1.96 * se_d

    # Non-parametric stats
    m_med, m_q25, m_q75 = float(np.median(m)), float(np.percentile(m, 25)), float(np.percentile(m, 75))
    mi_med, mi_q25, mi_q75 = float(np.median(mi)), float(np.percentile(mi, 25)), float(np.percentile(mi, 75))
    u_stat, u_p = stats.mannwhitneyu(m, mi, alternative="two-sided")
    # Rank-biserial correlation: r_rb = 2*U/(n1*n2) - 1
    r_rb = (2.0 * float(u_stat)) / (n1 * n2) - 1.0

    # Permutation test on mean difference
    rng = np.random.default_rng(seed)
    combined = np.concatenate([m, mi])
    obs_diff = abs(m_mean - mi_mean)
    count_extreme = 0
    for _ in range(n_perm):
        perm = rng.permutation(combined)
        if abs(np.mean(perm[:n1]) - np.mean(perm[n1:])) >= obs_diff - 1e-12:
            count_extreme += 1
    perm_p = float((count_extreme + 1) / (n_perm + 1))

    # JZS Bayes Factor (using Student t and Welch t)
    bf_welch = jzs_bayes_factor_ind(t_welch, n1, n2)
    bf_student = jzs_bayes_factor_ind(t_student, n1, n2)

    # Log-transformed comparison (10 * log10) for strictly positive data
    log_stats = {}
    if np.all(m > 0) and np.all(mi > 0):
        lm = 10.0 * np.log10(m)
        lmi = 10.0 * np.log10(mi)
        lt_w, lp_w = stats.ttest_ind(lm, lmi, equal_var=False)
        l_pool = math.sqrt(((n1 - 1) * np.var(lm, ddof=1) + (n2 - 1) * np.var(lmi, ddof=1)) / (n1 + n2 - 2))
        ld = float((np.mean(lm) - np.mean(lmi)) / l_pool) if l_pool > 0 else 0.0
        lbf = jzs_bayes_factor_ind(lt_w, n1, n2)
        log_stats = {
            "made_db_mean": float(np.mean(lm)),
            "made_db_sd": float(np.std(lm, ddof=1)),
            "missed_db_mean": float(np.mean(lmi)),
            "missed_db_sd": float(np.std(lmi, ddof=1)),
            "t_welch": float(lt_w),
            "p_welch": float(lp_w),
            "cohens_d": ld,
            "BF01": lbf["BF01"],
            "BF10": lbf["BF10"],
        }

    # Variance comparison (Levene's test & F-ratio)
    lev_stat, lev_p = stats.levene(m, mi, center="median")
    f_ratio_miss_over_made = (mi_sd ** 2) / (m_sd ** 2) if m_sd > 0 else np.nan
    sd_ratio_miss_over_made = mi_sd / m_sd if m_sd > 0 else np.nan

    return {
        "n_made": int(n1),
        "n_missed": int(n2),
        "made_mean": m_mean,
        "made_sd": m_sd,
        "made_sem": m_sem,
        "made_median": m_med,
        "made_iqr": float(m_q75 - m_q25),
        "made_q25": m_q25,
        "made_q75": m_q75,
        "made_cv_pct": float(m_sd / abs(m_mean) * 100.0) if m_mean != 0 else np.nan,
        "missed_mean": mi_mean,
        "missed_sd": mi_sd,
        "missed_sem": mi_sem,
        "missed_median": mi_med,
        "missed_iqr": float(mi_q75 - mi_q25),
        "missed_q25": mi_q25,
        "missed_q75": mi_q75,
        "missed_cv_pct": float(mi_sd / abs(mi_mean) * 100.0) if mi_mean != 0 else np.nan,
        "pct_diff_made_vs_missed": float((m_mean - mi_mean) / abs(mi_mean) * 100.0) if mi_mean != 0 else np.nan,
        "t_welch": float(t_welch),
        "df_welch": float(df_welch),
        "p_welch": float(p_welch),
        "t_student": float(t_student),
        "p_student": float(p_student),
        "cohens_d": float(cohens_d),
        "hedges_g": float(hedges_g),
        "cohens_d_95ci": [float(d_ci_low), float(d_ci_high)],
        "u_stat": float(u_stat),
        "u_p": float(u_p),
        "rank_biserial_r": float(r_rb),
        "perm_p": perm_p,
        "BF01_welch": bf_welch["BF01"],
        "BF10_welch": bf_welch["BF10"],
        "BF01_student": bf_student["BF01"],
        "BF10_student": bf_student["BF10"],
        "levene_stat": float(lev_stat),
        "levene_p": float(lev_p),
        "sd_ratio_miss_over_made": float(sd_ratio_miss_over_made),
        "var_f_ratio_miss_over_made": float(f_ratio_miss_over_made),
        "log10_db_comparison": log_stats,
    }


def compare_from_summary_stats(m_mean, m_sd, n1, mi_mean, mi_sd, n2):
    """Compute Welch t, Cohen d, and JZS Bayes Factor from summary statistics (for Execution & Post-Shot)."""
    v1, v2 = (m_sd ** 2) / n1, (mi_sd ** 2) / n2
    se_diff = math.sqrt(v1 + v2)
    t_welch = (m_mean - mi_mean) / se_diff if se_diff > 0 else 0.0
    df_welch = ((v1 + v2) ** 2) / ((v1 ** 2) / (n1 - 1) + (v2 ** 2) / (n2 - 1))
    p_welch = float(2.0 * (1.0 - stats.t.cdf(abs(t_welch), df_welch)))
    pooled_sd = math.sqrt(((n1 - 1) * (m_sd ** 2) + (n2 - 1) * (mi_sd ** 2)) / (n1 + n2 - 2))
    cohens_d = (m_mean - mi_mean) / pooled_sd if pooled_sd > 0 else 0.0
    bf = jzs_bayes_factor_ind(t_welch, n1, n2)
    return {
        "made_mean": float(m_mean),
        "made_sd": float(m_sd),
        "missed_mean": float(mi_mean),
        "missed_sd": float(mi_sd),
        "t_welch": float(t_welch),
        "df_welch": float(df_welch),
        "p_welch": float(p_welch),
        "cohens_d": float(cohens_d),
        "BF01": bf["BF01"],
        "BF10": bf["BF10"],
    }


# =============================================================================
# 6. Artifact-to-Baseline Ratio (ABR) Computation
# =============================================================================
def compute_abr_analysis_s2(phase_summary, n_made=34, n_missed=44):
    """
    Compute Artifact-to-Baseline Ratio (ABR = P_exec / P_pre), percentage surge,
    decibel surge 10*log10(ABR), and statistical significance for Made, Missed, and Combined.
    """
    n_total = n_made + n_missed
    abr_results = {}
    for band in BANDS:
        pre = phase_summary[band]["preShot"]
        exe = phase_summary[band]["recording"]
        post = phase_summary[band]["postShot"]

        # Combined mean and pooled variance across Made (34) and Missed (44)
        def _combine(m_mean, m_sd, mi_mean, mi_sd):
            c_mean = (n_made * m_mean + n_missed * mi_mean) / n_total
            ss_within = (n_made - 1) * (m_sd ** 2) + (n_missed - 1) * (mi_sd ** 2)
            ss_between = n_made * ((m_mean - c_mean) ** 2) + n_missed * ((mi_mean - c_mean) ** 2)
            c_sd = math.sqrt((ss_within + ss_between) / (n_total - 1))
            return c_mean, c_sd

        pre_all_mean, pre_all_sd = _combine(pre["made_mean"], pre["made_sd"], pre["missed_mean"], pre["missed_sd"])
        exe_all_mean, exe_all_sd = _combine(exe["made_mean"], exe["made_sd"], exe["missed_mean"], exe["missed_sd"])
        post_all_mean, post_all_sd = _combine(post["made_mean"], post["made_sd"], post["missed_mean"], post["missed_sd"])

        # Unpaired conservative Welch t-test between Execution and Pre-Shot (since r_pre_exec >= 0, paired t is even larger)
        def _surge_stats(p_mean, p_sd, e_mean, e_sd, n):
            abr = e_mean / p_mean
            pct_surge = (abr - 1.0) * 100.0
            db_surge = 10.0 * math.log10(abr)
            se = math.sqrt((p_sd ** 2) / n + (e_sd ** 2) / n)
            t_val = (e_mean - p_mean) / se
            v1, v2 = (p_sd ** 2) / n, (e_sd ** 2) / n
            df = ((v1 + v2) ** 2) / ((v1 ** 2) / (n - 1) + (v2 ** 2) / (n - 1))
            p_val = float(2.0 * stats.t.sf(abs(t_val), df))
            pooled = math.sqrt(0.5 * (p_sd ** 2 + e_sd ** 2))
            d_val = (e_mean - p_mean) / pooled
            bf = jzs_bayes_factor_one_sample(t_val, n)
            return {
                "pre_mean": float(p_mean),
                "pre_sd": float(p_sd),
                "exec_mean": float(e_mean),
                "exec_sd": float(e_sd),
                "abr_ratio": float(abr),
                "surge_pct": float(pct_surge),
                "surge_db": float(db_surge),
                "t_stat": float(t_val),
                "df": float(df),
                "p_val": p_val,
                "cohens_d": float(d_val),
                "BF10": bf["BF10"],
            }

        abr_results[band] = {
            "made": _surge_stats(pre["made_mean"], pre["made_sd"], exe["made_mean"], exe["made_sd"], n_made),
            "missed": _surge_stats(pre["missed_mean"], pre["missed_sd"], exe["missed_mean"], exe["missed_sd"], n_missed),
            "combined": _surge_stats(pre_all_mean, pre_all_sd, exe_all_mean, exe_all_sd, n_total),
            "post_shot_combined": {
                "post_mean": float(post_all_mean),
                "post_sd": float(post_all_sd),
                "post_over_pre_ratio": float(post_all_mean / pre_all_mean),
                "post_over_pre_pct": float((post_all_mean / pre_all_mean - 1.0) * 100.0),
            },
            "exec_made_vs_missed": compare_from_summary_stats(
                exe["made_mean"], exe["made_sd"], n_made, exe["missed_mean"], exe["missed_sd"], n_missed
            ),
            "post_made_vs_missed": compare_from_summary_stats(
                post["made_mean"], post["made_sd"], n_made, post["missed_mean"], post["missed_sd"], n_missed
            ),
        }
    return abr_results


# =============================================================================
# 7. Pilot Session 1 Complete Analysis (n=20 All Shots & n=15 Post-Warmup)
# =============================================================================
def analyze_session1():
    with open(S1_DATA_PATH) as f:
        s1 = json.load(f)

    shots = s1["shots"]
    t0 = s1["session_start_time"]
    timestamps = [sh["timestamp"] - t0 for sh in shots]
    outcomes = [bool(sh["success"]) for sh in shots]
    shot_ids = [int(sh["shot_id"]) for sh in shots]

    behav_all20 = analyze_behavioral_sequence(outcomes, timestamps, shot_ids)
    behav_postwarmup15 = analyze_behavioral_sequence(outcomes[5:], timestamps[5:], shot_ids[5:])

    def _analyze_s1_subset(shot_subset):
        succ = np.array([bool(sh["success"]) for sh in shot_subset], dtype=bool)
        s_nums = np.arange(1, len(shot_subset) + 1)
        out_bands = {}
        phase_arrays = {ph: {} for ph in ["pre_shot", "during_shot", "post_shot"]}

        for band in BANDS:
            for ph in ["pre_shot", "during_shot", "post_shot"]:
                phase_arrays[ph][band] = np.array([np.mean(sh["eeg_data"][ph][band]) for sh in shot_subset], dtype=float)

            pre_arr = phase_arrays["pre_shot"][band]
            dur_arr = phase_arrays["during_shot"][band]
            post_arr = phase_arrays["post_shot"][band]

            # Paired execution vs pre-shot test
            t_paired, p_paired = stats.ttest_rel(dur_arr, pre_arr)
            w_stat, w_p = stats.wilcoxon(dur_arr, pre_arr)
            diff_arr = dur_arr - pre_arr
            dz = float(np.mean(diff_arr) / np.std(diff_arr, ddof=1))
            abr_all = float(np.mean(dur_arr) / np.mean(pre_arr))
            abr_made = float(np.mean(dur_arr[succ]) / np.mean(pre_arr[succ]))
            abr_miss = float(np.mean(dur_arr[~succ]) / np.mean(pre_arr[~succ]))

            # Drift across shots
            r_drift, p_drift = stats.pearsonr(s_nums, pre_arr)
            rho_drift, sp_p_drift = stats.spearmanr(s_nums, pre_arr)

            out_bands[band] = {
                "pre_shot": compare_two_groups_complete(pre_arr[succ], pre_arr[~succ]),
                "during_shot": compare_two_groups_complete(dur_arr[succ], dur_arr[~succ]),
                "post_shot": compare_two_groups_complete(post_arr[succ], post_arr[~succ]),
                "abr_execution_vs_preshot": {
                    "all_pre_mean": float(np.mean(pre_arr)),
                    "all_pre_sd": float(np.std(pre_arr, ddof=1)),
                    "all_during_mean": float(np.mean(dur_arr)),
                    "all_during_sd": float(np.std(dur_arr, ddof=1)),
                    "all_post_mean": float(np.mean(post_arr)),
                    "all_post_sd": float(np.std(post_arr, ddof=1)),
                    "abr_ratio_all": abr_all,
                    "surge_pct_all": float((abr_all - 1.0) * 100.0),
                    "surge_db_all": float(10.0 * math.log10(abr_all)),
                    "abr_ratio_made": abr_made,
                    "surge_pct_made": float((abr_made - 1.0) * 100.0),
                    "abr_ratio_missed": abr_miss,
                    "surge_pct_missed": float((abr_miss - 1.0) * 100.0),
                    "t_paired": float(t_paired),
                    "p_paired": float(p_paired),
                    "wilcoxon_w": float(w_stat),
                    "wilcoxon_p": float(w_p),
                    "cohens_dz": dz,
                    "BF10_paired": jzs_bayes_factor_one_sample(t_paired, len(pre_arr))["BF10"],
                },
                "longitudinal_drift": {
                    "pearson_r": float(r_drift),
                    "pearson_p": float(p_drift),
                    "spearman_rho": float(rho_drift),
                    "spearman_p": float(sp_p_drift),
                },
                "shot_values_pre": pre_arr.tolist(),
                "shot_values_during": dur_arr.tolist(),
                "shot_values_post": post_arr.tolist(),
            }

        # Theta / Alpha ratio in Session 1
        ta_pre = phase_arrays["pre_shot"]["theta"] / phase_arrays["pre_shot"]["alpha"]
        ta_dur = phase_arrays["during_shot"]["theta"] / phase_arrays["during_shot"]["alpha"]
        ta_post = phase_arrays["post_shot"]["theta"] / phase_arrays["post_shot"]["alpha"]
        r_ta, p_ta = stats.pearsonr(s_nums, ta_pre)
        rho_ta, sp_ta = stats.spearmanr(s_nums, ta_pre)
        out_bands["theta_alpha"] = {
            "pre_shot": compare_two_groups_complete(ta_pre[succ], ta_pre[~succ]),
            "during_shot": compare_two_groups_complete(ta_dur[succ], ta_dur[~succ]),
            "post_shot": compare_two_groups_complete(ta_post[succ], ta_post[~succ]),
            "longitudinal_drift": {
                "pearson_r": float(r_ta),
                "pearson_p": float(p_ta),
                "spearman_rho": float(rho_ta),
                "spearman_p": float(sp_ta),
            },
            "shot_values_pre": ta_pre.tolist(),
            "shot_values_during": ta_dur.tolist(),
            "shot_values_post": ta_post.tolist(),
        }
        return out_bands

    return {
        "session_metadata": {
            "player_id": s1["player_id"],
            "date": "2025-04-02",
            "architecture": "Gen 1 Desktop Python + BrainFlow + PyQt5 + OpenCV",
            "power_metric_note": "Mean absolute bandpass-filtered amplitude (uV) via BrainFlow 4th-order Butterworth filter",
            "n_attempted": 20,
            "n_valid": 20,
            "yield_pct": 100.0,
            "active_span_sec": float(timestamps[-1] - timestamps[0]),
            "total_elapsed_sec": float(timestamps[-1]),
        },
        "behavioral_all20": behav_all20,
        "behavioral_postwarmup15": behav_postwarmup15,
        "spectral_all20": _analyze_s1_subset(shots),
        "spectral_postwarmup15": _analyze_s1_subset(shots[5:]),
        "timestamps_rel_sec": timestamps,
        "outcomes": outcomes,
    }


# =============================================================================
# 8. Block 3 Biomechanical Pose Re-Analysis (Raw, Despiked, and Canonical)
# =============================================================================
def analyze_pose_kinematics(s2_preshot_78):
    with open(VIDEO_RESULTS_PATH) as f:
        va = json.load(f)

    shot_times_map = {str(s["shot_number"]): s for s in va["shot_times"]}
    fps_data = va["features_per_shot"]
    all_shot_keys = sorted(fps_data.keys(), key=int)

    # Identify canonical 121-frame free-throw shots vs post-shot rebound walk-off shots
    canonical_keys = []
    rebound_corrupted_keys = []
    diagnostic_per_shot = []

    for sn in all_shot_keys:
        d = fps_data[sn]
        st = shot_times_map[sn]
        ts = np.asarray(d["timestamps"], dtype=float)
        bl = np.asarray(d["body_lean_angle"], dtype=float)
        wh = np.asarray(d["wrist_height"], dtype=float)
        ka = np.asarray(d["knee_angle"], dtype=float)
        rel_idx = int(d["release_idx_in_epoch"])
        t_rel_video = float(d["release_frame"] / 30.0)
        rec_start = float(st["recording_start"])
        rec_end = float(st["recording_end"])

        is_canonical = (
            len(ts) == 121
            and abs(ts[0] - (-2.0)) < 0.05
            and abs(ts[-1] - 2.0) < 0.05
            and wh[rel_idx] < 0.62
            and bl[rel_idx] < 15.0
        )
        if is_canonical:
            canonical_keys.append(sn)
        else:
            rebound_corrupted_keys.append(sn)

        diagnostic_per_shot.append({
            "shot_number": int(sn),
            "success": bool(st["success"]),
            "n_frames": int(len(ts)),
            "t_min": float(ts[0]),
            "t_max": float(ts[-1]),
            "release_frame": int(d["release_frame"]),
            "release_time_video_sec": t_rel_video,
            "recording_start_sec": rec_start,
            "recording_end_sec": rec_end,
            "offset_from_rec_start_sec": float(t_rel_video - rec_start),
            "release_wrist_height": float(wh[rel_idx]),
            "release_body_lean_deg": float(bl[rel_idx]),
            "min_knee_angle_deg": float(np.min(ka)),
            "max_body_lean_deg": float(np.max(bl)),
            "is_canonical_release_locked": bool(is_canonical),
        })

    # Fisher's exact test on tracking corruption vs shot outcome (Made vs Missed)
    c_made = sum(1 for sn in canonical_keys if shot_times_map[sn]["success"])
    c_miss = sum(1 for sn in canonical_keys if not shot_times_map[sn]["success"])
    bad_made = sum(1 for sn in rebound_corrupted_keys if shot_times_map[sn]["success"])
    bad_miss = sum(1 for sn in rebound_corrupted_keys if not shot_times_map[sn]["success"])
    corrupt_or, corrupt_fisher_p = stats.fisher_exact([[c_made, bad_made], [c_miss, bad_miss]])

    def _clean_series(arr, lo, hi):
        a = np.asarray(arr, dtype=float).copy()
        bad = (a < lo) | (a > hi) | np.isnan(a)
        if np.any(bad) and not np.all(bad):
            a[bad] = np.interp(np.flatnonzero(bad), np.flatnonzero(~bad), a[~bad])
        elif np.all(bad):
            a[:] = np.nan
        return a

    def _compute_dataset_metrics(shot_list, despike=True):
        made_list = [sn for sn in shot_list if shot_times_map[sn]["success"]]
        miss_list = [sn for sn in shot_list if not shot_times_map[sn]["success"]]

        feature_names = [
            "dip_min_knee_deg",
            "dip_min_elbow_deg",
            "dip_min_shoulder_deg",
            "dip_min_com_y",
            "dip_min_wrist_h",
            "t_motion_start_sec",
            "rel_elbow_deg",
            "rel_shoulder_deg",
            "rel_knee_deg",
            "rel_wrist_h",
            "rel_com_y",
            "rel_body_lean_deg",
            "knee_dip_to_rel_excursion_deg",
            "knee_dip_to_ft_excursion_deg",
            "elbow_dip_to_rel_excursion_deg",
            "peak_vel_elbow_deg_s",
            "peak_vel_shoulder_deg_s",
            "peak_vel_knee_deg_s",
            "peak_vel_wrist_norm_s",
            "ft_peak_elbow_deg",
            "ft_peak_shoulder_deg",
            "ft_peak_knee_deg",
            "ft_peak_wrist_h",
            "whole_epoch_peak_body_lean_deg",
            "whole_epoch_peak_elbow_deg",
            "whole_epoch_peak_knee_deg",
            "whole_epoch_peak_wrist_h",
        ]
        vals_by_outcome = {k: {"made": [], "missed": [], "by_shot": {}} for k in feature_names}

        # Also accumulate time-aligned 121-frame trajectories on common_t = linspace(-2, 2, 121)
        common_t = np.linspace(-2.0, 2.0, 121)
        traj_keys = ["elbow_angle", "shoulder_angle", "knee_angle", "wrist_height", "center_of_mass_y", "body_lean_angle"]
        trajectories = {k: {"made": [], "missed": []} for k in traj_keys}

        for sn in shot_list:
            d = fps_data[sn]
            grp = "made" if shot_times_map[sn]["success"] else "missed"
            ts = np.asarray(d["timestamps"], dtype=float)
            ea = np.asarray(d["elbow_angle"], dtype=float)
            sa = np.asarray(d["shoulder_angle"], dtype=float)
            ka = np.asarray(d["knee_angle"], dtype=float)
            wh = np.asarray(d["wrist_height"], dtype=float)
            cm = np.asarray(d["center_of_mass_y"], dtype=float)
            bl = np.asarray(d["body_lean_angle"], dtype=float)

            if despike:
                bl = _clean_series(bl, 0.0, 20.0)
                ka = _clean_series(ka, 135.0, 179.5)
                ea = _clean_series(ea, 30.0, 178.0)
                sa = _clean_series(sa, 0.0, 155.0)
                wh = _clean_series(wh, 0.15, 0.72)
                cm = _clean_series(cm, 0.15, 0.40)

            for tk, arr in zip(traj_keys, [ea, sa, ka, wh, cm, bl]):
                interp_v = np.interp(common_t, ts, arr, left=np.nan, right=np.nan)
                trajectories[tk][grp].append(interp_v)

            dip_mask = (ts >= -0.60) & (ts <= -0.15)
            drv_mask = (ts >= -0.27) & (ts <= 0.05)
            ft_mask = (ts >= 0.0) & (ts <= 0.40)
            rel_idx = int(d["release_idx_in_epoch"])
            mot_idx = int(d["motion_start_idx"])

            dip_k = float(np.nanmin(ka[dip_mask])) if np.any(dip_mask) else np.nan
            dip_e = float(np.nanmin(ea[dip_mask])) if np.any(dip_mask) else np.nan
            dip_s = float(np.nanmin(sa[dip_mask])) if np.any(dip_mask) else np.nan
            dip_c = float(np.nanmin(cm[dip_mask])) if np.any(dip_mask) else np.nan
            dip_w = float(np.nanmin(wh[dip_mask])) if np.any(dip_mask) else np.nan

            t_mot = float(ts[mot_idx]) if mot_idx < len(ts) else np.nan
            if despike and not (-1.5 <= t_mot <= -0.05):
                t_mot = np.nan

            rel_e = float(ea[rel_idx])
            rel_s = float(sa[rel_idx])
            rel_k = float(ka[rel_idx])
            rel_w = float(wh[rel_idx])
            rel_c = float(cm[rel_idx])
            rel_b = float(bl[rel_idx])

            ft_e = float(np.nanmax(ea[ft_mask])) if np.any(ft_mask) else np.nan
            ft_s = float(np.nanmax(sa[ft_mask])) if np.any(ft_mask) else np.nan
            ft_k = float(np.nanmax(ka[ft_mask])) if np.any(ft_mask) else np.nan
            ft_w = float(np.nanmax(wh[ft_mask])) if np.any(ft_mask) else np.nan

            dt = 1.0 / 30.0
            vel_e = float(np.nanmax(np.gradient(ea[drv_mask], dt))) if np.sum(drv_mask) >= 3 else np.nan
            vel_s = float(np.nanmax(np.gradient(sa[drv_mask], dt))) if np.sum(drv_mask) >= 3 else np.nan
            vel_k = float(np.nanmax(np.gradient(ka[drv_mask], dt))) if np.sum(drv_mask) >= 3 else np.nan
            vel_w = float(np.nanmax(np.gradient(wh[drv_mask], dt))) if np.sum(drv_mask) >= 3 else np.nan

            shot_feats = {
                "dip_min_knee_deg": dip_k,
                "dip_min_elbow_deg": dip_e,
                "dip_min_shoulder_deg": dip_s,
                "dip_min_com_y": dip_c,
                "dip_min_wrist_h": dip_w,
                "t_motion_start_sec": t_mot,
                "rel_elbow_deg": rel_e,
                "rel_shoulder_deg": rel_s,
                "rel_knee_deg": rel_k,
                "rel_wrist_h": rel_w,
                "rel_com_y": rel_c,
                "rel_body_lean_deg": rel_b,
                "knee_dip_to_rel_excursion_deg": rel_k - dip_k if not (np.isnan(rel_k) or np.isnan(dip_k)) else np.nan,
                "knee_dip_to_ft_excursion_deg": ft_k - dip_k if not (np.isnan(ft_k) or np.isnan(dip_k)) else np.nan,
                "elbow_dip_to_rel_excursion_deg": rel_e - dip_e if not (np.isnan(rel_e) or np.isnan(dip_e)) else np.nan,
                "peak_vel_elbow_deg_s": vel_e,
                "peak_vel_shoulder_deg_s": vel_s,
                "peak_vel_knee_deg_s": vel_k,
                "peak_vel_wrist_norm_s": vel_w,
                "ft_peak_elbow_deg": ft_e,
                "ft_peak_shoulder_deg": ft_s,
                "ft_peak_knee_deg": ft_k,
                "ft_peak_wrist_h": ft_w,
                "whole_epoch_peak_body_lean_deg": float(np.nanmax(bl)),
                "whole_epoch_peak_elbow_deg": float(np.nanmax(ea)),
                "whole_epoch_peak_knee_deg": float(np.nanmax(ka)),
                "whole_epoch_peak_wrist_h": float(np.nanmax(wh)),
            }

            for fk, fv in shot_feats.items():
                vals_by_outcome[fk][grp].append(fv)
                vals_by_outcome[fk]["by_shot"][sn] = fv

        stats_summary = {}
        for fk in feature_names:
            stats_summary[fk] = compare_two_groups_complete(
                vals_by_outcome[fk]["made"], vals_by_outcome[fk]["missed"]
            )

        # Compute ensemble trajectory statistics (Mean, SD, SEM across time)
        traj_summary = {"timestamps": common_t.tolist(), "features": {}}
        for tk in traj_keys:
            m_mat = np.asarray(trajectories[tk]["made"], dtype=float)
            mi_mat = np.asarray(trajectories[tk]["missed"], dtype=float)
            m_mean = np.nanmean(m_mat, axis=0)
            m_sd = np.nanstd(m_mat, ddof=1, axis=0)
            m_n = np.sum(~np.isnan(m_mat), axis=0).clip(min=1)
            m_sem = m_sd / np.sqrt(m_n)

            mi_mean = np.nanmean(mi_mat, axis=0)
            mi_sd = np.nanstd(mi_mat, ddof=1, axis=0)
            mi_n = np.sum(~np.isnan(mi_mat), axis=0).clip(min=1)
            mi_sem = mi_sd / np.sqrt(mi_n)

            traj_summary["features"][tk] = {
                "made_mean": m_mean.tolist(),
                "made_sd": m_sd.tolist(),
                "made_sem": m_sem.tolist(),
                "missed_mean": mi_mean.tolist(),
                "missed_sd": mi_sd.tolist(),
                "missed_sem": mi_sem.tolist(),
                "mean_temporal_sd_made": float(np.nanmean(m_sd)),
                "mean_temporal_sd_missed": float(np.nanmean(mi_sd)),
                "release_window_sd_made": float(np.nanmean(m_sd[(common_t >= -0.5) & (common_t <= 0.5)])),
                "release_window_sd_missed": float(np.nanmean(mi_sd[(common_t >= -0.5) & (common_t <= 0.5)])),
            }

        return {
            "n_shots": len(shot_list),
            "n_made": len(made_list),
            "n_missed": len(miss_list),
            "feature_comparisons": stats_summary,
            "raw_feature_values": vals_by_outcome,
            "trajectories": traj_summary,
        }

    raw_36 = _compute_dataset_metrics(all_shot_keys, despike=False)
    despiked_36 = _compute_dataset_metrics(all_shot_keys, despike=True)
    canonical_25 = _compute_dataset_metrics(canonical_keys, despike=True)

    # Multivariate logistic regression / ROC AUC analysis on Canonical 25 & Despiked 36
    def _compute_roc_auc(y_true, y_score):
        y_true = np.asarray(y_true, dtype=bool)
        y_score = np.asarray(y_score, dtype=float)
        pos = y_score[y_true]
        neg = y_score[~y_true]
        if len(pos) == 0 or len(neg) == 0:
            return 0.5
        u, _ = stats.mannwhitneyu(pos, neg, alternative="two-sided")
        auc = float(u / (len(pos) * len(neg)))
        return max(auc, 1.0 - auc)

    def _fit_logistic_loocv(X, y):
        """Standardized L2-regularized logistic regression with Leave-One-Out CV ROC AUC."""
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        n, p = X.shape

        def _fit_weights(X_tr, y_tr, lam=1.0):
            mu = np.mean(X_tr, axis=0)
            sd = np.std(X_tr, axis=0).clip(min=1e-8)
            Xs = np.column_stack([np.ones(len(X_tr)), (X_tr - mu) / sd])

            def loss(w):
                z = np.clip(Xs @ w, -30.0, 30.0)
                pr = 1.0 / (1.0 + np.exp(-z))
                nll = -np.sum(y_tr * np.log(pr + 1e-12) + (1.0 - y_tr) * np.log(1.0 - pr + 1e-12))
                return nll + 0.5 * lam * np.sum(w[1:] ** 2)

            res = optimize.minimize(loss, np.zeros(p + 1), method="BFGS")
            return res.x, mu, sd

        # In-sample fit
        w_full, mu_f, sd_f = _fit_weights(X, y)
        Xs_full = np.column_stack([np.ones(n), (X - mu_f) / sd_f])
        probs_in = 1.0 / (1.0 + np.exp(-np.clip(Xs_full @ w_full, -30.0, 30.0)))
        u_in, _ = stats.mannwhitneyu(probs_in[y == 1], probs_in[y == 0])
        auc_in = float(u_in / (np.sum(y == 1) * np.sum(y == 0)))

        # LOOCV
        probs_loo = np.zeros(n)
        for i in range(n):
            mask = np.ones(n, dtype=bool)
            mask[i] = False
            w_i, mu_i, sd_i = _fit_weights(X[mask], y[mask])
            x_te = np.concatenate([[1.0], (X[i] - mu_i) / sd_i])
            probs_loo[i] = 1.0 / (1.0 + math.exp(-float(np.clip(x_te @ w_i, -30.0, 30.0))))
        u_loo, _ = stats.mannwhitneyu(probs_loo[y == 1], probs_loo[y == 0])
        auc_loo = float(u_loo / (np.sum(y == 1) * np.sum(y == 0)))
        acc_loo = float(np.mean((probs_loo >= 0.5) == (y == 1)) * 100.0)
        return {
            "in_sample_roc_auc": auc_in,
            "loocv_roc_auc": auc_loo,
            "loocv_accuracy_pct": acc_loo,
            "standardized_weights": w_full[1:].tolist(),
            "intercept": float(w_full[0]),
        }

    # Build feature matrices for Canonical 25
    y_can = np.array([1.0 if shot_times_map[sn]["success"] else 0.0 for sn in canonical_keys])
    X_kin_can = np.column_stack([
        [canonical_25["raw_feature_values"]["knee_dip_to_rel_excursion_deg"]["by_shot"][sn] for sn in canonical_keys],
        [canonical_25["raw_feature_values"]["peak_vel_knee_deg_s"]["by_shot"][sn] for sn in canonical_keys],
        [canonical_25["raw_feature_values"]["rel_knee_deg"]["by_shot"][sn] for sn in canonical_keys],
        [canonical_25["raw_feature_values"]["rel_elbow_deg"]["by_shot"][sn] for sn in canonical_keys],
    ])
    X_eeg_can = np.column_stack([
        [s2_preshot_78["theta"][int(sn) - 1] for sn in canonical_keys],
        [s2_preshot_78["alpha"][int(sn) - 1] for sn in canonical_keys],
        [s2_preshot_78["theta_alpha"][int(sn) - 1] for sn in canonical_keys],
    ])
    X_joint_can = np.column_stack([X_kin_can, X_eeg_can])

    # Cross-modal Brain-Body correlations in Block 3 (Canonical n=25 and All n=36)
    cross_modal_correlations = []
    for eeg_name in ["delta", "theta", "alpha", "beta", "gamma", "theta_alpha"]:
        eeg_vec_can = np.array([s2_preshot_78[eeg_name][int(sn) - 1] for sn in canonical_keys])
        for kin_name in [
            "rel_wrist_h",
            "t_motion_start_sec",
            "rel_elbow_deg",
            "rel_shoulder_deg",
            "rel_knee_deg",
            "knee_dip_to_rel_excursion_deg",
            "peak_vel_knee_deg_s",
            "dip_min_elbow_deg",
        ]:
            kin_vec_can = np.array([canonical_25["raw_feature_values"][kin_name]["by_shot"][sn] for sn in canonical_keys])
            r_val, p_val = stats.pearsonr(eeg_vec_can, kin_vec_can)
            rho_val, sp_p = stats.spearmanr(eeg_vec_can, kin_vec_can)
            cross_modal_correlations.append({
                "eeg_band": eeg_name,
                "kinematic_feature": kin_name,
                "n": len(canonical_keys),
                "pearson_r": float(r_val),
                "pearson_p": float(p_val),
                "spearman_rho": float(rho_val),
                "spearman_p": float(sp_p),
            })

    return {
        "outlier_diagnosis": {
            "total_block3_shots": 36,
            "canonical_release_locked_shots": len(canonical_keys),
            "canonical_made": c_made,
            "canonical_missed": c_miss,
            "rebound_walkoff_corrupted_shots": len(rebound_corrupted_keys),
            "corrupted_made": bad_made,
            "corrupted_missed": bad_miss,
            "corrupted_shot_numbers": [int(s) for s in rebound_corrupted_keys],
            "canonical_shot_numbers": [int(s) for s in canonical_keys],
            "fisher_odds_ratio_missed_vs_made_corruption": float(corrupt_or),
            "fisher_p_missed_vs_made_corruption": float(corrupt_fisher_p),
            "root_cause_explanation": (
                "In pose_analysis.py (line 328), detect_release_from_full_window() searched the entire "
                "27-second trial window (prep_start to shot_end) for the global maximum of smoothed 2D wrist height "
                "np.argmax(wrist_smooth). On 9 of 20 missed shots (45.0%) vs 2 of 16 made shots (12.5%, Fisher's exact p = 0.0488), "
                "long rebounds forced the shooter to walk toward the camera during the post-shot/review window (+5.6s to +30.5s after "
                "recording_start). Perspective foreshortening elevated apparent 2D wrist height above the free-throw release height, "
                "and stepping across the lower/lateral camera border caused MediaPipe to invert the hip-shoulder vector and wrap "
                "body_lean_angle toward 180 deg (producing the naive report.tex SD of 42-44 deg at release and 41-52 deg at peak)."
            ),
            "per_shot_diagnostics": diagnostic_per_shot,
        },
        "raw_all36": raw_36,
        "despiked_all36": despiked_36,
        "canonical_25": canonical_25,
        "predictive_modeling_canonical25": {
            "kinematics_only": _fit_logistic_loocv(X_kin_can, y_can),
            "eeg_only": _fit_logistic_loocv(X_eeg_can, y_can),
            "combined_brain_body": _fit_logistic_loocv(X_joint_can, y_can),
            "univariate_roc_auc": {
                "knee_dip_to_rel_excursion_deg": _compute_roc_auc(y_can, X_kin_can[:, 0]),
                "peak_vel_knee_deg_s": _compute_roc_auc(y_can, X_kin_can[:, 1]),
                "rel_knee_deg": _compute_roc_auc(y_can, X_kin_can[:, 2]),
                "preshot_theta": _compute_roc_auc(y_can, X_eeg_can[:, 0]),
                "preshot_theta_alpha": _compute_roc_auc(y_can, X_eeg_can[:, 2]),
            },
        },
        "cross_modal_correlations_canonical25": cross_modal_correlations,
    }


# =============================================================================
# 9. Main Orchestrator
# =============================================================================
def main():
    print("Running comprehensive reanalysis...")
    with open(S2_STATS_PATH) as f:
        s2_stats = json.load(f)

    # 1. Recover Session 2 vector data
    s2_vec = recover_session2_vector_data(s2_stats)
    shots_meta = s2_vec["shots_meta"]
    success_mask = s2_vec["success_mask"]
    preshot_78 = s2_vec["preshot_78"]
    phase_summary = s2_vec["phase_summary"]

    # 2. Session 1 analysis
    s1_res = analyze_session1()

    # 3. System Telemetry & Yield Breakdown
    b1_info = s2_stats["block_info"]["1"]
    b2_info = s2_stats["block_info"]["2"]
    b3_info = s2_stats["block_info"]["3"]

    b1_shots = b1_info["shots"]
    b2_shots = b2_info["shots"]
    b3_shots = b3_info["shots"]

    behav_b1 = analyze_behavioral_sequence(
        [s["success"] for s in b1_shots],
        [s["recording_start_local"] for s in b1_shots],
        [s["block_shot_number"] for s in b1_shots],
    )
    behav_b2 = analyze_behavioral_sequence(
        [s["success"] for s in b2_shots],
        [s["recording_start_local"] for s in b2_shots],
        [s["block_shot_number"] for s in b2_shots],
    )
    behav_b3 = analyze_behavioral_sequence(
        [s["success"] for s in b3_shots],
        [s["recording_start_local"] for s in b3_shots],
        [s["block_shot_number"] for s in b3_shots],
    )
    behav_s2_all = analyze_behavioral_sequence(
        [s["success"] for s in shots_meta],
        [s["global_time_sec"] for s in shots_meta],
        None,
    )
    # Pool all within-block consecutive ISIs across Session 2
    s2_all_within_block_isis = []
    s2_consec_isis = []
    for b_shots in [b1_shots, b2_shots, b3_shots]:
        ts_b = np.array([s["recording_start_local"] for s in b_shots], dtype=float)
        bsn_b = np.array([s["block_shot_number"] for s in b_shots], dtype=int)
        if len(ts_b) > 1:
            diffs = np.diff(ts_b)
            s2_all_within_block_isis.extend(diffs.tolist())
            s2_consec_isis.extend(diffs[np.diff(bsn_b) == 1].tolist())
    s2_all_within_block_isis = np.array(s2_all_within_block_isis)
    s2_consec_isis = np.array(s2_consec_isis)

    behav_s2_all["isi_stats"]["within_block_all"] = {
        "n_intervals": int(len(s2_all_within_block_isis)),
        "mean_sec": float(np.mean(s2_all_within_block_isis)),
        "sd_sec": float(np.std(s2_all_within_block_isis, ddof=1)),
        "median_sec": float(np.median(s2_all_within_block_isis)),
        "iqr_sec": float(np.percentile(s2_all_within_block_isis, 75) - np.percentile(s2_all_within_block_isis, 25)),
        "min_sec": float(np.min(s2_all_within_block_isis)),
        "max_sec": float(np.max(s2_all_within_block_isis)),
    }
    behav_s2_all["isi_stats"]["within_block_strictly_consecutive"] = {
        "n_intervals": int(len(s2_consec_isis)),
        "mean_sec": float(np.mean(s2_consec_isis)),
        "sd_sec": float(np.std(s2_consec_isis, ddof=1)),
        "median_sec": float(np.median(s2_consec_isis)),
        "iqr_sec": float(np.percentile(s2_consec_isis, 75) - np.percentile(s2_consec_isis, 25)),
        "min_sec": float(np.min(s2_consec_isis)),
        "max_sec": float(np.max(s2_consec_isis)),
    }

    combined_outcomes_98 = s1_res["outcomes"] + [bool(s["success"]) for s in shots_meta]
    behav_combined_98 = analyze_behavioral_sequence(combined_outcomes_98)

    telemetry = {
        "session1_pilot": s1_res["session_metadata"],
        "session2_blocks": {
            "block1": {
                "attempted": 40,
                "valid_eeg": b1_info["valid_shots"],
                "excluded_missed_cue": b1_info["excluded_shots"],
                "invalid_buffer_freeze": b1_info["invalid_shots"],
                "note_flagged_cues_in_invalid": [18, 35],
                "yield_pct": float(b1_info["valid_shots"] / 40.0 * 100.0),
                "made": int(behav_b1["n_made"]),
                "missed": int(behav_b1["n_missed"]),
                "accuracy_pct": behav_b1["accuracy_pct"],
                "sample_duration_sec": b1_info["sample_duration_sec"],
                "wall_clock_duration_sec": b1_info["wall_clock_duration_sec"],
                "has_video": True,
            },
            "block2": {
                "attempted": 40,
                "valid_eeg": b2_info["valid_shots"],
                "excluded_missed_cue": b2_info["excluded_shots"],
                "excluded_shot_numbers": [34],
                "invalid_buffer_freeze": b2_info["invalid_shots"],
                "yield_pct": float(b2_info["valid_shots"] / 40.0 * 100.0),
                "made": int(behav_b2["n_made"]),
                "missed": int(behav_b2["n_missed"]),
                "accuracy_pct": behav_b2["accuracy_pct"],
                "sample_duration_sec": b2_info["sample_duration_sec"],
                "wall_clock_duration_sec": b2_info["wall_clock_duration_sec"],
                "has_video": False,
            },
            "block3": {
                "attempted": 40,
                "valid_eeg": b3_info["valid_shots"],
                "excluded_missed_cue": b3_info["excluded_shots"],
                "excluded_shot_numbers": [8, 21, 22, 25],
                "invalid_buffer_freeze": b3_info["invalid_shots"],
                "yield_pct": float(b3_info["valid_shots"] / 40.0 * 100.0),
                "made": int(behav_b3["n_made"]),
                "missed": int(behav_b3["n_missed"]),
                "accuracy_pct": behav_b3["accuracy_pct"],
                "sample_duration_sec": b3_info["sample_duration_sec"],
                "wall_clock_duration_sec": b3_info["wall_clock_duration_sec"],
                "has_video": True,
            },
            "session2_total": {
                "attempted": 120,
                "valid_eeg": 78,
                "excluded_missed_cue": 5,
                "invalid_buffer_freeze": 37,
                "yield_pct": 65.0,
                "post_buffer_fix_blocks2_3_valid": 75,
                "post_buffer_fix_blocks2_3_attempted": 80,
                "post_buffer_fix_yield_pct": 93.75,
                "made": 34,
                "missed": 44,
                "accuracy_pct": float(34.0 / 78.0 * 100.0),
                "active_eeg_duration_sec": float(
                    b1_info["sample_duration_sec"] + b2_info["sample_duration_sec"] + b3_info["sample_duration_sec"]
                ),
                "active_eeg_duration_min": float(s2_stats["session_duration_min"]),
                "total_wall_clock_sec": float(
                    b1_info["wall_clock_duration_sec"] + b2_info["wall_clock_duration_sec"] + b3_info["wall_clock_duration_sec"]
                ),
                "total_wall_clock_min": float(
                    (b1_info["wall_clock_duration_sec"] + b2_info["wall_clock_duration_sec"] + b3_info["wall_clock_duration_sec"]) / 60.0
                ),
            },
            "combined_all_sessions": {
                "attempted": 140,
                "valid_eeg": 98,
                "yield_pct": 70.0,
                "made_all20_s1": 43,
                "missed_all20_s1": 55,
                "accuracy_all20_s1_pct": float(43.0 / 98.0 * 100.0),
            },
        },
    }

    # 4. Session 2 Pre-Shot Spectral & Longitudinal Analysis (All 78 Shots)
    s2_spectral = {}
    shot_nums_78 = np.arange(1, 79, dtype=float)
    shot_times_78 = np.array([s["global_time_sec"] for s in shots_meta], dtype=float)
    block_ids_78 = np.array([s["block"] for s in shots_meta], dtype=int)

    for band in BANDS + ["theta_alpha"]:
        vals = preshot_78[band]
        comp = compare_two_groups_complete(vals[success_mask], vals[~success_mask])

        # Longitudinal correlations with shot number (1..78) and elapsed time (sec)
        r_num, p_num = stats.pearsonr(shot_nums_78, vals)
        rho_num, sp_num = stats.spearmanr(shot_nums_78, vals)
        r_time, p_time = stats.pearsonr(shot_times_78, vals)
        rho_time, sp_time = stats.spearmanr(shot_times_78, vals)
        slope_shot, intercept_shot = np.polyfit(shot_nums_78, vals, 1)
        slope_min, intercept_min = np.polyfit(shot_times_78 / 60.0, vals, 1)

        # Block-wise breakdown (Block 1 n=3, Block 2 n=39, Block 3 n=36)
        b1_v, b2_v, b3_v = vals[block_ids_78 == 1], vals[block_ids_78 == 2], vals[block_ids_78 == 3]
        f_blk, p_blk = stats.f_oneway(b1_v, b2_v, b3_v)
        kw_blk, kw_p_blk = stats.kruskal(b1_v, b2_v, b3_v)
        b3_vs_b2 = compare_two_groups_complete(b3_v, b2_v)

        s2_spectral[band] = {
            "preshot_made_vs_missed": comp,
            "longitudinal_drift": {
                "r_shot_num": float(r_num),
                "p_shot_num": float(p_num),
                "spearman_rho_shot_num": float(rho_num),
                "spearman_p_shot_num": float(sp_num),
                "r_elapsed_time": float(r_time),
                "p_elapsed_time": float(p_time),
                "spearman_rho_elapsed_time": float(rho_time),
                "spearman_p_elapsed_time": float(sp_time),
                "linear_slope_per_shot": float(slope_shot),
                "linear_intercept_shot": float(intercept_shot),
                "linear_slope_per_min": float(slope_min),
                "block1_mean": float(np.mean(b1_v)),
                "block1_sd": float(np.std(b1_v, ddof=1)),
                "block2_mean": float(np.mean(b2_v)),
                "block2_sd": float(np.std(b2_v, ddof=1)),
                "block2_median": float(np.median(b2_v)),
                "block2_iqr": float(np.percentile(b2_v, 75) - np.percentile(b2_v, 25)),
                "block3_mean": float(np.mean(b3_v)),
                "block3_sd": float(np.std(b3_v, ddof=1)),
                "block3_median": float(np.median(b3_v)),
                "block3_iqr": float(np.percentile(b3_v, 75) - np.percentile(b3_v, 25)),
                "anova_f_blocks": float(f_blk),
                "anova_p_blocks": float(p_blk),
                "kruskal_h_blocks": float(kw_blk),
                "kruskal_p_blocks": float(kw_p_blk),
                "block3_vs_block2_t": b3_vs_b2["t_welch"],
                "block3_vs_block2_p": b3_vs_b2["p_welch"],
                "block3_vs_block2_d": b3_vs_b2["cohens_d"],
            },
            "shot_values_78": vals.tolist(),
        }

    # 5. Session 2 ABR Analysis
    s2_abr = compute_abr_analysis_s2(phase_summary, n_made=34, n_missed=44)

    # 6. Statistical Power & Sample Size Calibration Curves
    target_ds = [0.0794, 0.1115, 0.15, 0.1929, 0.1970, 0.20, 0.25, 0.265, 0.2781, 0.30, 0.3307, 0.333, 0.40, 0.50, 0.80]
    power_calibration = {"effect_size_benchmarks": {}, "power_curves_two_sample": {}}
    n_grid = [10, 15, 20, 25, 30, 34, 39, 44, 50, 60, 75, 100, 125, 150, 175, 200, 250, 300, 350, 400, 500, 600, 750, 1000]

    for d_val in target_ds:
        key = f"d_{d_val:.4f}"
        power_calibration["effect_size_benchmarks"][key] = {
            "d": d_val,
            "power_at_s2_n34_vs_44": power_two_sample_t(d_val, 38.35897, alpha=0.05),  # harmonic mean n = 2*34*44/78 = 38.36
            "power_at_s1_n9_vs_11": power_two_sample_t(d_val, 9.9, alpha=0.05),
            "two_sample_80pct": required_n_per_group(d_val, 0.80, 0.05),
            "two_sample_90pct": required_n_per_group(d_val, 0.90, 0.05),
            "paired_80pct": required_n_paired(d_val, 0.80, 0.05),
            "paired_90pct": required_n_paired(d_val, 0.90, 0.05),
        }
        power_calibration["power_curves_two_sample"][key] = {
            "n_per_condition": n_grid,
            "power": [power_two_sample_t(d_val, n, 0.05) for n in n_grid],
        }

    # 7. Pose Kinematics Re-Analysis
    pose_res = analyze_pose_kinematics(preshot_78)

    # Assemble complete JSON output
    complete_results = {
        "manuscript_title": (
            "Toward Ecological Validity in Sport Neuroscience: Calibration of an Open-Source "
            "Portable EEG and Markerless Pose Estimation System During Basketball Free-Throw Shooting"
        ),
        "authors": ["Lukas Laskowski", "Kyle E. Mathewson"],
        "telemetry_and_yield": telemetry,
        "behavioral_psychophysics": {
            "session1_all20": s1_res["behavioral_all20"],
            "session1_postwarmup15": s1_res["behavioral_postwarmup15"],
            "session2_block1": behav_b1,
            "session2_block2": behav_b2,
            "session2_block3": behav_b3,
            "session2_all78": behav_s2_all,
            "combined_all98": behav_combined_98,
        },
        "session2_spectral_and_bayesian": s2_spectral,
        "session2_execution_abr": s2_abr,
        "session2_phase_summary": phase_summary,
        "session2_shot_locked_curves": {
            "split_made_missed": s2_vec["shot_locked_split"],
            "all_shots": s2_vec["shot_locked_all"],
        },
        "session2_shots_metadata": shots_meta,
        "session1_complete": s1_res,
        "power_and_sample_size_calibration": power_calibration,
        "block3_pose_kinematics": pose_res,
    }

    MANUSCRIPT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON_PATH, "w") as f:
        json.dump(complete_results, f, indent=2)
    print(f"Saved complete JSON results to {OUT_JSON_PATH}")

    # Generate Markdown Statistical Summary Report
    generate_markdown_report(complete_results)
    print(f"Saved Markdown statistical summary report to {OUT_MD_PATH}")


def generate_markdown_report(res):
    tel = res["telemetry_and_yield"]
    beh = res["behavioral_psychophysics"]
    s2_spec = res["session2_spectral_and_bayesian"]
    s2_abr = res["session2_execution_abr"]
    s1 = res["session1_complete"]
    pwr = res["power_and_sample_size_calibration"]["effect_size_benchmarks"]
    pose = res["block3_pose_kinematics"]

    lines = [
        "# Comprehensive Biostatistical, Spectral, Bayesian, and Biomechanical Calibration Report",
        "",
        "**Manuscript:** *Toward Ecological Validity in Sport Neuroscience: Calibration of an Open-Source Portable EEG and Markerless Pose Estimation System During Basketball Free-Throw Shooting*  ",
        "**Authors:** Lukas Laskowski & Kyle E. Mathewson (University of Alberta)  ",
        "",
        "---",
        "",
        "## 1. System Telemetry, Data Yield, and Inter-Shot Timing ($N = 140$ Attempted Free Throws)",
        "",
        "| Session / Block | Platform Architecture | Attempted | Valid EEG | Excluded (Missed Cue) | Invalid (Buffer Freeze) | Capture Yield | Made / Valid (Accuracy %) | Active EEG Duration | Wall-Clock Duration | Consecutive ISI Mean ± SD (Median, IQR) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    s1_isi = beh["session1_all20"]["isi_stats"]["consecutive_trials_only"]
    lines.append(
        f"| **Session 1 (Pilot, 2025-04-02)** | Gen 1 Python / BrainFlow | 20 | 20 | 0 | 0 | **100.0%** | 9 / 20 (45.0%) *(Shots 6–20: 9/15 = 60.0%)* | {tel['session1_pilot']['active_span_sec']:.1f} s ({tel['session1_pilot']['active_span_sec']/60:.2f} min) | {tel['session1_pilot']['total_elapsed_sec']:.1f} s ({tel['session1_pilot']['total_elapsed_sec']/60:.2f} min) | {s1_isi['mean_sec']:.2f} ± {s1_isi['sd_sec']:.2f} s ({s1_isi['median_sec']:.2f}, {s1_isi['iqr_sec']:.2f} s) |"
    )

    for b_key, b_label in [("block1", "Session 2 — Block 1"), ("block2", "Session 2 — Block 2"), ("block3", "Session 2 — Block 3")]:
        bi = tel["session2_blocks"][b_key]
        b_beh = beh[f"session2_{b_key}"]
        c_isi = b_beh["isi_stats"]["consecutive_trials_only"]
        lines.append(
            f"| **{b_label}** | Gen 2 Web BLE / WebRTC | {bi['attempted']} | {bi['valid_eeg']} | {bi['excluded_missed_cue']} | {bi['invalid_buffer_freeze']} | **{bi['yield_pct']:.1f}%** | {bi['made']} / {bi['valid_eeg']} ({bi['accuracy_pct']:.1f}%) | {bi['sample_duration_sec']:.1f} s ({bi['sample_duration_sec']/60:.2f} min) | {bi['wall_clock_duration_sec']:.1f} s ({bi['wall_clock_duration_sec']/60:.2f} min) | {c_isi['mean_sec']:.2f} ± {c_isi['sd_sec']:.2f} s ({c_isi['median_sec']:.2f}, {c_isi['iqr_sec']:.2f} s) |"
        )

    s2_tot = tel["session2_blocks"]["session2_total"]
    s2_c_isi = beh["session2_all78"]["isi_stats"]["within_block_strictly_consecutive"]
    lines.append(
        f"| **Session 2 Total** | Gen 2 Web BLE / WebRTC | 120 | 78 | 5 | 37 | **65.0%** *(Blocks 2–3: 75/80 = 93.8%)* | 34 / 78 (43.6%) | {s2_tot['active_eeg_duration_sec']:.1f} s ({s2_tot['active_eeg_duration_min']:.2f} min) | {s2_tot['total_wall_clock_sec']:.1f} s ({s2_tot['total_wall_clock_min']:.2f} min) | {s2_c_isi['mean_sec']:.2f} ± {s2_c_isi['sd_sec']:.2f} s ({s2_c_isi['median_sec']:.2f}, {s2_c_isi['iqr_sec']:.2f} s) |"
    )
    lines.append(
        f"| **Combined Total** | Gen 1 + Gen 2 | **140** | **98** | **5** | **37** | **70.0%** | **43 / 98 (43.9%)** | **3521.3 s (58.69 min)** | **4901.5 s (81.69 min)** | — |"
    )

    lines.extend([
        "",
        "### Engineering Telemetry Note on Trial Attrition",
        "- **Block 1 Buffer Saturation:** In Session 2 Block 1, the EEG recording sample counter stopped advancing after `sample_duration_sec = 191.44 s` (3.19 min, $49,008$ samples at 256 Hz) of a `1501.21 s` (25.02 min) wall-clock block, causing shots 4–40 ($37$ shots, two of which—shots 18 and 35—also had experimenter-noted missed cues) to have degenerate sample indices locked at the buffer ceiling.",
        "- **Blocks 2 & 3 Operational Stability:** Once the browser buffer lifecycle was reset between blocks, EEG capture efficiency rose to **39/40 (97.5%)** in Block 2 (only Shot 34 excluded for a missed audio cue; `1419.52 s` EEG vs `1420.75 s` wall clock) and **36/40 (90.0%)** in Block 3 (Shots 8, 21, 22, 25 excluded for missed audio cues; `1496.53 s` EEG vs `1497.84 s` wall clock), achieving **75/80 (93.75%)** valid EEG capture across Blocks 2 and 3.",
        "",
        "---",
        "",
        "## 2. Behavioral Psychophysics (Streaks, Runs Test, Autocorrelation, & Hot-Hand Test)",
        "",
        "| Dataset | $n$ | Made / Missed | Accuracy (95% Wilson CI) | Max Make / Miss Streak | Runs $R$ ($E[R]$, $Z$, $p$) | Lag-1 $r_1$ ($p$) | $P(\\text{Make}_t \\mid \\text{Make}_{t-1})$ | $P(\\text{Make}_t \\mid \\text{Miss}_{t-1})$ | Hot-Hand Fisher OR ($p$) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])

    for k, label in [
        ("session1_all20", "Session 1 (All $n=20$)"),
        ("session1_postwarmup15", "Session 1 (Post-Warmup $n=15$)"),
        ("session2_block2", "Session 2 — Block 2 ($n=39$)"),
        ("session2_block3", "Session 2 — Block 3 ($n=36$)"),
        ("session2_all78", "Session 2 — All ($n=78$)"),
        ("combined_all98", "Combined All Trials ($N=98$)"),
    ]:
        b = beh[k]
        ci = b["accuracy_wilson_95ci"]
        lines.append(
            f"| **{label}** | {b['n_trials']} | {b['n_made']} / {b['n_missed']} | {b['accuracy_pct']:.1f}% ([{ci[0]:.1f}%, {ci[1]:.1f}%]) | {b['max_make_streak']} / {b['max_miss_streak']} | {b['observed_runs']} ({b['expected_runs']:.1f}, $Z={b['runs_z']:+.2f}, p={b['runs_p']:.3f}$) | {b['lag1_autocorr_r']:+.3f} ({b['lag1_autocorr_p']:.3f}) | {b['p_make_given_prev_make']*100:.1f}% | {b['p_make_given_prev_miss']*100:.1f}% | {b['hot_hand_fisher_or']:.2f} ({b['hot_hand_fisher_p']:.3f}) |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 3. Session 2 Pre-Shot Spectral Power & Bayesian Analysis ($n = 78$: 34 Made vs. 44 Missed)",
        "",
        "| Band / Index | Made Mean ± SD ($\\mu\\text{V}^2$) | Missed Mean ± SD ($\\mu\\text{V}^2$) | Made Med (IQR) | Missed Med (IQR) | Welch $t$ ($df$, $p$) | Mann–Whitney $U$ ($p$, $r_{rb}$) | Perm $p$ | Cohen's $d$ [95% CI] | JZS Bayes Factor $BF_{01}$ ($BF_{10}$) | Log-Power (dB) $t$ ($p$, $BF_{01}$) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])

    for band in BANDS + ["theta_alpha"]:
        c = s2_spec[band]["preshot_made_vs_missed"]
        lg = c["log10_db_comparison"]
        b_label = "$\\theta/\\alpha$ Ratio" if band == "theta_alpha" else band.capitalize()
        ci = c["cohens_d_95ci"]
        lines.append(
            f"| **{b_label}** | {c['made_mean']:.2f} ± {c['made_sd']:.2f} | {c['missed_mean']:.2f} ± {c['missed_sd']:.2f} | {c['made_median']:.2f} ({c['made_iqr']:.2f}) | {c['missed_median']:.2f} ({c['missed_iqr']:.2f}) | {c['t_welch']:+.3f} ({c['df_welch']:.1f}, {c['p_welch']:.3f}) | {c['u_stat']:.0f} ({c['u_p']:.3f}, {c['rank_biserial_r']:+.3f}) | {c['perm_p']:.3f} | {c['cohens_d']:+.3f} [{ci[0]:+.2f}, {ci[1]:+.2f}] | **{c['BF01_welch']:.2f}** ({c['BF10_welch']:.3f}) | {lg['t_welch']:+.3f} ({lg['p_welch']:.3f}, {lg['BF01']:.2f}) |"
        )

    lines.extend([
        "",
        "### Longitudinal Time-on-Task Spectral Drift Across Session 2 ($n = 78$, 51.8 min)",
        "",
        "| Band / Index | Pearson $r$ vs Shot # ($p$) | Spearman $\\rho$ vs Shot # ($p$) | Pearson $r$ vs Time ($p$) | Slope per Shot | Block 1 Mean ± SD ($n=3$) | Block 2 Mean ± SD ($n=39$) | Block 3 Mean ± SD ($n=36$) | Block 3 vs Block 2 Welch $t$ ($p$, $d$) | Kruskal–Wallis $H$ ($p$) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])

    for band in BANDS + ["theta_alpha"]:
        ld = s2_spec[band]["longitudinal_drift"]
        b_label = "$\\theta/\\alpha$ Ratio" if band == "theta_alpha" else band.capitalize()
        lines.append(
            f"| **{b_label}** | **{ld['r_shot_num']:+.3f}** ({ld['p_shot_num']:.4f}) | **{ld['spearman_rho_shot_num']:+.3f}** ({ld['spearman_p_shot_num']:.4f}) | {ld['r_elapsed_time']:+.3f} ({ld['p_elapsed_time']:.4f}) | {ld['linear_slope_per_shot']:+.3f} | {ld['block1_mean']:.2f} ± {ld['block1_sd']:.2f} | {ld['block2_mean']:.2f} ± {ld['block2_sd']:.2f} | {ld['block3_mean']:.2f} ± {ld['block3_sd']:.2f} | {ld['block3_vs_block2_t']:+.2f} ({ld['block3_vs_block2_p']:.4f}, {ld['block3_vs_block2_d']:+.2f}) | {ld['kruskal_h_blocks']:.2f} ({ld['kruskal_p_blocks']:.4f}) |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 4. Execution-Phase Artifact Surge (Artifact-to-Baseline Ratio, ABR) in Session 2 ($n = 78$)",
        "",
        "| Band | Made Pre-Shot ($\\mu\\text{V}^2$) | Made Execution ($\\mu\\text{V}^2$) | Made ABR (% Surge, dB) | Missed Pre-Shot ($\\mu\\text{V}^2$) | Missed Execution ($\\mu\\text{V}^2$) | Missed ABR (% Surge, dB) | Combined ABR (% Surge, dB) | Execution vs Pre-Shot $t$ ($p$, $d$) | Exec Made vs Missed $t$ ($p$, $BF_{01}$) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])

    for band in BANDS:
        ab = s2_abr[band]
        m = ab["made"]
        mi = ab["missed"]
        cb = ab["combined"]
        emm = ab["exec_made_vs_missed"]
        lines.append(
            f"| **{band.capitalize()}** | {m['pre_mean']:.1f} ± {m['pre_sd']:.1f} | {m['exec_mean']:.1f} ± {m['exec_sd']:.1f} | **{m['abr_ratio']:.2f}x** (+{m['surge_pct']:.1f}%, +{m['surge_db']:.2f} dB) | {mi['pre_mean']:.1f} ± {mi['pre_sd']:.1f} | {mi['exec_mean']:.1f} ± {mi['exec_sd']:.1f} | **{mi['abr_ratio']:.2f}x** (+{mi['surge_pct']:.1f}%, +{mi['surge_db']:.2f} dB) | **{cb['abr_ratio']:.2f}x** (+{cb['surge_pct']:.1f}%, +{cb['surge_db']:.2f} dB) | {cb['t_stat']:+.2f} ($p={cb['p_val']:.2e}$, $d={cb['cohens_d']:+.2f}$) | {emm['t_welch']:+.2f} ({emm['p_welch']:.3f}, {emm['BF01']:.2f}) |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 5. Pilot Session 1 Spectral & ABR Summary ($n = 20$: 9 Made, 11 Missed; Post-Warmup Shots 6–20: 9 Made, 6 Missed)",
        "",
        "| Band / Index | All 20 Made Mean ± SD | All 20 Missed Mean ± SD | All 20 Pre-Shot Welch $t$ ($p$, $d$, $BF_{01}$) | Shots 6–20 Pre-Shot Welch $t$ ($p$, $d$, $BF_{01}$) | All 20 During-Shot Mean ± SD | All 20 ABR Ratio (% Change, Paired $t$, $p$) | Longitudinal Drift $r$ ($p$) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])

    for band in BANDS + ["theta_alpha"]:
        b20 = s1["spectral_all20"][band]
        b15 = s1["spectral_postwarmup15"][band]
        c20 = b20["pre_shot"]
        c15 = b15["pre_shot"]
        ld20 = b20["longitudinal_drift"]
        b_label = "$\\theta/\\alpha$ Ratio" if band == "theta_alpha" else f"{band.capitalize()} ($\\mu$V)"
        if band != "theta_alpha":
            ab20 = b20["abr_execution_vs_preshot"]
            abr_str = f"{ab20['abr_ratio_all']:.2f}x ({ab20['surge_pct_all']:+.1f}%, $t={ab20['t_paired']:+.2f}, p={ab20['p_paired']:.4f}$)"
            dur_str = f"{ab20['all_during_mean']:.2f} ± {ab20['all_during_sd']:.2f}"
        else:
            abr_str = "—"
            dur_str = f"{b20['during_shot']['made_mean']:.2f} / {b20['during_shot']['missed_mean']:.2f}"
        lines.append(
            f"| **{b_label}** | {c20['made_mean']:.2f} ± {c20['made_sd']:.2f} | {c20['missed_mean']:.2f} ± {c20['missed_sd']:.2f} | {c20['t_welch']:+.2f} ({c20['p_welch']:.3f}, {c20['cohens_d']:+.2f}, {c20['BF01_welch']:.2f}) | {c15['t_welch']:+.2f} ({c15['p_welch']:.3f}, {c15['cohens_d']:+.2f}, {c15['BF01_welch']:.2f}) | {dur_str} | {abr_str} | {ld20['pearson_r']:+.3f} ({ld20['pearson_p']:.4f}) |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 6. Statistical Power & Sample Size Calibration Benchmarks ($\\alpha = 0.05$, Two-Tailed)",
        "",
        "| Effect Size Benchmark | Cohen's $d$ | Power at Session 2 ($n=34$ vs $44$) | Required $N_{\\text{trials}}$ per Condition (80% Power) | Total Clean Trials $2N$ (80% Power) | Required $N_{\\text{trials}}$ per Condition (90% Power) | Total Clean Trials $2N$ (90% Power) | Paired / Within-Subject $N$ (80% / 90% Power) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])

    bench_labels = [
        ("d_0.0794", "Observed S2 Gamma ($d=0.079$)"),
        ("d_0.1115", "Observed S2 Beta ($d=0.112$)"),
        ("d_0.1500", "Small Benchmark ($d=0.150$)"),
        ("d_0.1929", "Observed S2 Alpha ($d=0.193$)"),
        ("d_0.1970", "Observed S2 $\\theta/\\alpha$ ($d=0.197$)"),
        ("d_0.2000", "Small Benchmark ($d=0.200$)"),
        ("d_0.2650", "Target Theta Benchmark ($d=0.265$)"),
        ("d_0.2781", "Observed S2 Delta ($d=0.278$)"),
        ("d_0.3307", "Observed S2 Theta ($d=0.331$)"),
        ("d_0.3330", "Target Gamma/Theta Benchmark ($d=0.333$)"),
        ("d_0.5000", "Medium Benchmark ($d=0.500$)"),
    ]
    for b_key, b_desc in bench_labels:
        b = pwr[b_key]
        lines.append(
            f"| **{b_desc}** | {b['d']:.3f} | {b['power_at_s2_n34_vs_44']*100:.1f}% | **{b['two_sample_80pct']['n_ceil']}** ({b['two_sample_80pct']['n_exact']:.1f}) | **{b['two_sample_80pct']['total_2n']}** | **{b['two_sample_90pct']['n_ceil']}** ({b['two_sample_90pct']['n_exact']:.1f}) | **{b['two_sample_90pct']['total_2n']}** | {b['paired_80pct']['n_ceil']} / {b['paired_90pct']['n_ceil']} |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 7. Block 3 Markerless 3D Pose Kinematics Re-Analysis ($n = 36$ Total vs. $n = 25$ Canonical Release-Locked)",
        "",
        "### Root-Cause Diagnosis of Single-Camera Tracking Outliers",
        f"- **Unconstrained Full-Window Apex Search (`pose_analysis.py` line 328):** `detect_release_from_full_window()` searched the entire 27-second trial window (`prep_start` to `shot_end`) for `np.argmax(wrist_smooth)`. In **25 of 36 shots** (14/16 Made [87.5%] and 11/20 Missed [55.0%]), the detector locked onto the true free-throw release (`len = 121` frames, `t = -2.0s` to `+2.0s`, release wrist height `0.518–0.575`, trunk lean `1.5°–4.6°`).",
        f"- **Post-Shot Rebound Retrieval Asymmetry:** In **11 of 36 shots** (2/16 Made [12.5%: Shots 63, 72] vs. 9/20 Missed [45.0%: Shots 47, 48, 51, 52, 57, 58, 60, 77, 78]; Fisher's exact $\\text{{OR}} = 5.73, p = 0.0488$), chasing a missed rebound toward the camera during the post-shot/review window (+5.6 s to +30.5 s after `recording_start`) caused perspective foreshortening (`wrist_height` up to `1.175`) and frame-edge occlusion where MediaPipe wrapped `body_lean_angle` toward $180^\\circ$ (up to $179.3^\\circ$) and `knee_angle` down to $0.9^\\circ$.",
        "",
        "### Biomechanical Landmark Comparison: Raw ($n=36$), Despiked ($n=36$), and Canonical Release-Locked ($n=25$: 14 Made, 11 Missed)",
        "",
        "| Biomechanical Feature | Raw $n=36$ Made vs Missed ($M \\pm SD$) | Despiked $n=36$ Made vs Missed ($M \\pm SD$) | Despiked $n=36$ SD Ratio Miss/Made (Levene $p$) | Canonical $n=25$ Made ($n=14$) | Canonical $n=25$ Missed ($n=11$) | Canonical Welch $t$ ($p$, Cohen's $d$) | Canonical Mann–Whitney $U$ ($p$) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])

    kin_rows = [
        ("dip_min_knee_deg", "Dip Min Knee Angle (°)"),
        ("dip_min_elbow_deg", "Dip Min Elbow Angle (°)"),
        ("dip_min_wrist_h", "Dip Min Wrist Height (norm)"),
        ("dip_min_com_y", "Dip Min CoM Height (norm)"),
        ("t_motion_start_sec", "Dip Initiation Time $t_{\\text{dip}}$ (s)"),
        ("rel_elbow_deg", "Release Elbow Angle (°)"),
        ("rel_shoulder_deg", "Release Shoulder Angle (°)"),
        ("rel_knee_deg", "Release Knee Angle (°)"),
        ("rel_wrist_h", "Release Wrist Height (norm)"),
        ("rel_body_lean_deg", "Release Trunk Lean (°)"),
        ("knee_dip_to_rel_excursion_deg", "**Dip-to-Release Knee Excursion $\\Delta\\theta_{\\text{knee}}$ (°)**"),
        ("knee_dip_to_ft_excursion_deg", "Dip-to-Follow-Through Knee Excursion (°)"),
        ("peak_vel_elbow_deg_s", "Peak Elbow Angular Velocity (°/s)"),
        ("peak_vel_shoulder_deg_s", "Peak Shoulder Angular Velocity (°/s)"),
        ("peak_vel_knee_deg_s", "**Peak Knee Extension Velocity $\\dot{\\theta}_{\\text{knee}}$ (°/s)**"),
        ("ft_peak_elbow_deg", "Follow-Through Peak Elbow (°)"),
        ("ft_peak_shoulder_deg", "Follow-Through Peak Shoulder (°)"),
        ("ft_peak_knee_deg", "Follow-Through Peak Knee (°)"),
        ("ft_peak_wrist_h", "Follow-Through Peak Wrist Height"),
        ("whole_epoch_peak_body_lean_deg", "Whole-Epoch Peak Trunk Lean (°)"),
    ]

    for fk, flabel in kin_rows:
        r36 = pose["raw_all36"]["feature_comparisons"][fk]
        d36 = pose["despiked_all36"]["feature_comparisons"][fk]
        c25 = pose["canonical_25"]["feature_comparisons"][fk]
        lines.append(
            f"| {flabel} | {r36['made_mean']:.2f}±{r36['made_sd']:.2f} vs {r36['missed_mean']:.2f}±{r36['missed_sd']:.2f} | {d36['made_mean']:.2f}±{d36['made_sd']:.2f} vs {d36['missed_mean']:.2f}±{d36['missed_sd']:.2f} | {d36['sd_ratio_miss_over_made']:.2f}x ({d36['levene_p']:.3f}) | {c25['made_mean']:.2f} ± {c25['made_sd']:.2f} | {c25['missed_mean']:.2f} ± {c25['missed_sd']:.2f} | **{c25['t_welch']:+.2f}** ({c25['p_welch']:.4f}, $d={c25['cohens_d']:+.2f}$) | {c25['u_stat']:.0f} ({c25['u_p']:.4f}) |"
        )

    pm = pose["predictive_modeling_canonical25"]
    lines.extend([
        "",
        "### Multivariate Classification & Cross-Modal Brain–Body Coupling (Canonical $n=25$)",
        f"- **Univariate ROC AUC for Shot Success:** Dip-to-Release Knee Excursion $\\Delta\\theta_{{\\text{{knee}}}}$ $\\text{{AUC}} = {pm['univariate_roc_auc']['knee_dip_to_rel_excursion_deg']:.3f}$; Peak Knee Extension Velocity $\\dot{{\\theta}}_{{\\text{{knee}}}}$ $\\text{{AUC}} = {pm['univariate_roc_auc']['peak_vel_knee_deg_s']:.3f}$; Release Knee Angle $\\text{{AUC}} = {pm['univariate_roc_auc']['rel_knee_deg']:.3f}$; Pre-Shot Theta $\\text{{AUC}} = {pm['univariate_roc_auc']['preshot_theta']:.3f}$.",
        f"- **Multivariate L2-Logistic Regression:** Kinematics-only in-sample $\\text{{AUC}} = {pm['kinematics_only']['in_sample_roc_auc']:.3f}$ (LOOCV $\\text{{AUC}} = {pm['kinematics_only']['loocv_roc_auc']:.3f}$); EEG-only in-sample $\\text{{AUC}} = {pm['eeg_only']['in_sample_roc_auc']:.3f}$; Combined Brain–Body in-sample $\\text{{AUC}} = {pm['combined_brain_body']['in_sample_roc_auc']:.3f}$.",
        "- **Significant Cross-Modal Brain–Body Correlations ($n = 25$):**",
    ])
    for cm_corr in pose["cross_modal_correlations_canonical25"]:
        if cm_corr["pearson_p"] < 0.05 or cm_corr["spearman_p"] < 0.05:
            lines.append(
                f"  - Pre-shot **{cm_corr['eeg_band']}** vs. **{cm_corr['kinematic_feature']}**: Pearson $r = {cm_corr['pearson_r']:+.3f}$ ($p = {cm_corr['pearson_p']:.4f}$), Spearman $\\rho = {cm_corr['spearman_rho']:+.3f}$ ($p = {cm_corr['spearman_p']:.4f}$)."
            )

    with open(OUT_MD_PATH, "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
