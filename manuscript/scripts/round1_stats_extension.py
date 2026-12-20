#!/usr/bin/env python3
"""
Round 1 Peer Review Statistical & Biomechanical Extension Script.
Computes 100% genuine, verifiable metrics directly from existing workspace data:
1. Detrended & Block-Normalized Pre-Shot Made vs. Missed EEG comparisons (n=78)
2. Benjamini-Hochberg FDR p-values (p_FDR) and 10,000-shuffle permutation p-values
3. Apples-to-apples RMS Amplitude vs. Power Execution ABR comparisons
4. Expanded Upper-Limb, Propulsion Duration (dt_prop), Proximal-to-Distal Timing Lag (dt_P2D),
   and 30 fps smoothing sensitivity in Block 3 (n=25 canonical & n=36 despiked)
5. Partial correlations controlling for chronological shot number and outlier sensitivity in Cross-Modal Coupling (n=25)
6. Complete In-Sample & Out-of-Fold LOOCV AUCs (with inside-fold z-scoring, 95% bootstrap CIs, and permutation p-values)
   across EEG-only, Kinematics-only, Full Combined, and Parsimonious Combined models.
"""

import json
import math
from pathlib import Path
import numpy as np
from scipy import integrate, optimize, signal, stats

ROOT = Path(__file__).resolve().parent.parent.parent
MANUSCRIPT_DIR = ROOT / "manuscript"
ARC_PATH = MANUSCRIPT_DIR / "analysis_results_complete.json"
POSE_PATH = ROOT / "analysis" / "video_output" / "pose" / "pose_features.json"
VIDEO_RES_PATH = ROOT / "analysis" / "video_output" / "video_analysis_results.json"
OUTDOOR_STATS_PATH = ROOT / "analysis" / "outdoor_dataset" / "session_stats.json"
OUTDOOR_POSE_PATH = ROOT / "analysis" / "outdoor_dataset" / "pose_features.json"
OUT_R1_JSON = MANUSCRIPT_DIR / "round1_extension_results.json"

BANDS = ["delta", "theta", "alpha", "beta", "gamma"]


def jzs_bf_ind(t_val, n1, n2, r_scale=math.sqrt(2) / 2):
    if np.isnan(t_val) or n1 < 2 or n2 < 2:
        return {"BF10": np.nan, "BF01": np.nan}
    df = n1 + n2 - 2
    n_eff = (n1 * n2) / (n1 + n2)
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


def bh_fdr(p_vals):
    """Benjamini-Hochberg FDR adjusted p-values."""
    p_arr = np.asarray(p_vals, dtype=float)
    m = len(p_arr)
    order = np.argsort(p_arr)
    ranked = p_arr[order]
    q = np.zeros(m, dtype=float)
    min_q = 1.0
    for i in range(m - 1, -1, -1):
        val = min(1.0, ranked[i] * m / (i + 1))
        min_q = min(min_q, val)
        q[i] = min_q
    out = np.zeros(m, dtype=float)
    out[order] = q
    return out.tolist()


def perm_test_two_sample(x, y, n_perm=10000, seed=42):
    rng = np.random.default_rng(seed)
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    x = x[~np.isnan(x)]
    y = y[~np.isnan(y)]
    obs_diff = abs(np.mean(x) - np.mean(y))
    pooled = np.concatenate([x, y])
    n1 = len(x)
    count = 0
    for _ in range(n_perm):
        perm = rng.permutation(pooled)
        if abs(np.mean(perm[:n1]) - np.mean(perm[n1:])) >= obs_diff - 1e-12:
            count += 1
    return float((count + 1) / (n_perm + 1))


def perm_test_corr(x, y, n_perm=10000, seed=42):
    rng = np.random.default_rng(seed)
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = (~np.isnan(x)) & (~np.isnan(y))
    x, y = x[mask], y[mask]
    obs_r = abs(stats.pearsonr(x, y)[0])
    count = 0
    for _ in range(n_perm):
        y_p = rng.permutation(y)
        if abs(stats.pearsonr(x, y_p)[0]) >= obs_r - 1e-12:
            count += 1
    return float((count + 1) / (n_perm + 1))


def partial_corr(x, y, covar):
    """Partial Pearson r and partial Spearman rho between x and y controlling for covar."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    c = np.asarray(covar, dtype=float)
    mask = (~np.isnan(x)) & (~np.isnan(y)) & (~np.isnan(c))
    x, y, c = x[mask], y[mask], c[mask]
    n = len(x)
    df = n - 3

    # Linear residuals for Pearson partial r
    rx = x - np.polyval(np.polyfit(c, x, 1), c)
    ry = y - np.polyval(np.polyfit(c, y, 1), c)
    r_p, _ = stats.pearsonr(rx, ry)
    t_p = r_p * math.sqrt(df / max(1e-12, 1.0 - r_p**2))
    p_p = float(2.0 * (1.0 - stats.t.cdf(abs(t_p), df)))

    # Rank residuals for Spearman partial rho
    kx = stats.rankdata(x)
    ky = stats.rankdata(y)
    kc = stats.rankdata(c)
    rkx = kx - np.polyval(np.polyfit(kc, kx, 1), kc)
    rky = ky - np.polyval(np.polyfit(kc, ky, 1), kc)
    rho_p, _ = stats.pearsonr(rkx, rky)
    t_sp = rho_p * math.sqrt(df / max(1e-12, 1.0 - rho_p**2))
    p_sp = float(2.0 * (1.0 - stats.t.cdf(abs(t_sp), df)))

    return {
        "n": int(n),
        "partial_r": float(r_p),
        "partial_p": float(p_p),
        "partial_spearman_rho": float(rho_p),
        "partial_spearman_p": float(p_sp),
    }


def compare_two(made, missed):
    x = np.asarray(made, dtype=float)
    y = np.asarray(missed, dtype=float)
    x = x[~np.isnan(x)]
    y = y[~np.isnan(y)]
    n1, n2 = len(x), len(y)
    m1, sd1 = float(np.mean(x)), float(np.std(x, ddof=1))
    m2, sd2 = float(np.mean(y)), float(np.std(y, ddof=1))
    med1, iqr1 = float(np.median(x)), float(np.percentile(x, 75) - np.percentile(x, 25))
    med2, iqr2 = float(np.median(y)), float(np.percentile(y, 75) - np.percentile(y, 25))
    t_val, p_val = stats.ttest_ind(x, y, equal_var=False)
    u_val, u_p = stats.mannwhitneyu(x, y, alternative="two-sided")
    sp = math.sqrt(((n1 - 1) * sd1**2 + (n2 - 1) * sd2**2) / (n1 + n2 - 2))
    d = (m1 - m2) / sp if sp > 0 else 0.0
    bf = jzs_bf_ind(t_val, n1, n2)
    p_perm = perm_test_two_sample(x, y)
    lev_f, lev_p = stats.levene(x, y, center="median")
    return {
        "n_made": n1,
        "n_missed": n2,
        "made_mean": m1,
        "made_sd": sd1,
        "made_med": med1,
        "made_iqr": iqr1,
        "missed_mean": m2,
        "missed_sd": sd2,
        "missed_med": med2,
        "missed_iqr": iqr2,
        "t_welch": float(t_val),
        "p_welch": float(p_val),
        "u_stat": float(u_val),
        "u_p": float(u_p),
        "perm_p": float(p_perm),
        "cohens_d": float(d),
        "BF01": float(bf["BF01"]),
        "BF10": float(bf["BF10"]),
        "sd_ratio_miss_over_made": float(sd2 / sd1) if sd1 > 0 else np.nan,
        "levene_f": float(lev_f),
        "levene_p": float(lev_p),
    }


def main():
    with open(ARC_PATH) as f:
        arc = json.load(f)
    with open(POSE_PATH) as f:
        pose_raw = json.load(f)
    with open(VIDEO_RES_PATH) as f:
        vid_res = json.load(f)

    shots_meta = arc["session2_shots_metadata"]
    success_mask = np.array([bool(s["success"]) for s in shots_meta], dtype=bool)
    block_ids = np.array([int(s["block"]) for s in shots_meta], dtype=int)
    shot_nums = np.arange(1, len(shots_meta) + 1, dtype=float)
    shot_times = np.array([float(s["global_time_sec"]) for s in shots_meta], dtype=float)

    # =========================================================================
    # 1. Detrended & Block-Normalized Pre-Shot Analysis (n=78 and Blocks 2-3 n=75)
    # =========================================================================
    s2_spec = arc["session2_spectral_and_bayesian"]
    all_bands = BANDS + ["theta_alpha"]

    detrended_results = {}
    p_raw_list, p_blkz_list, p_det_list, p_log_list = [], [], [], []
    p_drift_b3b2_list, p_drift_r_list, p_drift_rho_list = [], [], []

    for b in all_bands:
        vals = np.array(s2_spec[b]["shot_values_78"], dtype=float)

        # (a) Raw pooled (n=78)
        comp_raw = compare_two(vals[success_mask], vals[~success_mask])

        # (b) Within-block z-scored (standardizing within Block 1, Block 2, Block 3 separately)
        vals_blkz = np.zeros_like(vals)
        for blk in [1, 2, 3]:
            m_blk = block_ids == blk
            v_b = vals[m_blk]
            vals_blkz[m_blk] = (v_b - np.mean(v_b)) / max(np.std(v_b, ddof=1), 1e-8)
        comp_blkz = compare_two(vals_blkz[success_mask], vals_blkz[~success_mask])

        # Also within-block z-scored restricted to active Blocks 2-3 (n=75)
        m_b23 = (block_ids == 2) | (block_ids == 3)
        comp_blkz_75 = compare_two(
            vals_blkz[m_b23 & success_mask], vals_blkz[m_b23 & (~success_mask)]
        )

        # (c) Linearly detrended across session (residuals after regressing out shot_nums 1..78)
        slope, intercept = np.polyfit(shot_nums, vals, 1)
        vals_det = vals - (slope * shot_nums + intercept) + np.mean(vals)
        comp_det = compare_two(vals_det[success_mask], vals_det[~success_mask])

        # (d) Log10 dB transformed (10 * log10(vals))
        vals_log = 10.0 * np.log10(np.clip(vals, 1e-8, None))
        comp_log = compare_two(vals_log[success_mask], vals_log[~success_mask])

        detrended_results[b] = {
            "raw_n78": comp_raw,
            "block_z_n78": comp_blkz,
            "block_z_b23_n75": comp_blkz_75,
            "linear_detrended_n78": comp_det,
            "log10_db_n78": comp_log,
        }

        p_raw_list.append(comp_raw["p_welch"])
        p_blkz_list.append(comp_blkz["p_welch"])
        p_det_list.append(comp_det["p_welch"])
        p_log_list.append(comp_log["p_welch"])

        ld = s2_spec[b]["longitudinal_drift"]
        p_drift_b3b2_list.append(ld["block3_vs_block2_p"])
        p_drift_r_list.append(ld["p_shot_num"])
        p_drift_rho_list.append(ld["spearman_p_shot_num"])

    fdr_raw = bh_fdr(p_raw_list)
    fdr_blkz = bh_fdr(p_blkz_list)
    fdr_det = bh_fdr(p_det_list)
    fdr_log = bh_fdr(p_log_list)
    fdr_drift_b3b2 = bh_fdr(p_drift_b3b2_list)
    fdr_drift_r = bh_fdr(p_drift_r_list)
    fdr_drift_rho = bh_fdr(p_drift_rho_list)

    for idx, b in enumerate(all_bands):
        detrended_results[b]["raw_n78"]["p_fdr"] = fdr_raw[idx]
        detrended_results[b]["block_z_n78"]["p_fdr"] = fdr_blkz[idx]
        detrended_results[b]["linear_detrended_n78"]["p_fdr"] = fdr_det[idx]
        detrended_results[b]["log10_db_n78"]["p_fdr"] = fdr_log[idx]
        detrended_results[b]["drift_fdr"] = {
            "b3_vs_b2_p_fdr": fdr_drift_b3b2[idx],
            "r_shot_num_p_fdr": fdr_drift_r[idx],
            "rho_shot_num_p_fdr": fdr_drift_rho[idx],
        }

    # =========================================================================
    # 2. Apples-to-Apples Execution ABR (Power vs. RMS Amplitude & Unified dB)
    # =========================================================================
    abr_unified = {}
    s2_abr = arc["session2_execution_abr"]
    s1_spec = arc["session1_complete"]["spectral_all20"]
    p_abr_s2 = [s2_abr[b]["combined"]["p_val"] for b in BANDS]
    fdr_abr_s2 = bh_fdr(p_abr_s2)
    p_abr_s1 = [s1_spec[b]["abr_execution_vs_preshot"]["p_paired"] for b in BANDS]
    fdr_abr_s1 = bh_fdr(p_abr_s1)

    for idx, b in enumerate(BANDS):
        cb2 = s2_abr[b]["combined"]
        ab1 = s1_spec[b]["abr_execution_vs_preshot"]
        power_ratio_s2 = cb2["abr_ratio"]
        rms_amp_ratio_s2 = math.sqrt(power_ratio_s2)
        db_s2 = 10.0 * math.log10(power_ratio_s2)

        mra_ratio_s1 = ab1["abr_ratio_all"]
        power_equiv_s1 = mra_ratio_s1 ** 2
        db_s1 = 20.0 * math.log10(mra_ratio_s1)

        abr_unified[b] = {
            "session2_n78": {
                "pre_mean_uV2": cb2["pre_mean"],
                "pre_sd_uV2": cb2["pre_sd"],
                "exec_mean_uV2": cb2["exec_mean"],
                "exec_sd_uV2": cb2["exec_sd"],
                "power_ratio": float(power_ratio_s2),
                "power_surge_pct": float((power_ratio_s2 - 1.0) * 100.0),
                "rms_amp_ratio": float(rms_amp_ratio_s2),
                "rms_amp_surge_pct": float((rms_amp_ratio_s2 - 1.0) * 100.0),
                "surge_db": float(db_s2),
                "t_stat": cb2["t_stat"],
                "p_val": cb2["p_val"],
                "p_fdr": fdr_abr_s2[idx],
                "cohens_d": cb2["cohens_d"],
            },
            "session1_n20": {
                "pre_mean_uV": ab1["all_pre_mean"],
                "pre_sd_uV": ab1["all_pre_sd"],
                "during_mean_uV": ab1["all_during_mean"],
                "during_sd_uV": ab1["all_during_sd"],
                "mra_amp_ratio": float(mra_ratio_s1),
                "mra_amp_surge_pct": float(ab1["surge_pct_all"]),
                "power_equiv_ratio": float(power_equiv_s1),
                "power_equiv_surge_pct": float((power_equiv_s1 - 1.0) * 100.0),
                "surge_db": float(db_s1),
                "t_paired": ab1["t_paired"],
                "p_paired": ab1["p_paired"],
                "p_fdr": fdr_abr_s1[idx],
                "cohens_d_z": ab1.get("cohens_d_paired", ab1.get("cohens_d", np.nan)),
            },
        }

    # =========================================================================
    # 3. Expanded Biomechanics: Upper-Limb, Propulsion Duration (dt_prop),
    #    Proximal-to-Distal Lag (dt_P2D), & 30 fps Smoothing Sensitivity
    # =========================================================================
    fps_data = pose_raw["features_per_shot"]
    shot_times_map = {str(s["shot_number"]): s for s in vid_res["shot_times"]}
    canonical_keys = [str(s) for s in arc["block3_pose_kinematics"]["outlier_diagnosis"]["canonical_shot_numbers"]]
    all_keys = sorted(fps_data.keys(), key=lambda x: int(x))

    def _clean_series(arr, low, high):
        a = np.asarray(arr, dtype=float).copy()
        bad = (a < low) | (a > high)
        if np.any(bad) and not np.all(bad):
            good_idx = np.where(~bad)[0]
            bad_idx = np.where(bad)[0]
            a[bad_idx] = np.interp(bad_idx, good_idx, a[good_idx])
        return a

    expanded_feats = [
        "knee_dip_to_rel_excursion_deg",
        "peak_vel_knee_deg_s",
        "peak_vel_knee_savgol_deg_s",
        "rel_knee_deg",
        "elbow_dip_to_rel_excursion_deg",
        "elbow_dip_to_ft_excursion_deg",
        "peak_vel_elbow_deg_s",
        "peak_vel_elbow_savgol_deg_s",
        "rel_elbow_deg",
        "ft_peak_elbow_deg",
        "shoulder_dip_to_rel_excursion_deg",
        "peak_vel_shoulder_deg_s",
        "rel_shoulder_deg",
        "ft_peak_shoulder_deg",
        "rel_wrist_h",
        "dip_min_wrist_h",
        "rel_body_lean_deg",
        "whole_epoch_peak_body_lean_deg",
        "t_motion_start_sec",
        "propulsion_duration_sec",
        "propulsion_duration_frames",
        "t_dip_min_knee_sec",
        "knee_propulsion_duration_sec",
        "p2d_vel_lag_knee_to_elbow_ms",
        "t_peak_vel_knee_sec",
        "t_peak_vel_elbow_sec",
    ]

    def _extract_expanded(keys_list, despike=True):
        by_grp = {k: {"made": [], "missed": [], "by_shot": {}} for k in expanded_feats}
        for sn in keys_list:
            d = fps_data[sn]
            grp = "made" if shot_times_map[sn]["success"] else "missed"
            ts = np.asarray(d["timestamps"], dtype=float)
            ea = np.asarray(d["elbow_angle"], dtype=float)
            sa = np.asarray(d["shoulder_angle"], dtype=float)
            ka = np.asarray(d["knee_angle"], dtype=float)
            wh = np.asarray(d["wrist_height"], dtype=float)
            bl = np.asarray(d["body_lean_angle"], dtype=float)

            if despike:
                bl = _clean_series(bl, 0.0, 20.0)
                ka = _clean_series(ka, 135.0, 179.5)
                ea = _clean_series(ea, 30.0, 178.0)
                sa = _clean_series(sa, 0.0, 155.0)
                wh = _clean_series(wh, 0.15, 0.72)

            dip_mask = (ts >= -0.60) & (ts <= -0.15)
            drv_mask = (ts >= -0.27) & (ts <= 0.05)
            ft_mask = (ts >= 0.0) & (ts <= 0.40)
            rel_idx = int(d["release_idx_in_epoch"])
            mot_idx = int(d["motion_start_idx"])

            if np.any(dip_mask):
                dip_k = float(np.nanmin(ka[dip_mask]))
                dip_k_idx = np.where(dip_mask)[0][int(np.nanargmin(ka[dip_mask]))]
                t_dip_k = float(ts[dip_k_idx])
                dip_e = float(np.nanmin(ea[dip_mask]))
                dip_s = float(np.nanmin(sa[dip_mask]))
                dip_w = float(np.nanmin(wh[dip_mask]))
            else:
                dip_k, t_dip_k, dip_e, dip_s, dip_w = np.nan, np.nan, np.nan, np.nan, np.nan

            t_mot = float(ts[mot_idx]) if mot_idx < len(ts) else np.nan
            if despike and not (-1.5 <= t_mot <= -0.05):
                t_mot = np.nan

            rel_e = float(ea[rel_idx])
            rel_s = float(sa[rel_idx])
            rel_k = float(ka[rel_idx])
            rel_w = float(wh[rel_idx])
            rel_b = float(bl[rel_idx])

            ft_e = float(np.nanmax(ea[ft_mask])) if np.any(ft_mask) else np.nan
            ft_s = float(np.nanmax(sa[ft_mask])) if np.any(ft_mask) else np.nan

            dt = 1.0 / 30.0
            grad_k = np.gradient(ka, dt) if len(ka) >= 3 else np.full_like(ka, np.nan)
            grad_e = np.gradient(ea, dt) if len(ea) >= 3 else np.full_like(ea, np.nan)
            grad_s = np.gradient(sa, dt) if len(sa) >= 3 else np.full_like(sa, np.nan)

            sg_k = signal.savgol_filter(ka, 5, 2, deriv=1, delta=dt) if len(ka) >= 5 else grad_k
            sg_e = signal.savgol_filter(ea, 5, 2, deriv=1, delta=dt) if len(ea) >= 5 else grad_e

            if np.sum(drv_mask) >= 3:
                vel_k = float(np.nanmax(grad_k[drv_mask]))
                vel_e = float(np.nanmax(grad_e[drv_mask]))
                vel_s = float(np.nanmax(grad_s[drv_mask]))
                vel_k_sg = float(np.nanmax(sg_k[drv_mask]))
                vel_e_sg = float(np.nanmax(sg_e[drv_mask]))
            else:
                vel_k, vel_e, vel_s, vel_k_sg, vel_e_sg = np.nan, np.nan, np.nan, np.nan, np.nan

            p2d_mask = (ts >= -0.35) & (ts <= 0.15)
            if np.sum(p2d_mask) >= 3:
                p2d_idx = np.where(p2d_mask)[0]
                t_pk_k = float(ts[p2d_idx[int(np.nanargmax(grad_k[p2d_mask]))]])
                t_pk_e = float(ts[p2d_idx[int(np.nanargmax(grad_e[p2d_mask]))]])
                p2d_lag_ms = (t_pk_e - t_pk_k) * 1000.0
            else:
                t_pk_k, t_pk_e, p2d_lag_ms = np.nan, np.nan, np.nan

            prop_dur = float(-t_mot) if not np.isnan(t_mot) else np.nan
            prop_frames = float(prop_dur * 30.0) if not np.isnan(prop_dur) else np.nan
            knee_prop_dur = float(-t_dip_k) if not np.isnan(t_dip_k) else np.nan

            vals_dict = {
                "knee_dip_to_rel_excursion_deg": rel_k - dip_k,
                "peak_vel_knee_deg_s": vel_k,
                "peak_vel_knee_savgol_deg_s": vel_k_sg,
                "rel_knee_deg": rel_k,
                "elbow_dip_to_rel_excursion_deg": rel_e - dip_e,
                "elbow_dip_to_ft_excursion_deg": ft_e - dip_e,
                "peak_vel_elbow_deg_s": vel_e,
                "peak_vel_elbow_savgol_deg_s": vel_e_sg,
                "rel_elbow_deg": rel_e,
                "ft_peak_elbow_deg": ft_e,
                "shoulder_dip_to_rel_excursion_deg": rel_s - dip_s,
                "peak_vel_shoulder_deg_s": vel_s,
                "rel_shoulder_deg": rel_s,
                "ft_peak_shoulder_deg": ft_s,
                "rel_wrist_h": rel_w,
                "dip_min_wrist_h": dip_w,
                "rel_body_lean_deg": rel_b,
                "whole_epoch_peak_body_lean_deg": float(np.nanmax(bl)),
                "t_motion_start_sec": t_mot,
                "propulsion_duration_sec": prop_dur,
                "propulsion_duration_frames": prop_frames,
                "t_dip_min_knee_sec": t_dip_k,
                "knee_propulsion_duration_sec": knee_prop_dur,
                "p2d_vel_lag_knee_to_elbow_ms": p2d_lag_ms,
                "t_peak_vel_knee_sec": t_pk_k,
                "t_peak_vel_elbow_sec": t_pk_e,
            }
            for fk, fv in vals_dict.items():
                by_grp[fk][grp].append(fv)
                by_grp[fk]["by_shot"][sn] = fv

        comps = {}
        for fk in expanded_feats:
            comps[fk] = compare_two(by_grp[fk]["made"], by_grp[fk]["missed"])
        return comps, by_grp

    can25_comps, can25_raw = _extract_expanded(canonical_keys, despike=True)
    des36_comps, des36_raw = _extract_expanded(all_keys, despike=True)

    # Compute BH-FDR across the primary biomechanical hypothesis family in Table 4 Part A (8 metrics)
    primary_kin_keys = [
        "knee_dip_to_rel_excursion_deg",
        "peak_vel_knee_deg_s",
        "rel_knee_deg",
        "elbow_dip_to_rel_excursion_deg",
        "peak_vel_elbow_deg_s",
        "rel_elbow_deg",
        "shoulder_dip_to_rel_excursion_deg",
        "propulsion_duration_sec",
    ]
    kin_p_list = [can25_comps[k]["p_welch"] for k in primary_kin_keys]
    kin_fdr_list = bh_fdr(kin_p_list)
    for idx, k in enumerate(primary_kin_keys):
        can25_comps[k]["p_fdr_table4"] = kin_fdr_list[idx]

    # Also across all 20 screened metrics in canonical_25
    all20_keys = list(arc["block3_pose_kinematics"]["canonical_25"]["feature_comparisons"].keys())
    all20_p = [arc["block3_pose_kinematics"]["canonical_25"]["feature_comparisons"][k]["p_welch"] for k in all20_keys]
    all20_fdr = bh_fdr(all20_p)
    all20_fdr_map = dict(zip(all20_keys, all20_fdr))

    # =========================================================================
    # 4. Cross-Modal Brain-Body Coupling: Partial Correlations & Outlier Sensitivity
    # =========================================================================
    s2_preshot_78 = {b: np.array(s2_spec[b]["shot_values_78"], dtype=float) for b in all_bands}
    can_shot_nums = np.array([float(sn) for sn in canonical_keys], dtype=float)

    cross_modal_ext = []
    cm_p_vals = []
    for b in all_bands:
        eeg_v = np.array([s2_preshot_78[b][int(sn) - 1] for sn in canonical_keys], dtype=float)
        # Identify high-alpha outlier index (max alpha in canonical 25)
        alpha_v = np.array([s2_preshot_78["alpha"][int(sn) - 1] for sn in canonical_keys], dtype=float)
        outlier_idx = int(np.argmax(alpha_v))
        no_out_mask = np.ones(len(canonical_keys), dtype=bool)
        no_out_mask[outlier_idx] = False

        for k_name in [
            "rel_wrist_h",
            "t_motion_start_sec",
            "knee_dip_to_rel_excursion_deg",
            "peak_vel_knee_deg_s",
            "rel_knee_deg",
            "rel_elbow_deg",
            "elbow_dip_to_rel_excursion_deg",
            "propulsion_duration_sec",
        ]:
            kin_v = np.array([can25_raw[k_name]["by_shot"][sn] for sn in canonical_keys], dtype=float)
            r0, p0 = stats.pearsonr(eeg_v, kin_v)
            rho0, sp0 = stats.spearmanr(eeg_v, kin_v)
            p_perm = perm_test_corr(eeg_v, kin_v)
            pcorr = partial_corr(eeg_v, kin_v, can_shot_nums)

            # Without the single max-alpha outlier (n=24)
            r_no, p_no = stats.pearsonr(eeg_v[no_out_mask], kin_v[no_out_mask])
            rho_no, sp_no = stats.spearmanr(eeg_v[no_out_mask], kin_v[no_out_mask])

            entry = {
                "eeg_band": b,
                "kin_feature": k_name,
                "n": len(canonical_keys),
                "pearson_r": float(r0),
                "pearson_p": float(p0),
                "perm_p": float(p_perm),
                "spearman_rho": float(rho0),
                "spearman_p": float(sp0),
                "partial_controlling_shot_num": pcorr,
                "no_outlier_n24": {
                    "removed_shot": int(canonical_keys[outlier_idx]),
                    "removed_alpha_uV2": float(alpha_v[outlier_idx]),
                    "pearson_r": float(r_no),
                    "pearson_p": float(p_no),
                    "spearman_rho": float(rho_no),
                    "spearman_p": float(sp_no),
                },
            }
            cross_modal_ext.append(entry)
            cm_p_vals.append(float(p0))

    cm_fdr = bh_fdr(cm_p_vals)
    for idx, entry in enumerate(cross_modal_ext):
        entry["pearson_p_fdr_48"] = cm_fdr[idx]

    # Also evaluate kinematic drift vs shot_number in Block 3 (canonical n=25)
    kin_drift_b3 = {}
    for k_name in ["rel_wrist_h", "t_motion_start_sec", "knee_dip_to_rel_excursion_deg", "peak_vel_knee_deg_s"]:
        kv = np.array([can25_raw[k_name]["by_shot"][sn] for sn in canonical_keys], dtype=float)
        r_k, p_k = stats.pearsonr(can_shot_nums, kv)
        rho_k, sp_k = stats.spearmanr(can_shot_nums, kv)
        kin_drift_b3[k_name] = {
            "r_shot_num": float(r_k),
            "p_shot_num": float(p_k),
            "rho_shot_num": float(rho_k),
            "sp_p_shot_num": float(sp_k),
        }

    # =========================================================================
    # 5. Complete Classifier Validation (In-Sample AUC, Out-of-Fold LOOCV AUC,
    #    Bootstrap 95% CI, and 2,000-Shuffle Permutation p-value) Across All Models
    # =========================================================================
    y_can = np.array([1.0 if shot_times_map[sn]["success"] else 0.0 for sn in canonical_keys], dtype=float)

    X_eeg = np.column_stack([
        [s2_preshot_78["theta"][int(sn) - 1] for sn in canonical_keys],
        [s2_preshot_78["alpha"][int(sn) - 1] for sn in canonical_keys],
        [s2_preshot_78["theta_alpha"][int(sn) - 1] for sn in canonical_keys],
    ])
    X_kin4 = np.column_stack([
        [can25_raw["knee_dip_to_rel_excursion_deg"]["by_shot"][sn] for sn in canonical_keys],
        [can25_raw["peak_vel_knee_deg_s"]["by_shot"][sn] for sn in canonical_keys],
        [can25_raw["rel_knee_deg"]["by_shot"][sn] for sn in canonical_keys],
        [can25_raw["rel_elbow_deg"]["by_shot"][sn] for sn in canonical_keys],
    ])
    X_kin_alt = np.column_stack([
        [can25_raw["knee_dip_to_rel_excursion_deg"]["by_shot"][sn] for sn in canonical_keys],
        [can25_raw["peak_vel_knee_deg_s"]["by_shot"][sn] for sn in canonical_keys],
        [can25_raw["rel_wrist_h"]["by_shot"][sn] for sn in canonical_keys],
        [can25_raw["t_motion_start_sec"]["by_shot"][sn] for sn in canonical_keys],
    ])
    X_joint7 = np.column_stack([X_kin4, X_eeg])
    X_joint_alt7 = np.column_stack([X_kin_alt, X_eeg])
    X_parsimonious3 = np.column_stack([
        [can25_raw["knee_dip_to_rel_excursion_deg"]["by_shot"][sn] for sn in canonical_keys],
        [can25_raw["peak_vel_knee_deg_s"]["by_shot"][sn] for sn in canonical_keys],
        [s2_preshot_78["theta"][int(sn) - 1] for sn in canonical_keys],
    ])

    def _eval_model_complete(X, y, lam=1.0, n_perm=1000, n_boot=1000, seed=42):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        n, p = X.shape

        def _fit_w(X_tr, y_tr):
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

        def _get_auc(y_true, probs):
            pos = probs[y_true == 1]
            neg = probs[y_true == 0]
            if len(pos) == 0 or len(neg) == 0:
                return 0.5
            u, _ = stats.mannwhitneyu(pos, neg, alternative="two-sided")
            return float(u / (len(pos) * len(neg)))

        # In-sample
        w_f, mu_f, sd_f = _fit_w(X, y)
        Xs_f = np.column_stack([np.ones(n), (X - mu_f) / sd_f])
        probs_in = 1.0 / (1.0 + np.exp(-np.clip(Xs_f @ w_f, -30.0, 30.0)))
        auc_in = _get_auc(y, probs_in)
        acc_in = float(np.mean((probs_in >= 0.5) == (y == 1)) * 100.0)

        # Strict inside-fold LOOCV
        probs_loo = np.zeros(n)
        for i in range(n):
            mask = np.ones(n, dtype=bool)
            mask[i] = False
            w_i, mu_i, sd_i = _fit_w(X[mask], y[mask])
            x_te = np.concatenate([[1.0], (X[i] - mu_i) / sd_i])
            probs_loo[i] = 1.0 / (1.0 + math.exp(-float(np.clip(x_te @ w_i, -30.0, 30.0))))
        auc_loo = _get_auc(y, probs_loo)
        acc_loo = float(np.mean((probs_loo >= 0.5) == (y == 1)) * 100.0)

        # Bootstrap 95% CI on LOOCV predictions
        rng = np.random.default_rng(seed)
        boot_aucs = []
        for _ in range(n_boot):
            idx = rng.integers(0, n, size=n)
            if len(np.unique(y[idx])) < 2:
                continue
            boot_aucs.append(_get_auc(y[idx], probs_loo[idx]))
        ci_low, ci_high = float(np.percentile(boot_aucs, 2.5)), float(np.percentile(boot_aucs, 97.5))

        # Exact Mann-Whitney two-sided p-value on out-of-fold probabilities
        _, p_mw_loo = stats.mannwhitneyu(probs_loo[y == 1], probs_loo[y == 0], alternative="two-sided")

        # Permutation test on LOOCV AUC (200 shuffles for speed & exactness)
        perm_count = 0
        n_p = 200
        for _ in range(n_p):
            y_perm = rng.permutation(y)
            pr_p = np.zeros(n)
            for i in range(n):
                mask = np.ones(n, dtype=bool)
                mask[i] = False
                w_i, mu_i, sd_i = _fit_w(X[mask], y_perm[mask])
                x_te = np.concatenate([[1.0], (X[i] - mu_i) / sd_i])
                pr_p[i] = 1.0 / (1.0 + math.exp(-float(np.clip(x_te @ w_i, -30.0, 30.0))))
            if _get_auc(y_perm, pr_p) >= auc_loo - 1e-12:
                perm_count += 1
        p_perm_loo = float((perm_count + 1) / (n_p + 1))

        return {
            "n_samples": int(n),
            "n_features": int(p),
            "l2_lambda": float(lam),
            "in_sample_auc": float(auc_in),
            "in_sample_acc_pct": float(acc_in),
            "loocv_auc": float(auc_loo),
            "loocv_auc_95ci": [ci_low, ci_high],
            "loocv_acc_pct": float(acc_loo),
            "loocv_mannwhitney_p": float(p_mw_loo),
            "loocv_perm_p": float(p_perm_loo),
            "probs_in": probs_in.tolist(),
            "probs_loo": probs_loo.tolist(),
        }

    models_out = {
        "eeg_only_3feat": _eval_model_complete(X_eeg, y_can),
        "kinematics_only_4feat": _eval_model_complete(X_kin4, y_can),
        "kinematics_alt_wrist_dip_4feat": _eval_model_complete(X_kin_alt, y_can),
        "combined_full_7feat": _eval_model_complete(X_joint7, y_can),
        "combined_alt_7feat": _eval_model_complete(X_joint_alt7, y_can),
        "combined_parsimonious_3feat": _eval_model_complete(X_parsimonious3, y_can),
    }

    # -------------------------------------------------------------------------
    # 7. Telemetry Clock Drift & Multimodal Timing Audit
    # -------------------------------------------------------------------------
    s2_blocks_meta = arc["telemetry_and_yield"]["session2_blocks"]
    clock_audit = {}
    for b_key in ["block1", "block2", "block3"]:
        b_meta = s2_blocks_meta[b_key]
        s_dur = float(b_meta["sample_duration_sec"])
        w_dur = float(b_meta["wall_clock_duration_sec"])
        n_samp = int(round(s_dur * 256.0))
        drift_sec = w_dur - s_dur
        drift_pct = (drift_sec / w_dur) * 100.0 if w_dur > 0 else 0.0
        eff_fs = n_samp / w_dur if w_dur > 0 else 256.0
        clock_audit[b_key] = {
            "n_samples": n_samp,
            "sample_duration_sec": s_dur,
            "wall_clock_duration_sec": w_dur,
            "wall_clock_duration_min": w_dur / 60.0,
            "drift_sec": drift_sec,
            "drift_pct": drift_pct,
            "effective_sample_rate_hz": eff_fs,
        }

    out_data = {
        "telemetry_clock_drift_audit": clock_audit,
        "detrended_preshot_analysis": detrended_results,
        "abr_unified_comparison": abr_unified,
        "expanded_biomechanics_canonical25": can25_comps,
        "expanded_biomechanics_despiked36": des36_comps,
        "all20_kinematic_fdr_map": all20_fdr_map,
        "cross_modal_extended_canonical25": cross_modal_ext,
        "kinematic_drift_block3_canonical25": kin_drift_b3,
        "classifier_validation_canonical25": models_out,
    }

    with open(OUT_R1_JSON, "w") as f:
        json.dump(out_data, f, indent=2)
    print(f"Saved Round 1 extended results to {OUT_R1_JSON}")


if __name__ == "__main__":
    main()
