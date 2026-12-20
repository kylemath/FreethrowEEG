#!/usr/bin/env python3
"""
Publication-Grade Manuscript Figure Generator (Following `clean-scientific-figures` skill):
- Zero verbose statistical callout boxes / text rectangles on data plots.
- Concise series-only legend labels placed in unoccupied corners with generous axis headroom.
- All detailed statistical metrics (t, p, d, BF01, means ± SDs) reserved for figure captions and manuscript tables.
"""

import json
import math
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, Circle, Polygon
from matplotlib.gridspec import GridSpec
from PIL import Image
from scipy import stats

# =============================================================================
# Global Typography & Okabe-Ito Colorblind-Safe Palette
# =============================================================================
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 9.5,
    "axes.titlesize": 10.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.labelweight": "bold",
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
    "figure.titlesize": 11.5,
    "figure.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.9,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

COL_MADE = "#009E73"       # Bluish green (Okabe-Ito)
COL_MISSED = "#D55E00"     # Vermilion (Okabe-Ito)
COL_BLUE = "#0072B2"       # Deep blue (Okabe-Ito)
COL_SKY = "#56B4E9"        # Sky blue (Okabe-Ito)
COL_ORANGE = "#E69F00"     # Orange (Okabe-Ito)
COL_PURPLE = "#CC79A7"     # Reddish purple (Okabe-Ito)
COL_DARK = "#222222"       # Charcoal
COL_GRAY = "#7F7F7F"       # Neutral gray

ROOT = Path("/Users/fulkanjou/FreeThrowEEG")
RESULTS_PATH = ROOT / "manuscript" / "analysis_results_complete.json"
FIG_DIR = ROOT / "manuscript" / "figures"
KEYFRAMES_DIR = ROOT / "analysis" / "video_output" / "pose" / "keyframes"


def save_pub_fig(fig, stem):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = FIG_DIR / f"{stem}.pdf"
    png_path = FIG_DIR / f"{stem}.png"
    fig.savefig(pdf_path, format="pdf", dpi=300, bbox_inches="tight", pad_inches=0.08)
    fig.savefig(png_path, format="png", dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(f"Saved: {pdf_path.name} & {png_path.name}")


def add_panel_label(ax, label, x=-0.08, y=1.05):
    ax.text(
        x, y, label,
        transform=ax.transAxes,
        fontsize=12, fontweight="bold", va="bottom", ha="left",
        color="#111111"
    )


def add_sig_bracket(ax, x1, x2, y, h, text="*", col="#222222"):
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], lw=1.1, c=col)
    ax.text((x1 + x2) / 2.0, y + h + 0.01 * (ax.get_ylim()[1] - ax.get_ylim()[0]),
            text, ha="center", va="bottom", color=col, fontsize=9.5, fontweight="bold")


# =============================================================================
# FIGURE 1: Hardware/Software Architecture, 10-20 Montage, State Machine & App UI
# =============================================================================
def generate_fig1(res):
    fig = plt.figure(figsize=(13.8, 12.6), constrained_layout=True)
    gs = GridSpec(3, 2, figure=fig, width_ratios=[1.15, 1.0], height_ratios=[0.92, 0.68, 1.35])

    # -------------------------------------------------------------------------
    # Panel A: Gen 1 vs Gen 2 FreethrowEEG System Architecture
    # -------------------------------------------------------------------------
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.set_xlim(0, 100)
    ax_a.set_ylim(0, 100)
    ax_a.axis("off")
    add_panel_label(ax_a, "A", x=-0.05, y=1.03)
    ax_a.set_title("FreethrowEEG Acquisition and Signal Processing Architecture", loc="left", pad=6)

    def draw_box(ax, x, y, w, h, title, lines, fc="#F8FAFC", ec="#0072B2", lw=1.4, title_col="#0072B2"):
        box = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.6,rounding_size=2.2",
            facecolor=fc, edgecolor=ec, linewidth=lw
        )
        ax.add_patch(box)
        ax.text(x + w / 2, y + h - 5.5, title, ha="center", va="top",
                fontsize=8.6, fontweight="bold", color=title_col)
        body = "\n".join(lines)
        ax.text(x + w / 2, y + (h - 9.0) / 2, body, ha="center", va="center",
                fontsize=7.6, color="#222222", linespacing=1.25)

    ax_a.text(1, 93, "Generation 1: Desktop Python Pipeline (Session 1)",
              fontsize=8.8, fontweight="bold", color=COL_BLUE)
    draw_box(ax_a, 1, 56, 28, 33, "Muse 2 + BrainFlow",
             ["4 Ch: TP9, AF7, AF8, TP10", "256 Hz Bluetooth LE", "PyQt5 + OpenCV GUI"],
             fc="#EBF5FB", ec=COL_BLUE, title_col=COL_BLUE)
    draw_box(ax_a, 35, 56, 31, 33, "Time-Domain Bandpass",
             ["4th-Order Butterworth IIR", "Mean Rectified Amplitude", "11 s Trial Window"],
             fc="#EBF5FB", ec=COL_BLUE, title_col=COL_BLUE)
    draw_box(ax_a, 72, 56, 27, 33, "Synchronized Output",
             ["JSON Band Amplitudes", "720p30 MP4 Video", "HUD Overlay"],
             fc="#EBF5FB", ec=COL_BLUE, title_col=COL_BLUE)

    for x0, x1 in [(29.5, 34.5), (66.5, 71.5)]:
        ax_a.annotate("", xy=(x1, 72.5), xytext=(x0, 72.5),
                      arrowprops=dict(arrowstyle="->", lw=1.6, color=COL_BLUE))

    ax_a.text(1, 45, "Generation 2: Zero-Install Browser Pipeline (Outdoor & Session 2)",
              fontsize=8.8, fontweight="bold", color=COL_MADE)
    draw_box(ax_a, 1, 7, 28, 34, "Web Bluetooth + WebRTC",
             ["Direct GATT Stream (256 Hz)", "500 ms BLE Packet Watchdog", "30 fps WebM + Audio Cue"],
             fc="#E8F8F5", ec=COL_MADE, title_col="#00664B")
    draw_box(ax_a, 35, 7, 31, 34, "Sliding FFT & Pose",
             ["256-pt Hann Window (1.0 s)", "60 Hz Notch + Bandpass", "MediaPipe 33-Joint Pose"],
             fc="#E8F8F5", ec=COL_MADE, title_col="#00664B")
    draw_box(ax_a, 72, 7, 27, 34, "Multimodal Streams",
             ["JSONL / JSON Telemetry", "Release-Aligned Kinematics", "Automated QC Flags"],
             fc="#FEF9E7", ec=COL_ORANGE, title_col="#9C640C")

    for x0, x1 in [(29.5, 34.5), (66.5, 71.5)]:
        ax_a.annotate("", xy=(x1, 24.0), xytext=(x0, 24.0),
                      arrowprops=dict(arrowstyle="->", lw=1.6, color=COL_MADE))

    # -------------------------------------------------------------------------
    # Panel B: 10-20 Electrode Montage
    # -------------------------------------------------------------------------
    ax_b = fig.add_subplot(gs[0, 1])
    ax_b.set_xlim(-1.45, 1.45)
    ax_b.set_ylim(-1.32, 1.32)
    ax_b.set_aspect("equal")
    ax_b.axis("off")
    add_panel_label(ax_b, "B", x=-0.05, y=1.03)
    ax_b.set_title("Muse 2 Montage vs. 10–20 Sensorimotor Sites", loc="left", pad=6)

    head = Circle((0, 0), 1.0, facecolor="#F9FBFD", edgecolor="#333333", linewidth=1.8, zorder=1)
    ax_b.add_patch(head)
    inner_grid = Circle((0, 0), 0.76, facecolor="none", edgecolor="#CCCCCC", linewidth=0.9, linestyle="--", zorder=2)
    ax_b.add_patch(inner_grid)
    ax_b.plot([-1.0, 1.0], [0, 0], color="#CCCCCC", lw=0.9, ls="--", zorder=2)
    ax_b.plot([0, 0], [-1.0, 1.0], color="#CCCCCC", lw=0.9, ls="--", zorder=2)

    nose = Polygon([(-0.14, 0.98), (0.0, 1.16), (0.14, 0.98)], closed=True,
                   facecolor="#F9FBFD", edgecolor="#333333", linewidth=1.6, zorder=1)
    ax_b.add_patch(nose)
    ear_l = mpatches.Ellipse((-1.04, 0.0), 0.11, 0.34, facecolor="#F9FBFD", edgecolor="#333333", lw=1.4, zorder=0)
    ear_r = mpatches.Ellipse((1.04, 0.0), 0.11, 0.34, facecolor="#F9FBFD", edgecolor="#333333", lw=1.4, zorder=0)
    ax_b.add_patch(ear_l)
    ax_b.add_patch(ear_r)

    smr_box = mpatches.Ellipse((0, 0.0), 0.96, 0.36, facecolor="#D5F5E3", edgecolor=COL_MADE,
                               linestyle=":", linewidth=1.3, alpha=0.50, zorder=2)
    ax_b.add_patch(smr_box)

    muse_sites = [("AF7", -0.45, 0.78), ("AF8", 0.45, 0.78), ("TP9", -0.86, -0.34), ("TP10", 0.86, -0.34)]
    for name, x, y in muse_sites:
        c = Circle((x, y), 0.125, facecolor=COL_BLUE, edgecolor="white", linewidth=1.5, zorder=5)
        ax_b.add_patch(c)
        ax_b.text(x, y, name, ha="center", va="center", color="white", fontsize=8.0, fontweight="bold", zorder=6)

    c_ref = Circle((0.0, 0.86), 0.10, facecolor=COL_ORANGE, edgecolor="white", linewidth=1.4, zorder=5)
    ax_b.add_patch(c_ref)
    ax_b.text(0.0, 0.86, "Fpz", ha="center", va="center", color="#111111", fontsize=7.5, fontweight="bold", zorder=6)

    unmeasured = [("Fz", 0.0, 0.44), ("C3", -0.46, 0.0), ("Cz", 0.0, 0.0), ("C4", 0.46, 0.0), ("Pz", 0.0, -0.64)]
    for name, x, y in unmeasured:
        c = Circle((x, y), 0.105, facecolor="white", edgecolor="#666666", linewidth=1.2, linestyle="--", zorder=4)
        ax_b.add_patch(c)
        ax_b.text(x, y, name, ha="center", va="center", color="#555555", fontsize=7.8, fontweight="bold", zorder=5)

    ax_b.scatter([], [], s=65, c=COL_BLUE, label="Muse 2 dry electrodes")
    ax_b.scatter([], [], s=65, c=COL_ORANGE, label="Reference (Fpz)")
    ax_b.scatter([], [], s=60, facecolors="white", edgecolors="#666666", label="Unmeasured 10–20 sites")
    ax_b.legend(loc="lower center", bbox_to_anchor=(0.5, -0.05), ncol=3, frameon=False, fontsize=7.6)

    # -------------------------------------------------------------------------
    # Panel C: Synchronized Trial State Machine & Biomechanical Timeline
    # -------------------------------------------------------------------------
    ax_c = fig.add_subplot(gs[1, :])
    ax_c.set_xlim(-13.0, 8.8)
    ax_c.set_ylim(0, 100)
    ax_c.spines["left"].set_visible(False)
    ax_c.set_yticks([])
    ax_c.set_xlabel("Time Relative to Execution Cue / Ball Release (s)")
    add_panel_label(ax_c, "C", x=-0.03, y=1.03)
    ax_c.set_title("Audio-Cued Trial State Machine and Pose Tracking Window", loc="left", pad=6)

    phases = [
        (-12.0, -5.0, "1. Preparation\n(-12 to -5 s)", "#EBEDEF", "#5D6D7E"),
        (-5.0, 0.0, "2. Pre-Shot Readiness\n(-5 to 0 s)", "#D4EFDF", "#1E8449"),
        (0.0, 2.0, "3. Execution\n(0 to +2 s)", "#FADBD8", "#C0392B"),
        (2.0, 5.0, "4. Post-Shot\n(+2 to +5 s)", "#FCF3CF", "#B7950B"),
        (5.0, 8.0, "5. Outcome Log\n(+5 to +8 s)", "#E8DAEF", "#7D3C98"),
    ]
    for t0, t1, label, fc, ec in phases:
        rect = FancyBboxPatch(
            (t0 + 0.06, 52), (t1 - t0) - 0.12, 32,
            boxstyle="round,pad=0.2,rounding_size=0.4",
            facecolor=fc, edgecolor=ec, linewidth=1.5
        )
        ax_c.add_patch(rect)
        ax_c.text((t0 + t1) / 2.0, 68, label, ha="center", va="center",
                  fontsize=7.9, fontweight="bold", color=ec, linespacing=1.22)

    cues = [
        (-12.0, "Cue 1 (440 Hz)", "#34495E"),
        (-5.0, "Cue 2 (660 Hz)", "#1E8449"),
        (0.0, "Cue 3 (880 Hz)", "#C0392B"),
        (5.0, "Cue 4 (330 Hz)", "#7D3C98"),
    ]
    for tc, clabel, ccol in cues:
        ax_c.axvline(tc, ymin=0.48, ymax=0.90, color=ccol, linestyle="--", linewidth=1.3)
        ax_c.text(tc, 88, clabel, ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=ccol)

    ax_c.plot([-2.0, 2.0], [22, 22], color="#333333", lw=2.0)
    bio_events = [
        (-2.0, -2.8, 34, "Pose Window Start (-2.0 s)", COL_GRAY),
        (-0.47, -1.2, 8, "Dip Onset (-0.47 s)", COL_BLUE),
        (0.0, 0.0, 36, "Ball Release (0.0 s)", COL_MADE),
        (0.40, 1.3, 8, "Follow-Through (+0.40 s)", COL_ORANGE),
        (2.0, 2.9, 34, "Pose Window End (+2.0 s)", COL_GRAY),
    ]
    for tb, tx, ty, blab, bcol in bio_events:
        ax_c.scatter([tb], [22], s=55, color=bcol, zorder=5, edgecolor="white", linewidth=1.2)
        ax_c.annotate(
            blab, xy=(tb, 22), xytext=(tx, ty),
            ha="center", va="center", fontsize=7.8, fontweight="bold", color=bcol,
            arrowprops=dict(arrowstyle="->", color=bcol, lw=1.0)
        )

    ax_c.set_xticks(np.arange(-12, 9, 2))

    # -------------------------------------------------------------------------
    # Panel D & E: Application Views During Setup and Live Training Session
    # -------------------------------------------------------------------------
    ax_d = fig.add_subplot(gs[2, 0])
    ax_d.set_anchor("N")
    add_panel_label(ax_d, "D", x=-0.06, y=1.03)
    ax_d.set_title("FreethrowEEG Interface: Session Setup View", loc="left", pad=6)
    setup_img_path = FIG_DIR / "app_view_setup.png"
    if setup_img_path.exists():
        ax_d.imshow(np.asarray(Image.open(setup_img_path).convert("RGB")))
    ax_d.axis("off")

    ax_e = fig.add_subplot(gs[2, 1])
    ax_e.set_anchor("N")
    add_panel_label(ax_e, "E", x=-0.06, y=1.03)
    ax_e.set_title("FreethrowEEG Interface: Live Recording View", loc="left", pad=6)
    rec_img_path = FIG_DIR / "app_view_recording.png"
    if rec_img_path.exists():
        ax_e.imshow(np.asarray(Image.open(rec_img_path).convert("RGB")))
    ax_e.axis("off")

    save_pub_fig(fig, "fig1_system_architecture_protocol")


# =============================================================================
# FIGURE 2: Behavioral Psychophysics, Block Yield, & Longitudinal Alpha Drift
# =============================================================================
def generate_fig2(res):
    fig = plt.figure(figsize=(13.8, 8.2), constrained_layout=True)
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.15, 1.0], height_ratios=[1.0, 1.05])

    shots_meta = res["session2_shots_metadata"]
    s1_outcomes = res["session1_complete"]["outcomes"]
    s2_outcomes = [bool(s["success"]) for s in shots_meta]
    shot_nums = np.arange(1, 79)

    # -------------------------------------------------------------------------
    # Panel A: Cumulative Shooting Accuracy & Trial Outcome Raster
    # -------------------------------------------------------------------------
    ax_a = fig.add_subplot(gs[0, 0])
    add_panel_label(ax_a, "A", x=-0.08, y=1.04)
    ax_a.set_title("Cumulative Shooting Accuracy and Trial Outcome Raster", loc="left")

    s2_cum = np.cumsum(s2_outcomes) / shot_nums * 100.0
    s1_nums = np.arange(1, 21)
    s1_cum = np.cumsum(s1_outcomes) / s1_nums * 100.0

    ax_a.axvspan(0.5, 3.5, color="#FADBD8", alpha=0.22)
    ax_a.axvspan(3.5, 42.5, color="#EBF5FB", alpha=0.28)
    ax_a.axvspan(42.5, 78.5, color="#E8F8F5", alpha=0.28)

    ax_a.plot(shot_nums, s2_cum, color=COL_DARK, lw=2.1, label="Session 2 (n = 78)")
    ax_a.plot(s1_nums, s1_cum, color=COL_BLUE, lw=1.7, ls="--", label="Session 1 (n = 20)")
    ax_a.axhline(43.59, color=COL_GRAY, ls=":", lw=1.1, label="Session 2 mean")

    # Trial raster ticks at top of Panel A
    for idx, succ in enumerate(s2_outcomes, start=1):
        col = COL_MADE if succ else COL_MISSED
        y0 = 103 if succ else 96
        ax_a.plot([idx, idx], [y0, y0 + 4.5], color=col, lw=1.6)

    ax_a.plot([], [], color=COL_MADE, lw=2.0, label="Made trial tick")
    ax_a.plot([], [], color=COL_MISSED, lw=2.0, label="Missed trial tick")

    ax_a.set_xlim(0, 80)
    ax_a.set_ylim(0, 114)
    ax_a.set_xlabel("Valid Trial Number")
    ax_a.set_ylabel("Cumulative Shooting Accuracy (%)")
    ax_a.legend(loc="lower right", ncol=2, frameon=True, facecolor="white", framealpha=0.92, fontsize=7.8)

    # -------------------------------------------------------------------------
    # Panel B: Capture Efficiency & Telemetry Breakdown Across Blocks
    # -------------------------------------------------------------------------
    ax_b = fig.add_subplot(gs[0, 1])
    add_panel_label(ax_b, "B", x=-0.08, y=1.04)
    ax_b.set_title("System Telemetry Yield Across Blocks", loc="left")

    categories = [
        "Session 1\nPilot",
        "Outdoor\nPilot",
        "Session 2\nBlock 1",
        "Session 2\nBlock 2",
        "Session 2\nBlock 3",
        "Blocks 2+3\nCombined",
    ]
    valid_pct = [100.0, 100.0, 7.5, 97.5, 90.0, 93.75]
    cue_excl_pct = [0.0, 0.0, 0.0, 2.5, 10.0, 6.25]
    freeze_pct = [0.0, 0.0, 92.5, 0.0, 0.0, 0.0]

    x_pos = np.arange(len(categories))
    w = 0.54
    ax_b.bar(x_pos, valid_pct, width=w, color=COL_MADE, edgecolor="white", label="Valid trial")
    ax_b.bar(x_pos, cue_excl_pct, width=w, bottom=valid_pct, color=COL_ORANGE, edgecolor="white",
             label="Missed audio cue")
    ax_b.bar(x_pos, freeze_pct, width=w, bottom=np.array(valid_pct) + np.array(cue_excl_pct),
             color=COL_MISSED, edgecolor="white", alpha=0.85, label="BLE buffer freeze")

    ax_b.set_xticks(x_pos)
    ax_b.set_xticklabels(categories, fontsize=8.3)
    ax_b.set_ylim(0, 122)
    ax_b.set_yticks([0, 20, 40, 60, 80, 100])
    ax_b.set_ylabel("Attempted Trials (%)")
    ax_b.legend(loc="upper right", ncol=3, frameon=True, facecolor="white", framealpha=0.92, fontsize=7.6)

    # -------------------------------------------------------------------------
    # Panel C: Longitudinal Pre-Shot Alpha Power Progression
    # -------------------------------------------------------------------------
    ax_c = fig.add_subplot(gs[1, 0])
    add_panel_label(ax_c, "C", x=-0.08, y=1.04)
    ax_c.set_title("Longitudinal Pre-Shot Alpha Power Across Session 2", loc="left")

    alpha_78 = np.array(res["session2_spectral_and_bayesian"]["alpha"]["shot_values_78"])
    drift_a = res["session2_spectral_and_bayesian"]["alpha"]["longitudinal_drift"]

    ax_c.axvspan(0.5, 3.5, color="#FADBD8", alpha=0.20)
    ax_c.axvspan(3.5, 42.5, color="#EBF5FB", alpha=0.25)
    ax_c.axvspan(42.5, 78.5, color="#E8F8F5", alpha=0.25)

    made_mask = np.array(s2_outcomes)
    ax_c.scatter(shot_nums[made_mask], alpha_78[made_mask], color=COL_MADE, s=34, alpha=0.85,
                 edgecolors="white", linewidth=0.5, label="Made (n = 34)", zorder=4)
    ax_c.scatter(shot_nums[~made_mask], alpha_78[~made_mask], color=COL_MISSED, s=34, marker="^", alpha=0.85,
                 edgecolors="white", linewidth=0.5, label="Missed (n = 44)", zorder=4)

    slope = drift_a["linear_slope_per_shot"]
    intercept = drift_a["linear_intercept_shot"]
    y_hat = intercept + slope * shot_nums
    resid = alpha_78 - y_hat
    s_err = np.sqrt(np.sum(resid ** 2) / (len(shot_nums) - 2))
    ci = 1.96 * s_err * np.sqrt(1.0 / len(shot_nums) + (shot_nums - np.mean(shot_nums)) ** 2 / np.sum((shot_nums - np.mean(shot_nums)) ** 2))

    ax_c.plot(shot_nums, y_hat, color=COL_DARK, lw=2.0, label="OLS linear trend")
    ax_c.fill_between(shot_nums, y_hat - ci, y_hat + ci, color=COL_DARK, alpha=0.14)

    b2_m = drift_a["block2_mean"]
    b3_m = drift_a["block3_mean"]
    ax_c.hlines(b2_m, 4, 42, colors=COL_BLUE, linestyles="--", lw=1.6, label="Block mean")
    ax_c.hlines(b3_m, 43, 78, colors=COL_BLUE, linestyles="--", lw=1.6)

    ax_c.set_xlim(0, 80)
    ax_c.set_ylim(-10, 395)
    ax_c.set_xlabel("Chronological Valid Shot Number")
    ax_c.set_ylabel("Pre-Shot Alpha Power (μV²)")
    ax_c.legend(loc="upper left", ncol=2, frameon=True, facecolor="white", framealpha=0.92, fontsize=7.8)

    # -------------------------------------------------------------------------
    # Panel D: Cross-Band Temporal Drift
    # -------------------------------------------------------------------------
    ax_d = fig.add_subplot(gs[1, 1])
    add_panel_label(ax_d, "D", x=-0.08, y=1.04)
    ax_d.set_title("Cross-Band Temporal Drift Correlation with Trial Number", loc="left")

    bands_order = ["delta", "theta", "alpha", "beta", "gamma", "theta_alpha"]
    labels_d = ["Delta", "Theta", "Alpha", "Beta", "Gamma", "θ/α Ratio"]
    r_vals = [res["session2_spectral_and_bayesian"][b]["longitudinal_drift"]["r_shot_num"] for b in bands_order]
    rho_vals = [res["session2_spectral_and_bayesian"][b]["longitudinal_drift"]["spearman_rho_shot_num"] for b in bands_order]

    x_d = np.arange(len(bands_order))
    w_d = 0.35
    ax_d.bar(x_d - w_d / 2, r_vals, width=w_d, color=COL_BLUE, edgecolor="white", label="Pearson r")
    ax_d.bar(x_d + w_d / 2, rho_vals, width=w_d, color=COL_PURPLE, edgecolor="white", label="Spearman ρ")
    ax_d.axhline(0, color="#333333", lw=1.0)
    ax_d.axhline(0.2227, color=COL_GRAY, ls=":", lw=1.1, label="95% critical threshold")
    ax_d.axhline(-0.2227, color=COL_GRAY, ls=":", lw=1.1)

    ax_d.set_xticks(x_d)
    ax_d.set_xticklabels(labels_d, fontsize=8.5)
    ax_d.set_ylim(-0.68, 0.62)
    ax_d.set_ylabel("Correlation Coefficient (n = 78)")
    ax_d.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.8)

    save_pub_fig(fig, "fig2_behavioral_and_alpha_drift")


# =============================================================================
# FIGURE 3: Pre-Shot Baseline vs Execution Artifact Surge (ABR) across S2 & S1
# =============================================================================
def generate_fig3(res):
    fig = plt.figure(figsize=(14.0, 8.4), constrained_layout=True)
    gs = GridSpec(2, 3, figure=fig, height_ratios=[1.0, 1.05])

    sl_split = res["session2_shot_locked_curves"]["split_made_missed"]
    t_grid = np.array(sl_split["timestamps"])

    # -------------------------------------------------------------------------
    # Panels A1–A3: Time-Resolved Shot-Locked Curves (Theta, Alpha, Beta)
    # -------------------------------------------------------------------------
    top_bands = [
        ("theta", "A1", "Theta (4–8 Hz) Shot-Locked Power", 17500),
        ("alpha", "A2", "Alpha (8–13 Hz) Shot-Locked Power", 10800),
        ("beta", "A3", "Beta (13–30 Hz) Shot-Locked Power", 2550),
    ]
    for idx, (b_key, p_lbl, title_str, y_top) in enumerate(top_bands):
        ax = fig.add_subplot(gs[0, idx])
        add_panel_label(ax, p_lbl, x=-0.14, y=1.04)
        ax.set_title(title_str, loc="left", fontsize=9.8)

        b_data = sl_split["bands"][b_key]
        m_mean = np.array(b_data["made_mean"])
        m_sem = np.array(b_data["made_sem"])
        mi_mean = np.array(b_data["missed_mean"])
        mi_sem = np.array(b_data["missed_sem"])

        ax.axvspan(-5.0, 0.0, color="#D4EFDF", alpha=0.40, label="Pre-shot (-5 to 0 s)")
        ax.axvspan(0.0, 2.0, color="#FADBD8", alpha=0.45, label="Execution (0 to +2 s)")
        ax.axvline(0.0, color="#C0392B", ls="--", lw=1.2)

        ax.plot(t_grid, m_mean, color=COL_MADE, lw=1.9, label="Made (n = 34)")
        ax.fill_between(t_grid, m_mean - m_sem, m_mean + m_sem, color=COL_MADE, alpha=0.22)
        ax.plot(t_grid, mi_mean, color=COL_MISSED, lw=1.9, ls="--", label="Missed (n = 44)")
        ax.fill_between(t_grid, mi_mean - mi_sem, mi_mean + mi_sem, color=COL_MISSED, alpha=0.20)

        ax.set_xlim(-12.0, 7.75)
        ax.set_ylim(-0.03 * y_top, y_top)
        ax.set_xlabel("Time Relative to Execution Cue (s)")
        ax.set_ylabel("Spectral Power (μV²)")
        if idx == 0:
            ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.6)

    # -------------------------------------------------------------------------
    # Panel B: Session 2 ABR Surge Across All 5 Bands
    # -------------------------------------------------------------------------
    ax_b = fig.add_subplot(gs[1, 0:2])
    add_panel_label(ax_b, "B", x=-0.05, y=1.04)
    ax_b.set_title("Execution-Phase Power Surge Over Pre-Shot Baseline (Session 2)", loc="left", fontsize=10.0)

    bands_5 = ["delta", "theta", "alpha", "beta", "gamma"]
    b_names = ["Delta\n(1–4 Hz)", "Theta\n(4–8 Hz)", "Alpha\n(8–13 Hz)", "Beta\n(13–30 Hz)", "Gamma\n(30–50 Hz)"]
    surge_made = [res["session2_execution_abr"][b]["made"]["surge_pct"] for b in bands_5]
    surge_comb = [res["session2_execution_abr"][b]["combined"]["surge_pct"] for b in bands_5]
    surge_miss = [res["session2_execution_abr"][b]["missed"]["surge_pct"] for b in bands_5]

    x_b = np.arange(len(bands_5))
    w_b = 0.25
    ax_b.bar(x_b - w_b, surge_made, width=w_b, color=COL_MADE, edgecolor="white", label="Made (n = 34)")
    ax_b.bar(x_b, surge_comb, width=w_b, color=COL_BLUE, edgecolor="white", label="Combined (n = 78)")
    ax_b.bar(x_b + w_b, surge_miss, width=w_b, color=COL_MISSED, edgecolor="white", label="Missed (n = 44)")

    ax_b.set_xticks(x_b)
    ax_b.set_xticklabels(b_names, fontsize=8.5)
    ax_b.set_ylim(0, 3550)
    ax_b.set_ylabel("Execution Power Surge (%)")
    ax_b.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.0)

    # -------------------------------------------------------------------------
    # Panel C: Cross-Generation Replication in Pilot Session 1 (n=20)
    # -------------------------------------------------------------------------
    ax_c = fig.add_subplot(gs[1, 2])
    add_panel_label(ax_c, "C", x=-0.10, y=1.04)
    ax_c.set_title("Phase Amplitudes in Pilot Session 1 (n = 20)", loc="left", fontsize=9.8)

    s1_spec = res["session1_complete"]["spectral_all20"]
    phases_x = [0, 1, 2]
    phase_lbls = ["Pre-Shot\n(-5 to 0 s)", "Execution\n(0 to +2 s)", "Post-Shot\n(+2 to +5 s)"]

    for b_key, b_col, b_short in [
        ("delta", COL_BLUE, "Delta"),
        ("theta", COL_SKY, "Theta"),
        ("alpha", COL_MADE, "Alpha"),
        ("beta", COL_ORANGE, "Beta"),
        ("gamma", COL_PURPLE, "Gamma"),
    ]:
        pre_v = np.array(s1_spec[b_key]["shot_values_pre"])
        dur_v = np.array(s1_spec[b_key]["shot_values_during"])
        post_v = np.array(s1_spec[b_key]["shot_values_post"])
        means = [np.mean(pre_v), np.mean(dur_v), np.mean(post_v)]
        sems = [stats.sem(pre_v), stats.sem(dur_v), stats.sem(post_v)]
        ax_c.errorbar(phases_x, means, yerr=sems, marker="o", lw=1.8, capsize=3.5, color=b_col, label=b_short)

    ax_c.set_xticks(phases_x)
    ax_c.set_xticklabels(phase_lbls, fontsize=8.2)
    ax_c.set_xlim(-0.35, 2.35)
    ax_c.set_ylim(8, 86)
    ax_c.set_ylabel("Mean Bandpass Amplitude (μV)")
    ax_c.legend(loc="upper left", ncol=2, frameon=True, facecolor="white", framealpha=0.92, fontsize=7.6)

    save_pub_fig(fig, "fig3_pre_vs_execution_artifact_surge")


# =============================================================================
# FIGURE 4: Pre-Shot Readiness, Theta/Alpha Ratio, & Sample Size Calibration
# =============================================================================
def generate_fig4(res):
    fig = plt.figure(figsize=(13.8, 8.0), constrained_layout=True)
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.15, 1.0], height_ratios=[1.05, 1.0])

    s2_spec = res["session2_spectral_and_bayesian"]
    shots_meta = res["session2_shots_metadata"]
    made_mask = np.array([bool(s["success"]) for s in shots_meta])

    # -------------------------------------------------------------------------
    # Panel A: Pre-Shot Spectral Power (Made vs Missed) in dB
    # -------------------------------------------------------------------------
    ax_a = fig.add_subplot(gs[0, 0])
    add_panel_label(ax_a, "A", x=-0.08, y=1.04)
    ax_a.set_title("Pre-Shot Spectral Power by Shot Outcome (Session 2)", loc="left")

    bands_5 = ["delta", "theta", "alpha", "beta", "gamma"]
    b_labels = ["Delta\n(1–4 Hz)", "Theta\n(4–8 Hz)", "Alpha\n(8–13 Hz)", "Beta\n(13–30 Hz)", "Gamma\n(30–50 Hz)"]

    rng = np.random.default_rng(42)
    for i, b in enumerate(bands_5):
        vals = np.array(s2_spec[b]["shot_values_78"])
        db_vals = 10.0 * np.log10(np.clip(vals, 1e-3, None))
        m_db = db_vals[made_mask]
        mi_db = db_vals[~made_mask]

        pos_m = i - 0.18
        pos_mi = i + 0.18

        ax_a.boxplot([m_db], positions=[pos_m], widths=0.26, patch_artist=True,
                     showfliers=False, medianprops=dict(color="white", lw=1.5),
                     boxprops=dict(facecolor=COL_MADE, alpha=0.75, edgecolor=COL_MADE),
                     whiskerprops=dict(color=COL_MADE, lw=1.1), capprops=dict(color=COL_MADE, lw=1.1))
        ax_a.boxplot([mi_db], positions=[pos_mi], widths=0.26, patch_artist=True,
                     showfliers=False, medianprops=dict(color="white", lw=1.5),
                     boxprops=dict(facecolor=COL_MISSED, alpha=0.75, edgecolor=COL_MISSED),
                     whiskerprops=dict(color=COL_MISSED, lw=1.1), capprops=dict(color=COL_MISSED, lw=1.1))

        ax_a.scatter(pos_m + rng.uniform(-0.07, 0.07, len(m_db)), m_db,
                     s=15, color=COL_MADE, alpha=0.65, edgecolors="white", linewidth=0.3, zorder=4)
        ax_a.scatter(pos_mi + rng.uniform(-0.07, 0.07, len(mi_db)), mi_db,
                     s=15, color=COL_MISSED, alpha=0.65, edgecolors="white", linewidth=0.3, zorder=4)

    ax_a.scatter([], [], s=45, color=COL_MADE, label="Made (n = 34)")
    ax_a.scatter([], [], s=45, color=COL_MISSED, label="Missed (n = 44)")
    ax_a.set_xticks(range(len(bands_5)))
    ax_a.set_xticklabels(b_labels, fontsize=8.5)
    ax_a.set_ylim(-3, 44)
    ax_a.set_ylabel("Pre-Shot Power (10 log₁₀ μV² [dB])")
    ax_a.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.0)

    # -------------------------------------------------------------------------
    # Panel B: Pre-Shot Theta/Alpha Ratio in Session 2 & Session 1
    # -------------------------------------------------------------------------
    ax_b = fig.add_subplot(gs[0, 1])
    add_panel_label(ax_b, "B", x=-0.08, y=1.04)
    ax_b.set_title("Pre-Shot Theta/Alpha Ratio Across Sessions", loc="left")

    ta_s2 = np.array(s2_spec["theta_alpha"]["shot_values_78"])
    ta_s2_m = ta_s2[made_mask]
    ta_s2_mi = ta_s2[~made_mask]

    s1_ta = np.array(res["session1_complete"]["spectral_all20"]["theta_alpha"]["shot_values_pre"])
    s1_out = np.array(res["session1_complete"]["outcomes"], dtype=bool)
    ta_s1_m = s1_ta[s1_out]
    ta_s1_mi = s1_ta[~s1_out]

    groups_b = [ta_s2_m, ta_s2_mi, ta_s1_m, ta_s1_mi]
    pos_b = [0.8, 1.4, 2.5, 3.1]
    cols_b = [COL_MADE, COL_MISSED, COL_MADE, COL_MISSED]

    for g_arr, px, col in zip(groups_b, pos_b, cols_b):
        ax_b.boxplot([g_arr], positions=[px], widths=0.38, patch_artist=True,
                     showfliers=False, medianprops=dict(color="white", lw=1.6),
                     boxprops=dict(facecolor=col, alpha=0.75, edgecolor=col),
                     whiskerprops=dict(color=col, lw=1.2), capprops=dict(color=col, lw=1.2))
        ax_b.scatter(px + rng.uniform(-0.10, 0.10, len(g_arr)), g_arr,
                     s=26, color=col, alpha=0.80, edgecolors="white", linewidth=0.4, zorder=4)
        ax_b.scatter([px], [np.mean(g_arr)], s=50, marker="D", color="#111111", edgecolor="white", zorder=5)

    ax_b.scatter([], [], s=45, color=COL_MADE, label="Made")
    ax_b.scatter([], [], s=45, color=COL_MISSED, label="Missed")
    ax_b.scatter([], [], s=45, marker="D", color="#111111", label="Group mean")

    ax_b.set_xticks(pos_b)
    ax_b.set_xticklabels(["Session 2\nMade (n=34)", "Session 2\nMissed (n=44)",
                          "Session 1\nMade (n=9)", "Session 1\nMissed (n=11)"], fontsize=8.2)
    ax_b.set_xlim(0.3, 3.6)
    ax_b.set_ylim(0.4, 7.8)
    ax_b.set_ylabel("Pre-Shot Theta / Alpha Ratio")
    ax_b.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.0)

    # -------------------------------------------------------------------------
    # Panel C: Statistical Power & Sample Size Calibration Curves
    # -------------------------------------------------------------------------
    ax_c = fig.add_subplot(gs[1, :])
    add_panel_label(ax_c, "C", x=-0.04, y=1.04)
    ax_c.set_title("Statistical Power Curves by Effect Size and Per-Condition Trial Count", loc="left")

    n_dense = np.linspace(8, 750, 400)

    def calc_power_curve(d_val, n_arr, alpha=0.05):
        out = []
        for n in n_arr:
            df = 2.0 * n - 2.0
            ncp = d_val * math.sqrt(n / 2.0)
            t_crit = stats.t.ppf(1.0 - alpha / 2.0, df)
            pw = (1.0 - stats.nct.cdf(t_crit, df, ncp)) + stats.nct.cdf(-t_crit, df, ncp)
            out.append(pw * 100.0)
        return np.array(out)

    curve_specs = [
        (0.50, "#111111", "-", "Medium benchmark (0.50)"),
        (0.3307, COL_SKY, "-", "Theta benchmark (0.33)"),
        (0.2781, COL_BLUE, "--", "Delta benchmark (0.28)"),
        (0.2603, COL_PURPLE, "-.", "θ/α Ratio benchmark (0.26)"),
        (0.1929, COL_MADE, "-", "Alpha benchmark (0.19)"),
        (0.15, COL_ORANGE, ":", "Small benchmark (0.15)"),
    ]

    for d_v, col, ls, lbl in curve_specs:
        pw_arr = calc_power_curve(d_v, n_dense)
        ax_c.plot(n_dense, pw_arr, color=col, linestyle=ls, linewidth=2.0, label=lbl)

    ax_c.axhline(80.0, color="#C0392B", ls="--", lw=1.2, label="80% power threshold")
    nh_s2 = 2.0 * 34.0 * 44.0 / 78.0
    ax_c.axvline(nh_s2, color=COL_GRAY, ls="-.", lw=1.4, label="Session 2 sample size")

    ax_c.set_xlim(0, 750)
    ax_c.set_ylim(0, 104)
    ax_c.set_xlabel("Valid Trials Per Outcome Condition (N per group)")
    ax_c.set_ylabel("Statistical Power (1 - β, %)")
    ax_c.legend(loc="lower right", ncol=2, frameon=True, facecolor="white", framealpha=0.94, fontsize=7.8)

    save_pub_fig(fig, "fig4_preshot_readiness_bayesian_power")


# =============================================================================
# FIGURE 5: Release-Aligned Pose Kinematics, Knee Drive, & Trial Consistency
# =============================================================================
def generate_fig5(res):
    fig = plt.figure(figsize=(13.8, 8.6), constrained_layout=True)
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.05, 1.15], height_ratios=[1.0, 1.0])

    pose_res = res["block3_pose_kinematics"]
    can25 = pose_res["canonical_25"]
    desp36 = pose_res["despiked_all36"]
    diag = pose_res["outlier_diagnosis"]

    # -------------------------------------------------------------------------
    # Panel A: Single-Trial Still vs. Pixel-Averaged Release-Frame Composites
    # -------------------------------------------------------------------------
    gs_a = gs[0, 0].subgridspec(1, 3, wspace=0.05)
    can_nums = set(diag["canonical_shot_numbers"])
    made_imgs, miss_imgs = [], []
    single_img = None
    for p in sorted(KEYFRAMES_DIR.glob("shot*_release_*.png")):
        parts = p.stem.split("_")
        s_num = int(parts[0].replace("shot", ""))
        outcome = parts[1]
        if s_num == 43 and single_img is None:
            single_img = np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8)
        if s_num in can_nums:
            arr = np.asarray(Image.open(p).convert("RGB"), dtype=np.float32)
            if outcome == "made":
                made_imgs.append(arr)
            else:
                miss_imgs.append(arr)

    if made_imgs and miss_imgs and single_img is not None:
        avg_made = np.mean(made_imgs, axis=0).astype(np.uint8)
        avg_miss = np.mean(miss_imgs, axis=0).astype(np.uint8)
        crops = [
            ("Single Trial (S43)", COL_BLUE, single_img[50:470, 210:500]),
            ("Made Avg (n = 14)", COL_MADE, avg_made[50:470, 210:500]),
            ("Missed Avg (n = 11)", COL_MISSED, avg_miss[50:470, 210:500]),
        ]
        for idx_p, (lbl_p, col_p, c_img) in enumerate(crops):
            ax_sub = fig.add_subplot(gs_a[0, idx_p])
            ax_sub.set_anchor("N")
            if idx_p == 0:
                add_panel_label(ax_sub, "A", x=-0.16, y=1.05)
            ax_sub.imshow(c_img)
            ax_sub.set_title(lbl_p, fontsize=8.4, fontweight="bold", color=col_p, pad=4)
            ax_sub.axis("off")

    # -------------------------------------------------------------------------
    # Panel B: Release-Aligned Joint Angle Trajectories (-2.0s to +2.0s)
    # -------------------------------------------------------------------------
    ax_b = fig.add_subplot(gs[0, 1])
    add_panel_label(ax_b, "B", x=-0.08, y=1.03)
    ax_b.set_title("Release-Aligned Joint Angle Trajectories (Mean ± SEM)", loc="left", fontsize=9.8)

    t_traj = np.array(can25["trajectories"]["timestamps"])
    k_tr = can25["trajectories"]["features"]["knee_angle"]
    e_tr = can25["trajectories"]["features"]["elbow_angle"]
    s_tr = can25["trajectories"]["features"]["shoulder_angle"]

    ax_b.axvspan(-0.60, -0.15, color="#EBF5FB", alpha=0.40)
    ax_b.axvspan(-0.15, 0.05, color="#D4EFDF", alpha=0.40)
    ax_b.axvspan(0.05, 0.40, color="#FCF3CF", alpha=0.30)
    ax_b.axvline(0.0, color="#C0392B", ls="--", lw=1.2)

    for feat_tr, f_lbl, col_m, col_mi in [
        (k_tr, "Knee", "#00664B", "#C0392B"),
        (e_tr, "Elbow", COL_BLUE, COL_ORANGE),
        (s_tr, "Shoulder", "#332288", "#CC79A7"),
    ]:
        mm = np.array(feat_tr["made_mean"])
        ms = np.array(feat_tr["made_sem"])
        mim = np.array(feat_tr["missed_mean"])
        mis = np.array(feat_tr["missed_sem"])
        ax_b.plot(t_traj, mm, color=col_m, lw=2.0, label=f"{f_lbl} (Made)")
        ax_b.fill_between(t_traj, mm - ms, mm + ms, color=col_m, alpha=0.20)
        ax_b.plot(t_traj, mim, color=col_mi, lw=1.8, ls="--", label=f"{f_lbl} (Missed)")
        ax_b.fill_between(t_traj, mim - mis, mim + mis, color=col_mi, alpha=0.16)

    ax_b.set_xlim(-1.95, 1.95)
    ax_b.set_ylim(0, 185)
    ax_b.set_xlabel("Time Relative to Ball Release (s)")
    ax_b.set_ylabel("2D Joint Angle (deg)")
    ax_b.legend(loc="center left", bbox_to_anchor=(0.01, 0.58), ncol=1, frameon=True,
                facecolor="white", framealpha=0.92, fontsize=7.5)

    # -------------------------------------------------------------------------
    # Panel C: Lower-Limb Kinetic-Chain Drive (Excursion & Peak Velocity)
    # -------------------------------------------------------------------------
    ax_c = fig.add_subplot(gs[1, 0])
    add_panel_label(ax_c, "C", x=-0.06, y=1.03)
    ax_c.set_title("Lower-Limb Knee Extension Drive (n = 25)", loc="left", fontsize=9.8)

    exc_m = np.array(can25["raw_feature_values"]["knee_dip_to_rel_excursion_deg"]["made"])
    exc_mi = np.array(can25["raw_feature_values"]["knee_dip_to_rel_excursion_deg"]["missed"])
    vel_m = np.array(can25["raw_feature_values"]["peak_vel_knee_deg_s"]["made"])
    vel_mi = np.array(can25["raw_feature_values"]["peak_vel_knee_deg_s"]["missed"])

    ax_c2 = ax_c.twinx()
    ax_c2.spines["top"].set_visible(False)
    ax_c2.spines["right"].set_visible(True)
    ax_c.axvline(1.8, color="#CCCCCC", ls=":", lw=0.9)

    rng = np.random.default_rng(7)
    ax_c.boxplot([exc_m], positions=[0.8], widths=0.32, patch_artist=True, showfliers=False,
                 medianprops=dict(color="white", lw=1.6),
                 boxprops=dict(facecolor=COL_MADE, alpha=0.78, edgecolor=COL_MADE))
    ax_c.boxplot([exc_mi], positions=[1.3], widths=0.32, patch_artist=True, showfliers=False,
                 medianprops=dict(color="white", lw=1.6),
                 boxprops=dict(facecolor=COL_MISSED, alpha=0.78, edgecolor=COL_MISSED))
    ax_c.scatter(0.8 + rng.uniform(-0.08, 0.08, len(exc_m)), exc_m, color=COL_MADE, s=28, edgecolors="white", lw=0.5, zorder=4)
    ax_c.scatter(1.3 + rng.uniform(-0.08, 0.08, len(exc_mi)), exc_mi, color=COL_MISSED, s=28, edgecolors="white", lw=0.5, zorder=4)

    ax_c2.boxplot([vel_m], positions=[2.3], widths=0.32, patch_artist=True, showfliers=False,
                  medianprops=dict(color="white", lw=1.6),
                  boxprops=dict(facecolor=COL_MADE, alpha=0.78, edgecolor=COL_MADE))
    ax_c2.boxplot([vel_mi], positions=[2.8], widths=0.32, patch_artist=True, showfliers=False,
                  medianprops=dict(color="white", lw=1.6),
                  boxprops=dict(facecolor=COL_MISSED, alpha=0.78, edgecolor=COL_MISSED))
    ax_c2.scatter(2.3 + rng.uniform(-0.08, 0.08, len(vel_m)), vel_m, color=COL_MADE, s=28, edgecolors="white", lw=0.5, zorder=4)
    ax_c2.scatter(2.8 + rng.uniform(-0.08, 0.08, len(vel_mi)), vel_mi, color=COL_MISSED, s=28, edgecolors="white", lw=0.5, zorder=4)

    ax_c.set_ylim(2.5, 14.8)
    ax_c2.set_ylim(25.0, 138.0)
    add_sig_bracket(ax_c, 0.8, 1.3, 12.6, 0.35, "*")
    add_sig_bracket(ax_c2, 2.3, 2.8, 118.0, 3.2, "*")

    ax_c.scatter([], [], s=45, color=COL_MADE, label="Made (n = 14)")
    ax_c.scatter([], [], s=45, color=COL_MISSED, label="Missed (n = 11)")
    ax_c.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.8)

    ax_c.set_xticks([1.05, 2.55])
    ax_c.set_xticklabels(["Knee Excursion\n(deg)", "Peak Knee Velocity\n(deg/s)"], fontsize=8.5)
    ax_c.set_xlim(0.35, 3.25)
    ax_c.set_ylabel("Dip-to-Release Knee Excursion (deg)", color=COL_DARK)
    ax_c2.set_ylabel("Peak Upward Knee Velocity (deg/s)", color=COL_DARK)

    # -------------------------------------------------------------------------
    # Panel D: Trial-to-Trial Kinematic Variance (Missed / Made SD Ratio)
    # -------------------------------------------------------------------------
    ax_d = fig.add_subplot(gs[1, 1])
    add_panel_label(ax_d, "D", x=-0.08, y=1.03)
    ax_d.set_title("Between-Trial Kinematic Variance Ratio (Block 3, n = 36)", loc="left", fontsize=9.8)

    var_features = [
        ("dip_min_wrist_h", "Dip Min Wrist Height *"),
        ("rel_body_lean_deg", "Release Trunk Lean"),
        ("whole_epoch_peak_body_lean_deg", "Peak Trunk Lean **"),
        ("rel_knee_deg", "Release Knee Angle"),
        ("ft_peak_elbow_deg", "Follow-Through Elbow"),
        ("rel_shoulder_deg", "Release Shoulder Angle"),
        ("rel_elbow_deg", "Release Elbow Angle"),
    ]
    y_lbls = [lbl for _, lbl in var_features]
    sd_ratios = [desp36["feature_comparisons"][k]["sd_ratio_miss_over_made"] for k, _ in var_features]
    lev_ps = [desp36["feature_comparisons"][k]["levene_p"] for k, _ in var_features]

    y_pos = np.arange(len(var_features))
    ax_d.barh([y_pos[i] for i in range(len(lev_ps)) if lev_ps[i] < 0.05],
              [sd_ratios[i] for i in range(len(lev_ps)) if lev_ps[i] < 0.05],
              height=0.56, color=COL_MISSED, edgecolor="white", alpha=0.88, label="Significant variance diff.")
    ax_d.barh([y_pos[i] for i in range(len(lev_ps)) if lev_ps[i] >= 0.05],
              [sd_ratios[i] for i in range(len(lev_ps)) if lev_ps[i] >= 0.05],
              height=0.56, color=COL_ORANGE, edgecolor="white", alpha=0.88, label="Non-significant")
    ax_d.axvline(1.0, color=COL_DARK, ls="--", lw=1.4, label="Equal variance (1.0)")

    ax_d.set_yticks(y_pos)
    ax_d.set_yticklabels(y_lbls, fontsize=8.4)
    ax_d.invert_yaxis()
    ax_d.set_xlim(0, 6.8)
    ax_d.set_xlabel("Inter-Trial SD Ratio (SD Missed / SD Made)")
    ax_d.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.8)

    save_pub_fig(fig, "fig5_release_aligned_kinematics")


# =============================================================================
# FIGURE 6: Multimodal Brain–Body Alignment & Cross-Modal Coupling Synthesis
# =============================================================================
def generate_fig6(res):
    fig = plt.figure(figsize=(13.8, 8.2), constrained_layout=True)
    gs = GridSpec(2, 3, figure=fig, height_ratios=[1.08, 1.0])

    # -------------------------------------------------------------------------
    # Panel A (Top Full Width): Joint EEG & Biomechanical Temporal Alignment
    # -------------------------------------------------------------------------
    ax_a = fig.add_subplot(gs[0, :])
    add_panel_label(ax_a, "A", x=-0.04, y=1.04)
    ax_a.set_title("Multimodal Temporal Alignment of Pre-Shot EEG and Release Kinematics", loc="left", fontsize=10.2)

    sl_all = res["session2_shot_locked_curves"]["all_shots"]
    t_eeg = np.array(sl_all["timestamps"])
    alpha_curve = np.array(sl_all["bands"]["alpha"]["all_mean"])
    alpha_sem = np.array(sl_all["bands"]["alpha"]["all_sem"])

    can25 = res["block3_pose_kinematics"]["canonical_25"]
    t_pose = np.array(can25["trajectories"]["timestamps"])
    wrist_m = np.array(can25["trajectories"]["features"]["wrist_height"]["made_mean"])
    wrist_s = np.array(can25["trajectories"]["features"]["wrist_height"]["made_sem"])

    ax_a2 = ax_a.twinx()
    ax_a2.spines["top"].set_visible(False)
    ax_a2.spines["right"].set_visible(True)

    ax_a.axvspan(-5.0, -0.47, color="#D4EFDF", alpha=0.38, label="Pre-shot (-5.0 to -0.47 s)")
    ax_a.axvspan(-0.47, 0.0, color="#EBF5FB", alpha=0.45, label="Dip & drive (-0.47 to 0.0 s)")
    ax_a.axvspan(0.0, 2.0, color="#FADBD8", alpha=0.42, label="Release & follow-through (0 to +2.0 s)")

    # Shift cue-locked EEG axis by mean cue-to-release latency (-1.50 s) so both traces share physical Ball Release (t = 0.0 s)
    t_eeg_rel = t_eeg - 1.50
    mask_t = (t_eeg_rel >= -5.5) & (t_eeg_rel <= 3.5)
    ax_a.plot(t_eeg_rel[mask_t], alpha_curve[mask_t], color=COL_MADE, lw=2.2, label="EEG Alpha power (n = 78)")
    ax_a.fill_between(t_eeg_rel[mask_t], (alpha_curve - alpha_sem)[mask_t], (alpha_curve + alpha_sem)[mask_t],
                      color=COL_MADE, alpha=0.22)

    ax_a2.plot(t_pose, wrist_m, color=COL_BLUE, lw=2.2, ls="-", label="Wrist height (n = 14)")
    ax_a2.fill_between(t_pose, wrist_m - wrist_s, wrist_m + wrist_s, color=COL_BLUE, alpha=0.20)

    ax_a.axvline(-0.47, color=COL_BLUE, ls="--", lw=1.3)
    ax_a.axvline(0.0, color="#C0392B", ls="--", lw=1.4)

    ax_a.set_xlim(-5.5, 3.5)
    ax_a.set_ylim(-250, 8400)
    ax_a2.set_ylim(0.18, 0.68)
    ax_a.set_xlabel("Time Relative to Ball Release (s)")
    ax_a.set_ylabel("EEG Alpha Power (μV²)", color="#00664B")
    ax_a2.set_ylabel("Normalized 2D Wrist Height", color=COL_BLUE)

    lines1, labels1 = ax_a.get_legend_handles_labels()
    lines2, labels2 = ax_a2.get_legend_handles_labels()
    ax_a.legend(lines1 + lines2, labels1 + labels2, loc="upper left", ncol=2, frameon=True,
                facecolor="white", framealpha=0.92, fontsize=7.8)

    # Prepare data for Panels B, C, D
    can_nums = res["block3_pose_kinematics"]["outlier_diagnosis"]["canonical_shot_numbers"]
    alpha_78 = np.array(res["session2_spectral_and_bayesian"]["alpha"]["shot_values_78"])
    theta_78 = np.array(res["session2_spectral_and_bayesian"]["theta"]["shot_values_78"])
    ta_78 = np.array(res["session2_spectral_and_bayesian"]["theta_alpha"]["shot_values_78"])
    shots_meta = res["session2_shots_metadata"]
    succ_78 = np.array([bool(s["success"]) for s in shots_meta])

    a_can = np.array([alpha_78[sn - 1] for sn in can_nums])
    t_can = np.array([theta_78[sn - 1] for sn in can_nums])
    ta_can = np.array([ta_78[sn - 1] for sn in can_nums])
    s_can = np.array([succ_78[sn - 1] for sn in can_nums])
    wh_can = np.array([can25["raw_feature_values"]["rel_wrist_h"]["by_shot"][str(sn)] for sn in can_nums])
    tm_can = np.array([can25["raw_feature_values"]["t_motion_start_sec"]["by_shot"][str(sn)] for sn in can_nums])

    # -------------------------------------------------------------------------
    # Panel B: Pre-Shot Alpha vs Release Wrist Height
    # -------------------------------------------------------------------------
    ax_b = fig.add_subplot(gs[1, 0])
    add_panel_label(ax_b, "B", x=-0.10, y=1.04)
    ax_b.set_title("Alpha Power vs. Release Height", loc="left", fontsize=9.8)

    ax_b.scatter(a_can[s_can], wh_can[s_can], color=COL_MADE, s=42, edgecolors="white", lw=0.6, label="Made (n = 14)", zorder=4)
    ax_b.scatter(a_can[~s_can], wh_can[~s_can], color=COL_MISSED, s=42, marker="^", edgecolors="white", lw=0.6, label="Missed (n = 11)", zorder=4)

    sl_b, int_b = np.polyfit(a_can, wh_can, 1)
    x_grid_b = np.linspace(np.min(a_can) - 10, np.max(a_can) + 10, 100)
    ax_b.plot(x_grid_b, int_b + sl_b * x_grid_b, color=COL_DARK, lw=1.8, ls="--", label="Linear fit")

    ax_b.set_ylim(0.514, 0.584)
    ax_b.set_xlabel("Pre-Shot Alpha Power (μV²)")
    ax_b.set_ylabel("Release Wrist Height")
    ax_b.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.6)

    # -------------------------------------------------------------------------
    # Panel C: Pre-Shot Alpha vs Dip Initiation Timing
    # -------------------------------------------------------------------------
    ax_c = fig.add_subplot(gs[1, 1])
    add_panel_label(ax_c, "C", x=-0.10, y=1.04)
    ax_c.set_title("Alpha Power vs. Dip Onset Time", loc="left", fontsize=9.8)

    ax_c.scatter(a_can[s_can], tm_can[s_can], color=COL_MADE, s=42, edgecolors="white", lw=0.6, label="Made (n = 14)", zorder=4)
    ax_c.scatter(a_can[~s_can], tm_can[~s_can], color=COL_MISSED, s=42, marker="^", edgecolors="white", lw=0.6, label="Missed (n = 11)", zorder=4)

    sl_c, int_c = np.polyfit(a_can, tm_can, 1)
    ax_c.plot(x_grid_b, int_c + sl_c * x_grid_b, color=COL_BLUE, lw=1.8, ls="--", label="Linear fit")

    ax_c.set_ylim(-1.15, -0.25)
    ax_c.set_xlabel("Pre-Shot Alpha Power (μV²)")
    ax_c.set_ylabel("Dip Onset Relative to Release (s)")
    ax_c.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.6)

    # -------------------------------------------------------------------------
    # Panel D: Multimodal ROC Curves (EEG, Kinematics, Combined)
    # -------------------------------------------------------------------------
    ax_d = fig.add_subplot(gs[1, 2])
    add_panel_label(ax_d, "D", x=-0.10, y=1.04)
    ax_d.set_title("Multimodal Outcome Classification", loc="left", fontsize=9.8)

    # Compute exact Out-of-Fold LOOCV and In-Sample ROC curves for the 3 logistic models on canonical n=25
    y_true = s_can.astype(int)
    k_exc = np.array([can25["raw_feature_values"]["knee_dip_to_rel_excursion_deg"]["by_shot"][str(sn)] for sn in can_nums])
    k_vel = np.array([can25["raw_feature_values"]["peak_vel_knee_deg_s"]["by_shot"][str(sn)] for sn in can_nums])
    k_rel = np.array([can25["raw_feature_values"]["rel_knee_deg"]["by_shot"][str(sn)] for sn in can_nums])
    e_rel = np.array([can25["raw_feature_values"]["rel_elbow_deg"]["by_shot"][str(sn)] for sn in can_nums])

    r1_path = ROOT / "manuscript" / "round1_extension_results.json"
    with open(r1_path) as f_r1:
        r1_data = json.load(f_r1)["classifier_validation_canonical25"]

    def scores_to_roc(scores, y):
        scores = np.asarray(scores, dtype=float)
        thresh = np.r_[np.inf, np.sort(np.unique(scores))[::-1], -np.inf]
        tpr = [np.mean(scores[y == 1] >= th) for th in thresh]
        fpr = [np.mean(scores[y == 0] >= th) for th in thresh]
        return np.array(fpr), np.array(tpr)

    fpr_kin_loo, tpr_kin_loo = scores_to_roc(r1_data["kinematics_only_4feat"]["probs_loo"], y_true)
    fpr_par_loo, tpr_par_loo = scores_to_roc(r1_data["combined_parsimonious_3feat"]["probs_loo"], y_true)
    fpr_all_loo, tpr_all_loo = scores_to_roc(r1_data["combined_full_7feat"]["probs_loo"], y_true)
    fpr_eeg_loo, tpr_eeg_loo = scores_to_roc(r1_data["eeg_only_3feat"]["probs_loo"], y_true)
    fpr_all_in, tpr_all_in = scores_to_roc(r1_data["combined_full_7feat"]["probs_in"], y_true)

    ax_d.plot(fpr_kin_loo, tpr_kin_loo, color=COL_BLUE, lw=2.2, label="Pose 4-Feat LOOCV")
    ax_d.plot(fpr_par_loo, tpr_par_loo, color=COL_PURPLE, lw=1.9, ls="-", label="Parsim. 3-Feat LOOCV")
    ax_d.plot(fpr_all_loo, tpr_all_loo, color=COL_MADE, lw=2.0, ls="--", label="Full 7-Feat LOOCV")
    ax_d.plot(fpr_all_in, tpr_all_in, color=COL_MADE, lw=1.3, ls=":", alpha=0.75, label="Full 7-Feat In-Sample")
    ax_d.plot(fpr_eeg_loo, tpr_eeg_loo, color=COL_ORANGE, lw=1.8, ls="-.", label="EEG 3-Feat LOOCV")
    ax_d.plot([0, 1], [0, 1], color=COL_GRAY, lw=1.0, ls=":", label="Chance")

    ax_d.set_xlim(-0.02, 1.05)
    ax_d.set_ylim(-0.04, 1.04)
    ax_d.set_xlabel("False Positive Rate")
    ax_d.set_ylabel("True Positive Rate")
    ax_d.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.2)

    save_pub_fig(fig, "fig6_multimodal_brain_body_alignment")


# =============================================================================
# FIGURE 7: Single-Trial Stills & Multi-Phase Averaged Movement Video Composites
#           Across Indoor Gymnasium and Outdoor Dusk Court Datasets
# =============================================================================
def generate_fig7(res):
    fig = plt.figure(figsize=(14.4, 13.8), constrained_layout=True)
    gs = GridSpec(6, 6, figure=fig, height_ratios=[0.78, 1.0, 1.0, 1.0, 0.65, 0.65])

    frames_indoor = ROOT / "analysis" / "video_output" / "frames"
    frames_outdoor = ROOT / "analysis" / "outdoor_dataset" / "frames"
    s1_frame_path = FIG_DIR / "session1_frames" / "s1_frame_02500.png"

    # -------------------------------------------------------------------------
    # Row 0 (Spanning 6 cols as 4 panels): Single-Trial Reference Stills
    # -------------------------------------------------------------------------
    gs_top = gs[0, :].subgridspec(1, 4, wspace=0.06)
    top_specs = [
        ("A1", "Single-Trial Raw Frame (S43 Made)", frames_indoor / "shot_43_key_throw_mid.png"),
        ("A2", "Single-Trial Pose Overlay (S43 Made)", KEYFRAMES_DIR / "shot43_made_release_f828.png"),
        ("A3", "Indoor Gymnasium Court (Session 1)", s1_frame_path),
        ("A4", "Outdoor Dusk Court Still (S06 Made)", KEYFRAMES_DIR / "shot06_made_release_f5688.png"),
    ]
    for idx, (plab, ptitle, ppath) in enumerate(top_specs):
        ax = fig.add_subplot(gs_top[0, idx])
        ax.set_anchor("N")
        ax.set_title(f"{plab}. {ptitle}", loc="left", fontsize=8.6, fontweight="bold", pad=5)
        if ppath.exists():
            img = np.asarray(Image.open(ppath).convert("RGB"))
            if img.shape[0] == 480 and img.shape[1] == 640:
                img = img[60:420, :, :]
            ax.imshow(img)
        ax.axis("off")

    # -------------------------------------------------------------------------
    # Rows 1–3: Indoor Gymnasium 6-Phase Averaged Movement Progression (n = 36)
    # -------------------------------------------------------------------------
    b3_made_nums, b3_miss_nums = [], []
    for p in sorted(KEYFRAMES_DIR.glob("shot*_release_*.png")):
        parts = p.stem.split("_")
        s_num = int(parts[0].replace("shot", ""))
        if s_num >= 43:
            if parts[1] == "made" and s_num not in b3_made_nums:
                b3_made_nums.append(s_num)
            elif parts[1] == "missed" and s_num not in b3_miss_nums:
                b3_miss_nums.append(s_num)

    phase_keys = [
        ("prep_start", "1. Prep (-12.0 s)"),
        ("preshot_start", "2. Pre-Shot (-5.0 s)"),
        ("throw_start", "3. Dip / Load (0.0 s)"),
        ("throw_mid", "4. Release Mid (+1.0 s)"),
        ("throw_end", "5. Follow-Through (+2.0 s)"),
        ("postshot_start", "6. Post-Shot (+3.0 s)"),
    ]

    for col_idx, (pk, plabel) in enumerate(phase_keys):
        m_arrs, mi_arrs = [], []
        for sn in b3_made_nums:
            fp = frames_indoor / f"shot_{sn}_key_{pk}.png"
            if fp.exists():
                m_arrs.append(np.asarray(Image.open(fp).convert("RGB"), dtype=np.float32))
        for sn in b3_miss_nums:
            fp = frames_indoor / f"shot_{sn}_key_{pk}.png"
            if fp.exists():
                mi_arrs.append(np.asarray(Image.open(fp).convert("RGB"), dtype=np.float32))

        avg_m = np.mean(m_arrs, axis=0)
        avg_mi = np.mean(mi_arrs, axis=0)
        diff_img = np.clip(np.abs(avg_m - avg_mi) * 3.2, 0, 255).astype(np.uint8)

        # Crop to shooter ROI [30:470, 120:600] for crisp visualization
        c_m = avg_m.astype(np.uint8)[30:470, 110:590]
        c_mi = avg_mi.astype(np.uint8)[30:470, 110:590]
        c_df = diff_img[30:470, 110:590]

        ax_m = fig.add_subplot(gs[1, col_idx])
        ax_mi = fig.add_subplot(gs[2, col_idx])
        ax_df = fig.add_subplot(gs[3, col_idx])

        ax_m.imshow(c_m)
        ax_mi.imshow(c_mi)
        ax_df.imshow(c_df)

        ax_m.set_title(plabel, fontsize=8.4, fontweight="bold", color=COL_MADE, pad=3)
        ax_mi.set_title(plabel, fontsize=8.4, fontweight="bold", color=COL_MISSED, pad=3)
        ax_df.set_title(f"|Diff| {plabel.split()[1]}", fontsize=8.2, fontweight="bold", color="#333333", pad=3)

        for a in (ax_m, ax_mi, ax_df):
            a.set_xticks([])
            a.set_yticks([])
            for sp in a.spines.values():
                sp.set_visible(False)

        if col_idx == 0:
            add_panel_label(ax_m, "B", x=-0.18, y=1.04)
            add_panel_label(ax_mi, "C", x=-0.18, y=1.04)
            add_panel_label(ax_df, "D", x=-0.18, y=1.04)
            ax_m.set_ylabel("Indoor Made\n(n = 16)", fontsize=8.5, fontweight="bold", color=COL_MADE)
            ax_mi.set_ylabel("Indoor Missed\n(n = 20)", fontsize=8.5, fontweight="bold", color=COL_MISSED)
            ax_df.set_ylabel("Indoor |Diff|\n(×3.2 Gain)", fontsize=8.5, fontweight="bold", color="#222222")

    # -------------------------------------------------------------------------
    # Rows 4–5: Outdoor Dusk Court Dataset (n = 10: 3 Made, 7 Missed)
    #           Multi-Frame Ball-Flight Progression & Stroboscopic Arc Composite
    # -------------------------------------------------------------------------
    out_made_nums = [6, 9, 10]
    out_miss_nums = [1, 2, 3, 4, 5, 7, 8]
    rec_specs = [
        ("rec_01", "t = +0.4 s (Ascent)"),
        ("rec_02", "t = +0.8 s (High Arc)"),
        ("rec_04", "t = +1.6 s (Apex)"),
        ("rec_05", "t = +2.0 s (Descent)"),
        ("rec_06", "t = +2.4 s (Rim Entry)"),
    ]

    made_seq_avgs, miss_seq_avgs = [], []
    for col_idx, (rk, rlabel) in enumerate(rec_specs):
        om_list = [np.asarray(Image.open(frames_outdoor / f"shot_{sn:02d}_{rk}.png").convert("RGB"), dtype=np.float32)
                   for sn in out_made_nums if (frames_outdoor / f"shot_{sn:02d}_{rk}.png").exists()]
        omi_list = [np.asarray(Image.open(frames_outdoor / f"shot_{sn:02d}_{rk}.png").convert("RGB"), dtype=np.float32)
                    for sn in out_miss_nums if (frames_outdoor / f"shot_{sn:02d}_{rk}.png").exists()]

        avg_om = np.mean(om_list, axis=0)
        avg_omi = np.mean(omi_list, axis=0)
        made_seq_avgs.append(avg_om)
        miss_seq_avgs.append(avg_omi)

        ax_om = fig.add_subplot(gs[4, col_idx])
        ax_omi = fig.add_subplot(gs[5, col_idx])

        ax_om.imshow(avg_om.astype(np.uint8))
        ax_omi.imshow(avg_omi.astype(np.uint8))

        ax_om.set_title(f"Made: {rlabel}", fontsize=8.1, fontweight="bold", color=COL_MADE, pad=3)
        ax_omi.set_title(f"Missed: {rlabel}", fontsize=8.1, fontweight="bold", color=COL_MISSED, pad=3)

        for a in (ax_om, ax_omi):
            a.set_xticks([])
            a.set_yticks([])
            for sp in a.spines.values():
                sp.set_visible(False)

        if col_idx == 0:
            add_panel_label(ax_om, "E", x=-0.18, y=1.04)
            add_panel_label(ax_omi, "F", x=-0.18, y=1.04)
            ax_om.set_ylabel("Outdoor Made\n(n = 3)", fontsize=8.5, fontweight="bold", color=COL_MADE)
            ax_omi.set_ylabel("Outdoor Missed\n(n = 7)", fontsize=8.5, fontweight="bold", color=COL_MISSED)

    # Column 5 (6th column) of Rows 4–5: Chronophotographic Stroboscopic Arc & Trajectory Difference
    ax_arc_m = fig.add_subplot(gs[4, 5])
    ax_arc_d = fig.add_subplot(gs[5, 5])

    # Stroboscopic minimum-intensity projection across flight frames shows all ball positions along the arc
    strobo_made = np.min(np.stack(made_seq_avgs, axis=0), axis=0).astype(np.uint8)
    traj_diff = np.clip(np.mean([np.abs(m - mi) for m, mi in zip(made_seq_avgs, miss_seq_avgs)], axis=0) * 3.8, 0, 255).astype(np.uint8)

    ax_arc_m.imshow(strobo_made)
    ax_arc_d.imshow(traj_diff)
    ax_arc_m.set_title("Stroboscopic Flight Arc", fontsize=8.1, fontweight="bold", color=COL_BLUE, pad=3)
    ax_arc_d.set_title("|Made - Missed| Arc Map", fontsize=8.1, fontweight="bold", color="#222222", pad=3)
    for a in (ax_arc_m, ax_arc_d):
        a.set_xticks([])
        a.set_yticks([])
        for sp in a.spines.values():
            sp.set_visible(False)

    save_pub_fig(fig, "fig7_averaged_movement_composites")


def main():
    with open(RESULTS_PATH) as f:
        res = json.load(f)
    generate_fig1(res)
    generate_fig2(res)
    generate_fig3(res)
    generate_fig4(res)
    generate_fig5(res)
    generate_fig6(res)
    generate_fig7(res)
    print("All 7 clean publication-grade figures generated successfully.")


if __name__ == "__main__":
    main()
