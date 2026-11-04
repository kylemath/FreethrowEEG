# Comprehensive Biostatistical, Spectral, Bayesian, and Biomechanical Calibration Report

**Manuscript:** *Toward Ecological Validity in Sport Neuroscience: Calibration of an Open-Source Portable EEG and Markerless Pose Estimation System During Basketball Free-Throw Shooting*  
**Authors:** Lukas Laskowski & Kyle E. Mathewson (University of Alberta)  

---

## 1. System Telemetry, Data Yield, and Inter-Shot Timing ($N = 140$ Attempted Free Throws)

| Session / Block | Platform Architecture | Attempted | Valid EEG | Excluded (Missed Cue) | Invalid (Buffer Freeze) | Capture Yield | Made / Valid (Accuracy %) | Active EEG Duration | Wall-Clock Duration | Consecutive ISI Mean ± SD (Median, IQR) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Session 1 (Pilot, 2025-04-02)** | Gen 1 Python / BrainFlow | 20 | 20 | 0 | 0 | **100.0%** | 9 / 20 (45.0%) *(Shots 6–20: 9/15 = 60.0%)* | 413.8 s (6.90 min) | 481.7 s (8.03 min) | 21.78 ± 8.35 s (18.66, 2.98 s) |
| **Session 2 — Block 1** | Gen 2 Web BLE / WebRTC | 40 | 3 | 0 | 37 | **7.5%** | 1 / 3 (33.3%) | 191.4 s (3.19 min) | 1501.2 s (25.02 min) | 42.63 ± 10.11 s (42.63, 7.15 s) |
| **Session 2 — Block 2** | Gen 2 Web BLE / WebRTC | 40 | 39 | 1 | 0 | **97.5%** | 17 / 39 (43.6%) | 1419.5 s (23.66 min) | 1420.7 s (23.68 min) | 34.13 ± 5.89 s (33.28, 4.73 s) |
| **Session 2 — Block 3** | Gen 2 Web BLE / WebRTC | 40 | 36 | 4 | 0 | **90.0%** | 16 / 36 (44.4%) | 1496.5 s (24.94 min) | 1497.8 s (24.96 min) | 37.05 ± 18.71 s (33.98, 7.90 s) |
| **Session 2 Total** | Gen 2 Web BLE / WebRTC | 120 | 78 | 5 | 37 | **65.0%** *(Blocks 2–3: 75/80 = 93.8%)* | 34 / 78 (43.6%) | 3107.5 s (51.79 min) | 4419.8 s (73.66 min) | 35.69 ± 13.34 s (33.75, 6.49 s) |
| **Combined Total** | Gen 1 + Gen 2 | **140** | **98** | **5** | **37** | **70.0%** | **43 / 98 (43.9%)** | **3521.3 s (58.69 min)** | **4901.5 s (81.69 min)** | — |

### Engineering Telemetry Note on Trial Attrition
- **Block 1 Buffer Saturation:** In Session 2 Block 1, the EEG recording sample counter stopped advancing after `sample_duration_sec = 191.44 s` (3.19 min, $49,008$ samples at 256 Hz) of a `1501.21 s` (25.02 min) wall-clock block, causing shots 4–40 ($37$ shots, two of which—shots 18 and 35—also had experimenter-noted missed cues) to have degenerate sample indices locked at the buffer ceiling.
- **Blocks 2 & 3 Operational Stability:** Once the browser buffer lifecycle was reset between blocks, EEG capture efficiency rose to **39/40 (97.5%)** in Block 2 (only Shot 34 excluded for a missed audio cue; `1419.52 s` EEG vs `1420.75 s` wall clock) and **36/40 (90.0%)** in Block 3 (Shots 8, 21, 22, 25 excluded for missed audio cues; `1496.53 s` EEG vs `1497.84 s` wall clock), achieving **75/80 (93.75%)** valid EEG capture across Blocks 2 and 3.

---

## 2. Behavioral Psychophysics (Streaks, Runs Test, Autocorrelation, & Hot-Hand Test)

| Dataset | $n$ | Made / Missed | Accuracy (95% Wilson CI) | Max Make / Miss Streak | Runs $R$ ($E[R]$, $Z$, $p$) | Lag-1 $r_1$ ($p$) | $P(\text{Make}_t \mid \text{Make}_{t-1})$ | $P(\text{Make}_t \mid \text{Miss}_{t-1})$ | Hot-Hand Fisher OR ($p$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Session 1 (All $n=20$)** | 20 | 9 / 11 | 45.0% ([25.8%, 65.8%]) | 4 / 5 | 11 (10.9, $Z=+0.05, p=0.963$) | -0.056 (0.821) | 44.4% | 50.0% | 0.80 (1.000) |
| **Session 1 (Post-Warmup $n=15$)** | 15 | 9 / 6 | 60.0% ([35.7%, 80.2%]) | 4 / 2 | 10 (8.2, $Z=+1.01, p=0.313$) | -0.344 (0.228) | 44.4% | 80.0% | 0.20 (0.301) |
| **Session 2 — Block 2 ($n=39$)** | 39 | 17 / 22 | 43.6% ([29.3%, 59.0%]) | 5 / 7 | 17 (20.2, $Z=-1.05, p=0.294$) | +0.136 (0.414) | 50.0% | 36.4% | 1.75 (0.511) |
| **Session 2 — Block 3 ($n=36$)** | 36 | 16 / 20 | 44.4% ([29.5%, 60.4%]) | 6 / 7 | 14 (18.8, $Z=-1.64, p=0.102$) | +0.248 (0.150) | 56.2% | 31.6% | 2.79 (0.182) |
| **Session 2 — All ($n=78$)** | 78 | 34 / 44 | 43.6% ([33.1%, 54.6%]) | 7 / 7 | 32 (39.4, $Z=-1.71, p=0.088$) | +0.181 (0.115) | 52.9% | 34.9% | 2.10 (0.164) |
| **Combined All Trials ($N=98$)** | 98 | 43 / 55 | 43.9% ([34.5%, 53.7%]) | 7 / 7 | 43 (49.3, $Z=-1.29, p=0.196$) | +0.123 (0.231) | 51.2% | 38.9% | 1.65 (0.304) |

---

## 3. Session 2 Pre-Shot Spectral Power & Bayesian Analysis ($n = 78$: 34 Made vs. 44 Missed)

| Band / Index | Made Mean ± SD ($\mu\text{V}^2$) | Missed Mean ± SD ($\mu\text{V}^2$) | Made Med (IQR) | Missed Med (IQR) | Welch $t$ ($df$, $p$) | Mann–Whitney $U$ ($p$, $r_{rb}$) | Perm $p$ | Cohen's $d$ [95% CI] | JZS Bayes Factor $BF_{01}$ ($BF_{10}$) | Log-Power (dB) $t$ ($p$, $BF_{01}$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Delta** | 1717.72 ± 2600.62 | 1137.97 ± 1577.85 | 681.51 (1265.24) | 660.86 (902.42) | +1.147 (51.3, 0.257) | 846 (0.326, +0.131) | 0.233 | +0.278 [-0.17, +0.73] | **2.40** (0.417) | +1.171 (0.245, 2.34) |
| **Theta** | 390.35 ± 426.19 | 279.54 ± 243.11 | 214.98 (243.73) | 221.30 (255.78) | +1.355 (49.3, 0.182) | 818 (0.484, +0.094) | 0.156 | +0.331 [-0.12, +0.78] | **1.92** (0.522) | +1.207 (0.232, 2.26) |
| **Alpha** | 105.94 ± 89.26 | 90.76 ± 69.55 | 75.66 (69.51) | 82.09 (102.69) | +0.818 (60.9, 0.416) | 789 (0.683, +0.055) | 0.404 | +0.193 [-0.26, +0.64] | **3.16** (0.316) | +0.859 (0.393, 3.07) |
| **Beta** | 84.73 ± 72.33 | 77.22 ± 63.24 | 57.91 (59.05) | 66.85 (74.53) | +0.480 (65.9, 0.633) | 766 (0.860, +0.024) | 0.624 | +0.112 [-0.34, +0.56] | **3.83** (0.261) | +0.666 (0.508, 3.49) |
| **Gamma** | 11.64 ± 9.99 | 10.89 ± 8.98 | 7.77 (7.93) | 8.78 (10.75) | +0.343 (67.0, 0.733) | 748 (1.000, +0.000) | 0.725 | +0.079 [-0.37, +0.53] | **4.02** (0.249) | +0.579 (0.564, 3.66) |
| **$\theta/\alpha$ Ratio** | 3.53 ± 1.25 | 3.24 ± 0.98 | 3.28 (1.55) | 3.03 (1.37) | +1.104 (60.9, 0.274) | 842 (0.346, +0.126) | 0.269 | +0.260 [-0.19, +0.71] | **2.50** (0.400) | +0.969 (0.336, 2.82) |

### Longitudinal Time-on-Task Spectral Drift Across Session 2 ($n = 78$, 51.8 min)

| Band / Index | Pearson $r$ vs Shot # ($p$) | Spearman $\rho$ vs Shot # ($p$) | Pearson $r$ vs Time ($p$) | Slope per Shot | Block 1 Mean ± SD ($n=3$) | Block 2 Mean ± SD ($n=39$) | Block 3 Mean ± SD ($n=36$) | Block 3 vs Block 2 Welch $t$ ($p$, $d$) | Kruskal–Wallis $H$ ($p$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Delta** | **+0.034** (0.7709) | **+0.291** (0.0098) | +0.020 (0.8647) | +3.091 | 52.34 ± 16.09 | 1426.79 ± 2376.28 | 1463.09 ± 1824.42 | +0.07 (0.9408, +0.02) | 10.67 (0.0048) |
| **Theta** | **+0.131** (0.2544) | **+0.356** (0.0014) | +0.112 (0.3304) | +1.945 | 29.89 ± 7.05 | 299.55 ± 361.73 | 383.32 ± 311.22 | +1.08 (0.2849, +0.25) | 13.44 (0.0012) |
| **Alpha** | **+0.307** (0.0063) | **+0.444** (0.0000) | +0.281 (0.0126) | +1.063 | 8.51 ± 0.58 | 79.71 ± 68.92 | 123.92 ± 81.69 | +2.52 (0.0140, +0.59) | 15.96 (0.0003) |
| **Beta** | **+0.325** (0.0037) | **+0.466** (0.0000) | +0.301 (0.0074) | +0.962 | 5.79 ± 0.96 | 62.18 ± 56.47 | 106.55 ± 69.76 | +3.01 (0.0037, +0.70) | 18.03 (0.0001) |
| **Gamma** | **+0.215** (0.0592) | **+0.404** (0.0002) | +0.189 (0.0972) | +0.089 | 1.16 ± 0.29 | 9.77 ± 9.58 | 13.61 ± 8.78 | +1.81 (0.0739, +0.42) | 15.26 (0.0005) |
| **$\theta/\alpha$ Ratio** | **-0.494** (0.0000) | **-0.470** (0.0000) | -0.483 (0.0000) | -0.024 | 3.56 ± 1.08 | 3.76 ± 1.30 | 2.93 ± 0.65 | -3.52 (0.0009, -0.79) | 7.93 (0.0189) |

---

## 4. Execution-Phase Artifact Surge (Artifact-to-Baseline Ratio, ABR) in Session 2 ($n = 78$)

| Band | Made Pre-Shot ($\mu\text{V}^2$) | Made Execution ($\mu\text{V}^2$) | Made ABR (% Surge, dB) | Missed Pre-Shot ($\mu\text{V}^2$) | Missed Execution ($\mu\text{V}^2$) | Missed ABR (% Surge, dB) | Combined ABR (% Surge, dB) | Execution vs Pre-Shot $t$ ($p$, $d$) | Exec Made vs Missed $t$ ($p$, $BF_{01}$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Delta** | 1717.7 ± 2600.6 | 15949.0 ± 12569.4 | **9.28x** (+828.5%, +9.68 dB) | 1138.0 ± 1577.9 | 18267.4 ± 14496.5 | **16.05x** (+1505.3%, +12.06 dB) | **12.41x** (+1140.9%, +10.94 dB) | +10.15 ($p=4.65e-16$, $d=+1.62$) | -0.76 (0.452, 3.30) |
| **Theta** | 390.4 ± 426.2 | 5694.0 ± 4012.2 | **14.59x** (+1358.7%, +11.64 dB) | 279.5 ± 243.1 | 6187.0 ± 4806.3 | **22.13x** (+2113.3%, +13.45 dB) | **18.22x** (+1721.6%, +12.60 dB) | +11.15 ($p=8.22e-18$, $d=+1.79$) | -0.49 (0.623, 3.80) |
| **Alpha** | 105.9 ± 89.3 | 2443.0 ± 1713.3 | **23.06x** (+2205.9%, +13.63 dB) | 90.8 ± 69.5 | 2932.9 ± 2974.1 | **32.31x** (+3131.4%, +15.09 dB) | **27.93x** (+2692.5%, +14.46 dB) | +9.25 ($p=3.85e-14$, $d=+1.48$) | -0.91 (0.364, 2.95) |
| **Beta** | 84.7 ± 72.3 | 650.6 ± 396.8 | **7.68x** (+667.9%, +8.85 dB) | 77.2 ± 63.2 | 761.2 ± 620.3 | **9.86x** (+885.8%, +9.94 dB) | **8.86x** (+785.8%, +9.47 dB) | +10.37 ($p=1.96e-16$, $d=+1.66$) | -0.96 (0.342, 2.85) |
| **Gamma** | 11.6 ± 10.0 | 68.8 ± 38.8 | **5.91x** (+491.2%, +7.72 dB) | 10.9 ± 9.0 | 81.0 ± 65.2 | **7.44x** (+643.8%, +8.71 dB) | **6.75x** (+574.8%, +8.29 dB) | +10.15 ($p=4.02e-16$, $d=+1.63$) | -1.03 (0.308, 2.68) |

---

## 5. Pilot Session 1 Spectral & ABR Summary ($n = 20$: 9 Made, 11 Missed; Post-Warmup Shots 6–20: 9 Made, 6 Missed)

| Band / Index | All 20 Made Mean ± SD | All 20 Missed Mean ± SD | All 20 Pre-Shot Welch $t$ ($p$, $d$, $BF_{01}$) | Shots 6–20 Pre-Shot Welch $t$ ($p$, $d$, $BF_{01}$) | All 20 During-Shot Mean ± SD | All 20 ABR Ratio (% Change, Paired $t$, $p$) | Longitudinal Drift $r$ ($p$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Delta ($\mu$V)** | 32.44 ± 12.47 | 44.13 ± 16.35 | -1.81 (0.087, -0.79, 0.83) | -1.14 (0.289, -0.66, 1.49) | 54.29 ± 20.80 | 1.40x (+39.7%, $t=+5.64, p=0.0000$) | -0.333 (0.1512) |
| **Theta ($\mu$V)** | 33.63 ± 12.72 | 44.64 ± 16.32 | -1.70 (0.107, -0.74, 0.95) | -0.89 (0.402, -0.51, 1.75) | 58.26 ± 19.94 | 1.47x (+46.8%, $t=+5.77, p=0.0000$) | -0.353 (0.1267) |
| **Alpha ($\mu$V)** | 33.89 ± 15.16 | 42.13 ± 18.91 | -1.08 (0.294, -0.48, 1.67) | -0.68 (0.516, -0.39, 1.94) | 54.41 ± 20.33 | 1.42x (+41.6%, $t=+4.52, p=0.0002$) | -0.238 (0.3130) |
| **Beta ($\mu$V)** | 29.48 ± 12.39 | 40.57 ± 12.81 | -1.96 (0.066, -0.88, 0.70) | -1.13 (0.283, -0.61, 1.49) | 48.48 ± 18.96 | 1.36x (+36.3%, $t=+5.11, p=0.0001$) | -0.409 (0.0730) |
| **Gamma ($\mu$V)** | 16.48 ± 6.82 | 24.77 ± 8.50 | -2.42 (0.026, -1.06, 0.38) | -1.30 (0.230, -0.74, 1.32) | 26.68 ± 10.40 | 1.27x (+26.8%, $t=+3.97, p=0.0008$) | -0.411 (0.0721) |
| **$\theta/\alpha$ Ratio** | 1.02 ± 0.10 | 1.10 ± 0.22 | -1.11 (0.284, -0.47, 1.63) | -0.40 (0.702, -0.23, 2.15) | 1.13 / 1.07 | — | -0.210 (0.3741) |

---

## 6. Statistical Power & Sample Size Calibration Benchmarks ($\alpha = 0.05$, Two-Tailed)

| Effect Size Benchmark | Cohen's $d$ | Power at Session 2 ($n=34$ vs $44$) | Required $N_{\text{trials}}$ per Condition (80% Power) | Total Clean Trials $2N$ (80% Power) | Required $N_{\text{trials}}$ per Condition (90% Power) | Total Clean Trials $2N$ (90% Power) | Paired / Within-Subject $N$ (80% / 90% Power) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Observed S2 Gamma ($d=0.079$)** | 0.079 | 6.4% | **2491** (2490.9) | **4982** | **3335** (3334.3) | **6670** | 1247 / 1669 |
| **Observed S2 Beta ($d=0.112$)** | 0.112 | 7.7% | **1264** (1263.6) | **2528** | **1692** (1691.3) | **3384** | 634 / 848 |
| **Small Benchmark ($d=0.150$)** | 0.150 | 9.9% | **699** (698.6) | **1398** | **935** (935.0) | **1870** | 351 / 469 |
| **Observed S2 Alpha ($d=0.193$)** | 0.193 | 13.3% | **423** (422.8) | **846** | **566** (565.7) | **1132** | 213 / 285 |
| **Observed S2 $\theta/\alpha$ ($d=0.197$)** | 0.197 | 13.6% | **406** (405.4) | **812** | **543** (542.5) | **1086** | 205 / 273 |
| **Small Benchmark ($d=0.200$)** | 0.200 | 13.9% | **394** (393.4) | **788** | **527** (526.3) | **1054** | 199 / 265 |
| **Target Theta Benchmark ($d=0.265$)** | 0.265 | 20.9% | **225** (224.5) | **450** | **301** (300.2) | **602** | 114 / 152 |
| **Observed S2 Delta ($d=0.278$)** | 0.278 | 22.5% | **204** (203.9) | **408** | **273** (272.7) | **546** | 104 / 138 |
| **Observed S2 Theta ($d=0.331$)** | 0.331 | 29.8% | **145** (144.5) | **290** | **194** (193.1) | **388** | 74 / 99 |
| **Target Gamma/Theta Benchmark ($d=0.333$)** | 0.333 | 30.2% | **143** (142.5) | **286** | **191** (190.5) | **382** | 73 / 97 |
| **Medium Benchmark ($d=0.500$)** | 0.500 | 58.0% | **64** (63.8) | **128** | **86** (85.0) | **172** | 34 / 44 |

---

## 7. Block 3 Markerless 3D Pose Kinematics Re-Analysis ($n = 36$ Total vs. $n = 25$ Canonical Release-Locked)

### Root-Cause Diagnosis of Single-Camera Tracking Outliers
- **Unconstrained Full-Window Apex Search (`pose_analysis.py` line 328):** `detect_release_from_full_window()` searched the entire 27-second trial window (`prep_start` to `shot_end`) for `np.argmax(wrist_smooth)`. In **25 of 36 shots** (14/16 Made [87.5%] and 11/20 Missed [55.0%]), the detector locked onto the true free-throw release (`len = 121` frames, `t = -2.0s` to `+2.0s`, release wrist height `0.518–0.575`, trunk lean `1.5°–4.6°`).
- **Post-Shot Rebound Retrieval Asymmetry:** In **11 of 36 shots** (2/16 Made [12.5%: Shots 63, 72] vs. 9/20 Missed [45.0%: Shots 47, 48, 51, 52, 57, 58, 60, 77, 78]; Fisher's exact $\text{OR} = 5.73, p = 0.0488$), chasing a missed rebound toward the camera during the post-shot/review window (+5.6 s to +30.5 s after `recording_start`) caused perspective foreshortening (`wrist_height` up to `1.175`) and frame-edge occlusion where MediaPipe wrapped `body_lean_angle` toward $180^\circ$ (up to $179.3^\circ$) and `knee_angle` down to $0.9^\circ$.

### Biomechanical Landmark Comparison: Raw ($n=36$), Despiked ($n=36$), and Canonical Release-Locked ($n=25$: 14 Made, 11 Missed)

| Biomechanical Feature | Raw $n=36$ Made vs Missed ($M \pm SD$) | Despiked $n=36$ Made vs Missed ($M \pm SD$) | Despiked $n=36$ SD Ratio Miss/Made (Levene $p$) | Canonical $n=25$ Made ($n=14$) | Canonical $n=25$ Missed ($n=11$) | Canonical Welch $t$ ($p$, Cohen's $d$) | Canonical Mann–Whitney $U$ ($p$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Dip Min Knee Angle (°) | 162.67±3.87 vs 150.36±40.40 | 162.67±3.87 vs 161.20±6.98 | 1.81x (0.471) | 161.73 ± 2.42 | 162.54 ± 1.56 | **-1.01** (0.3226, $d=-0.39$) | 63 (0.4599) |
| Dip Min Elbow Angle (°) | 58.26±30.12 vs 57.29±32.48 | 58.26±30.12 vs 59.80±29.38 | 0.98x (0.637) | 48.05 ± 2.03 | 47.76 ± 3.43 | **+0.24** (0.8115, $d=+0.10$) | 87 (0.6030) |
| Dip Min Wrist Height (norm) | 0.36±0.02 vs 0.40±0.12 | 0.36±0.02 vs 0.40±0.11 | 6.01x (0.039) | 0.36 ± 0.01 | 0.36 ± 0.01 | **-0.40** (0.6950, $d=-0.15$) | 69 (0.6814) |
| Dip Min CoM Height (norm) | 0.28±0.09 vs 0.34±0.13 | 0.27±0.04 vs 0.29±0.06 | 1.34x (0.343) | 0.26 ± 0.01 | 0.26 ± 0.01 | **-1.16** (0.2582, $d=-0.45$) | 47 (0.1063) |
| Dip Initiation Time $t_{\text{dip}}$ (s) | -0.41±0.16 vs -0.93±2.63 | -0.44±0.11 vs -0.43±0.18 | 1.63x (0.371) | -0.47 ± 0.06 | -0.47 ± 0.04 | **+0.28** (0.7826, $d=+0.11$) | 80 (0.8893) |
| Release Elbow Angle (°) | 93.79±28.42 vs 113.63±32.56 | 100.80±18.63 vs 113.63±32.56 | 1.75x (0.156) | 95.54 ± 11.26 | 94.42 ± 8.35 | **+0.29** (0.7775, $d=+0.11$) | 80 (0.8911) |
| Release Shoulder Angle (°) | 100.61±27.08 vs 73.68±47.59 | 92.96±24.99 vs 73.68±47.59 | 1.90x (0.051) | 101.45 ± 9.36 | 99.50 ± 6.31 | **+0.62** (0.5415, $d=+0.24$) | 87 (0.6030) |
| Release Knee Angle (°) | 167.02±11.89 vs 167.32±7.44 | 170.38±2.45 vs 167.32±7.44 | 3.03x (0.063) | 169.59 ± 1.24 | 168.43 ± 1.76 | **+1.84** (0.0823, $d=+0.77$) | 108 (0.0950) |
| Release Wrist Height (norm) | 0.57±0.08 vs 0.66±0.18 | 0.53±0.07 vs 0.60±0.07 | 1.01x (0.156) | 0.54 ± 0.02 | 0.54 ± 0.01 | **+0.36** (0.7251, $d=+0.14$) | 84 (0.7220) |
| Release Trunk Lean (°) | 13.30±42.35 vs 20.88±44.22 | 2.56±1.15 vs 5.38±5.87 | 5.10x (0.057) | 2.87 ± 0.84 | 3.09 ± 1.04 | **-0.57** (0.5733, $d=-0.24$) | 70 (0.7220) |
| **Dip-to-Release Knee Excursion $\Delta\theta_{\text{knee}}$ (°)** | 4.35±14.98 vs 16.11±37.24 | 7.71±2.56 vs 5.27±7.35 | 2.88x (0.142) | 7.86 ± 2.15 | 5.90 ± 1.55 | **+2.66** (0.0141, $d=+1.03$) | 120 (0.0200) |
| Dip-to-Follow-Through Knee Excursion (°) | 11.60±3.55 vs 23.65±40.17 | 11.60±3.55 vs 12.65±6.07 | 1.71x (0.533) | 12.27 ± 2.88 | 10.37 ± 2.31 | **+1.84** (0.0790, $d=+0.72$) | 110 (0.0752) |
| Peak Elbow Angular Velocity (°/s) | 901.85±315.51 vs 918.79±403.55 | 787.39±238.40 vs 912.17±390.96 | 1.64x (0.315) | 866.34 ± 96.11 | 888.96 ± 64.48 | **-0.70** (0.4898, $d=-0.27$) | 69 (0.6814) |
| Peak Shoulder Angular Velocity (°/s) | 733.90±472.08 vs 587.54±266.28 | 654.21±215.89 vs 587.54±266.28 | 1.23x (0.443) | 666.07 ± 103.16 | 674.65 ± 77.33 | **-0.24** (0.8142, $d=-0.09$) | 79 (0.9346) |
| **Peak Knee Extension Velocity $\dot{\theta}_{\text{knee}}$ (°/s)** | 85.51±54.01 vs 246.66±516.56 | 85.51±54.01 vs 98.53±71.03 | 1.32x (0.293) | 76.82 ± 17.17 | 58.78 ± 17.18 | **+2.61** (0.0162, $d=+1.05$) | 120 (0.0200) |
| Follow-Through Peak Elbow (°) | 157.36±5.67 vs 156.08±16.58 | 157.36±5.67 vs 156.08±16.58 | 2.92x (0.067) | 156.48 ± 4.84 | 156.42 ± 3.00 | **+0.04** (0.9708, $d=+0.01$) | 74 (0.8911) |
| Follow-Through Peak Shoulder (°) | 137.08±30.78 vs 104.40±56.93 | 133.56±30.29 vs 102.97±55.48 | 1.83x (0.071) | 142.93 ± 3.91 | 142.24 ± 2.53 | **+0.53** (0.5983, $d=+0.20$) | 90 (0.4938) |
| Follow-Through Peak Knee (°) | 174.27±2.02 vs 174.43±3.24 | 174.27±2.02 vs 174.26±3.01 | 1.48x (0.239) | 174.00 ± 1.99 | 172.90 ± 1.23 | **+1.70** (0.1042, $d=+0.65$) | 102 (0.1798) |
| Follow-Through Peak Wrist Height | 0.67±0.10 vs 0.75±0.21 | 0.64±0.02 vs 0.66±0.03 | 1.43x (0.182) | 0.64 ± 0.01 | 0.64 ± 0.01 | **-0.44** (0.6618, $d=-0.17$) | 68 (0.6417) |
| Whole-Epoch Peak Trunk Lean (°) | 18.72±42.84 vs 31.51±53.34 | 8.06±1.27 vs 10.72±4.81 | 3.80x (0.009) | 7.76 ± 0.91 | 7.58 ± 1.42 | **+0.37** (0.7146, $d=+0.16$) | 81 (0.8480) |

### Multivariate Classification & Cross-Modal Brain–Body Coupling (Canonical $n=25$)
- **Univariate ROC AUC for Shot Success:** Dip-to-Release Knee Excursion $\Delta\theta_{\text{knee}}$ $\text{AUC} = 0.779$; Peak Knee Extension Velocity $\dot{\theta}_{\text{knee}}$ $\text{AUC} = 0.779$; Release Knee Angle $\text{AUC} = 0.701$; Pre-Shot Theta $\text{AUC} = 0.526$.
- **Multivariate L2-Logistic Regression:** Kinematics-only in-sample $\text{AUC} = 0.844$ (LOOCV $\text{AUC} = 0.727$); EEG-only in-sample $\text{AUC} = 0.623$; Combined Brain–Body in-sample $\text{AUC} = 0.890$.
- **Significant Cross-Modal Brain–Body Correlations ($n = 25$):**
  - Pre-shot **delta** vs. **t_motion_start_sec**: Pearson $r = +0.411$ ($p = 0.0412$), Spearman $\rho = +0.444$ ($p = 0.0263$).
  - Pre-shot **theta** vs. **rel_wrist_h**: Pearson $r = -0.460$ ($p = 0.0208$), Spearman $\rho = -0.210$ ($p = 0.3137$).
  - Pre-shot **theta** vs. **t_motion_start_sec**: Pearson $r = +0.414$ ($p = 0.0397$), Spearman $\rho = +0.131$ ($p = 0.5323$).
  - Pre-shot **alpha** vs. **rel_wrist_h**: Pearson $r = -0.484$ ($p = 0.0142$), Spearman $\rho = -0.430$ ($p = 0.0319$).
  - Pre-shot **alpha** vs. **t_motion_start_sec**: Pearson $r = +0.458$ ($p = 0.0212$), Spearman $\rho = +0.201$ ($p = 0.3361$).
  - Pre-shot **beta** vs. **rel_wrist_h**: Pearson $r = -0.455$ ($p = 0.0224$), Spearman $\rho = -0.415$ ($p = 0.0389$).
  - Pre-shot **beta** vs. **t_motion_start_sec**: Pearson $r = +0.427$ ($p = 0.0333$), Spearman $\rho = +0.264$ ($p = 0.2014$).
  - Pre-shot **beta** vs. **rel_shoulder_deg**: Pearson $r = -0.420$ ($p = 0.0368$), Spearman $\rho = -0.198$ ($p = 0.3416$).
  - Pre-shot **gamma** vs. **rel_wrist_h**: Pearson $r = -0.488$ ($p = 0.0134$), Spearman $\rho = -0.420$ ($p = 0.0366$).
  - Pre-shot **gamma** vs. **t_motion_start_sec**: Pearson $r = +0.399$ ($p = 0.0483$), Spearman $\rho = +0.243$ ($p = 0.2419$).
  - Pre-shot **gamma** vs. **rel_shoulder_deg**: Pearson $r = -0.452$ ($p = 0.0234$), Spearman $\rho = -0.118$ ($p = 0.5753$).
