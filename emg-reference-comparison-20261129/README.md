# Two 8-second EMG comparisons

This report compares two user-collected 8-second clips with the same labeled official left-hand EgoEMG reference window. Each collected clip, official raw signal, and official filtered signal is independently 8 seconds. Each plot shows all eight channels and the official gesture-active annotation. Y-axis scales are independent for each signal panel.

## Selected data

- Recording A: left-1 reverse loose; selected 8-second window begins at sample 22400 (11.200 s in its source MAT).
- Recording B: left-1 reverse tight; selected 8-second window begins at sample 23200 (11.600 s in its source MAT).
- Official reference: `sess_20261016_161026`, left hand, samples `492000`–`508000` (246.005 s relative to the session start).
- Official gesture label: `Hand-Object/1-椰树牌椰汁`; `emg_valid` and `joint_angles_valid` are valid for 100% of this clip.

## Figures

![Recording A comparison](comparison_A.png)

![Recording B comparison](comparison_B.png)

Per-channel RMS and peak amplitude are in [`summary.csv`](summary.csv). Selection and label metadata are in [`manifest.json`](manifest.json).

## Summary

Median RMS across the eight channels (native collected values and official mV are intentionally not cross-compared):

| Signal | Median RMS across 8 channels |
|---|---:|
| Recording A (rawdata value; unit unknown) | 1323.73 |
| Recording B (rawdata value; unit unknown) | 1116.38 |
| Official raw (mV) | 0.0477028 |
| Official filtered (mV) | 0.000524928 |

These RMS values are descriptive only. Collected and official values have different unit certainty and must not be interpreted as calibrated absolute-amplitude comparisons.

## Channel activity timing diagnostic

| Clip | 100 ms RMS envelope peak-time range (s) | Peak spread (s) | Median pairwise log-envelope correlation |
|---|---:|---:|---:|
| Recording A | 5.85–6.05 | 0.20 | 0.993 |
| Recording B | 5.55–7.55 | 2.00 | 0.986 |

Peak times describe each channel's 100 ms RMS envelope within the selected window, not sample-accurate onset times. Correlated envelopes can reflect shared muscle activity or common motion/electrode artifact. Because the legacy MAT files have no per-channel timestamps, these values do not verify hardware synchronization.

## Method and limitations

- All windows are individually 8 seconds at nominal 2000 Hz. The collected MAT files provide `rawdata_save[N,8]` and `accV`, but omit sample-rate, per-channel timestamps, and unit fields. The acquisition project documents a nominal 2 kHz rate and a vendor µV convention; the physical gain/unit scale is not independently calibrated. Collected samples are retained unchanged and shown as rawdata values of unknown physical unit.
- Collected windows are selected by the highest clipped mean log multi-channel 100 ms RMS ratio across sliding 8-second windows. This favors sustained activity across the window and caps the pooled envelope at its full-recording 95th percentile so one extreme transient cannot dominate. All eight channels use the same selected row-index slice; no channel-specific shifts are applied.
- Official `emg_raw` and `emg_filtered` are the published 8-channel mV arrays. The official window is selected for stronger filtered activity among 8-second windows with continuous timestamps, one segment, `emg_valid`, active gesture, finite joint angles, and a valid joint-angle label. Raw, filtered, and labels share that exact sample interval.
- The plotted common sample axis verifies software slicing only. Legacy collected files do not contain per-channel timestamps, so hardware-level synchronization cannot be independently verified. The user recordings and official session are independent and not time-synchronized; there is no sample-by-sample alignment or electrode-equivalence claim.
- The filename-derived loose/tight labels are descriptive metadata, not independent ground-truth annotations. Official gesture labels are shown only for the official reference.
- No raw MAT files or per-sample signal arrays are included in this report; only plots and per-channel summary statistics are generated.
