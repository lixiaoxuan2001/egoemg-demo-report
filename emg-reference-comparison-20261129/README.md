# Two 8-second EMG comparisons

This report compares two user-collected 8-second clips with the same labeled official left-hand EgoEMG reference window. Each plot shows eight channels for collected raw EMG, official raw EMG, and official filtered EMG, plus the official gesture-active annotation. Y-axis scales are independent for each signal panel.

## Selected data

- Recording A: left-1 reverse loose; centered 8-second window from its source MAT.
- Recording B: left-1 reverse tight; centered 8-second window from its source MAT.
- Official reference: `sess_20261016_161026`, left hand, samples `4000`–`20000` (2.000 s relative to the session start).
- Official gesture label: `Hand-Object/1-椰树牌椰汁`; `emg_valid` and `joint_angles_valid` are valid for 100% of this clip.

## Figures

![Recording A comparison](comparison_A.png)

![Recording B comparison](comparison_B.png)

Per-channel RMS and peak amplitude are in [`summary.csv`](summary.csv). Selection and label metadata are in [`manifest.json`](manifest.json).

## Summary

Median RMS across the eight channels (collected values converted assuming µV):

| Signal | Median RMS across 8 channels |
|---|---:|
| Recording A (assumed mV) | 1.32372 |
| Recording B (assumed mV) | 0.638043 |
| Official raw (mV) | 0.0501982 |
| Official filtered (mV) | 0.000279395 |

These RMS values are descriptive only. The collected MAT unit and gain are not confirmed, so absolute amplitude comparisons with official mV values are not calibrated.

## Method and limitations

- All windows are 8 seconds at nominal 2000 Hz. User MAT files provide `rawdata_save[N,8]` but omit sampling-rate and unit metadata. The 2 kHz rate follows the acquisition project's nominal rate; µV is the vendor-documented unit. Neither assumption was independently calibrated for these legacy exports. Collected values are converted from assumed µV to mV for display. Per-panel y-axis scales are independent, so the waveform panels compare morphology rather than calibrated amplitude.
- Official `emg_raw` and `emg_filtered` are the published 8-channel mV arrays. The selected official window requires continuous timestamps, one segment, `emg_valid`, active gesture, finite joint angles, and a valid joint-angle label.
- The user recordings and official session are independent and not time-synchronized. Plots use separate columns and relative time; they do not claim sample-by-sample alignment or channel electrode equivalence.
- The filename-derived loose/tight labels are descriptive metadata, not independent ground-truth annotations. Official gesture labels are shown only for the official reference.
- No raw MAT files or per-sample signal arrays are included in this report; only plots and per-channel summary statistics are generated.
