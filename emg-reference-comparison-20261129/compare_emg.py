#!/usr/bin/env python3
"""Compare two collected 8-second EMG clips with one labeled official clip."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np
from scipy.io import loadmat

FS_USER = 2000
DURATION_S = 8
CHANNELS = 8
ENVELOPE_BIN_S = 0.1
WINDOW_STEP_S = 0.25


def read_mat(path: Path) -> np.ndarray:
    mat = loadmat(path)
    data = np.asarray(mat.get("rawdata_save"))
    if data.ndim != 2 or data.shape[1] != CHANNELS or not np.isfinite(data).all():
        raise ValueError(f"Expected finite rawdata_save[N,8] in {path.name}")
    return data.astype(np.float64, copy=False)


def memmap_array(session_dir: Path, spec: dict) -> np.ndarray:
    return np.memmap(
        session_dir / spec["path"], mode="r", dtype=spec["dtype"],
        shape=tuple(spec["shape"]),
    )


def channel_activity_envelope(values: np.ndarray, fs: int) -> np.ndarray:
    bin_samples = int(round(fs * ENVELOPE_BIN_S))
    usable = len(values) // bin_samples * bin_samples
    frames = values[:usable].reshape(-1, bin_samples, CHANNELS)
    centered = frames - np.mean(frames, axis=1, keepdims=True)
    return np.sqrt(np.mean(centered ** 2, axis=1))


def activity_envelope(values: np.ndarray, fs: int) -> np.ndarray:
    envelope = channel_activity_envelope(values, fs)
    baseline = np.maximum(np.percentile(envelope, 20, axis=0), np.finfo(float).eps)
    return np.mean(np.log1p(envelope / baseline), axis=1)


def select_active_window(values: np.ndarray, fs: int, length: int) -> dict:
    pooled = activity_envelope(values, fs)
    width = int(round(DURATION_S / ENVELOPE_BIN_S))
    step = max(1, int(round(WINDOW_STEP_S / ENVELOPE_BIN_S)))
    cap = float(np.percentile(pooled, 95))
    threshold = float(np.percentile(pooled, 70))
    starts = range(0, len(pooled) - width + 1, step)
    candidates = []
    for frame_start in starts:
        window = pooled[frame_start:frame_start + width]
        score = float(np.mean(np.minimum(window, cap)))
        occupancy = float(np.mean(window > threshold))
        candidates.append((score, occupancy, frame_start))
    if not candidates:
        raise ValueError("Recording is shorter than an 8-second analysis window")
    score, occupancy, frame_start = max(candidates)
    start = int(round(frame_start * ENVELOPE_BIN_S * fs))
    start = min(start, len(values) - length)
    channel_envelope = channel_activity_envelope(values[start:start + length], fs)
    peak_bins = np.argmax(channel_envelope, axis=0)
    peak_times = np.round(peak_bins * ENVELOPE_BIN_S + ENVELOPE_BIN_S / 2, 2).tolist()
    correlations = np.corrcoef(np.log1p(channel_envelope), rowvar=False)
    pairwise = correlations[np.triu_indices(CHANNELS, 1)]
    return {
        "start_sample": start,
        "score": score,
        "active_bin_fraction": occupancy,
        "channel_envelope_peak_times_s": [float(value) for value in peak_times],
        "channel_envelope_peak_spread_s": round(float(np.ptp(peak_times)), 2),
        "median_pairwise_log_envelope_correlation": float(np.median(pairwise)),
    }


def official_window(root: Path, session_id: str, length: int):
    dataset = json.loads((root / "dataset.json").read_text(encoding="utf-8"))
    entry = next((item for item in dataset["sessions"] if item["session_id"] == session_id), None)
    if entry is None:
        raise ValueError(f"Session not found in official dataset: {session_id}")
    manifest_path = root / entry["path"]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    hand = manifest["hands"]["left"]
    arrays = hand["arrays"]
    fs = int(hand["filter"]["fs_hz"])
    if fs != FS_USER:
        raise ValueError(f"Expected 2000 Hz official EMG, got {fs}")
    session_dir = manifest_path.parent

    raw = memmap_array(session_dir, arrays["emg_raw"])
    filtered = memmap_array(session_dir, arrays["emg_filtered"])
    emg_valid = memmap_array(session_dir, arrays["emg_valid"]).astype(bool)
    gesture_class = memmap_array(session_dir, arrays["gesture_class"])
    gesture_active = memmap_array(session_dir, arrays["gesture_active"]).astype(bool)
    label_key = "joint_angles_valid" if "joint_angles_valid" in arrays else "label_valid"
    label_valid = memmap_array(session_dir, arrays[label_key]).astype(bool)
    timestamps = memmap_array(session_dir, arrays["timestamps"])
    segment_id = memmap_array(session_dir, arrays["segment_id"]) if "segment_id" in arrays else None
    joint_angles = memmap_array(session_dir, arrays["joint_angles"]) if "joint_angles" in arrays else None

    n = len(raw)
    margin = 2 * fs
    step = fs // 2
    candidates = []
    envelope = activity_envelope(np.asarray(filtered), fs)
    envelope_width = int(round(DURATION_S / ENVELOPE_BIN_S))
    envelope_cap = float(np.percentile(envelope, 95))
    envelope_threshold = float(np.percentile(envelope, 70))
    for start in range(margin, n - length - margin + 1, step):
        sl = slice(start, start + length)
        if not emg_valid[sl].all() or not label_valid[sl].all() or not gesture_active[sl].all():
            continue
        if joint_angles is not None and not np.isfinite(joint_angles[sl]).all():
            continue
        ids = np.unique(gesture_class[sl])
        if ids.size != 1 or ids[0] < 0:
            continue
        if segment_id is not None and np.unique(segment_id[sl]).size != 1:
            continue
        diffs = np.diff(timestamps[sl])
        if len(diffs) != length - 1 or np.median(diffs) not in range(400, 601) or np.max(diffs) > 1000:
            continue
        frame_start = int(round(start / fs / ENVELOPE_BIN_S))
        frame_stop = frame_start + envelope_width
        if frame_stop > len(envelope):
            continue
        frame_activity = envelope[frame_start:frame_stop]
        score = float(np.mean(np.minimum(frame_activity, envelope_cap)))
        occupancy = float(np.mean(frame_activity > envelope_threshold))
        candidates.append((score, occupancy, start, int(ids[0]), float(np.median(diffs))))
    if not candidates:
        raise ValueError("No 8-second official window has continuous valid EMG and labels")

    score, occupancy, start, class_id, dt_us = max(candidates)
    stop = start + length
    labels = dataset["gesture_classes"]
    class_name = labels[class_id] if class_id < len(labels) else str(class_id)
    return {
        "raw": np.asarray(raw[start:stop], dtype=np.float64),
        "filtered": np.asarray(filtered[start:stop], dtype=np.float64),
        "emg_valid": np.asarray(emg_valid[start:stop]),
        "label_valid": np.asarray(label_valid[start:stop]),
        "gesture_active": np.asarray(gesture_active[start:stop]),
        "gesture_class": np.asarray(gesture_class[start:stop]),
        "class_name": class_name,
        "label_key": label_key,
        "start_sample": start,
        "start_time_s": float((timestamps[start] - timestamps[0]) / 1_000_000),
        "median_dt_us": dt_us,
        "selection_score": score,
        "active_bin_fraction": occupancy,
        "filter": hand["filter"],
        "session_id": session_id,
    }


def plot_comparison(recording_id: str, user_label: str, user_values: np.ndarray,
                    official: dict, out: Path) -> None:
    official_raw = official["raw"]
    official_filtered = official["filtered"]
    t = np.arange(len(user_values), dtype=np.float64) / FS_USER
    full_label = official["class_name"]
    if not full_label.isascii():
        left, _, right = full_label.partition("/")
        short_label = f"{left}/{right.split('-', 1)[0]}"
    else:
        short_label = full_label
    columns = [
        (user_values, "Collected raw (native unit unknown)", "rawdata value", "#198577"),
        (official_raw, "Official raw", "mV", "#557a9e"),
        (official_filtered, "Official filtered", "mV", "#c36b4d"),
    ]
    fig = plt.figure(figsize=(18, 16), layout="constrained")
    grid = GridSpec(9, 3, figure=fig, height_ratios=[1] * 8 + [0.38], hspace=0.12, wspace=0.16)
    axes = [[fig.add_subplot(grid[row, col]) for col in range(3)] for row in range(CHANNELS)]
    label_ax = fig.add_subplot(grid[8, :])

    for ch in range(CHANNELS):
        for col, (values, title, unit, color) in enumerate(columns):
            ax = axes[ch][col]
            ax.plot(t, values[:, ch], color=color, linewidth=0.35, rasterized=True)
            limit = max(float(np.max(np.abs(values[:, ch]))) * 1.05, 1e-8)
            ax.set_ylim(-limit, limit)
            ax.grid(alpha=0.16, linewidth=0.45)
            ax.spines[["top", "right"]].set_visible(False)
            if col == 0:
                ax.set_ylabel(f"CH {ch + 1}\n({unit})")
            if ch == 0:
                ax.set_title(title, fontsize=11)
            if ch == CHANNELS - 1:
                ax.set_xlabel("Relative time (s)")
            else:
                ax.tick_params(labelbottom=False)

    active = official["gesture_active"].astype(bool)
    label_valid = official["label_valid"].astype(bool)
    label_ax.fill_between(t, 0, active.astype(float), where=label_valid,
                          step="post", color="#3f9b73", alpha=0.75)
    label_ax.fill_between(t, 0, 1, where=~label_valid, step="post",
                          color="#d58b34", alpha=0.6)
    label_ax.set_xlim(0, DURATION_S)
    label_ax.set_ylim(0, 1.15)
    label_ax.set_yticks([0, 1], ["inactive", "active"])
    label_ax.set_xlabel("Official gesture-active annotation; amber marks invalid joint labels")
    label_ax.grid(axis="x", alpha=0.16)
    label_ax.spines[["top", "right", "left"]].set_visible(False)
    fig.suptitle(
        f"{recording_id}: {user_label} vs official left-hand EMG\n"
        f"Each signal: 8 seconds · official label: {short_label} · independent scales",
        fontsize=14,
    )
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--file-a", required=True)
    parser.add_argument("--file-b", required=True)
    parser.add_argument("--official-root", type=Path, required=True)
    parser.add_argument("--session", default="sess_20261016_161026")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    out = args.output_dir
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {out}")
    if not args.input_dir.is_dir() or not args.official_root.is_dir():
        raise FileNotFoundError("Input or official dataset directory does not exist")

    length = FS_USER * DURATION_S
    official = official_window(args.official_root, args.session, length)
    files = [args.input_dir / args.file_a, args.input_dir / args.file_b]
    labels = ["left-1 reverse loose", "left-1 reverse tight"]
    recordings = []
    for recording_id, label, path in zip(("A", "B"), labels, files):
        values = read_mat(path)
        if len(values) < length:
            raise ValueError(f"Recording shorter than 8 seconds: {path.name}")
        selected = select_active_window(values, FS_USER, length)
        start = selected["start_sample"]
        selected_values = values[start:start + length]
        recordings.append((recording_id, label, selected_values, selected))

    out.mkdir(parents=True)
    metrics_path = out / "summary.csv"
    summary_rows = []
    with metrics_path.open("w", newline="", encoding="utf-8") as stream:
        fields = ["source_id", "variant", "channel", "unit", "rms", "peak_abs",
                  "n_samples", "duration_s", "source_start_sample"]
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        sources = [(rid, "collected_raw", data, selection["start_sample"], "rawdata value (unit unknown)")
                   for rid, _, data, selection in recordings]
        sources += [
            ("official", "official_raw", official["raw"], official["start_sample"], "mV"),
            ("official", "official_filtered", official["filtered"], official["start_sample"], "mV"),
        ]
        for source_id, variant, data, start, unit in sources:
            for ch in range(CHANNELS):
                row = {
                    "source_id": source_id, "variant": variant, "channel": ch + 1,
                    "unit": unit,
                    "rms": f"{np.sqrt(np.mean(data[:, ch] ** 2)):.8g}",
                    "peak_abs": f"{np.max(np.abs(data[:, ch])):.8g}",
                    "n_samples": len(data), "duration_s": DURATION_S,
                    "source_start_sample": start,
                }
                summary_rows.append(row)
                writer.writerow(row)

    for recording_id, label, values, _ in recordings:
        plot_comparison(
            recording_id, label, values, official,
            out / f"comparison_{recording_id}.png",
        )

    manifest = {
        "duration_s": DURATION_S,
        "nominal_sample_rate_hz": FS_USER,
        "channels": CHANNELS,
        "collected_unit": "rawdata_save values retained unchanged; physical unit and gain not independently verified",
        "collected_sample_rate_assumption": "2000 Hz; legacy MAT exports contain no fs_hz field",
        "collected_channel_alignment": {
            "method": "all eight channels use the same row-index slice and common nominal 2000 Hz time axis",
            "per_channel_time_shift_applied": False,
            "hardware_channel_synchronization_verified": False,
            "source_timestamp_fields": [],
        },
        "collected_selection": {
            "method": "maximize clipped mean log multi-channel 100 ms RMS ratio over an 8-second sliding window",
            "window_step_s": WINDOW_STEP_S,
            "single_transient_robustness": "pooled activity capped at the full-recording 95th percentile",
        },
        "collected_window_diagnostics": [
            {
                "recording_id": rid,
                "channel_envelope_peak_times_s": selection["channel_envelope_peak_times_s"],
                "channel_envelope_peak_spread_s": selection["channel_envelope_peak_spread_s"],
                "median_pairwise_log_envelope_correlation": selection["median_pairwise_log_envelope_correlation"],
            }
            for rid, _, _, selection in recordings
        ],
        "official_session_id": official["session_id"],
        "official_hand": "left",
        "official_start_sample": official["start_sample"],
        "official_start_time_s": official["start_time_s"],
        "official_selection_method": "highest clipped mean 100 ms filtered-EMG activity among continuous valid active labeled 8-second windows",
        "official_selection_score": official["selection_score"],
        "official_active_bin_fraction": official["active_bin_fraction"],
        "official_timestamp_median_interval_us": official["median_dt_us"],
        "official_annotation": {
            "gesture_class": official["class_name"],
            "gesture_active_fraction": float(official["gesture_active"].mean()),
            "emg_valid_fraction": float(official["emg_valid"].mean()),
            "label_valid_field": official["label_key"],
            "label_valid_fraction": float(official["label_valid"].mean()),
        },
        "official_filter": official["filter"],
        "sample_arrays_exported": False,
        "source_filenames_exported": False,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    median_rms = {}
    for source_id, variant in (("A", "collected_raw"), ("B", "collected_raw"),
                               ("official", "official_raw"), ("official", "official_filtered")):
        values = [float(row["rms"]) for row in summary_rows
                  if row["source_id"] == source_id and row["variant"] == variant]
        median_rms[(source_id, variant)] = float(np.median(values))
    rms_a = median_rms[("A", "collected_raw")]
    rms_b = median_rms[("B", "collected_raw")]
    rms_official_raw = median_rms[("official", "official_raw")]
    rms_official_filtered = median_rms[("official", "official_filtered")]
    rms_table = "\n".join([
        "| Signal | Median RMS across 8 channels |",
        "|---|---:|",
        f"| Recording A (rawdata value; unit unknown) | {rms_a:.6g} |",
        f"| Recording B (rawdata value; unit unknown) | {rms_b:.6g} |",
        f"| Official raw (mV) | {rms_official_raw:.6g} |",
        f"| Official filtered (mV) | {rms_official_filtered:.6g} |",
    ])
    timing_table = "\n".join([
        "| Clip | 100 ms RMS envelope peak-time range (s) | Peak spread (s) | Median pairwise log-envelope correlation |",
        "|---|---:|---:|---:|",
        *[
            f"| Recording {rid} | "
            f"{min(selection['channel_envelope_peak_times_s']):.2f}–"
            f"{max(selection['channel_envelope_peak_times_s']):.2f} | "
            f"{selection['channel_envelope_peak_spread_s']:.2f} | "
            f"{selection['median_pairwise_log_envelope_correlation']:.3f} |"
            for rid, _, _, selection in recordings
        ],
    ])

    report = f"""# Two 8-second EMG comparisons

This report compares two user-collected 8-second clips with the same labeled official left-hand EgoEMG reference window. Each collected clip, official raw signal, and official filtered signal is independently 8 seconds. Each plot shows all eight channels and the official gesture-active annotation. Y-axis scales are independent for each signal panel.

## Selected data

- Recording A: left-1 reverse loose; selected 8-second window begins at sample {recordings[0][3]['start_sample']} ({recordings[0][3]['start_sample'] / FS_USER:.3f} s in its source MAT).
- Recording B: left-1 reverse tight; selected 8-second window begins at sample {recordings[1][3]['start_sample']} ({recordings[1][3]['start_sample'] / FS_USER:.3f} s in its source MAT).
- Official reference: `{official['session_id']}`, left hand, samples `{official['start_sample']}`–`{official['start_sample'] + length}` ({official['start_time_s']:.3f} s relative to the session start).
- Official gesture label: `{official['class_name']}`; `emg_valid` and `{official['label_key']}` are valid for 100% of this clip.

## Figures

![Recording A comparison](comparison_A.png)

![Recording B comparison](comparison_B.png)

Per-channel RMS and peak amplitude are in [`summary.csv`](summary.csv). Selection and label metadata are in [`manifest.json`](manifest.json).

## Summary

Median RMS across the eight channels (native collected values and official mV are intentionally not cross-compared):

{rms_table}

These RMS values are descriptive only. Collected and official values have different unit certainty and must not be interpreted as calibrated absolute-amplitude comparisons.

## Channel activity timing diagnostic

{timing_table}

Peak times describe each channel's 100 ms RMS envelope within the selected window, not sample-accurate onset times. Correlated envelopes can reflect shared muscle activity or common motion/electrode artifact. Because the legacy MAT files have no per-channel timestamps, these values do not verify hardware synchronization.

## Method and limitations

- All windows are individually 8 seconds at nominal 2000 Hz. The collected MAT files provide `rawdata_save[N,8]` and `accV`, but omit sample-rate, per-channel timestamps, and unit fields. The acquisition project documents a nominal 2 kHz rate and a vendor µV convention; the physical gain/unit scale is not independently calibrated. Collected samples are retained unchanged and shown as rawdata values of unknown physical unit.
- Collected windows are selected by the highest clipped mean log multi-channel 100 ms RMS ratio across sliding 8-second windows. This favors sustained activity across the window and caps the pooled envelope at its full-recording 95th percentile so one extreme transient cannot dominate. All eight channels use the same selected row-index slice; no channel-specific shifts are applied.
- Official `emg_raw` and `emg_filtered` are the published 8-channel mV arrays. The official window is selected for stronger filtered activity among 8-second windows with continuous timestamps, one segment, `emg_valid`, active gesture, finite joint angles, and a valid joint-angle label. Raw, filtered, and labels share that exact sample interval.
- The plotted common sample axis verifies software slicing only. Legacy collected files do not contain per-channel timestamps, so hardware-level synchronization cannot be independently verified. The user recordings and official session are independent and not time-synchronized; there is no sample-by-sample alignment or electrode-equivalence claim.
- The filename-derived loose/tight labels are descriptive metadata, not independent ground-truth annotations. Official gesture labels are shown only for the official reference.
- No raw MAT files or per-sample signal arrays are included in this report; only plots and per-channel summary statistics are generated.
"""
    (out / "README.md").write_text(report, encoding="utf-8")
    print(json.dumps({"output": str(out), "official_label": official["class_name"],
                      "official_start_sample": official["start_sample"],
                      "recordings": [{"id": rid, "start_sample": selection["start_sample"],
                                      "n_samples": length, "selection_score": selection["score"],
                                      "active_bin_fraction": selection["active_bin_fraction"],
                                      "channel_envelope_peak_times_s": selection["channel_envelope_peak_times_s"],
                                      "channel_envelope_peak_spread_s": selection["channel_envelope_peak_spread_s"],
                                      "median_pairwise_log_envelope_correlation": selection["median_pairwise_log_envelope_correlation"]}
                                     for rid, _, _, selection in recordings]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
