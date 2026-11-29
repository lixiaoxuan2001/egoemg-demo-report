#!/usr/bin/env python3
"""Render one synchronized left-hand EMG comparison and EMGFormer prediction video."""
from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

BG = (9, 18, 29)
PANEL = (17, 31, 46)
WHITE = (239, 245, 249)
MUTED = (157, 176, 194)
RAW = (139, 157, 174)
FILTERED = (47, 203, 171)
AMBER = (250, 190, 95)
FINGERS = [(242, 182, 109), (125, 220, 195), (103, 185, 239), (166, 160, 245), (237, 147, 181)]
CHAINS = [[5, 6, 7, 0], [5, 8, 9, 10, 1], [5, 11, 12, 13, 2], [5, 14, 15, 16, 3], [5, 17, 18, 19, 4]]


def font(size: int, bold: bool = False):
    paths = (["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"] if bold else
             ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"])
    for path in paths:
        if Path(path).is_file():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input-dir", type=Path, required=True, help="Inference directory")
    p.add_argument("--preprocessed", type=Path, required=True, help="Matching processed_emg.npz")
    p.add_argument("--source-name", required=True)
    p.add_argument("--output", type=Path)
    p.add_argument("--ffmpeg", default="ffmpeg")
    p.add_argument("--fps", type=int, default=15)
    args = p.parse_args()

    folder = args.input_dir
    pred = np.load(folder / "pose_video_data.npz", allow_pickle=False)
    proc = np.load(args.preprocessed, allow_pickle=False)
    manifest = json.loads((folder / "manifest.json").read_text())
    raw = np.asarray(proc["saved_emg_uv"], dtype=np.float32)
    filtered = np.asarray(proc["filtered_emg_uv"], dtype=np.float32)
    fs = int(np.asarray(proc["fs_hz"]).item())
    n = len(raw)
    if raw.shape != filtered.shape or raw.shape != (n, 8) or fs != 2000:
        raise ValueError("Expected matching N x 8 signals sampled at 2000 Hz")
    sample_indices = np.asarray(pred["sample_indices"], dtype=np.int64)
    times = np.asarray(pred["time_s"], dtype=np.float64)
    valid = np.asarray(pred["valid"], dtype=bool)
    poses = np.asarray(pred["landmarks_mm"], dtype=np.float32)
    if len(times) != len(sample_indices) or len(valid) != len(times) or poses.shape != (len(times), 21, 3):
        raise ValueError("Pose video data has inconsistent frame dimensions")

    width, height = 1280, 720
    panel = (24, 154, 1256, 678)
    pose_box = (56, 220, 430, 624)
    cam = np.array([[0, .5, .8660254], [-1, 0, 0]])
    projected = poses[valid] @ cam.T
    lo = projected.min(axis=(0, 1))
    hi = projected.max(axis=(0, 1))
    center = (lo + hi) / 2
    scale = min(300 / max(hi[0] - lo[0], 1), 330 / max(hi[1] - lo[1], 1))
    screen_center = np.array([(pose_box[0] + pose_box[2]) / 2, (pose_box[1] + pose_box[3]) / 2 + 10])
    max_amp = np.maximum(np.percentile(np.abs(np.concatenate([raw, filtered], axis=1)), 99.8, axis=0), 1.0)
    emg_left, emg_right, emg_top, emg_bottom = 484, 1236, 212, 626
    row_h = (emg_bottom - emg_top) / 8
    history = fs
    title_font, body_font, small_font = font(22, True), font(15), font(12)
    stamp = re.search(r"20261127[ -]+(\d{2})(\d{2})(\d{2})", args.source_name)
    display_name = f"2026-11-27 {stamp.group(1)}:{stamp.group(2)}:{stamp.group(3)} | left-hand clip" if stamp else "Left-hand clip"
    poster_saved = False
    out = args.output or folder / "emgformer_emg_comparison.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    command = [args.ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
               "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(args.fps), "-i", "-",
               "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "24", "-pix_fmt", "yuv420p",
               "-movflags", "+faststart", str(out)]
    proc_ff = subprocess.Popen(command, stdin=subprocess.PIPE)
    indices = np.minimum(np.floor(np.arange(int(np.ceil(n / fs * args.fps))) * fs / args.fps).astype(np.int64), n - 1)
    transitions = [float(v["time_s"]) for v in manifest["window_transitions"]]
    try:
        for frame_no, sample in enumerate(indices):
            t = sample / fs
            im = Image.new("RGB", (width, height), BG)
            d = ImageDraw.Draw(im)
            d.text((28, 20), "LEFT-HAND EMG  /  EMGFORMER-S", fill=FILTERED, font=small_font)
            d.text((28, 47), display_name, fill=WHITE, font=title_font)
            d.text((28, 83), f"{t:06.2f} s  |  8 channels  |  2,000 Hz  |  exploratory, unlabeled inference", fill=MUTED, font=body_font)
            d.rounded_rectangle(panel, radius=10, fill=PANEL)
            d.text((48, 174), "PREDICTED LEFT-HAND POSE", fill=WHITE, font=body_font)
            d.text((484, 174), "EMG SIGNAL  |  same per-channel scale", fill=WHITE, font=body_font)
            d.text((484, 194), "Saved signal", fill=RAW, font=small_font)
            d.line((574, 201, 579, 201), fill=RAW, width=3)
            d.line((585, 201, 590, 201), fill=RAW, width=3)
            d.line((596, 201, 601, 201), fill=RAW, width=3)
            d.text((616, 194), "Filtered", fill=FILTERED, font=small_font)
            d.line((674, 201, 701, 201), fill=FILTERED, width=3)
            if valid[frame_no]:
                points = (poses[frame_no] @ cam.T - center) * scale + screen_center
                pts = [tuple(map(float, q)) for q in points]
                d.polygon([pts[k] for k in [5, 8, 11, 14, 17]], fill=(29, 52, 72), outline=(83, 113, 139), width=2)
                for chain, color in zip(CHAINS, FINGERS):
                    d.line([pts[k] for k in chain], fill=color, width=8, joint="curve")
                    for k in chain[1:]:
                        x, y = pts[k]
                        d.ellipse((x-5, y-5, x+5, y+5), fill=color, outline=WHITE, width=1)
                wrist = np.asarray(pred["angles_deg"])[frame_no, 20:]
                d.text((55, 632), f"Wrist FE {wrist[0]:+.1f} deg   DEV {wrist[1]:+.1f} deg", fill=WHITE, font=small_font)
            else:
                d.text((106, 406), "No prediction yet", fill=MUTED, font=title_font)
                d.text((106, 436), "Initial model context", fill=MUTED, font=body_font)
            start = max(0, sample - history)
            x0 = emg_left + (sample - start) / fs * (emg_right - emg_left)
            for ch in range(8):
                ymid = emg_top + (ch + .5) * row_h
                d.text((444, ymid - 7), f"{ch+1}", fill=MUTED, font=small_font)
                d.line((emg_left, ymid, emg_right, ymid), fill=(45, 63, 80), width=1)
                lo_i, hi_i = start, sample + 1
                stride = max(1, (hi_i - lo_i) // 450)
                xs_i = np.arange(lo_i, hi_i, stride, dtype=np.int64)
                if len(xs_i) < 2:
                    continue
                xs = emg_left + (xs_i - start) / max(sample - start, 1) * (emg_right - emg_left)
                amp = max_amp[ch]
                filtered_y = ymid - np.clip(filtered[xs_i, ch] / amp, -1.0, 1.0) * (row_h * .38)
                raw_y = ymid - np.clip(raw[xs_i, ch] / amp, -1.0, 1.0) * (row_h * .38)
                d.line(list(zip(xs.tolist(), filtered_y.tolist())), fill=FILTERED, width=1)
                raw_points = list(zip(xs.tolist(), raw_y.tolist()))
                for segment in range(0, len(raw_points) - 1, 6):
                    d.line(raw_points[segment:segment + 3], fill=RAW, width=2)
            d.text((emg_left, 637), f"{start/fs:.2f} s", fill=MUTED, font=small_font)
            d.text((emg_right-48, 637), f"{t:.2f} s", fill=MUTED, font=small_font)
            if any(abs(t - b) <= .1 for b in transitions):
                status, color = "WINDOW TRANSITION / PREDICTION MAY JUMP", AMBER
            elif not valid[frame_no]:
                status, color = "NO PREDICTION / INITIAL CONTEXT", MUTED
            else:
                status, color = "PREDICTED POSE", FILTERED
            d.text((484, 648), status, fill=color, font=small_font)
            d.text((28, 690), "EMG units and channel order unverified. Filtered trace is an approximate offline recipe; no ground-truth pose or accuracy measurement.", fill=MUTED, font=small_font)
            proc_ff.stdin.write(im.tobytes())
            if sample >= fs and not poster_saved:
                im.save(folder / "video_poster.jpg", quality=88)
                poster_saved = True
    finally:
        proc_ff.stdin.close()
    if proc_ff.wait() != 0:
        raise RuntimeError("ffmpeg encoding failed")
    print(json.dumps({"video": str(out), "frames": len(indices), "fps": args.fps, "duration_s": len(indices)/args.fps,
                      "bytes": out.stat().st_size}, indent=2))


if __name__ == "__main__":
    main()
