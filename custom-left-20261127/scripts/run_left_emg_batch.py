#!/usr/bin/env python3
"""Run preprocessing, EMGFormer inference, and synchronized video per MAT clip."""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", nargs="+", type=Path, required=True)
    p.add_argument("--output-root", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--egoemg-root", type=Path, required=True)
    p.add_argument("--stats", type=Path, required=True)
    p.add_argument("--input-unit", choices=["uV", "mV"], default="uV")
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()

    root = Path(__file__).resolve().parents[1]
    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    index = []
    for i, source in enumerate(args.inputs, 1):
        slug = re.sub(r"[^A-Za-z0-9_-]+", "-", source.stem).strip("-") or f"clip-{i:02d}"
        clip = output_root / f"{i:02d}-{slug}"
        pre = clip / "preprocessing"
        inf = clip / "inference"
        if inf.exists():
            raise FileExistsError(f"Refusing to overwrite existing inference output: {inf}")
        clip.mkdir(parents=True, exist_ok=True)
        subprocess.run([sys.executable, str(root / "scripts/preprocess_emg.py"), "--inputs", str(source),
                        "--output-dir", str(pre), "--input-unit", args.input_unit, "--stats", str(args.stats)], check=True)
        subprocess.run([sys.executable, str(root / "scripts/infer_left_emg.py"), "--input", str(pre / "processed_emg.npz"),
                        "--preprocessing-metadata", str(pre / "metadata.json"), "--checkpoint", str(args.checkpoint),
                        "--egoemg-root", str(args.egoemg_root), "--output-dir", str(inf), "--device", args.device], check=True)
        subprocess.run([sys.executable, str(root / "scripts/render_emg_inference_video.py"), "--input-dir", str(inf),
                        "--preprocessed", str(pre / "processed_emg.npz"), "--source-name", source.name], check=True)
        inference = json.loads((inf / "manifest.json").read_text())
        preprocessing = json.loads((pre / "metadata.json").read_text())
        index.append({"source_name": source.name, "clip_dir": clip.name, "samples": inference["samples"],
                      "duration_s": inference["duration_s"], "window_starts": inference["window_starts"],
                      "valid_samples": inference["valid_samples"], "normalization_abs_z_gt_5_fraction": inference["normalization_abs_z_gt_5_fraction"],
                      "video": f"{clip.name}/inference/emgformer_emg_comparison.mp4",
                      "preprocessing_unit_assumption": preprocessing["input_unit_assumption"]})
        (output_root / "batch_manifest.json").write_text(json.dumps({"hand": "left", "clips": index}, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"output_root": str(output_root), "clips": len(index), "videos": [v["video"] for v in index]}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
