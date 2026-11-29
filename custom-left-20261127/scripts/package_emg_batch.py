#!/usr/bin/env python3
"""Build a result-only GitHub Pages package for a completed 15-clip run."""
from __future__ import annotations

import hashlib
import html
import json
import shutil
import re
import statistics
from pathlib import Path


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def sanitize(value):
    if isinstance(value, dict):
        return {k: sanitize(v) for k, v in value.items()}
    if isinstance(value, list):
        return [sanitize(v) for v in value]
    if isinstance(value, str) and value.startswith(("/Users/", "/project/")):
        return Path(value).name
    return value


def main():
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-root", type=Path, required=True)
    p.add_argument("--report-repo", type=Path, required=True)
    args = p.parse_args()
    source = args.source_root.resolve()
    repo = args.report_repo.resolve()
    batch = json.loads((source / "batch_manifest.json").read_text())
    if len(batch["clips"]) != 15:
        raise ValueError(f"Expected exactly 15 completed clips, got {len(batch['clips'])}")
    batch["clips"].sort(key=lambda item: re.search(r"20261127[ -]+(\d{6})", item["source_name"]).group(1))
    dest = repo / "custom-left-20261127"
    dest.mkdir(parents=True, exist_ok=True)
    clips = []
    for item in batch["clips"]:
        src_clip = source / item["clip_dir"]
        inf, pre = src_clip / "inference", src_clip / "preprocessing"
        clip_dest = dest / "clips" / item["clip_dir"]
        media = clip_dest / "media"
        figures = clip_dest / "figures"
        data = clip_dest / "data"
        for folder in [media, figures, data]:
            folder.mkdir(parents=True, exist_ok=True)
        shutil.copy2(inf / "emgformer_emg_comparison.mp4", media / "emgformer_emg_comparison.mp4")
        shutil.copy2(inf / "video_poster.jpg", media / "poster.jpg")
        prediction_source = inf / "predictions.csv.gz"
        if not prediction_source.exists():
            prediction_source = inf / "predictions.csv"
        shutil.copy2(prediction_source, data / prediction_source.name)
        pred = sanitize(json.loads((inf / "manifest.json").read_text()))
        prep = sanitize(json.loads((pre / "metadata.json").read_text()))
        (data / "inference_manifest.json").write_text(json.dumps(pred, ensure_ascii=False, indent=2) + "\n")
        (data / "preprocessing_metadata.json").write_text(json.dumps(prep, ensure_ascii=False, indent=2) + "\n")
        metrics_text = (pre / "metrics.csv").read_text(encoding="utf-8").replace("\r\n", "\n")
        (data / "metrics.csv").write_text(metrics_text, encoding="utf-8")
        for name in ["waveforms_full.png", "waveforms_zoom.png", "psd_comparison.png", "filter_response.png"]:
            shutil.copy2(pre / name, figures / name)
        clips.append({**item, "clip_dir": f"clips/{item['clip_dir']}",
                      "video": f"clips/{item['clip_dir']}/media/emgformer_emg_comparison.mp4",
                      "poster": f"clips/{item['clip_dir']}/media/poster.jpg",
                      "prediction_csv": f"clips/{item['clip_dir']}/data/{prediction_source.name}",
                      "waveform_plot": f"clips/{item['clip_dir']}/figures/waveforms_full.png",
                      "zoom_plot": f"clips/{item['clip_dir']}/figures/waveforms_zoom.png",
                      "psd_plot": f"clips/{item['clip_dir']}/figures/psd_comparison.png"})

    z_fractions = [value for item in clips for value in item["normalization_abs_z_gt_5_fraction"]]
    z_median = statistics.median(z_fractions)
    z_mean = statistics.mean(z_fractions)
    safe = {"hand": "left", "date": "2026-11-27", "model": "EgoEMG EMGFormer-S",
            "clips": clips, "source_files_count": len(clips),
            "normalization_abs_z_gt_5_fraction_median": z_median,
            "normalization_abs_z_gt_5_fraction_mean": z_mean,
            "note": "Exploratory, unlabeled predictions; EMG units and electrode mapping are unverified."}
    (dest / "manifest.json").write_text(json.dumps(safe, ensure_ascii=False, indent=2) + "\n")
    cards = []
    for item in clips:
        title = html.escape(item["source_name"])
        cards.append(f'''<details class="clip"><summary><img src="{item['poster']}" alt="Video poster"><span><strong>{title}</strong><small>{item['duration_s']:.2f} s · {item['samples']:,} samples · {item['valid_samples']:,} predicted samples</small></span></summary>
<div class="content"><video controls preload="none" poster="{item['poster']}" src="{item['video']}"></video>
<p><a href="{item['prediction_csv']}">Joint-angle CSV</a> · <a href="{item['clip_dir']}/data/inference_manifest.json">Inference manifest</a> · <a href="{item['clip_dir']}/data/preprocessing_metadata.json">Preprocessing metadata</a> · <a href="{item['clip_dir']}/data/metrics.csv">Channel metrics</a></p>
<div class="figures"><figure><img loading="lazy" src="{item['waveform_plot']}" alt="Before and after EMG waveform"><figcaption>Whole recording, saved vs filtered signal</figcaption></figure><figure><img loading="lazy" src="{item['zoom_plot']}" alt="Zoomed EMG waveform comparison"><figcaption>Highest-energy two-second view</figcaption></figure><figure><img loading="lazy" src="{item['psd_plot']}" alt="Before and after power spectrum"><figcaption>Power spectrum by channel</figcaption></figure></div></div></details>''')
    page = '''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Left-hand EMG · 2026-11-27</title><style>
:root{color-scheme:dark;background:#101820;color:#eaf0f4;font:16px/1.5 system-ui,sans-serif}body{max-width:1080px;margin:auto;padding:28px 18px 64px}h1{font-size:30px;margin:0 0 8px}p{color:#b8c5ce}.notice{border-left:3px solid #e6ad55;padding:10px 14px;background:#1a2832;margin:20px 0}.clip{border-top:1px solid #33434e;padding:14px 0}.clip summary{display:flex;gap:14px;align-items:center;cursor:pointer;list-style:none}.clip summary::-webkit-details-marker{display:none}.clip summary img{width:144px;aspect-ratio:16/9;object-fit:cover;background:#17232c}.clip summary strong,.clip summary small{display:block}.clip summary small{color:#aab9c3;margin-top:5px}.content{padding:14px 0 8px 158px}.content video{width:min(100%,800px);background:#080d12}.content a{color:#7ddcc3}.figures{display:grid;grid-template-columns:1fr;gap:14px;max-width:900px}.figures img{width:100%;height:auto}figure{margin:0}figcaption{font-size:13px;color:#aab9c3}@media(max-width:650px){.content{padding-left:0}.clip summary img{width:100px}.figures{grid-template-columns:1fr}}
</style></head><body><h1>Left-hand EMG · November 27, 2026</h1><p>15 independent clips · EgoEMG EMGFormer-S · 8-channel, 2 kHz wrist EMG</p><div class="notice"><strong>Exploratory inference only.</strong> No ground-truth pose labels are available. Input units and electrode-channel mapping have not been verified. Each video synchronizes the saved signal, an approximate filtered trace, and the predicted left-hand pose. The filter recipe is an engineering approximation, not a confirmed reproduction of the authors' complete preprocessing.</div><p>Open a recording to view its synchronized video and signal comparisons. Original MAT files, full signal arrays, and model weights are not included.</p>''' + "\n".join(cards) + '''<footer><p>Model and hand-model attribution: EgoEMG / UmeTrack. <a href="../LICENSE.md">License notes</a></p></footer></body></html>'''
    page = page.replace("No ground-truth pose labels are available.",
        f"No ground-truth pose labels are available. Under the assumed µV scale, median |z|>5 fraction across 120 clip-channel pairs is {z_median:.1%} (mean {z_mean:.1%}); verify the signal units and electrode mapping before interpreting these poses.")
    (dest / "index.html").write_text(page)

    readme = f'''# 自采左手 EMG 片段 · 2026-11-27

本次逐文件处理并推理 {len(clips)} 段左手腕带 EMG。每段独立滤波、归一化、运行官方 EgoEMG EMGFormer-S，并生成同步 MP4：视频包含原始保存波形、滤波后波形和预测手部骨架。原始 MAT、处理后完整信号数组和模型权重不发布。

**关键限制：**假定单位为 µV 并使用官方归一化统计后，120 个片段-通道组合的 `|z|>5` 样本比例中位数为 {z_median:.1%}（均值 {z_mean:.1%}）。幅度分布与训练统计明显不匹配；在核实采集单位、增益和电极映射前，推理只能作为流程演示，不能据此判断真实手部动作。

- [浏览 15 个同步视频及处理前后对比](index.html)
- [结果清单](manifest.json)

## 预处理

采样率按采集设置取 2000 Hz；每份 MAT 的 `rawdata_save` 为有限实数 N×8。输入数值按 µV 解释（未独立核实）。滤波采用 20 Hz 四阶 Butterworth 高通、450 Hz 四阶低通及 50–450 Hz 每隔 50 Hz 的二阶陷波（Q=30），合并 SOS 后双向滤波。随后换算为 mV，并使用官方左手 filtered EMG 统计量标准化。由于采集信号本身已有滤波迹象，这是近似工程流程，不是完整官方预处理实现；无法恢复此前滤波丢失的信息。

原始单位、佩戴电极与官方通道顺序均未核实。当前按原始 8 列顺序直接输入。归一化绝对值超过 5 的样本比例见各片段 inference manifest；较大比例提示幅度分布与训练统计可能不匹配，因此预测仅作探索，不代表动作准确率。

## 推理约定

使用官方 `emgformer_s.ckpt` 和 EgoEMG 源码；4 秒窗口、官方模型时间对齐，覆盖窗口重叠处取平均。无监督真值，不能计算准确率。首段模型上下文、窗口转换以及输入接缝均须谨慎解释；视频显示未预测上下文与窗口过渡提醒。不做额外角度裁剪或平滑。运行所用 PyTorch 2.2.2/CUDA 11.8 对远端 GPU SM120 发出架构兼容性警告；推理数值检查全部通过，但未在受支持的另一 GPU 上交叉复现。

每个片段目录含同步视频、逐采样关节角 CSV（gzip 压缩）、推理与预处理 metadata、前后波形图、功率谱图和指标表。为保护原始记录，网站不包含完整 EMG 数组。

## 复现

需提供原始 MAT、官方 EgoEMG 代码和 EMGFormer-S 权重，并安装支持的依赖。项目内 `scripts/` 和 `assets/` 提供本实验代码及归一化统计量。可按文件顺序执行：

```sh
python scripts/run_left_emg_batch.py --inputs /path/to/clip-01.mat /path/to/clip-02.mat \\
  --output-root work/left-emg-results --checkpoint /path/to/emgformer_s.ckpt \\
  --egoemg-root /path/to/EgoEMG \\
  --stats assets/egoemg_emg_normalization_filtered.json --input-unit uV --device cuda:0
```

每个输入独立运行。输入单位默认只是假设；确认原始数据单位后，应调整 `--input-unit` 并重新生成结果。
'''
    (dest / "README.md").write_text(readme)
    scripts_dest = dest / "scripts"
    scripts_dest.mkdir(exist_ok=True)
    for name in ["preprocess_emg.py", "infer_left_emg.py", "render_emg_inference_video.py", "run_left_emg_batch.py", "package_emg_batch.py"]:
        shutil.copy2(Path(__file__).resolve().parent / name, scripts_dest / name)
    assets_dest = dest / "assets"
    assets_dest.mkdir(exist_ok=True)
    shutil.copy2(Path(__file__).resolve().parents[1] / "assets/egoemg_emg_normalization_filtered.json",
                 assets_dest / "egoemg_emg_normalization_filtered.json")
    artifacts = [{"path": str(p.relative_to(dest)), "bytes": p.stat().st_size, "sha256": digest(p)}
                 for p in sorted(dest.rglob("*")) if p.is_file() and p.name != "publication_manifest.json"]
    (dest / "publication_manifest.json").write_text(json.dumps({"artifacts": artifacts}, ensure_ascii=False, indent=2) + "\n")
    index = repo / "index.html"
    if index.exists():
        text = index.read_text()
        link = '<p><a href="custom-left-20261127/">新增：2026-11-27 自采左手 · 15 段同步 EMG / 推理视频 →</a></p>'
        if "custom-left-20261127/" not in text:
            text = text.replace('<div class="legend" aria-label="Skeleton legend">', link + '\n    <div class="legend" aria-label="Skeleton legend">')
            index.write_text(text)
    r = repo / "README.md"
    if r.exists():
        text = r.read_text()
        if "custom-left-20261127" not in text:
            text += "\n## 自采左手 EMG（2026-11-27）\n\n[浏览 15 个逐片段同步视频、EMG 处理前后波形及探索性姿态推理](custom-left-20261127/)。原始 MAT 与完整 EMG 数组未公开；单位/通道映射待核实，无真值准确率。\n"
            r.write_text(text)
    print(json.dumps({"publication_dir": str(dest), "clips": len(clips), "files": len(artifacts),
                      "bytes": sum(x["bytes"] for x in artifacts)}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
