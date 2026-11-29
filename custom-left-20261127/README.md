# 自采左手 EMG 片段 · 2026-11-27

本次逐文件处理并推理 15 段左手腕带 EMG。每段独立滤波、归一化、运行官方 EgoEMG EMGFormer-S，并生成同步 MP4：视频包含原始保存波形、滤波后波形和预测手部骨架。原始 MAT、处理后完整信号数组和模型权重不发布。

**关键限制：**假定单位为 µV 并使用官方归一化统计后，120 个片段-通道组合的 `|z|>5` 样本比例中位数为 44.9%（均值 43.7%）。幅度分布与训练统计明显不匹配；在核实采集单位、增益和电极映射前，推理只能作为流程演示，不能据此判断真实手部动作。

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
python scripts/run_left_emg_batch.py --inputs /path/to/clip-01.mat /path/to/clip-02.mat \
  --output-root work/left-emg-results --checkpoint /path/to/emgformer_s.ckpt \
  --egoemg-root /path/to/EgoEMG \
  --stats assets/egoemg_emg_normalization_filtered.json --input-unit uV --device cuda:0
```

每个输入独立运行。输入单位默认只是假设；确认原始数据单位后，应调整 `--input-unit` 并重新生成结果。
