#!/usr/bin/env python
"""同一段扰动在频率上是怎么分布的、在时间和频率上有多"毛糙"：比较原方法和两处改进 (README 2.10 节)。

改进一 (每一步同时针对干净波形和随机混响波形) 的扰动在另外四个编码器里也推得更远，原因是什么呢？这里量几个描述性的量：
  - 频带分布：扰动波形的功率落在 7 个频带里的比例 (与信号自己的频带分布对照)，以及每个频带里扰动相对信号的电平
  - 时间上的毛糙程度：相邻两帧的扰动差多少 (log10 幅度)；隔 80 ms 的两份扰动的相关系数
  - 频率上的毛糙程度：相邻两个频点的扰动差多少
混响会把时间上的细节抹平，也会改变各个频带的相对电平。如果改进一的扰动在时间上更平缓、或者不那么集中在某个频带，
就能解释它为什么在别的编码器里也有效果。这里只是把差别量出来，不等于证明了因果关系。

用法 (项目根目录)：
    python scripts/perturbation_bands.py --runs results/official_80 results/mine_eot results/mine_multi results/mine_both --per-speaker 2
输出 results/perturbation_bands.json、results/perturbation_bands.csv 和 results/perturbation_bands.png。
各方法用的是同一批语音 (清单里每位说话人前 N 条测试语音)，所以可以逐条配对比较 (Wilcoxon 符号秩检验)。
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for folder in (ROOT, ROOT / "vendor" / "silence-the-mimic-release"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

from stm.paths import default_manifest  # noqa: E402

SAMPLE_RATE, N_FFT, HOP = 16000, 512, 256
BANDS = (0, 250, 500, 1000, 2000, 4000, 6000, 8000)   # Hz，与 scripts/perturbation_survival.py 相同
BAND_LABELS = ("0–250", "250–500", "500–1k", "1–2k", "2–4k", "4–6k", "6–8k")
NAMES = {"official_80": "原方法", "mine_eot": "改进一", "mine_multi": "改进二", "mine_both": "组合"}
# 图里用英文：默认字体没有中文字形
LABELS = {"official_80": "Original method (paper)", "mine_eot": "Improvement 1: clean + random reverb", "mine_multi": "Improvement 2: FreeVC + ECAPA-TDNN",
          "mine_both": "Both improvements combined"}
COLORS = ("#4a5568", "#2b6cb0", "#dd6b20", "#2f855a")
KEYS = ("time_roughness", "freq_roughness", "signal_time_roughness", "signal_freq_roughness", "coherence_1", "coherence_5", "coherence_20", "delta_std")


def measure(clean: np.ndarray, protected: np.ndarray) -> dict:
    """一条语音的扰动落在哪些频带、有多毛糙。可行域的划法与 stm/core.py 的 _prepare 相同。"""
    from stm.psychoacoustics import masking_threshold

    def spectra(audio):
        return torch.stft(torch.from_numpy(np.ascontiguousarray(audio)) * 1e4, n_fft=N_FFT, hop_length=HOP, window=torch.hann_window(N_FFT),
                          center=True, normalized=True, return_complex=True)

    def log_magnitude(spectrum):
        return torch.log10(spectrum.abs() / 1e4 + 1e-5)

    original, moved = spectra(clean), spectra(protected)
    magnitude = original.abs() / 1e4
    audible = magnitude >= masking_threshold(original, SAMPLE_RATE) / 1e4
    delta = log_magnitude(moved) - log_magnitude(original)                              # 扰动，单位 log10 幅度
    log_signal = log_magnitude(original)

    power = spectra(protected - clean).abs() ** 2 / 1e8                               # 扰动波形的功率谱 (spectra 里有 1e4 的比例因子，这里除回去)
    bins = np.fft.rfftfreq(N_FFT, 1 / SAMPLE_RATE)
    in_band = [torch.from_numpy((bins >= low) & (bins < high)).to(power.device) for low, high in zip(BANDS, BANDS[1:])]
    band_power = [float(power[mask].sum()) for mask in in_band]
    band_signal = [float(magnitude[mask].pow(2).sum()) for mask in in_band]

    both_t, both_f = audible[:, 1:] & audible[:, :-1], audible[1:, :] & audible[:-1, :]   # 两个格子都可听才算

    def coherence(lag: int):                                                            # 隔 lag 帧的两份扰动在各频点上的相关系数，再对所有频点平均
        first = delta[:, :-lag] - delta[:, :-lag].mean(dim=1, keepdim=True)
        second = delta[:, lag:] - delta[:, lag:].mean(dim=1, keepdim=True)
        return float(torch.nn.functional.cosine_similarity(first, second, dim=0).mean())

    return dict(
        band_power=[value / sum(band_power) for value in band_power],
        band_signal=[value / sum(band_signal) for value in band_signal],
        band_level_db=[10 * np.log10((p + 1e-20) / (s + 1e-20)) for p, s in zip(band_power, band_signal)],
        time_roughness=float((delta[:, 1:] - delta[:, :-1]).abs()[both_t].mean()),
        freq_roughness=float((delta[1:, :] - delta[:-1, :]).abs()[both_f].mean()),
        signal_time_roughness=float((log_signal[:, 1:] - log_signal[:, :-1]).abs()[both_t].mean()),
        signal_freq_roughness=float((log_signal[1:, :] - log_signal[:-1, :]).abs()[both_f].mean()),
        coherence_1=coherence(1),
        coherence_5=coherence(5),
        coherence_20=coherence(20),
        delta_std=float(delta[audible].std()),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", nargs="+", default=["results/official_80", "results/mine_eot", "results/mine_multi", "results/mine_both"])
    parser.add_argument("--manifest", default=default_manifest())
    parser.add_argument("--per-speaker", type=int, default=2, help="每位说话人取前几条测试语音")
    parser.add_argument("--out", default="results/perturbation_bands")
    args = parser.parse_args()
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))

    manifest = ROOT / args.manifest
    with manifest.open(encoding="utf-8") as handle:
        rows = [row for row in csv.DictReader(handle) if row["role"] == "test"]
    chosen, count = [], {}
    for row in rows:
        if count.get(row["speaker"], 0) < args.per_speaker:
            count[row["speaker"]] = count.get(row["speaker"], 0) + 1
            chosen.append(row)

    per_run: dict[str, dict[str, dict]] = {}
    for run in args.runs:
        folder = ROOT / run
        records = {}
        for row in chosen:
            path = folder / "audio" / f"{row['utt_id']}.wav"
            if not path.is_file():
                continue
            clean, _ = sf.read(manifest.parent / row["wav"], dtype="float32")
            protected, _ = sf.read(path, dtype="float32")
            length = min(clean.size, protected.size)
            records[row["utt_id"]] = measure(clean[:length], protected[:length])
        if not records:
            raise SystemExit(f"{folder} 里没有这批语音的受保护音频")
        per_run[folder.name] = records
        print(f"  {NAMES.get(folder.name, folder.name)}: {len(records)} 条", flush=True)

    shared = set.intersection(*[set(records) for records in per_run.values()])
    base = (ROOT / args.runs[0]).resolve().name
    summary = {}
    for name, records in per_run.items():
        kept = [records[utt_id] for utt_id in sorted(shared)]
        summary[name] = dict(
            n_clips=len(kept),
            band_power=[round(statistics.fmean(r["band_power"][i] for r in kept), 4) for i in range(len(BAND_LABELS))],
            band_signal=[round(statistics.fmean(r["band_signal"][i] for r in kept), 4) for i in range(len(BAND_LABELS))],
            band_level_db=[round(statistics.fmean(r["band_level_db"][i] for r in kept), 2) for i in range(len(BAND_LABELS))],
            **{key: round(statistics.fmean(r[key] for r in kept), 5) for key in KEYS},
        )
        tests = {}
        for key in KEYS:   # 与原方法逐条配对：差值的中位数、Wilcoxon 符号秩检验的 p 值
            differences = [records[utt_id][key] - per_run[base][utt_id][key] for utt_id in sorted(shared)]
            result = wilcoxon(differences) if any(differences) else None
            tests[key] = dict(median_difference=round(statistics.median(differences), 5), p=float(result.pvalue) if result else 1.0)
        summary[name]["paired_against_baseline"] = tests

    output = ROOT / args.out
    output.with_suffix(".json").write_text(json.dumps(dict(n_clips=len(shared), bands_hz=BANDS, runs=summary), ensure_ascii=False, indent=2), encoding="utf-8")
    with output.with_suffix(".csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["run", "utt_id", *KEYS])
        for name, records in per_run.items():
            for utt_id in sorted(records):
                writer.writerow([name, utt_id, *[round(records[utt_id][key], 6) for key in KEYS]])

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [LABELS.get((ROOT / run).name, (ROOT / run).name) for run in args.runs]
    keys = [(ROOT / run).name for run in args.runs]
    width = 0.8 / (len(keys) + 1)
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.5), constrained_layout=True)

    x = np.arange(len(BAND_LABELS))
    for index, key in enumerate(keys):
        axes[0].bar(x + (index - len(keys) / 2) * width, [100 * v for v in summary[key]["band_power"]], width * 0.92, color=COLORS[index % len(COLORS)], label=names[index])
    axes[0].plot(x, [100 * v for v in summary[base]["band_signal"]], color="black", linestyle="--", marker=".", label="the speech itself")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(BAND_LABELS, fontsize=8)
    axes[0].set_xlabel("frequency band (Hz)")
    axes[0].set_ylabel("share of the perturbation's power (%)")
    axes[0].set_title("Where the perturbation sits in frequency", loc="left", fontsize=9.5)
    axes[0].grid(axis="y", alpha=0.3)

    metrics = (("time_roughness", "frame-to-frame change\n(log10 magnitude)"), ("freq_roughness", "bin-to-bin change\n(log10 magnitude)"),
               ("coherence_5", "correlation of the perturbation\n80 ms apart"))
    for index, key in enumerate(keys):
        axes[1].bar(np.arange(len(metrics)) + (index - len(keys) / 2) * width, [summary[key][name] for name, _ in metrics], width * 0.92,
                    color=COLORS[index % len(COLORS)], label=names[index])
    axes[1].set_xticks(np.arange(len(metrics)))
    axes[1].set_xticklabels([label for _, label in metrics], fontsize=8)
    axes[1].set_title("How rough the perturbation is in time and frequency", loc="left", fontsize=9.5)
    axes[1].grid(axis="y", alpha=0.3)

    for index, key in enumerate(keys):
        axes[2].plot(x, summary[key]["band_level_db"], marker="o", color=COLORS[index % len(COLORS)], label=names[index])
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(BAND_LABELS, fontsize=8)
    axes[2].invert_yaxis()
    axes[2].set_ylabel("perturbation relative to the speech (dB)")
    axes[2].set_title("Perturbation level in each band", loc="left", fontsize=9.5)
    axes[2].grid(alpha=0.3)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=len(keys) + 1, fontsize=9)
    fig.savefig(output.with_suffix(".png"), dpi=150)
    plt.close(fig)

    print(f"写入 {output.with_suffix('.json')}、{output.with_suffix('.csv')}、{output.with_suffix('.png')}")
    print(f"\n== 同一批 {len(shared)} 条语音 ==")
    for key in keys:
        entry, tests = summary[key], summary[key]["paired_against_baseline"]
        print(f"  {NAMES.get(key, key)}: 频带功率占比 {[f'{100 * v:.1f}%' for v in entry['band_power']]}")
        print(f"    时间毛糙 {entry['time_roughness']:.4f} (信号自身 {entry['signal_time_roughness']:.4f})，频率毛糙 {entry['freq_roughness']:.4f}，隔 80 ms 的相关 {entry['coherence_5']:.3f}"
              f" | 相对原方法: 时间 {tests['time_roughness']['median_difference']:+.4f} (p = {tests['time_roughness']['p']:.1e})，"
              f"频率 {tests['freq_roughness']['median_difference']:+.4f} (p = {tests['freq_roughness']['p']:.1e})")


if __name__ == "__main__":
    main()
