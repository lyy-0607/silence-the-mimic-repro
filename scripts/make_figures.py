#!/usr/bin/env python
"""把一次实验的结果画成图：典型案例频谱、相似度分布、音质指标、耗时。

用法 (项目根目录)：
    python scripts/make_figures.py --run results/official_80
    python scripts/make_figures.py --run results/mine_80 --compare results/official_80

先运行 scripts/evaluate.py 生成 metrics.csv / summary.json。图输出到 <run>/figures/。
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from stm.paths import default_manifest  # noqa: E402

N_FFT, HOP = 512, 256
CLEAN, PROTECTED, ALERT = "#2b6cb0", "#dd6b20", "#c53030"


def load_run(name: str) -> tuple[dict, list[dict], Path]:
    run = ROOT / name
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    with (run / "metrics.csv").open(encoding="utf-8") as handle:
        rows = [{key: (float(value) if key not in ("utt_id", "speaker", "target_speaker") else value) for key, value in row.items()} for row in csv.DictReader(handle)]
    return summary, rows, run


def read_wav(path: Path) -> np.ndarray:
    audio, sample_rate = sf.read(path, dtype="float32")
    assert sample_rate == 16000, sample_rate
    return audio


def spectrogram_db(waveform: np.ndarray) -> np.ndarray:
    import librosa

    magnitude = np.abs(librosa.stft(waveform, n_fft=N_FFT, hop_length=HOP, window="hann"))
    return librosa.amplitude_to_db(magnitude, ref=np.max)


def figure_cases(rows: list[dict], run: Path, manifest: Path, count: int) -> list[Path]:
    """典型案例：按保护效果取 最强 / 中位 / 最弱 的语音，画 原始 / 受保护 / 扰动 三幅频谱。"""
    ranked = sorted(rows, key=lambda row: row["sv_protected"])
    picks = [ranked[0], ranked[len(ranked) // 2], ranked[-1]][:count]
    with manifest.open(encoding="utf-8") as handle:
        clean_path = {row["utt_id"]: manifest.parent / row["wav"] for row in csv.DictReader(handle)}
    outputs = []
    for row in picks:
        clean = read_wav(clean_path[row["utt_id"]])
        protected = read_wav(run / "audio" / f"{row['utt_id']}.wav")
        length = min(clean.size, protected.size)
        clean, protected = clean[:length], protected[:length]
        fig, axes = plt.subplots(3, 1, figsize=(8.5, 6.4), sharex=True, constrained_layout=True)
        top = spectrogram_db(clean)
        image = axes[0].imshow(top, origin="lower", aspect="auto", cmap="magma", vmin=-80, vmax=0)
        axes[0].set_title("Original", loc="left")
        axes[1].imshow(spectrogram_db(protected), origin="lower", aspect="auto", cmap="magma", vmin=-80, vmax=0)
        axes[1].set_title("Protected (STM)", loc="left")
        difference = spectrogram_db(protected - clean)
        axes[2].imshow(difference, origin="lower", aspect="auto", cmap="inferno", vmin=-80, vmax=0)
        axes[2].set_title(f"Perturbation only   SNR {row['snr_db']:.1f} dB", loc="left")
        for axis in axes:
            axis.set_ylabel("Frequency bin")
        axes[-1].set_xlabel("Frame (16 ms)")
        fig.colorbar(image, ax=axes, label="dB", shrink=0.9, location="right")
        fig.suptitle(
            f"{row['utt_id']}  |  SV similarity {row['sv_clean']:.2f} -> {row['sv_protected']:.2f}  |  "
            f"PESQ {row['pesq_wb']:.2f}  STOI {row['stoi']:.2f}  |  {row['protect_seconds']:.1f} s",
            fontsize=10,
        )
        path = run / "figures" / f"case_{row['utt_id']}.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        outputs.append(path)
    return outputs


def figure_similarity(summary: dict, rows: list[dict], run: Path) -> Path:
    threshold = summary["sv_threshold"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
    axes[0].hist([row["sv_clean"] for row in rows], bins=40, alpha=0.6, color=CLEAN, label="original")
    axes[0].hist([row["sv_protected"] for row in rows], bins=40, alpha=0.6, color=PROTECTED, label="protected")
    axes[0].axvline(threshold, color=ALERT, linestyle="--", label=f"threshold (EER) = {threshold:.3f}")
    axes[0].set_xlabel("ECAPA-TDNN cosine similarity to the speaker's enrollment audio")
    axes[0].set_ylabel("Utterances")
    axes[0].set_title("Speaker-verification similarity", loc="left")
    axes[0].legend(fontsize=8)

    clean = np.array([row["sv_clean"] for row in rows])
    protected = np.array([row["sv_protected"] for row in rows])
    rejected = protected < threshold
    limits = (min(clean.min(), protected.min()) - 0.03, max(clean.max(), protected.max()) + 0.03)
    axes[1].plot(limits, limits, color="gray", linewidth=0.8, linestyle=":")
    axes[1].axhline(threshold, color=ALERT, linestyle="--", linewidth=0.8)
    axes[1].scatter(clean[~rejected], protected[~rejected], s=14, color=CLEAN, label="still accepted")
    axes[1].scatter(clean[rejected], protected[rejected], s=14, color=PROTECTED, label="rejected")
    axes[1].set_xlabel("similarity of original audio")
    axes[1].set_ylabel("similarity of protected audio")
    # 这张图不经过克隆，被拒率不是论文口径的保护成功率 (论文口径见 clone/ 下的闭环评测)，标题里写清楚
    axes[1].set_title(
        f"Without cloning: {summary['protection_rate']:.1%} rejected ({rejected.sum()} / {len(rows)})\n(not the paper's cloning-based metric)",
        loc="left", fontsize=10,
    )
    axes[1].legend(fontsize=8, loc="lower right")
    path = run / "figures" / "sv_similarity.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def figure_quality(summary: dict, rows: list[dict], run: Path, paper: dict | None) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), constrained_layout=True)
    panels = (("pesq_wb", "PESQ (wideband, 16 kHz)", (0.5, 4.6)), ("stoi", "STOI", (0.6, 1.0)), ("snr_db", "SNR of the perturbation (dB)", None))
    for axis, (key, label, limits) in zip(axes, panels):
        values = np.array([row[key] for row in rows])
        axis.boxplot(values, positions=[0], widths=0.42, showfliers=False)
        rng = np.random.default_rng(0)
        axis.scatter(rng.normal(0, 0.05, values.size), values, s=6, color="#4a5568", alpha=0.5)
        axis.set_xticks([])
        axis.set_xlim(-0.6, 0.6)
        axis.set_ylabel(label)
        note = f"   PESQ < 2.0: {np.mean(values < 2.0):.1%}" if key == "pesq_wb" else ""
        axis.set_title(f"mean {np.nanmean(values):.3f}  std {np.nanstd(values):.3f}{note}", loc="left", fontsize=10)
        if limits:
            axis.set_ylim(*limits)
        if paper and key in paper:
            axis.axhline(paper[key], color=ALERT, linestyle="--", linewidth=0.9)
            axis.text(-0.58, paper[key], f"paper: {paper[key]}", color=ALERT, fontsize=8, va="bottom")
    path = run / "figures" / "quality.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def figure_runtime(summary: dict, rows: list[dict], run: Path) -> Path:
    seconds = np.array([row["seconds"] for row in rows])
    cost = np.array([row["protect_seconds"] for row in rows])
    fig, axis = plt.subplots(figsize=(5.6, 3.8), constrained_layout=True)
    axis.scatter(seconds, cost, s=12, color=CLEAN)
    slope, intercept = np.polyfit(seconds, cost, 1)
    order = np.argsort(seconds)
    axis.plot(seconds[order], slope * seconds[order] + intercept, color=PROTECTED, linewidth=1, label=f"linear fit: {slope:.2f} s per s of audio")
    axis.set_xlabel("Audio duration (s)")
    axis.set_ylabel("Protection time (s)")
    axis.set_title(f"{summary['settings'].get('device', '')}  |  mean {cost.mean():.2f} s per utterance", loc="left")
    axis.legend(fontsize=8)
    path = run / "figures" / "runtime.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def figure_compare(rows: list[dict], other: list[dict], run: Path, other_run: Path) -> Path:
    """自己实现 vs 官方实现：同一输入下受保护波形的最大逐点差、相似度是否一致。"""
    mine = {row["utt_id"]: row for row in rows}
    theirs = {row["utt_id"]: row for row in other}
    shared = sorted(set(mine) & set(theirs))
    if not shared:
        raise SystemExit("两次实验没有共同的语音，无法对比")
    max_diff, same_target, gaps = [], [], []
    for utt_id in shared:
        a = read_wav(run / "audio" / f"{utt_id}.wav")
        b = read_wav(other_run / "audio" / f"{utt_id}.wav")
        length = min(a.size, b.size)
        max_diff.append(float(np.abs(a[:length] - b[:length]).max()))
        same_target.append(mine[utt_id]["target_speaker"] == theirs[utt_id]["target_speaker"])
        gaps.append(mine[utt_id]["sv_protected"] - theirs[utt_id]["sv_protected"])
    max_diff, gaps = np.array(max_diff), np.array(gaps)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), constrained_layout=True)
    axes[0].hist(max_diff, bins=40, color=CLEAN)
    axes[0].set_xlabel("max |protected_mine - protected_official|  (sample values in [-1, 1])")
    axes[0].set_title(f"Waveform agreement over {len(shared)} utterances", loc="left")
    axes[1].hist(gaps, bins=40, color=PROTECTED)
    axes[1].set_xlabel("SV similarity (mine) - SV similarity (official)")
    axes[1].set_title(f"Same target speaker: {np.mean(same_target):.1%}", loc="left")
    path = run / "figures" / "engine_compare.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(
        f"对比 {len(shared)} 条: 受保护波形最大逐点差 中位数 {np.median(max_diff):.2e} / 最大 {max_diff.max():.2e}; "
        f"目标说话人一致率 {np.mean(same_target):.1%}; SV 相似度差 中位数 {np.median(np.abs(gaps)):.2e}"
    )
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True)
    parser.add_argument("--compare", help="另一次实验目录 (如官方实现)，用于对照")
    parser.add_argument("--manifest", default=default_manifest(), help="清单 CSV (默认：有完整数据就用它，否则用样例数据)")
    parser.add_argument("--cases", type=int, default=3)
    args = parser.parse_args()

    summary, rows, run = load_run(args.run)
    (run / "figures").mkdir(exist_ok=True)
    # 论文 Table II 中 FreeVC 编码器 + STM 的数值 (同一种编码器配置)
    paper = {"pesq_wb": 2.86, "stoi": 0.94}
    outputs = figure_cases(rows, run, ROOT / args.manifest, args.cases)
    outputs.append(figure_similarity(summary, rows, run))
    outputs.append(figure_quality(summary, rows, run, paper))
    outputs.append(figure_runtime(summary, rows, run))
    if args.compare:
        outputs.append(figure_compare(rows, load_run(args.compare)[1], run, ROOT / args.compare))
    for path in outputs:
        print(f"  {path}")


if __name__ == "__main__":
    main()
