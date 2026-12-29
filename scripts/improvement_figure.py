#!/usr/bin/env python
"""把两处改进 (README 2.10 节) 和原方法画在一起：左、中是两个克隆模型下的闭环被拒率，右是嵌入位移。

用法 (项目根目录)：
    python scripts/improvement_figure.py --baseline results/official_80 --runs results/mine_eot results/mine_multi results/mine_both
输出 results/improvements.png。缺哪项结果 (比如某个方法没跑 Seed-VC) 就跳过哪一块；某个方法缺某一块的结果时，
那一块里不给它画柱子。柱子是"参考语音 = 受保护语音"时的被拒率，柱子上的黑色短横线是"参考语音 = 原始语音"时的被拒率 (对照组)。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CONDITIONS = (("none", "None"), ("reverb", "Reverb\n0.3 s"), ("chain-reverb", "Far field\n(reverb -> noise -> MP3)"),
              ("opus-9k", "Opus\n~9 kbps"), ("mp3-64k", "MP3\n~64 kbps"))
ENCODERS = (("freevc", "FreeVC\n(optimized against)"), ("ecapa", "ECAPA-TDNN"), ("xvect", "x-vector"), ("wavlm", "WavLM-sv"), ("campp", "CAM++"))
SEEDVC_MODELS = (("ecapa", "ECAPA-TDNN"), ("xvect", "x-vector"), ("wavlm", "WavLM-sv"), ("campp", "CAMPPlus\n(Seed-VC's encoder)"))
COLORS = ("#4a5568", "#2b6cb0", "#dd6b20", "#2f855a")


def load(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def bars(axis, groups: list[str], values: list[list[float | None]], controls: list[list[float | None]], labels: list[str],
         colors: list[str], title: str, ylabel: str, top: float, scale: float, digits: int) -> None:
    """每个横轴位置一组柱子，一种方法一根。scale = 100 时画百分数，scale = 1 时画比值。controls 与 values 一一对应，None 处不画。"""
    x = np.arange(len(groups))
    width = 0.8 / len(values)
    for index, (row, control, label, color) in enumerate(zip(values, controls, labels, colors)):
        offset = (index - (len(values) - 1) / 2) * width
        positions = np.array([p for p, value in zip(x, row) if value is not None], dtype=float)
        heights = [scale * value for value in row if value is not None]
        axis.bar(positions + offset, heights, width * 0.92, color=color, label=label)
        for position, height in zip(positions, heights):
            axis.text(position + offset, height + 0.012 * top, f"{height:.{digits}f}", ha="center", va="bottom", fontsize=6.3, color="#2d3748")
        kept = [(p, value) for p, value in zip(x, control) if value is not None]
        if kept:
            axis.hlines([scale * value for _, value in kept], [p - width * 0.46 for p, _ in kept], [p + width * 0.46 for p, _ in kept],
                        color="black", linewidth=1.1, zorder=4)
    axis.set_xticks(x)
    axis.set_xticklabels(groups, fontsize=7.5)
    axis.set_ylim(0, top)
    axis.set_title(title, loc="left", fontsize=9.5)
    axis.set_ylabel(ylabel, fontsize=8.5)
    axis.tick_params(axis="y", labelsize=8)
    axis.grid(axis="y", alpha=0.3)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--baseline", default="results/official_80")
    parser.add_argument("--runs", nargs="+", default=["results/mine_eot", "results/mine_multi"])
    parser.add_argument("--out", default="results/improvements.png")
    args = parser.parse_args()
    methods = [(ROOT / args.baseline).resolve(), *((ROOT / run).resolve() for run in args.runs)]

    def title(run: Path) -> str:
        settings = load(run / "settings.json")
        if settings is None:
            return run.name
        if settings.get("variant") == "eot":
            return "Improvement 1: clean + random reverb"
        if settings.get("variant") == "multi":
            return "Improvement 2: FreeVC + ECAPA-TDNN"
        if settings.get("variant") == "both":
            return "Both improvements combined"
        return "Original method (paper)"

    labels = [title(method) for method in methods]
    clone = [load(method / "clone" / "summary.json") for method in methods]
    seedvc = [load(method / "seedvc" / "sv_models_summary.json") for method in methods]
    displacement = [load(method / "encoder_displacement.json") for method in methods]

    # 每一块是 (横轴标签, 每种方法的柱高, 每种方法的对照, 标题, 纵轴名, 纵轴上限, 放大倍数, 小数位)；某种方法在这一块没有结果时柱高和对照都是 None
    panels = []
    freevc_groups, freevc_values, freevc_controls = [], [[None] * len(CONDITIONS) for _ in methods], [[None] * len(CONDITIONS) for _ in methods]
    for index, (name, label) in enumerate(CONDITIONS):
        if all(summary and name in summary and "protected" in summary[name] for summary in clone):
            freevc_groups.append(label)
            for method, summary in enumerate(clone):
                freevc_values[method][index] = summary[name]["protected"]["rejection_rate"]
                freevc_controls[method][index] = summary[name]["clean"]["rejection_rate"] if "clean" in summary[name] else None
    if freevc_groups:
        kept = [index for index, value in enumerate(freevc_values[0]) if value is not None]
        panels.append(([freevc_groups[index] for index in kept], [[row[index] for index in kept] for row in freevc_values],
                       [[row[index] for index in kept] for row in freevc_controls],
                       "FreeVC cloning: cloned speech rejected", "rejected (%)", 112, 100, 1))

    seedvc_values = [[None] * len(SEEDVC_MODELS) for _ in methods]
    seedvc_controls = [[None] * len(SEEDVC_MODELS) for _ in methods]
    for method, models in enumerate(seedvc):
        for index, (model, _) in enumerate(SEEDVC_MODELS):
            record = ((models or {}).get(model, {}).get("purify", {}).get("none"))
            if record and "protected" in record:
                seedvc_values[method][index] = record["protected"]["rejection_rate"]
                seedvc_controls[method][index] = record["clean"]["rejection_rate"] if "clean" in record else None
    if sum(any(row) for row in seedvc_values) >= 2:   # 至少两种方法有结果才值得比
        panels.append(([label for _, label in SEEDVC_MODELS], seedvc_values, seedvc_controls,
                       "Seed-VC cloning, no processing:\ncloned speech rejected", "rejected (%)", 112, 100, 1))

    if all(displacement):
        panels.append(([label for _, label in ENCODERS], [[entry[model]["displacement_over_speaker_distance"] for model, _ in ENCODERS] for entry in displacement],
                       [[None] * len(ENCODERS) for _ in methods], "How far the perturbation moves the embedding", "displacement / distance between speakers", 1.25, 1, 2))
    if not panels:
        raise SystemExit("还没有可以比较的结果")

    fig, axes = plt.subplots(1, len(panels), figsize=(4.9 * len(panels), 4.5), constrained_layout=True)
    axes = np.atleast_1d(axes)
    for axis, (groups, values, controls, title_text, ylabel, top, scale, digits) in zip(axes, panels):
        active = [index for index, row in enumerate(values) if any(row)]   # 这一块里有结果的方法；颜色跟着方法走
        bars(axis, groups, [values[index] for index in active], [controls[index] for index in active], [labels[index] for index in active],
             [COLORS[index % len(COLORS)] for index in active], title_text, ylabel, top, scale, digits)
    handles, names = axes[0].get_legend_handles_labels()
    control_line = Line2D([0], [0], color="black", linewidth=1.1)
    fig.legend([*handles, control_line], [*names, "short black line: reference = clean (control)"], loc="outside lower center",
               ncol=len(names) + 1, fontsize=9)
    out = ROOT / args.out
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"写入 {out}")


if __name__ == "__main__":
    main()
