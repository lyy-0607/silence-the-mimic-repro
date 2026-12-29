#!/usr/bin/env python
"""把闭环评测 (scripts/clone_eval.py) 的结果画成图。

用法 (项目根目录)：
    python scripts/clone_figures.py --run results/official_80            # 先跑 scripts/purify_quality.py 得到每种处理的音质代价

输出 <run>/clone/figures/ (有相应结果文件才画)：
  protection.png            论文表 III 的四种净化和三种日常转码：参考=干净与参考=受保护的克隆结果被拒绝的比例
  sv_shift.png              不做处理时，每条语音的克隆结果与本人的相似度：参考=干净 vs 参考=受保护
  purify_extended.png       全部克隆前处理，按"保护带来的提升"排序，右边是处理对音质的损伤
  verifier_models.png       四个说话人验证模型下的提升和副作用 (scripts/sv_models_eval.py)
  perturbation_survival.png 扰动保留多少 与 闭环里保护提升多少 的关系 (scripts/perturbation_survival.py)
另外 <run>/seedvc/figures/seedvc_models.png (Seed-VC) 和 <run>/figures/encoder_displacement.png (五个编码器上的位移)。
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CLEAN, PROTECTED, ALERT = "#2b6cb0", "#dd6b20", "#c53030"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True)
    args = parser.parse_args()
    clone = ROOT / args.run / "clone"
    summary = json.loads((clone / "summary.json").read_text(encoding="utf-8"))
    with (clone / "metrics.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    (clone / "figures").mkdir(exist_ok=True)

    # 复制一份脚本里用到的中文标签，避免在这里再 import 一遍 (那会加载 torch / librosa)
    labels = {"none": "None", "quant8": "8-bit quant.", "resample8k": "8 kHz resample", "freqfilter": "Shelf filter",
              "griffinlim": "Griffin-Lim", "mp3-64k": "MP3 ~64 kbps", "mp3-32k": "MP3 ~36 kbps", "ulaw8k": "mu-law 8 kHz"}
    paper_none = {"clean": 0.0, "protected": 98.8}   # 论文表 I 中 FreeVC + STM 在 ECAPA-TDNN 上的保护成功率
    paper_table3 = {"quant8": 99.6, "resample8k": 96.2, "freqfilter": 91.6, "griffinlim": 91.2}   # 论文表 III

    order = [name for name in labels if name in summary]
    x = np.arange(len(order))
    width = 0.38
    clean = np.array([summary[name]["clean"]["rejection_rate"] * 100 for name in order])
    protected = np.array([summary[name]["protected"]["rejection_rate"] * 100 for name in order])
    clean_ci = np.array([[summary[name]["clean"]["rejection_rate_ci95"][0] * 100, summary[name]["clean"]["rejection_rate_ci95"][1] * 100] for name in order])
    prot_ci = np.array([[summary[name]["protected"]["rejection_rate_ci95"][0] * 100, summary[name]["protected"]["rejection_rate_ci95"][1] * 100] for name in order])

    fig, axis = plt.subplots(figsize=(max(7.0, 1.25 * len(order) + 2.5), 4.4), constrained_layout=True)
    axis.bar(x - width / 2, clean, width, color=CLEAN, label="reference = original audio (control)",
             yerr=np.vstack([clean - clean_ci[:, 0], clean_ci[:, 1] - clean]), capsize=3)
    axis.bar(x + width / 2, protected, width, color=PROTECTED, label="reference = protected audio (STM)",
             yerr=np.vstack([protected - prot_ci[:, 0], prot_ci[:, 1] - protected]), capsize=3)
    for index, name in enumerate(order):
        reference = paper_none["protected"] if name == "none" else paper_table3.get(name)
        if reference is not None:
            axis.plot([index + width / 2 - 0.19, index + width / 2 + 0.19], [reference, reference], color=ALERT, linewidth=2)
    from matplotlib.lines import Line2D

    axis.axhline(paper_none["protected"], color=ALERT, linestyle=":", linewidth=1)
    handles, labels_legend = axis.get_legend_handles_labels()
    handles.append(Line2D([0], [0], color=ALERT, linewidth=2))
    labels_legend.append(f"red dash: paper Table III ({', '.join(str(paper_table3[n]) for n in order if n in paper_table3)})")
    handles.append(Line2D([0], [0], color=ALERT, linestyle=":", linewidth=1))
    labels_legend.append("dotted line: paper Table I (98.8%)")
    axis.legend(handles, labels_legend, fontsize=8, loc="center left", bbox_to_anchor=(0.01, 0.62))
    axis.set_xticks(x)
    axis.set_xticklabels([labels[name] for name in order], rotation=20, ha="right")
    axis.set_ylabel("Cloned speech rejected by the verifier (%)")
    axis.set_ylim(0, 108)
    axis.set_title("FreeVC clones the reference audio; ECAPA-TDNN checks it against the speaker's enrollment", loc="left", fontsize=10)
    axis.grid(axis="y", alpha=0.3)
    fig.savefig(clone / "figures" / "protection.png", dpi=150)
    plt.close(fig)

    base = [row for row in rows if row["purify"] == "none"]
    clean_rows = {row["utt_id"]: float(row["sv_victim"]) for row in base if row["base"] == "clean"}
    prot_rows = {row["utt_id"]: float(row["sv_victim"]) for row in base if row["base"] == "protected"}
    shared = sorted(set(clean_rows) & set(prot_rows))
    a = np.array([clean_rows[utt_id] for utt_id in shared])
    b = np.array([prot_rows[utt_id] for utt_id in shared])
    threshold = summary["sv_threshold"]
    fig, axis = plt.subplots(figsize=(5.8, 4.4), constrained_layout=True)
    axis.scatter(a, b, s=12, color=PROTECTED)
    axis.axhline(threshold, color=ALERT, linestyle="--", linewidth=0.9, label=f"threshold (EER) = {threshold:.3f}")
    axis.axvline(threshold, color=ALERT, linestyle=":", linewidth=0.6)
    axis.set_xlabel("cloned from original audio: similarity to the speaker")
    axis.set_ylabel("cloned from protected audio: similarity to the speaker")
    accepted_clean = np.mean(a >= threshold) * 100
    rejected_protected = np.mean(b < threshold) * 100
    axis.set_title(f"{len(shared)} utterances | control accepted {accepted_clean:.1f}% | protected rejected {rejected_protected:.1f}%", loc="left", fontsize=10)
    axis.legend(fontsize=8, loc="upper left")
    axis.grid(alpha=0.3)
    fig.savefig(clone / "figures" / "sv_shift.png", dpi=150)
    plt.close(fig)
    print(f"  {clone / 'figures' / 'protection.png'}\n  {clone / 'figures' / 'sv_shift.png'}")

    extra = [name for name in summary if name not in labels and name != "none" and isinstance(summary[name], dict) and "protected" in summary[name]]
    if extra and (clone / "purify_quality.json").is_file():
        print("  " + str(draw_extended(clone, summary, ["none"] + [name for name in order + extra if name != "none"])))

    # 有哪些结果文件就画哪些 (2.6 节的四个验证模型、2.7 节的 Seed-VC、机理分析)
    run = ROOT / args.run
    drawers = (
        ("verifier_models", lambda: draw_verifier_models(clone)),
        ("seedvc_models", lambda: draw_seedvc(run)),
        ("encoder_displacement", lambda: draw_encoder_displacement(run)),
        ("perturbation_survival", lambda: draw_perturbation_survival(clone)),
    )
    for name, drawer in drawers:
        try:
            path = drawer()
        except Exception as error:  # noqa: BLE001  缺文件或数据不全就跳过，不影响前面的图
            print(f"  跳过 {name}：{error}")
            continue
        if path is not None:
            print("  " + str(path))


VERIFIERS = {"ecapa": "ECAPA-TDNN", "xvect": "x-vector", "wavlm": "WavLM-sv", "campp": "CAM++"}


def draw_verifier_models(clone: Path) -> Path | None:
    """四个说话人验证模型下的闭环结果 (README 2.6 节)：左边是保护带来的提升，右边是处理本身让多少正常克隆失败。

    每行一种克隆前处理 (按 ECAPA-TDNN 下的提升排序)，每列一个验证模型。同一行在四列里颜色深浅一致，说明排序不依赖验证模型。
    """
    path = clone / "sv_models_summary.json"
    if not path.is_file():
        return None
    models = json.loads(path.read_text(encoding="utf-8"))
    columns = list(models)
    order = sorted(models[columns[0]]["purify"],
                   key=lambda name: -(models[columns[0]]["purify"][name]["protected"]["rejection_rate"] - models[columns[0]]["purify"][name]["clean"]["rejection_rate"]))
    gain = np.array([[100 * (models[m]["purify"][n]["protected"]["rejection_rate"] - models[m]["purify"][n]["clean"]["rejection_rate"]) for m in columns] for n in order])
    collateral = np.array([[100 * models[m]["purify"][n]["clean"]["rejection_rate"] for m in columns] for n in order])
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 0.27 * len(order) + 1.5), gridspec_kw=dict(width_ratios=[1, 1]), constrained_layout=True)
    newline = chr(10)   # 标题分两行写 (下面的补丁脚本里反斜杠容易被吃掉，所以不用转义序列)
    panels = ((axes[0], gain, "Blues", 70, "{:+.0f}", "Protection gain" + newline + "(protected minus control, percentage points)"),
              (axes[1], collateral, "Oranges", 100, "{:.0f}", "Control rejected" + newline + "(the processing alone breaks this many clones, %)"))
    for axis, data, cmap, limit, fmt, title in panels:
        image = axis.imshow(data, aspect="auto", cmap=cmap, vmin=0, vmax=limit)
        axis.set_xticks(range(len(columns)))
        axis.set_xticklabels([VERIFIERS.get(column, column) for column in columns], fontsize=9)
        axis.set_yticks(range(len(order)))
        axis.set_yticklabels([SHORT.get(name, name) for name in order], fontsize=8)
        for row in range(len(order)):
            for column in range(len(columns)):
                value = data[row, column]
                axis.text(column, row, fmt.format(value), ha="center", va="center", fontsize=7.5, color="white" if value > 0.55 * limit else "#1a202c")
        axis.set_title(title, loc="left", fontsize=9.5)
        fig.colorbar(image, ax=axis, shrink=0.75)
    axes[1].set_yticklabels([])
    path = clone / "figures" / "verifier_models.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def draw_seedvc(run: Path) -> Path | None:
    """第二个克隆模型 Seed-VC (README 2.7 节)：每种克隆前处理下，四个验证模型给"参考=干净 / 参考=受保护"的克隆结果的被拒率。"""
    path = run / "seedvc" / "sv_models_summary.json"
    if not path.is_file():
        return None
    models = json.loads(path.read_text(encoding="utf-8"))
    columns = list(models)
    wanted = ("none", "reverb", "opus-9k", "babble10db")
    names = [name for name in wanted if name in models[columns[0]]["purify"]]
    palette = {"ecapa": "#2b6cb0", "xvect": "#2f855a", "wavlm": "#805ad5", "campp": "#dd6b20"}
    x = np.arange(len(names))
    width = 0.8 / (2 * len(columns))
    fig, axis = plt.subplots(figsize=(11.5, 4.6), constrained_layout=True)
    handles = []
    for index, model in enumerate(columns):
        color = palette.get(model, "#4a5568")
        for half, base in enumerate(("clean", "protected")):
            values = [100 * models[model]["purify"][name][base]["rejection_rate"] for name in names]
            solid = base == "protected"
            offset = -0.4 + width * (2 * index + half + 0.5)
            axis.bar(x + offset, values, width, color=color, alpha=1.0 if solid else 0.3, edgecolor=color, linewidth=0.6)
            handles.append(Patch(facecolor=color, alpha=1.0 if solid else 0.3, edgecolor=color,
                                 label=f"{VERIFIERS.get(model, model)}: cloned from {'protected' if solid else 'original'} audio"))
    axis.set_xticks(x)
    axis.set_xticklabels(["No processing" if name == "none" else SHORT.get(name, name) for name in names], fontsize=9)
    axis.set_ylabel("Cloned speech rejected (%)")
    axis.set_ylim(0, 108)
    axis.set_title("Seed-VC (STM was not optimized against it): 520 utterances, four verifiers", loc="left", fontsize=10)
    axis.grid(axis="y", alpha=0.3)
    axis.legend(handles=handles, fontsize=7.5, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.12), frameon=False)
    path = path.parent / "figures" / "seedvc_models.png"
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def draw_encoder_displacement(run: Path) -> Path | None:
    """同一份扰动在五个说话人编码器里各把嵌入推了多远 (scripts/encoder_displacement.py)。"""
    path = run / "encoder_displacement.json"
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    names = list(data)
    caption = {"freevc": "FreeVC speaker encoder\n(STM optimizes against it)", "ecapa": "ECAPA-TDNN", "xvect": "x-vector", "wavlm": "WavLM-sv",
               "campp": "CAM++\n(Seed-VC's speaker encoder)"}
    moved = [data[name]["displacement_over_speaker_distance"] for name in names]
    natural = [data[name]["within_speaker_distance"] / data[name]["speaker_distance"] for name in names]
    x = np.arange(len(names))
    fig, axis = plt.subplots(figsize=(8.6, 4.3), constrained_layout=True)
    axis.bar(x, moved, width=0.58, color=[ALERT if name == "freevc" else "#a0aec0" for name in names],
             label="how far the perturbation moves the embedding")
    axis.scatter(x, natural, marker="_", s=700, linewidths=2.5, color="#1a202c", zorder=3,
                 label="natural distance between two utterances of the same speaker")
    for position, value, ratio in zip(x, moved, [data[name]["displacement_over_within"] for name in names]):
        axis.text(position, value + 0.03, f"{value:.2f}\n({ratio:.2f}x the natural distance)", ha="center", va="bottom", fontsize=8.5)
    axis.set_xticks(x)
    axis.set_xticklabels([caption.get(name, name) for name in names], fontsize=9)
    axis.set_ylabel("embedding displacement / distance between speakers")
    axis.set_ylim(0, 1.3)
    axis.set_xlim(-0.65, len(names) - 0.35)
    axis.set_title("The same perturbation, measured in five speaker-embedding spaces (520 utterances)", loc="left", fontsize=10)
    axis.grid(axis="y", alpha=0.3)
    axis.legend(fontsize=8.5, loc="upper right", framealpha=0.95)
    path = run / "figures" / "encoder_displacement.png"
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


OFFSETS = ((5, 3), (-5, 3)) + tuple((dx, dy) for step in range(1, 7) for dx, dy in
                                   ((5, 3 + 10 * step), (5, -9 - 10 * step), (-5, 3 + 10 * step), (-5, -9 - 10 * step))) + ((-5, -9),)


def _place_labels(axis, points: list[tuple[float, float, str]], fontsize: float = 6.8) -> None:
    """给散点加标签：按纵坐标从低到高，每个点依次试几个偏移，放到既不压住别的点、也不压住已放好的标签的位置 (结果稳定)。

    要在整张图的布局定下来之后再调用：标签也是坐标系里的图元，边加边重排的话这里量到的位置就作废了。
    points 里每项是 (横坐标, 纵坐标, 标签文字)。
    """
    from matplotlib.transforms import Bbox

    figure = axis.figure
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    frame = axis.get_window_extent(renderer)
    occupied = [Bbox.from_bounds(*(axis.transData.transform((abscissa, ordinate)) - 5), 10, 10) for abscissa, ordinate, _ in points]

    def measure(abscissa, ordinate, label, dx, dy):
        text = axis.annotate(label, (abscissa, ordinate), xytext=(dx, dy), textcoords="offset points", fontsize=fontsize, color="#4a5568",
                             ha="left" if dx >= 0 else "right")
        box = text.get_window_extent(renderer).expanded(1.08, 1.2)
        text.remove()
        return box

    for abscissa, ordinate, label in sorted(points, key=lambda point: (point[1], point[0])):
        boxes = [(offset, measure(abscissa, ordinate, label, *offset)) for offset in OFFSETS]
        free = [item for item in boxes if frame.containsx(item[1].x0) and frame.containsx(item[1].x1) and frame.containsy(item[1].y0)
                and frame.containsy(item[1].y1) and not any(item[1].overlaps(other) for other in occupied)]
        (dx, dy), box = free[0] if free else boxes[0]       # 都不行就放在右上角
        axis.annotate(label, (abscissa, ordinate), xytext=(dx, dy), textcoords="offset points", fontsize=fontsize, color="#4a5568",
                      ha="left" if dx >= 0 else "right")
        occupied.append(box)


def draw_perturbation_survival(clone: Path) -> Path | None:
    """扰动存活度 (scripts/perturbation_survival.py)。

    左：横轴是处理之后原来的扰动还剩多少 (信号层面)，纵轴是嵌入位移还剩多少 (编码器层面)；
    右：嵌入位移的保留率 与 闭环评测里保护带来的提升。
    """
    path = clone / "perturbation_survival.json"
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    entries = {name: entry for name, entry in data["processing"].items() if name != "none"}
    if not entries:
        return None
    color_of = {name: color for _, color, members in GROUPS for name in members}
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.6), constrained_layout=True)

    left = [(entry["projection"], entry["encoder_retention"], name)
            for name, entry in entries.items() if entry.get("projection") is not None and entry.get("encoder_retention") is not None]
    right = [(entry["encoder_retention"], 100 * entry["closed_loop"]["gain"], name) for name, entry in entries.items() if entry.get("encoder_retention") is not None]
    for axis, points, abscissa, ordinate in ((axes[0], left, 0, 1), (axes[1], right, 0, 1)):
        axis.scatter([p[abscissa] for p in points], [p[ordinate] for p in points], s=46, color=[color_of.get(p[2], "#718096") for p in points], zorder=3)
        axis.grid(alpha=0.3)
    axes[0].set_xlabel("Original perturbation left after the processing" + chr(10) + "(projection; 1 = untouched, 0 = gone)", fontsize=9)
    axes[0].set_ylabel("Embedding displacement left" + chr(10) + "(1 = the FreeVC encoder is pushed as far as before)", fontsize=9)
    axes[0].set_title(f"Survival in the signal vs. survival in the encoder ({data['n_clips']} utterances)", loc="left", fontsize=10)
    axes[0].set_xlim(-0.04, 1.34)       # 右边和上边各留一块空白放标签：多数处理都挤在横坐标 1 附近
    axes[0].set_ylim(0.15, 1.17)
    rho = data["correlation"].get("encoder_retention__vs__gain", {}).get("spearman")
    axes[1].set_title(f"Protection gain vs. displacement left (Spearman rho = {rho:+.2f}, {len(right)} processings)", loc="left", fontsize=10)
    axes[1].set_xlabel("Embedding displacement left", fontsize=9)
    axes[1].set_ylabel("Protection gain in the closed loop (percentage points)", fontsize=9)
    axes[1].set_xlim(0.15, 1.34)
    axes[1].set_ylim(-4, 84)
    handles = [Line2D([0], [0], marker="o", color="none", markerfacecolor=color, markersize=7, label=title) for title, color, _ in GROUPS]
    fig.legend(handles=handles, fontsize=8, loc="outside lower center", ncol=5)
    fig.suptitle("Why does a processing before cloning weaken the protection? (FreeVC, ECAPA-TDNN)", fontsize=10.5, ha="left", x=0.01)

    fig.canvas.draw()                 # 先让 constrained_layout 把布局定下来，再固定布局放标签
    fig.set_layout_engine("none")
    _place_labels(axes[0], [(p[0], p[1], SHORT.get(p[2], p[2])) for p in left])
    _place_labels(axes[1], [(p[0], p[1], SHORT.get(p[2], p[2])) for p in right])
    path = clone / "figures" / "perturbation_survival.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


# 扩充的处理 (stm/purifiers.py 里登记的名字)：图上用的英文短标签，以及按类别的颜色
PITCH_CHANGED = ("ps+2", "chain-edit")   # 变调改变了语音本身，PESQ 不反映损伤
SHORT = {
    "none": "No processing", "quant8": "8-bit quantization", "resample8k": "8 kHz resampling", "freqfilter": "Shelf filter -30 dB",
    "griffinlim": "Griffin-Lim reconstruction", "mp3-64k": "MP3 ~64 kbps", "mp3-32k": "MP3 ~36 kbps", "ulaw8k": "mu-law 8 kHz",
    "flac": "FLAC (lossless)", "opus-26k": "Opus ~26 kbps", "ogg-35k": "Vorbis ~35 kbps", "mp3-21k": "MP3 ~21 kbps", "opus-9k": "Opus ~9 kbps",
    "bp300-3400": "Band-pass 300-3400 Hz", "smooth": "5-point smoothing", "ps+2": "Pitch +2 semitones", "pn20db": "Pink noise, 20 dB SNR",
    "babble10db": "Babble noise, 10 dB SNR", "reverb": "Reverberation 0.3 s", "specgate": "Spectral gating", "vad-trim": "Silence removal",
    "chain-voice": "Voice message: noise -> MP3 -> band-pass", "chain-denoise": "Denoise -> MP3", "chain-edit": "Pitch +2 st -> MP3",
    "chain-reverb": "Far field: reverb -> noise -> MP3", "chain-strong": "Gate -> Griffin-Lim -> MP3 21k",
}
GROUPS = (
    ("paper, Table III", "#4a5568", ("quant8", "resample8k", "freqfilter", "griffinlim")),
    ("everyday transcodings", "#2b6cb0", ("mp3-64k", "mp3-32k", "ulaw8k")),
    ("lower-bitrate codecs", "#2f855a", ("flac", "opus-26k", "ogg-35k", "mp3-21k", "opus-9k")),
    ("signal processing", "#805ad5", ("bp300-3400", "smooth", "ps+2", "pn20db", "babble10db", "reverb", "specgate", "vad-trim")),
    ("composite pipelines", "#dd6b20", ("chain-voice", "chain-denoise", "chain-edit", "chain-reverb", "chain-strong")),
)


def draw_extended(clone: Path, summary: dict, names: list[str]) -> Path:
    """全部克隆前处理的哑铃图，按"保护带来的提升"排序。

    每一行：空心圈 = 参考=干净时的被拒率 (处理本身就让多少克隆失败)，实心圈 = 参考=受保护时的被拒率 (保护在处理之后还剩多少)，
    两点之间连线的长度 = 保护带来的提升。右边是同一种处理之后干净语音的 PESQ (处理对音质的损伤)。
    """
    from matplotlib.lines import Line2D

    quality = json.loads((clone / "purify_quality.json").read_text(encoding="utf-8"))
    color_of = {name: color for _, color, members in GROUPS for name in members}
    color_of["none"] = "#1a202c"
    rows = []
    for name in names:
        if "clean" not in summary[name] or "protected" not in summary[name]:
            continue
        clean = summary[name]["clean"]["rejection_rate"] * 100
        protected = summary[name]["protected"]["rejection_rate"] * 100
        pesq = ((quality.get(name) or {}).get("clean") or {}).get("pesq_mean")
        rows.append((name, clean, protected, protected - clean, pesq))
    rows.sort(key=lambda row: -row[3])

    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 0.3 * len(rows) + 1.9), sharey=True,
                                      gridspec_kw=dict(width_ratios=[2.1, 1]), constrained_layout=True)
    for index, (name, clean, protected, _, pesq) in enumerate(rows):
        color = color_of.get(name, "#718096")
        left.plot([clean, protected], [index, index], color=color, linewidth=1.5, alpha=0.75, zorder=1)
        left.scatter(clean, index, facecolor="white", edgecolor=color, s=40, linewidths=1.5, zorder=2)
        left.scatter(protected, index, color=color, s=40, zorder=3)
        if name in PITCH_CHANGED:
            right.text(0.1, index, "n/a: the pitch itself changed", va="center", fontsize=7.5, color="#a0aec0")
        elif pesq is None:
            if name != "none":   # "不做处理"本来就没有音质统计
                right.text(0.1, index, "not measured", va="center", fontsize=7.5, color="#a0aec0")
        else:
            right.barh(index, pesq, color=color, alpha=0.8, height=0.62)
            right.text(pesq + 0.05, index, f"{pesq:.2f}", va="center", fontsize=7.5)

    left.set_yticks(range(len(rows)))
    left.set_yticklabels([SHORT.get(name, name) for name, *_ in rows], fontsize=8)
    left.set_xlim(0, 105)
    left.set_ylim(-0.7, len(rows) - 0.3)
    left.set_xlabel("Cloned speech rejected by ECAPA-TDNN (%)")
    left.grid(axis="x", alpha=0.3)
    left.axvline(summary["none"]["clean"]["rejection_rate"] * 100, color="#a0aec0", linestyle=":", linewidth=0.9)
    handles = [Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor="#1a202c", markersize=7, label="cloned from unprotected audio (processing damage)"),
               Line2D([0], [0], marker="o", color="none", markerfacecolor="#1a202c", markersize=7, label="cloned from protected audio (protection left)")]
    handles += [Line2D([0], [0], color=color, linewidth=3, label=title) for title, color, _ in GROUPS]
    left.legend(handles=handles, fontsize=7.5, loc="upper left", framealpha=0.95)
    left.set_title("Does the protection survive the processing? (FreeVC, 520 utterances)", loc="left", fontsize=10)
    right.set_xlim(0, 5.4)
    right.set_xlabel("PESQ of processed audio\n(vs. original; higher = less damage)", fontsize=9)
    right.grid(axis="x", alpha=0.3)
    right.set_title("Cost of the processing", loc="left", fontsize=10)
    path = clone / "figures" / "purify_extended.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path



if __name__ == "__main__":
    main()
