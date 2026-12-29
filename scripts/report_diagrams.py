#!/usr/bin/env python
"""报告里解释方法和实验设计用的三张示意图 (中文标注)：
  1. results/figures/method_overview.png       方法流程图，并标出两处改进各作用在哪一步 (README 2.10 节)
  2. results/figures/feasible_domain.png       一条真实语音上的可行域：幅度谱、上界、优化得到的扰动、一帧的切片
  3. results/figures/closed_loop_protocol.png  闭环评测的流程 (对照组 / 实验组、克隆前处理、克隆、验证、判定)

用法 (项目根目录)：
    python scripts/report_diagrams.py                  # 三张都画
    python scripts/report_diagrams.py --only overview  # 只画某一张：overview / domain / protocol
可行域那张图里的掩蔽阈值、上下界和扰动，是直接用项目里的实现 (stm/core.py 的 _prepare) 在一条真实语音上算出来的；
保护结果取 results/official_80/audio 里的那一条 (论文的方法，80 步)。
画框图的文字如果超出了框，会在这里打印出来 (检查文字的包围盒)，方便改字。
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib

import matplotlib.patheffects as pe

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from stm.config import STMConfig  # noqa: E402
from stm.core import STM  # noqa: E402
from stm.paths import default_manifest  # noqa: E402
from stm.psychoacoustics import masking_threshold  # noqa: E402

SAMPLE_RATE = 16000
INK = "#1a202c"
GREY = "#4a5568"
PAPER = "#edf2f7"      # 论文原来的步骤
STEP = "#ffffff"       # 迭代里的每一步
EOT = "#2b6cb0"        # 改进一
MULTI = "#dd6b20"      # 改进二
EXAMPLE = "p225_train-01_0011234"   # "Please call Stella."，2 秒，是清单里第一条测试语音
OUT = ROOT / "results" / "figures"
BODY = 10.5            # 框里正文的字号 (图缩到版心宽度之后大约 8 pt)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DengXian"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "dejavusans"


# ------------------------------------------------------------------ 画框和箭头
def canvas(width: float, height: float):
    figure, axis = plt.subplots(figsize=(width, height))
    axis.set_xlim(0, 100)
    axis.set_ylim(-1, 101)
    axis.axis("off")
    axis._boxes = []   # type: ignore[attr-defined]   (框和框里的文字，画完之后检查文字有没有超出框)
    return figure, axis


def box(axis, x: float, y: float, w: float, h: float, text: str, *, fc: str = STEP, ec: str = INK, fs: float = BODY, bold: bool = False, lw: float = 1.2,
        color: str = INK, ls: str = "-") -> None:
    patch = FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc=fc, ec=ec, lw=lw, linestyle=ls)
    axis.add_patch(patch)
    label = axis.text(x, y, text, ha="center", va="center", fontsize=fs, color=color, linespacing=1.55, fontweight="bold" if bold else "normal")
    axis._boxes.append((patch, label))   # type: ignore[attr-defined]


def arrow(axis, start: tuple[float, float], end: tuple[float, float], *, color: str = INK, lw: float = 1.3, text: str | None = None,
          offset: tuple[float, float] = (1.5, 0), fs: float = 9.5) -> None:
    axis.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=15, color=color, lw=lw, shrinkA=0, shrinkB=0))
    if text:
        axis.text((start[0] + end[0]) / 2 + offset[0], (start[1] + end[1]) / 2 + offset[1], text, ha="left" if offset[0] >= 0 else "right", va="center",
                  fontsize=fs, color=color)


def save(figure, axis, out: Path) -> None:
    """保存之前检查每个框里的文字有没有超出框。"""
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    overflow = 0
    for patch, label in axis._boxes:   # type: ignore[attr-defined]
        text_box, patch_box = label.get_window_extent(renderer), patch.get_window_extent(renderer)
        if text_box.width > patch_box.width - 4 or text_box.height > patch_box.height - 2:
            overflow += 1
            print(f"  [文字超出框] {label.get_text()!r}")
    figure.savefig(out, dpi=220, bbox_inches="tight", pad_inches=0.08)
    if overflow:
        print(f"  {out.name}：有 {overflow} 处文字超出框")
    plt.close(figure)


# ------------------------------------------------------------------ 1. 方法流程图
def method_overview(out: Path) -> None:
    """左列主流程（输入 → STFT → 可行域 → 80 步迭代 → 输出），右栏两张改进卡片用折线箭头指到对应步骤。
    所有箭头 zorder=9、画在框之上，端点留空隙，避免箭头被框体遮盖。"""
    ink, slate, muted = "#1F2937", "#334155", "#64748B"
    paper, paper_edge = "#EEF2F7", "#8FA3B8"
    step_fill, step_edge = "#FFFFFF", "#B9C6D4"
    cont_fill, cont_edge = "#F8FAFC", "#64748B"
    start_fill, end_fill = "#334155", "#0F766E"
    blue, blue_edge, blue_fill = "#1D4ED8", "#60A5FA", "#EFF6FF"
    orange, orange_edge, orange_fill = "#C2410C", "#FB923C", "#FFF7ED"
    shadow = "#CBD5E1"
    checks: list[tuple] = []  # (文字, 容纳它的框, 内边距 px)：画完检查有没有文字溢出

    def rbox(ax, cx, cy, w, h, fc, ec, lw=1.2, rad=1.4, ls="-", z=3, drop=True, dx=0.32, dy=-0.40):
        if drop:
            ax.add_patch(FancyBboxPatch((cx - w / 2 + dx, cy - h / 2 + dy), w, h, boxstyle=f"round,pad=0,rounding_size={rad}",
                                        fc=shadow, ec="none", alpha=0.45, zorder=z - 1))
        patch = FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle=f"round,pad=0,rounding_size={rad}",
                               fc=fc, ec=ec, lw=lw, linestyle=ls, zorder=z)
        ax.add_patch(patch)
        return patch

    def pill(ax, cx, cy, w, h, fc, text, size, z=4):
        patch = rbox(ax, cx, cy, w, h, fc, "none", lw=0, rad=h / 2, z=z)
        label = ax.text(cx, cy - 0.05, text, ha="center", va="center", fontsize=size, color="white", fontweight="bold", zorder=z + 3)
        checks.append((label, patch, 4))
        return patch

    def arrow(ax, p0, p1, color=slate, lw=1.35, ms=12.5, z=9):
        ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=ms, color=color, lw=lw, shrinkA=0, shrinkB=0,
                                     zorder=z, capstyle="round", joinstyle="round"))

    def elbow(ax, pts, color, lw=1.7):
        xs, ys = zip(*pts)
        line, = ax.plot(xs, ys, color=color, lw=lw, solid_capstyle="round", solid_joinstyle="round", zorder=8)
        line.set_path_effects([pe.withStroke(linewidth=4.8, foreground="#FFFFFF"), pe.Normal()])  # 白描边：跨过大框边线时仍清晰

    fig = plt.figure(figsize=(9.0, 9.32), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(1.5, 101.5)
    ax.set_ylim(-4.2, 99.3)
    ax.set_aspect("equal")
    ax.axis("off")

    cx, width = 34.5, 61.0
    inner_w = 53.0
    step_l = cx - inner_w / 2

    # ---- 顶部：输入 → STFT → 可行域
    pill(ax, cx, 95.4, width, 5.2, start_fill, "原始语音 x（16 kHz）", 11.8)
    arrow(ax, (cx, 92.4), (cx, 89.9))
    ax.text(cx + 1.3, 91.15, "式 (1)(2)", fontsize=9.0, color=muted, ha="left", va="center", zorder=6)

    patch = rbox(ax, cx, 85.9, width, 7.2, paper, paper_edge, lw=1.25, rad=1.5)
    label = ax.text(cx, 85.9, "STFT：512 点 Hann 窗，步长 256\n得到幅度 |X| 与相位 φ（相位全程不变）",
                    fontsize=10.5, color=ink, ha="center", va="center", linespacing=1.70, zorder=6)
    checks.append((label, patch, 5))

    arrow(ax, (cx, 81.9), (cx, 79.4))

    patch = rbox(ax, cx, 73.8, width, 10.4, paper, paper_edge, lw=1.25, rad=1.5)
    label = ax.text(cx, 73.8, "可行域 [L, U]：由心理声学掩蔽阈值逐格确定\n可听格子：对数幅度最多 ±0.15（约 ±3 dB）\n"
                             "被掩蔽格子：上界抬到掩蔽阈值，下限 −4（约 −80 dB）",
                    fontsize=10.25, color=ink, ha="center", va="center", linespacing=1.76, zorder=6)
    checks.append((label, patch, 5))

    arrow(ax, (cx, 68.2), (cx, 65.7))

    # ---- 迭代的大框：论文的 Algorithm 1
    cont_top, cont_bot = 65.3, 14.8
    rbox(ax, cx, (cont_top + cont_bot) / 2, width, cont_top - cont_bot, cont_fill, cont_edge, lw=1.5, rad=1.8, z=2, dx=0.45, dy=-0.5)
    ax.text(cx, 61.7, "迭代 80 步：Adam（学习率 1，每步 ×0.9）", fontsize=11.8, fontweight="bold", color=ink, ha="center", va="center", zorder=6)

    def step(cy_, h, num, title, desc, desc_fs=9.95):
        patch = rbox(ax, cx, cy_, inner_w, h, step_fill, step_edge, lw=1.15, rad=1.3, z=4, dx=0.25, dy=-0.30)
        ax.add_patch(plt.Circle((step_l + 3.6, cy_), 1.55, fc=slate, ec="none", zorder=7))
        ax.text(step_l + 3.6, cy_ - 0.08, str(num), fontsize=9.8, color="white", fontweight="bold", ha="center", va="center", zorder=8)
        tx = step_l + 6.4
        top_y = cy_ + (h / 2 - 2.35)
        label = ax.text(tx, top_y, title, fontsize=10.8, fontweight="bold", color=ink, ha="left", va="center", zorder=7)
        checks.append((label, patch, 4))
        lines = desc.count("\n") + 1
        desc_top = top_y - 2.15
        block_h = (lines - 1) * 2.05
        label = ax.text(tx, desc_top - block_h / 2, desc, fontsize=desc_fs, color="#374151", ha="left", va="center", linespacing=1.62, zorder=7)
        checks.append((label, patch, 4))

    step(53.4, 7.6, 1, "重建", "幅度改为 $|X|\\cdot 10^{\\delta}$，配回原相位 φ，逆 STFT 得到 $x'$")
    arrow(ax, (cx, 49.2), (cx, 46.8))
    step(43.4, 6.0, 2, "过编码器", "把 $x'$ 送进克隆模型的说话人编码器，得到嵌入 $e(x')$")
    arrow(ax, (cx, 40.0), (cx, 37.6))
    step(31.9, 10.6, 3, "计算损失：把 $e(x')$ 推向目标说话人",
         "目标：参考库里与本人距离第 6 远的说话人\n损失：L1 距离 + (1 − 余弦相似度) + 0.2·TV($\\delta$)")
    arrow(ax, (cx, 26.2), (cx, 23.8))
    step(20.2, 6.4, 4, "更新并裁剪", "梯度只传给 δ，Adam 走一步后把 δ 硬裁剪回可行域")

    # ---- 输出
    arrow(ax, (cx, 14.4), (cx, 12.0))
    pill(ax, cx, 8.6, width, 6.0, end_fill, "受保护语音 x′（导出为 WAV）", 11.6)
    arrow(ax, (cx, 5.2), (cx, 2.95), color="#94A3B8", lw=1.15, ms=11)
    patch = rbox(ax, cx, -0.05, width, 5.0, "#FBFCFD", "#94A3B8", lw=1.0, rad=1.4, ls=(0, (4, 2.2)), z=3, drop=False)
    label = ax.text(cx, -0.08, "人耳听不出差别，编码器却把 $x'$ 当成目标说话人", fontsize=10.0, color=muted,
                    ha="center", va="center", zorder=6)
    checks.append((label, patch, 5))

    # ---- 右栏：两处改进各改在哪一步
    rx, rw = 84.5, 29.0
    r_left = rx - rw / 2

    def card(top, bottom, color, edge, fill, title, body):
        cy = (top + bottom) / 2
        patch = rbox(ax, rx, cy, rw, top - bottom, fill, edge, lw=1.6, rad=1.6, z=4, dx=0.35, dy=-0.42)
        label = ax.text(rx, top - 3.6, title, fontsize=11.3, fontweight="bold", color=color, ha="center", va="center", zorder=7)
        checks.append((label, patch, 4))
        ax.plot([r_left + 3.0, rx + rw / 2 - 3.0], [top - 5.9, top - 5.9], color=edge, lw=0.9, alpha=0.9, zorder=6)
        lines = body.count("\n") + 1
        label = ax.text(rx, top - 8.9 - (lines - 1) * 3.25 / 2, body, fontsize=9.75, color="#374151",
                        ha="center", va="center", linespacing=1.72, zorder=7)
        checks.append((label, patch, 5))

    a_top, a_bot = 63.3, 40.5
    card(a_top, a_bot, blue, blue_edge, blue_fill, "改进一 · 抗混响",
         "每一步把 $x'$ 再卷上一段\n随机混响（0.1–0.5 秒），\n干净与混响两路各过一次\n编码器，两项损失相加")
    b_top, b_bot = 39.2, 16.4
    card(b_top, b_bot, orange, orange_edge, orange_fill, "改进二 · 双编码器",
         "损失中再加入一个编码器\nECAPA-TDNN 及其目标\n说话人嵌入，与 FreeVC\n的损失按权重 w 相加")

    # 折线连接：卡片 → 对应步骤，跨过大框边线处有白描边
    elbow(ax, [(r_left, (a_top + a_bot) / 2), (67.6, (a_top + a_bot) / 2), (67.6, 43.4), (64.4, 43.4)], blue)
    arrow(ax, (64.6, 43.4), (62.1, 43.4), color=blue, lw=1.7, ms=13.5)
    elbow(ax, [(r_left, (b_top + b_bot) / 2), (67.6, (b_top + b_bot) / 2), (67.6, 31.9), (64.4, 31.9)], orange)
    arrow(ax, (64.6, 31.9), (62.1, 31.9), color=orange, lw=1.7, ms=13.5)

    ax.text(rx, 11.6, "两处改进均不改变\n可行域、80 步迭代与硬裁剪", fontsize=9.2, color=muted,
            ha="center", va="center", linespacing=1.65, zorder=6)

    # ---- 保存前检查文字是否溢出，必要时自动缩字号
    overflow = 0
    for _ in range(8):
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        shrunk = False
        for label, patch, pad in checks:
            text_box, patch_box = label.get_window_extent(renderer), patch.get_window_extent(renderer)
            if text_box.width > patch_box.width - 2 * pad or text_box.height > patch_box.height - 2 * pad:
                label.set_fontsize(label.get_fontsize() - 0.2)
                shrunk = True
        if not shrunk:
            break
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for label, patch, pad in checks:
        text_box, patch_box = label.get_window_extent(renderer), patch.get_window_extent(renderer)
        if text_box.width > patch_box.width - 2 * pad or text_box.height > patch_box.height - 2 * pad:
            overflow += 1
            print(f"  [文字超出框] {label.get_text()!r}")
    if overflow:
        print(f"  {out.name}：有 {overflow} 处文字超出框")
    fig.savefig(out, dpi=240)
    plt.close(fig)


# ------------------------------------------------------------------ 2. 可行域
def feasible_domain(out: Path, run: str) -> None:
    manifest = ROOT / default_manifest()
    with manifest.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    clean_path = manifest.parent / next(row["wav"] for row in rows if row["utt_id"] == EXAMPLE)
    clean, _ = sf.read(clean_path, dtype="float32")
    protected, _ = sf.read(ROOT / run / "audio" / f"{EXAMPLE}.wav", dtype="float32")

    stm = STM(lambda waveform: waveform, STMConfig(), "cpu")   # 这一步用不到编码器：只借 _prepare 算掩蔽阈值和上下界
    waveform = torch.from_numpy(np.ascontiguousarray(clean))
    log_magnitude, _, lower, upper = stm._prepare(waveform, SAMPLE_RATE)
    spectra = torch.stft(waveform * stm.config.scale_factor, return_complex=True, **stm._stft_kwargs)
    log_threshold = torch.log10(masking_threshold(spectra, SAMPLE_RATE) / stm.config.scale_factor + stm.config.log_epsilon)
    perturbed = torch.stft(torch.from_numpy(np.ascontiguousarray(protected)) * stm.config.scale_factor, return_complex=True, **stm._stft_kwargs)
    delta = torch.log10(perturbed.abs() / stm.config.scale_factor + stm.config.log_epsilon) - log_magnitude

    db = lambda value: 20 * value.numpy()  # noqa: E731  (log10 幅度 -> dB)
    level, bounds_low, bounds_high, threshold_db = db(log_magnitude), db(log_magnitude + lower), db(log_magnitude + upper), db(log_threshold)
    frames = level.shape[1]
    seconds = frames * stm.config.hop_length / SAMPLE_RATE
    reference = float(level.max())
    frequencies = np.linspace(0, SAMPLE_RATE / 2, level.shape[0])
    extent = (0, seconds, 0, SAMPLE_RATE / 2)

    figure, axes = plt.subplots(2, 2, figsize=(8.6, 6.6))
    image = axes[0, 0].imshow(level, vmin=reference - 80, vmax=reference, origin="lower", aspect="auto", extent=extent, cmap="magma", interpolation="nearest")
    figure.colorbar(image, ax=axes[0, 0], fraction=0.046, pad=0.03, label="幅度 (dB)")
    image = axes[0, 1].imshow(np.minimum(bounds_high - level, 30), vmin=0, vmax=30, origin="lower", aspect="auto", extent=extent, cmap="viridis", interpolation="nearest")
    figure.colorbar(image, ax=axes[0, 1], fraction=0.046, pad=0.03, label="最多抬高 (dB)")
    image = axes[1, 0].imshow(db(delta), vmin=-6, vmax=6, origin="lower", aspect="auto", extent=extent, cmap="RdBu_r", interpolation="nearest")
    figure.colorbar(image, ax=axes[1, 0], fraction=0.046, pad=0.03, label="扰动 (dB)")
    for axis, title in zip((axes[0, 0], axes[0, 1], axes[1, 0]), ("(a) 原始语音的幅度谱 |X|", "(b) 上界 U：每个格子最多能抬高多少", "(c) 优化得到的扰动 δ（80 步之后）")):
        axis.set_title(title, fontsize=11)
        axis.set_ylabel("频率 (Hz)")
    for axis in (axes[0, 0], axes[1, 0]):
        axis.set_xlabel("时间 (s)")

    # ---- (d) 一帧的切片：取能量最高的一帧 (落在元音上)
    frame = int(level.max(axis=0).argmax())
    axis = axes[1, 1]
    axis.fill_between(frequencies, bounds_low[:, frame], bounds_high[:, frame], color="#c6f6d5", linewidth=0, label="可行域 [L, U]")
    axis.plot(frequencies, level[:, frame], color=INK, linewidth=1.5, label="|X|（原始幅度）")
    axis.plot(frequencies, threshold_db[:, frame], color=GREY, linewidth=1.1, linestyle="--", label="掩蔽阈值")
    axis.plot(frequencies, bounds_high[:, frame], color="#2f855a", linewidth=1.0, linestyle=":", label="上界 U")
    axis.plot(frequencies, bounds_low[:, frame], color="#2f855a", linewidth=1.0, linestyle=":", label="下界 L")
    axis.plot(frequencies, level[:, frame] + db(delta)[:, frame], color=MULTI, linewidth=1.3, label="|X|·10^δ（优化之后）")
    axis.set_xlim(0, 5000)
    axis.set_ylim(reference - 55, reference + 14)
    axis.set_xlabel("频率 (Hz)")
    axis.set_ylabel("幅度 (dB)")
    axis.set_title(f"(d) 第 {frame + 1} 帧（{frame * stm.config.hop_length / SAMPLE_RATE:.2f} s）上的可行域", fontsize=11)
    axis.grid(alpha=0.25)
    axis.legend(fontsize=8, loc="upper right", ncol=2)
    figure.suptitle(f"一条真实语音上的可行域（{EXAMPLE}：“Please call Stella.”，{seconds:.1f} s）", fontsize=11.5)
    figure.tight_layout()
    figure.savefig(out, dpi=200)
    plt.close(figure)
    audible = (bounds_high - bounds_low) <= 6.0 + 1e-6
    at_bound = ((delta - lower).abs() < 1e-4).logical_or((delta - upper).abs() < 1e-4)
    print(f"可行域：{frames} 帧；可听的格子 (宽度 6 dB) 占 {float(audible.mean()):.1%}；"
          f"可听格子里扰动贴着上界或下界的占 {float(at_bound[audible].float().mean()):.1%}；被掩蔽格子里 {float(at_bound[~audible].float().mean()):.1%}")


# ------------------------------------------------------------------ 3. 闭环评测的流程
def closed_loop_protocol(out: Path) -> None:
    figure, axis = canvas(8.4, 7.8)
    axis.set_ylim(-7, 101)
    two, three = 11.0, 14.5     # 两行、三行文字的框的高度
    box(axis, 50, 95.0, 94, two, "VCTK 的 104 位说话人，每人 5 条测试语音，共 520 条\n（记其中一条为 x，它的说话人为 v）", fc=PAPER)
    arrow(axis, (50, 89.5), (50, 85.8))
    box(axis, 50, 80.3, 94, two, "保护（论文的方法或两处改进）：x → x′\n每条语音只用 x、参考库和编码器来算，不用任何克隆模型", fc=PAPER)
    arrow(axis, (27, 74.8), (27, 71.1))
    arrow(axis, (73, 74.8), (73, 71.1))
    box(axis, 27, 65.6, 42, two, "对照组\n参考语音 = 干净的 x", fc="#f7fafc")
    box(axis, 73, 65.6, 42, two, "实验组\n参考语音 = 受保护的 x′", fc="#f7fafc")
    arrow(axis, (27, 60.1), (27, 56.4))
    arrow(axis, (73, 60.1), (73, 56.4))
    box(axis, 50, 50.9, 94, two, "可选：克隆之前先对参考语音做一步处理\n（共 25 种：转码 / 信号处理 / 复合链路；也可以不做）", fc="#f7fafc")
    arrow(axis, (50, 45.4), (50, 41.7))
    box(axis, 50, 34.45, 94, three, "克隆模型：把“内容来源”（另一位说话人的一条语音）\n转换成参考语音的音色，得到合成语音 y\n"
                                   "FreeVC（论文的设定）；换成 Seed-VC 就是在检验向没针对过的模型迁移", fc=PAPER)
    arrow(axis, (50, 27.2), (50, 23.5))
    box(axis, 50, 18.0, 94, two, "说话人验证：比较 y 与 v 的注册语音，得到相似度 s\n（FreeVC 用 ECAPA-TDNN；Seed-VC 另用四个验证模型分别判）", fc=PAPER)
    arrow(axis, (27, 12.5), (27, 8.8))
    arrow(axis, (73, 12.5), (73, 8.8))
    box(axis, 27, 3.3, 42, two, "s < 0.4244 → 拒绝\n保护成功", fc="#c6f6d5", ec="#2f855a", color="#22543d")
    box(axis, 73, 3.3, 42, two, "s ≥ 0.4244 → 通过\n克隆成功，保护失败", fc="#fed7d7", ec="#c53030", color="#742a2a")
    save(figure, axis, out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", choices=["overview", "domain", "protocol"], default=None)
    parser.add_argument("--run", default="results/official_80", help="可行域那张图里受保护语音所在的结果文件夹")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = {"overview": lambda: method_overview(OUT / "method_overview.png"),
            "protocol": lambda: closed_loop_protocol(OUT / "closed_loop_protocol.png"),
            "domain": lambda: feasible_domain(OUT / "feasible_domain.png", args.run)}
    for name, job in jobs.items():
        if args.only in (None, name):
            job()
            print(f"写入 {OUT}")


if __name__ == "__main__":
    main()
