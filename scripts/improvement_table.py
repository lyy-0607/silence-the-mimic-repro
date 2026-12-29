#!/usr/bin/env python
"""把两处改进 (README 2.10 节) 的结果和原方法放在同一张表里，免得手抄数字出错。

用法 (项目根目录)：
    python scripts/improvement_table.py --baseline results/official_80 --runs results/mine_eot results/mine_multi                  # 打印
    python scripts/improvement_table.py --baseline results/official_80 --runs results/mine_eot results/mine_multi --update-readme  # 写进 README

每一行是一项指标，每一列是一种保护方法。闭环评测的格子里写"参考 = 受保护时的被拒率 / 参考 = 干净时的被拒率"。
某个方法缺某项结果 (比如没有跑 Seed-VC) 就写 —。README 里这张表跟在 <!-- generated:improvements --> 注释后面。
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MARKER = "<!-- generated:improvements -->"
CONDITIONS = ("none", "reverb", "chain-reverb", "opus-9k", "mp3-64k", "quant8", "resample8k", "bp300-3400", "pn20db", "babble10db")
VERIFIERS = ("ecapa", "xvect", "wavlm", "campp")


def light_purifiers():
    """按文件路径加载 stm/purifiers.py：常规 import 会先执行 stm/__init__.py 导入 torch，这里用不着。"""
    spec = importlib.util.spec_from_file_location("stm_purifiers_light", ROOT / "stm" / "purifiers.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def title(run: Path) -> str:
    settings = load(run / "settings.json")
    if settings is None:              # 这个目录还没有结果
        return run.name
    variant = settings.get("variant")
    weight = (settings.get("config") or {}).get("second_weight")
    suffix = "" if weight in (None, 1.0) else f"（第二个编码器的权重 {weight:g}）"
    if variant == "eot":
        return "改进一：每一步干净波形 + 随机混响波形"
    if variant == "multi":
        return "改进二：FreeVC + ECAPA-TDNN 两个编码器" + suffix
    if variant == "both":
        return "组合：两处改进合在一起" + suffix
    return "原方法（官方实现）" if settings.get("engine") == "official" else "原方法（自己的实现）"


def rejection(record: dict | None) -> str:
    clean, protected = (record or {}).get("clean"), (record or {}).get("protected")
    if not clean or not protected:
        return "—"
    return f"**{protected['rejection_rate']:.1%}** / {clean['rejection_rate']:.1%}"


def row(label: str, cells: list[str]) -> str:
    return f"| {label} | " + " | ".join(cells) + " |"


def build(baseline: Path, runs: list[Path]) -> str:
    purifiers = light_purifiers().PURIFIERS
    methods = [baseline, *runs]
    lines = ["| 指标 | " + " | ".join(title(method) for method in methods) + " |", "|---|" + "---|" * len(methods)]

    quality = [load(method / "summary.json") for method in methods]
    lines.append(row("音质：PESQ-WB / STOI / SNR", [f"{q['pesq_wb_mean']:.3f} / {q['stoi_mean']:.3f} / {q['snr_db_mean']:.1f} dB" if q else "—" for q in quality]))
    for device, file in (("GPU", "improvement_timing.json"), ("CPU", "improvement_timing_cpu.json")):
        timing = load(ROOT / "results" / file)
        if not timing:   # 耗时只在同一台机器、同一次测量里可比，所以用单独测的结果 (scripts/timing_benchmark.py)，不用各次实验里记录的值
            continue
        cells = []
        for method in methods:
            seconds = (timing.get(method.name) or {}).get("median")
            cells.append(f"{seconds:.1f} 秒" if seconds is not None else "—")
        lines.append(row(f"每条语音的保护耗时（中位数，{device}）", cells))

    clone = [load(method / "clone" / "summary.json") for method in methods]
    if any(clone):
        lines.append(row("FreeVC 闭环（ECAPA-TDNN 判定）：受保护 / 干净", ["—" for _ in methods]))
        for name in CONDITIONS:
            cells = [rejection(summary.get(name)) if summary else "—" for summary in clone]
            if any(cell != "—" for cell in cells):
                lines.append(row("　" + ("不做处理" if name == "none" else purifiers[name][0]), cells))

    seedvc = [load(method / "seedvc" / "sv_models_summary.json") for method in methods]
    if any(seedvc[1:]):   # 只列至少一种改进方法测过的处理；原方法自己的 Seed-VC 结果在 2.7 节的表里
        present = [name for name in ("none", "reverb", "opus-9k", "babble10db")
                   if any(name in ((models or {}).get("ecapa") or {}).get("purify", {}) for models in seedvc[1:])]
        lines.append(row("Seed-VC 闭环（ECAPA-TDNN 判定）：受保护 / 干净", ["—" for _ in methods]))
        for name in present:
            cells = [rejection(models["ecapa"]["purify"].get(name)) if models else "—" for models in seedvc]
            lines.append(row("　" + ("不做处理" if name == "none" else purifiers[name][0]), cells))

    displacement = [load(method / "encoder_displacement.json") for method in methods]
    if any(displacement):
        lines.append(row("嵌入位移 ÷ 说话人间距（FreeVC 空间 / ECAPA-TDNN 空间）",
                         [f"{d['freevc']['displacement_over_speaker_distance']:.2f} / {d['ecapa']['displacement_over_speaker_distance']:.2f}" if d else "—" for d in displacement]))
    return "\n".join(lines)


def update_readme(table: str) -> None:
    path = ROOT / "README.md"
    lines = path.read_bytes().decode("utf-8").replace("\r\n", "\n").split("\n")   # 统一成 LF 再按行处理
    index = lines.index(MARKER)
    end = index + 1
    while end < len(lines) and lines[end] == "":
        end += 1
    start = end
    while end < len(lines) and lines[end].startswith("|"):
        end += 1
    block = ["", *table.split("\n")]
    if end == start:   # 这个位置还没有表：表后面补一个空行
        block.append("")
    lines[index + 1 : end] = block
    with path.open("w", encoding="utf-8", newline="\n") as handle:   # 仓库里的文件一律用 LF
        handle.write("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--baseline", default="results/official_80", help="原方法的结果目录")
    parser.add_argument("--runs", nargs="+", required=True, help="改进方法的结果目录 (scripts/run_experiment.py --variant ...)")
    parser.add_argument("--update-readme", action="store_true")
    args = parser.parse_args()
    table = build((ROOT / args.baseline).resolve(), [(ROOT / run).resolve() for run in args.runs])
    if args.update_readme:
        update_readme(table)
        print("README.md 里 2.10 节的表已更新")
    else:
        print(table)


if __name__ == "__main__":
    main()
