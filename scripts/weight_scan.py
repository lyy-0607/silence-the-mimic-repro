#!/usr/bin/env python
"""改进二的第二个编码器权重 w 扫描：w = 0.5 / 1 / 2，外加论文的方法 (相当于 w = 0) 作对照。

四个结果文件夹都用同一批 104 条语音 (每位说话人的第一条测试语音)。w = 1 的那一组取自 results/mine_multi 里相同的语音。
每条曲线上看的是：
  - FreeVC 闭环里的保护成功率 (受保护语音当参考，不做处理)
  - Seed-VC 闭环里的保护成功率 (四个验证模型分别判；要有 <run>/seedvc/sv_models.csv)
  - 音质 (PESQ)
  - 两个编码器里的位移 (要有 <run>/encoder_displacement.json 或只统计这 104 条的 encoder_displacement_subset.json)

用法 (项目根目录)：
    python scripts/weight_scan.py --runs results/official_80 results/mine_multi_w05 results/mine_multi results/mine_multi_w2
输出 results/weight_scan.json 和 results/weight_scan.png。缺哪项结果就跳过哪一项。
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

ROOT = Path(__file__).resolve().parents[1]
VERIFIERS = (("ecapa", "ECAPA-TDNN\n(used in improvement 2)"), ("campp", "CAM++\n(Seed-VC's encoder)"), ("xvect", "x-vector"), ("wavlm", "WavLM-sv"))
VERIFIER_COLORS = {"ecapa": "#2b6cb0", "campp": "#c53030", "xvect": "#2f855a", "wavlm": "#805ad5"}


def rows(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def mean(values: list[float]) -> float | None:
    return round(float(np.mean(values)), 4) if values else None


def errors(values: list[float], entries: list[dict]) -> list[list[float]]:
    """百分数的 95% 置信区间画成误差棒 (下、上两段)；比率的四舍五入可能让下段差一点点变成负数，这里截到 0。"""
    return [[max(0.0, value - entry["ci95"][0] * 100) for value, entry in zip(values, entries)],
            [max(0.0, entry["ci95"][1] * 100 - value) for value, entry in zip(values, entries)]]


def wilson(successes: int, total: int, z: float = 1.96) -> list[float]:
    if total == 0:
        return [float("nan"), float("nan")]
    share = successes / total
    spread = z * np.sqrt(share * (1 - share) / total + z**2 / (4 * total**2))
    centre = (share + z**2 / (2 * total)) / (1 + z**2 / total)
    return [round(float((centre - spread) / (1 + z**2 / total)), 4), round(float((centre + spread) / (1 + z**2 / total)), 4)]


def collect(run: Path, wanted: set[str]) -> dict:
    settings = json.loads((run / "settings.json").read_text(encoding="utf-8"))
    weight = settings["config"].get("second_weight", 1.0) if settings.get("variant") in ("multi", "both") else 0.0
    metrics = [row for row in rows(run / "metrics.csv") if row["utt_id"] in wanted]
    cloning = [row for row in rows(run / "clone" / "metrics.csv") if row["utt_id"] in wanted and row["purify"] == "none"]
    entry: dict = dict(weight=weight, n=len(metrics))
    column = lambda source, key: [float(row[key]) for row in source]  # noqa: E731
    entry.update(pesq=mean(column(metrics, "pesq_wb")), stoi=mean(column(metrics, "stoi")), snr_db=mean(column(metrics, "snr_db")),
                 freevc_encoder_cosine=mean(column(metrics, "freevc_cos_clean_protected")))
    for base in ("clean", "protected"):
        part = [row for row in cloning if row["base"] == base]
        rejected = sum(int(row["rejected"]) for row in part)
        entry[f"freevc_{base}"] = dict(n=len(part), rejected=rejected, rate=round(rejected / len(part), 4) if part else None,
                                       ci95=wilson(rejected, len(part)), similarity=mean(column(part, "sv_victim")))
    direct = sum(int(row["rejected"]) for row in metrics)
    entry["ecapa_direct_protected"] = dict(n=len(metrics), rejected=direct, rate=round(direct / len(metrics), 4) if metrics else None,
                                           similarity=mean(column(metrics, "sv_protected")))
    displacement_path = run / "encoder_displacement_subset.json"
    if not displacement_path.is_file():
        displacement_path = run / "encoder_displacement.json"
    if displacement_path.is_file():
        displacement = json.loads(displacement_path.read_text(encoding="utf-8"))
        entry["displacement"] = {
            model: dict(n=value["n"], cosine_to_own_protected=value["cosine_to_own_protected"], nearest_changed_protected=value["nearest_changed_protected"],
                        displacement_over_speaker_distance=value["displacement_over_speaker_distance"])
            for model, value in displacement.items()
        }
        entry["displacement_file"] = displacement_path.name
    seedvc = [row for row in rows(run / "seedvc" / "sv_models.csv") if row["utt_id"] in wanted and row["purify"] == "none"]
    if seedvc:
        entry["seedvc"] = {}
        for model, _ in VERIFIERS:
            entry["seedvc"][model] = {}
            for base in ("clean", "protected"):
                part = [row for row in seedvc if row["model"] == model and row["base"] == base]
                rejected = sum(int(row["rejected"]) for row in part)
                entry["seedvc"][model][base] = dict(n=len(part), rejected=rejected, rate=round(rejected / len(part), 4) if part else None, ci95=wilson(rejected, len(part)),
                                                    similarity=mean(column(part, "similarity")))
    return entry


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", nargs="+", default=["results/official_80", "results/mine_multi_w05", "results/mine_multi", "results/mine_multi_w2"])
    parser.add_argument("--out", default="results/weight_scan")
    args = parser.parse_args()

    runs = [(ROOT / run).resolve() for run in args.runs]
    for run in runs:
        if not (run / "settings.json").is_file():
            raise SystemExit(f"找不到 {run / 'settings.json'}：先按 README 4.6 节跑实验 (--out {run.name})")
    ids = [{row["utt_id"] for row in rows(run / "metrics.csv")} for run in runs]
    wanted = set.intersection(*ids) if ids else set()
    entries = [dict(run=run.name, **collect(run, wanted)) for run in runs]
    entries.sort(key=lambda entry: entry["weight"])
    payload = dict(n=len(wanted), runs=entries)
    out = ROOT / args.out
    out.with_suffix(".json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    weights = [entry["weight"] for entry in entries]
    figure, axes = plt.subplots(1, 3, figsize=(14, 4.2))

    # ---- FreeVC 闭环
    axis = axes[0]
    values = [entry["freevc_protected"]["rate"] * 100 for entry in entries]
    bars = errors(values, [entry["freevc_protected"] for entry in entries])
    axis.errorbar(weights, values, yerr=bars, marker="o", capsize=3, color="#dd6b20", linewidth=1.8, label="Protected reference")
    axis.plot(weights, [entry["freevc_clean"]["rate"] * 100 for entry in entries], linestyle="--", color="black", linewidth=1.2, label="Unprotected reference (control)")
    axis.set_title("FreeVC closed loop", fontsize=11)
    axis.set_ylabel("Clones rejected (%)")
    axis.set_ylim(0, 105)
    axis.legend(fontsize=8, loc="center right")

    # ---- Seed-VC 闭环 (四个验证模型)
    axis = axes[1]
    for model, label in VERIFIERS:
        points = [entry for entry in entries if entry.get("seedvc") and entry["seedvc"].get(model, {}).get("protected", {}).get("n")]
        if len(points) < 2:
            continue
        x = [entry["weight"] for entry in points]
        y = [entry["seedvc"][model]["protected"]["rate"] * 100 for entry in points]
        bars = errors(y, [entry["seedvc"][model]["protected"] for entry in points])
        axis.errorbar(x, y, yerr=bars, marker="o", capsize=3, color=VERIFIER_COLORS[model], linewidth=1.8, label=f"{label.replace(chr(10), ' ')}: protected")
        axis.plot(x, [entry["seedvc"][model]["clean"]["rate"] * 100 for entry in points], linestyle=":", color=VERIFIER_COLORS[model], linewidth=1.0)
    axis.set_title("Seed-VC closed loop (dotted: unprotected control)", fontsize=11)
    axis.set_ylabel("Clones rejected (%)")
    axis.set_ylim(0, 105)
    axis.legend(fontsize=7, loc="lower right")

    # ---- 音质和位移
    axis = axes[2]
    axis.plot(weights, [entry["pesq"] for entry in entries], marker="s", color="#4a5568", linewidth=1.8, label="PESQ (audio quality)")
    axis.set_ylabel("PESQ")
    axis.set_ylim(2.3, 3.1)
    right = axis.twinx()
    right.plot(weights, [entry["freevc_encoder_cosine"] for entry in entries], marker="^", color="#dd6b20", linewidth=1.8, linestyle="--", label="cos in FreeVC's encoder")
    if all("displacement" in entry and "ecapa" in entry["displacement"] for entry in entries):
        right.plot(weights, [entry["displacement"]["ecapa"]["cosine_to_own_protected"] for entry in entries], marker="v", color="#2b6cb0", linewidth=1.8, linestyle="--",
                   label="cos in ECAPA-TDNN")
    right.set_ylabel("cosine between embeddings\nof x and protected x'")
    right.set_ylim(0, 1.05)
    lines = axis.get_legend_handles_labels()[0] + right.get_legend_handles_labels()[0]
    labels = axis.get_legend_handles_labels()[1] + right.get_legend_handles_labels()[1]
    axis.legend(lines, labels, fontsize=7, loc="center right")
    axis.set_title("Audio quality and displacement", fontsize=11)

    for axis in axes:
        axis.set_xticks(weights, [f"{weight:g}" for weight in weights])
        axis.set_xlabel("Weight w of the second encoder (0 = the paper's method)")
        axis.grid(axis="y", alpha=0.3)
    figure.suptitle(f"Weight sweep of improvement 2 on the same {len(wanted)} clips", fontsize=10)
    figure.tight_layout()
    figure.savefig(out.with_suffix(".png"), dpi=170)
    print(f"写入 {out.with_suffix('.json')} 和 {out.with_suffix('.png')} ({len(wanted)} 条语音)")
    print(f"  {'w':>4}{'PESQ':>7}{'FreeVC':>8}{'(对照)':>8}{'直接判定':>9}  Seed-VC: " + "  ".join(f"{model:>7}" for model, _ in VERIFIERS))
    for entry in entries:
        seedvc = entry.get("seedvc", {})
        print(f"  {entry['weight']:>4g}{entry['pesq']:>7.3f}{entry['freevc_protected']['rate']:>8.1%}{entry['freevc_clean']['rate']:>8.1%}{entry['ecapa_direct_protected']['rate']:>9.1%}          "
              + "  ".join(f"{(seedvc.get(model, {}).get('protected', {}).get('rate') or float('nan')):>7.1%}" for model, _ in VERIFIERS))


if __name__ == "__main__":
    main()
