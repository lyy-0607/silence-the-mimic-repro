#!/usr/bin/env python
"""把多次实验的汇总并成一张表 (迭代数消融、TV 消融、自己实现 vs 官方实现等)。

用法 (项目根目录)：
    python scripts/ablation_table.py --baseline results/official_80 \
        --runs results/official_iter20 results/official_iter40 results/official_iter160 results/official_tv0

只统计所有实验共有的语音 (按 utt_id 取交集)。每个实验都应先运行 scripts/evaluate.py。
输出打印到屏幕，并写到 <baseline 目录的上级>/ablation_table.csv。
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(name: str) -> tuple[dict, dict[str, dict]]:
    run = ROOT / name
    summary_path = run / "summary.json"
    if not summary_path.is_file():
        raise SystemExit(f"{run / 'summary.json'} 不存在，先运行 scripts/evaluate.py --run {name}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    with (run / "metrics.csv").open(encoding="utf-8") as handle:
        metrics = {row["utt_id"]: row for row in csv.DictReader(handle)}
    return summary, metrics


def average(rows: list[dict], key: str) -> float:
    values = [float(row[key]) for row in rows if row.get(key) not in (None, "", "nan") and not math.isnan(float(row[key]))]
    return statistics.fmean(values) if values else float("nan")


def describe(config: dict, base: dict) -> str:
    """列出与基线不同的超参数 (只比较两边都有的键：自己实现的配置类比官方少了几个用不到的参数)。"""
    keys = [key for key in sorted(set(config) & set(base)) if config.get(key) != base.get(key)]
    return ", ".join(f"{key}={config[key]}" for key in keys) if keys else "基线"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--runs", nargs="+", required=True)
    args = parser.parse_args()

    names = [args.baseline] + args.runs
    loaded = {name: load(name) for name in names}
    shared = set.intersection(*[set(metrics) for _, metrics in loaded.values()])
    if not shared:
        raise SystemExit("这些实验没有共同的语音")
    base_config = loaded[args.baseline][0]["settings"].get("config", {})

    table = []
    for name in names:
        summary, metrics = loaded[name]
        rows = [metrics[utt_id] for utt_id in sorted(shared)]
        rejected = sum(int(row["rejected"]) for row in rows)
        config = summary["settings"].get("config", {})
        table.append(
            dict(
                run=name.split("/")[-1],
                engine=summary["settings"].get("engine", "?"),
                setting=describe(config, base_config),
                n=len(rows),
                protection_rate=round(rejected / len(rows), 4),
                sv_clean=round(average(rows, "sv_clean"), 4),
                sv_protected=round(average(rows, "sv_protected"), 4),
                pesq_wb=round(average(rows, "pesq_wb"), 4),
                stoi=round(average(rows, "stoi"), 4),
                snr_db=round(average(rows, "snr_db"), 2),
                protect_seconds=round(average(rows, "protect_seconds"), 4),
            )
        )

    header = f"{'实验':<22}{'设置':<34}{'条数':>5}{'保护成功率':>10}{'SV 干净':>9}{'SV 受保护':>10}{'PESQ':>8}{'STOI':>8}{'SNR':>7}{'秒/条':>8}"
    print(f"共同语音 {len(shared)} 条\n{header}")
    for row in table:
        print(
            f"{row['run']:<22}{row['setting']:<34}{row['n']:>5}{row['protection_rate']:>10.1%}{row['sv_clean']:>9.3f}"
            f"{row['sv_protected']:>10.3f}{row['pesq_wb']:>8.3f}{row['stoi']:>8.3f}{row['snr_db']:>7.1f}{row['protect_seconds']:>8.2f}"
        )
    output = (ROOT / args.baseline).parent / "ablation_table.csv"
    with output.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(table[0].keys()))
        writer.writeheader()
        writer.writerows(table)
    print(f"\n写入 {output}")


if __name__ == "__main__":
    main()
