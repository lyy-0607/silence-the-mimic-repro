#!/usr/bin/env python
"""对比两次实验（通常是"自己实现"与"官方实现"）在同一批语音上的输出是否一致。

用法 (项目根目录)：
    python scripts/compare_runs.py --a results/mine_80 --b results/official_80

对每条共同的语音比较：受保护波形的最大逐点差、两者余弦相似度、目标说话人是否一致、
ECAPA 相似度之差、耗时之比。结果打印并写到 <a>/compare_<b 的名字>.json。
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]


def read(path: Path) -> tuple[dict, list[dict]]:
    summary = json.loads((path / "summary.json").read_text(encoding="utf-8")) if (path / "summary.json").is_file() else {}
    metrics = {}
    if (path / "metrics.csv").is_file():
        with (path / "metrics.csv").open(encoding="utf-8") as handle:
            metrics = {row["utt_id"]: row for row in csv.DictReader(handle)}
    return summary, metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--a", required=True, help="自己的实验目录")
    parser.add_argument("--b", required=True, help="对照的实验目录")
    args = parser.parse_args()
    run_a, run_b = ROOT / args.a, ROOT / args.b
    records_a = {json.loads(path.read_text(encoding="utf-8"))["utt_id"] for path in (run_a / "records").glob("*.json")}
    records_b = {json.loads(path.read_text(encoding="utf-8"))["utt_id"] for path in (run_b / "records").glob("*.json")}
    shared = sorted(records_a & records_b)
    if not shared:
        raise SystemExit("两次实验没有共同的语音")
    summary_a, metrics_a = read(run_a)
    summary_b, metrics_b = read(run_b)

    max_diff, cosines, same_target, sv_gap, time_ratio = [], [], [], [], []
    for utt_id in shared:
        a, _ = sf.read(run_a / "audio" / f"{utt_id}.wav", dtype="float32")
        b, _ = sf.read(run_b / "audio" / f"{utt_id}.wav", dtype="float32")
        length = min(a.size, b.size)
        a, b = a[:length], b[:length]
        max_diff.append(float(np.abs(a - b).max()))
        cosines.append(float(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-20)))
        record_a = json.loads((run_a / "records" / f"{utt_id}.json").read_text(encoding="utf-8"))
        record_b = json.loads((run_b / "records" / f"{utt_id}.json").read_text(encoding="utf-8"))
        same_target.append(record_a["target_speaker"] == record_b["target_speaker"])
        if utt_id in metrics_a and utt_id in metrics_b:
            sv_gap.append(float(metrics_a[utt_id]["sv_protected"]) - float(metrics_b[utt_id]["sv_protected"]))
        time_ratio.append(record_a["protect_seconds"] / max(record_b["protect_seconds"], 1e-9))

    result = dict(
        a=args.a, b=args.b, n_shared=len(shared),
        waveform_max_abs_diff_median=float(np.median(max_diff)),
        waveform_max_abs_diff_max=float(np.max(max_diff)),
        waveform_cosine_min=float(np.min(cosines)),
        same_target_rate=float(np.mean(same_target)),
        sv_protected_gap_abs_median=float(np.median(np.abs(sv_gap))) if sv_gap else None,
        sv_protected_gap_abs_max=float(np.max(np.abs(sv_gap))) if sv_gap else None,
        protection_rate_a=summary_a.get("protection_rate"), protection_rate_b=summary_b.get("protection_rate"),
        pesq_a=summary_a.get("pesq_wb_mean"), pesq_b=summary_b.get("pesq_wb_mean"),
        protect_seconds_mean_a=summary_a.get("protect_seconds_mean"), protect_seconds_mean_b=summary_b.get("protect_seconds_mean"),
    )
    output = run_a / f"compare_{run_b.name}.json"
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"共同语音 {len(shared)} 条\n"
        f"  受保护波形最大逐点差: 中位数 {result['waveform_max_abs_diff_median']:.2e}, 最大 {result['waveform_max_abs_diff_max']:.2e}\n"
        f"  两版本受保护波形的余弦相似度: 最低 {result['waveform_cosine_min']:.6f}\n"
        f"  目标说话人一致率: {result['same_target_rate']:.1%}\n"
        + (f"  ECAPA 相似度之差 |a-b|: 中位数 {result['sv_protected_gap_abs_median']:.2e}, 最大 {result['sv_protected_gap_abs_max']:.2e}\n" if sv_gap else "")
        + f"  直接验证的被拒率 (不经过克隆): {result['protection_rate_a']} vs {result['protection_rate_b']} | PESQ: {result['pesq_a']} vs {result['pesq_b']} | "
        f"耗时: {result['protect_seconds_mean_a']} vs {result['protect_seconds_mean_b']} s/条\n"
        f"写入 {output}"
    )


if __name__ == "__main__":
    main()
