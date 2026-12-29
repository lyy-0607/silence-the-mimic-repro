#!/usr/bin/env python
"""受保护语音首尾的越界尖峰：它在哪里、有多大 (README 2.10 节)。

逆 STFT 在信号的首尾不能完全重叠相加，扰动在那两段里会被放大，少数语音的最后几个采样点因此远超满刻度
(官方实现和自己的实现都有，是方法本身的边界效应)。这里把每条受保护语音分成三段：开头 edge_ms 毫秒、结尾 edge_ms 毫秒、中间；
量每一段里扰动的最大幅度，以及整条语音的峰值超出 1 多少。只用 CPU，不需要模型。

用法 (项目根目录)：
    python scripts/edge_guard_locate.py --runs results/official_80 results/mine_eot --per-speaker 5
输出 results/edge_guard_locate.json。
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", nargs="+", default=["results/official_80", "results/mine_eot", "results/mine_multi", "results/mine_both"])
    parser.add_argument("--manifest", default="data/vctk_16k/manifest.csv" if (ROOT / "data/vctk_16k/manifest.csv").is_file() else "sample_data/manifest.csv")
    parser.add_argument("--per-speaker", type=int, default=0, help="每位说话人取前几条测试语音 (0 = 全部)")
    parser.add_argument("--edge-ms", type=float, default=30.0, help="首尾各算多长的一段")
    parser.add_argument("--out", default="results/edge_guard_locate.json")
    args = parser.parse_args()

    manifest = ROOT / args.manifest
    with manifest.open(encoding="utf-8") as handle:
        rows = [row for row in csv.DictReader(handle) if row["role"] == "test"]
    if args.per_speaker:
        chosen, count = [], {}
        for row in rows:
            if count.get(row["speaker"], 0) < args.per_speaker:
                count[row["speaker"]] = count.get(row["speaker"], 0) + 1
                chosen.append(row)
        rows = chosen
    edge = int(args.edge_ms * 16)
    output = dict(edge_ms=args.edge_ms, runs={})
    for run in args.runs:
        folder = ROOT / run
        if not (folder / "audio").is_dir():
            raise SystemExit(f"找不到 {folder / 'audio'}：先运行 scripts/run_experiment.py --out {run}")
        peaks, start, end, middle, over = [], [], [], [], []
        worst = []
        for row in rows:
            path = folder / "audio" / f"{row['utt_id']}.wav"
            if not path.is_file():
                continue
            clean, _ = sf.read(manifest.parent / row["wav"], dtype="float32")
            protected, _ = sf.read(path, dtype="float32")
            length = min(clean.size, protected.size)
            clean, protected = clean[:length], protected[:length]
            perturbation = np.abs(protected - clean)
            peaks.append(float(np.abs(protected).max()))
            start.append(float(perturbation[:edge].max()))
            end.append(float(perturbation[-edge:].max()))
            middle.append(float(perturbation[edge:-edge].max()))
            beyond = np.flatnonzero(np.abs(protected) > 1.0)
            if beyond.size:
                over.append(dict(utt_id=row["utt_id"], peak=round(float(np.abs(protected).max()), 3), samples=int(beyond.size),
                                 last_from_end=int(length - 1 - beyond[-1]), first_from_end=int(length - 1 - beyond[0])))
        over.sort(key=lambda item: -item["peak"])
        output["runs"][folder.name] = dict(
            n_clips=len(peaks), peak_over_one=len(over), peak_max=round(max(peaks), 2), peak_median=round(float(np.median(peaks)), 4),
            perturbation_max_start_median=round(float(np.median(start)), 5), perturbation_max_end_median=round(float(np.median(end)), 5),
            perturbation_max_middle_median=round(float(np.median(middle)), 5), worst=over[:8],
        )
        print(f"== {folder.name}：{len(peaks)} 条，峰值超过 1 的 {len(over)} 条 ==")
        print(f"  扰动的最大幅度 (中位数)：开头 {np.median(start):.4f}，结尾 {np.median(end):.4f}，中间 {np.median(middle):.4f}")
        for item in over[:5]:
            print(f"  {item['utt_id']}: 峰值 {item['peak']}，越界 {item['samples']} 个采样点，距结尾 {item['last_from_end']}–{item['first_from_end']} 个采样点")
    (ROOT / args.out).write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"写入 {ROOT / args.out}")


if __name__ == "__main__":
    main()
