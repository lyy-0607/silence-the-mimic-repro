#!/usr/bin/env python
"""用户给的录音不是标准数据：电平可能很低、可能很短、可能先过了电话带通。这里量一下这些输入条件对保护的影响。

对每条语音在几种条件下各做一次保护 (自己实现的 stm/core.py，80 步)，看：
  - FreeVC 说话人编码器给原声和受保护语音的嵌入相似度 (越低 = 扰动把嵌入推得越远，保护越强)
  - PESQ、STOI、SNR (音质代价)
条件：
  original           原样
  quiet              电平压到 -30 dB
  quiet_normalized   电平压到 -30 dB 后，先抬回原来的峰值再做保护 (网页演示和 scripts/protect.py 对很轻的录音就是这么做的)
  short2.5 / short1.5  只取前 2.5 s / 1.5 s
  bandpass           先过 300–3400 Hz 的电话带通

用法 (项目根目录；需要 artifacts/ 下的参考库)：
    python scripts/input_conditions.py --out results/input_conditions --count 104 --device cuda:0
输出 <out>/metrics.csv (逐条) 和 <out>/input_conditions.json (各条件的平均)。
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for folder in (ROOT, ROOT / "vendor" / "silence-the-mimic-release"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from silence_the_mimic.encoders import create_attack_encoder  # noqa: E402  (官方仓库的适配器)
from stm import STM, STMConfig  # noqa: E402
from stm.evaluation import pesq_wb, stoi_score  # noqa: E402
from stm.paths import default_bank, default_manifest, freevc_checkpoint  # noqa: E402

SAMPLE_RATE = 16000
MIN_SECONDS = 4.5   # 只用不短于它的语音，这样截短的条件才有意义
QUIET = 0.0316      # -30 dB


def bandpass(wave: np.ndarray) -> np.ndarray:
    from scipy.signal import butter, sosfiltfilt

    data = sosfiltfilt(butter(4, [300, 3400], btype="bandpass", fs=SAMPLE_RATE, output="sos"), wave).astype(np.float32)
    peak = float(np.abs(data).max())
    return data * (0.98 / peak) if peak > 0.98 else data   # 滤波会让个别采样点略超过 1，核心算法要求输入在 ±1 之内


def conditions(wave: np.ndarray) -> dict[str, np.ndarray]:
    peak = float(np.abs(wave).max())
    quiet = wave * QUIET
    return {
        "original": wave,
        "quiet": quiet,
        "quiet_normalized": quiet * (peak / float(np.abs(quiet).max())),
        "short2.5": wave[: int(2.5 * SAMPLE_RATE)],
        "short1.5": wave[: int(1.5 * SAMPLE_RATE)],
        "bandpass": bandpass(wave),
    }


def nanmean(values) -> float:
    values = [float(value) for value in values if value == value]
    return round(statistics.fmean(values), 4) if values else float("nan")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", default=default_manifest())
    parser.add_argument("--bank", default=default_bank())
    parser.add_argument("--freevc-root", default="vendor/FreeVC")
    parser.add_argument("--checkpoint", default=freevc_checkpoint())
    parser.add_argument("--out", default="results/input_conditions")
    parser.add_argument("--count", type=int, default=104, help="最多用多少位说话人 (每人第一条够长的测试语音)")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    manifest_path = ROOT / args.manifest
    with manifest_path.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    speakers, clips = set(), []
    for row in rows:
        if row["role"] == "test" and row["speaker"] not in speakers and float(row["seconds"]) >= MIN_SECONDS:
            speakers.add(row["speaker"])
            clips.append((row["utt_id"], manifest_path.parent / row["wav"]))
        if len(clips) >= args.count:
            break
    if not clips:
        raise SystemExit(f"清单 {args.manifest} 里没有不短于 {MIN_SECONDS} s 的测试语音")

    device = torch.device(args.device)
    encoder = create_attack_encoder("freevc", model_root=str(ROOT / args.freevc_root), checkpoint=str(ROOT / args.checkpoint), device=device)
    bank = torch.load(ROOT / args.bank, map_location="cpu", weights_only=True)
    stm = STM(encoder, STMConfig(), device=device)

    def embed(wave: np.ndarray) -> torch.Tensor:
        with torch.no_grad():
            return encoder(torch.from_numpy(np.ascontiguousarray(wave)).to(device)).detach().float().cpu()

    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    metrics_path = out / "metrics.csv"
    fieldnames = ["utt_id", "condition", "seconds", "encoder_cosine", "pesq_wb", "stoi", "snr_db", "protect_seconds"]
    done = set()
    rows_out: list[dict] = []
    if metrics_path.is_file():   # 支持中断续跑
        with metrics_path.open(encoding="utf-8") as handle:
            rows_out = list(csv.DictReader(handle))
        done = {(row["utt_id"], row["condition"]) for row in rows_out}

    started = time.time()
    for index, (utt_id, path) in enumerate(clips, 1):
        wave, rate = sf.read(path, dtype="float32")
        assert rate == SAMPLE_RATE, rate
        for name, data in conditions(wave).items():
            if (utt_id, name) in done:
                continue
            tensor = torch.from_numpy(np.ascontiguousarray(data)).to(device)
            clock = time.perf_counter()
            protected = stm.protect(tensor, sample_rate=SAMPLE_RATE, referral_bank=bank, seed=42).waveform.detach().float().cpu().numpy()
            seconds = time.perf_counter() - clock
            protected = np.clip(protected, -1.0, 1.0)
            noise = protected - data
            rows_out.append(dict(
                utt_id=utt_id, condition=name, seconds=round(data.size / SAMPLE_RATE, 3),
                encoder_cosine=round(float(F.cosine_similarity(embed(data), embed(protected), dim=0)), 5),
                pesq_wb=round(pesq_wb(data, protected), 4), stoi=round(stoi_score(data, protected), 5),
                snr_db=round(float(10 * np.log10((data**2).sum() / max((noise**2).sum(), 1e-20))), 3), protect_seconds=round(seconds, 3),
            ))
        if index % 8 == 0 or index == len(clips):
            with metrics_path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(rows_out)
            print(f"  {index}/{len(clips)} 条语音  {time.time() - started:.0f}s", flush=True)

    summary: dict[str, dict] = {}
    for name in ("original", "quiet", "quiet_normalized", "short2.5", "short1.5", "bandpass"):
        subset = [row for row in rows_out if row["condition"] == name]
        if subset:
            summary[name] = {key: nanmean(row[key] for row in subset) for key in ("encoder_cosine", "pesq_wb", "stoi", "snr_db")}
            summary[name]["n"] = len(subset)
            summary[name]["pesq_median"] = round(statistics.median(float(row["pesq_wb"]) for row in subset if row["pesq_wb"] == row["pesq_wb"]), 4)
            summary[name]["encoder_cosine_median"] = round(statistics.median(float(row["encoder_cosine"]) for row in subset), 4)
            summary[name]["pesq_below_2"] = sum(1 for row in subset if row["pesq_wb"] == row["pesq_wb"] and float(row["pesq_wb"]) < 2.0)
    (out / "input_conditions.json").write_text(
        json.dumps(dict(n_clips=len(clips), min_seconds=MIN_SECONDS, results=summary), ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"\n== {len(clips)} 条语音 (每条不短于 {MIN_SECONDS} s) ==")
    print(f"  {'条件':<20}{'编码器相似度 中位数':>20}{'PESQ 中位数':>14}{'PESQ < 2.0 的条数':>20}{'SNR dB (均值)':>16}")
    for name, entry in summary.items():
        print(f"  {name:<20}{entry['encoder_cosine_median']:>20.3f}{entry['pesq_median']:>14.2f}{entry['pesq_below_2']:>17} / {entry['n']}{entry['snr_db']:>16.1f}")


if __name__ == "__main__":
    main()
