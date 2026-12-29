#!/usr/bin/env python
"""四种保护方法 (原方法、改进一、改进二、两处合在一起) 每条语音的耗时，在同一台机器、同一批语音上交替测量。

各次实验里记录的耗时不能直接比：它们是在不同时间、机器负载不同的时候测的。这里对每条语音依次跑几种方法，
取中位数。原方法用官方实现 (与 results/official_80 相同的配置)；改进方法每一步要把波形多送几次编码器，所以更慢
(RTX 4060 Laptop 上实测：改进一约为原方法的 1.85 倍，改进二约为 1.71 倍，两处合在一起约为 3.4 倍；
没有显卡时后两者慢得多：CPU 上约 6.3 倍和 12.8 倍，见 results/improvement_timing_cpu.json)。

用法 (项目根目录)：
    python scripts/timing_benchmark.py --count 20 --device cuda:0                                      # 显卡空闲时跑
    python scripts/timing_benchmark.py --device cpu --count 4 --out results/improvement_timing_cpu.json  # 没有显卡时；CPU 上很慢，所以只测几条
输出 results/improvement_timing.json，scripts/improvement_table.py 会把它写进表里 (CPU 的那次也会写进去)。
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for folder in (ROOT, ROOT / "vendor" / "silence-the-mimic-release", ROOT / "vendor" / "FreeVC"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import soundfile as sf  # noqa: E402
import torch  # noqa: E402

from silence_the_mimic import STM as OfficialSTM  # noqa: E402  (官方仓库的对照实现)
from silence_the_mimic.encoders import create_attack_encoder  # noqa: E402
from stm.paths import default_bank, default_manifest, freevc_checkpoint  # noqa: E402
from stm.robust import CombinedConfig, CombinedSTM, MultiConfig, MultiSTM, RobustConfig, RobustSTM, differentiable_verifier  # noqa: E402

NAMES = ("official_80", "mine_eot", "mine_multi", "mine_both")   # 与结果目录同名，表里按这个找


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--count", type=int, default=20, help="测多少条语音 (测试清单里最前面的几条)")
    parser.add_argument("--manifest", default=default_manifest())
    parser.add_argument("--bank", default=default_bank())
    parser.add_argument("--checkpoint", default=freevc_checkpoint())
    parser.add_argument("--freevc-root", default="vendor/FreeVC")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="results/improvement_timing.json")
    args = parser.parse_args()

    spec = importlib.util.spec_from_file_location("run_experiment", ROOT / "scripts" / "run_experiment.py")
    experiment = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(experiment)
    manifest_path = ROOT / args.manifest
    with manifest_path.open(encoding="utf-8") as handle:
        rows = [row for row in csv.DictReader(handle) if row["role"] == "test"][: args.count]

    device = torch.device(args.device)
    bank = torch.load(ROOT / args.bank, map_location="cpu", weights_only=True)
    encoder = create_attack_encoder("freevc", model_root=str(ROOT / args.freevc_root), checkpoint=str(ROOT / args.checkpoint), device=device)
    second = ROOT / "pretrained_models" / "spkrec-ecapa-voxceleb"
    encoders = [encoder, differentiable_verifier(second, device=device)]
    banks = [bank, experiment.embedding_bank("ecapa", manifest_path, device)]
    methods = {
        "official_80": OfficialSTM(encoder, device=device),
        "mine_eot": RobustSTM(encoder, RobustConfig(), device=device),
        "mine_multi": MultiSTM(encoders, banks, MultiConfig(), device=device),
        "mine_both": CombinedSTM(encoders, banks, CombinedConfig(), device=device),
    }

    def sync() -> None:
        if device.type == "cuda":
            torch.cuda.synchronize()

    seconds: dict[str, list[float]] = {name: [] for name in NAMES}
    for index, row in enumerate(rows, 1):
        audio, _ = sf.read(manifest_path.parent / row["wav"], dtype="float32")
        waveform = torch.from_numpy(audio).to(device)
        for name in NAMES:   # 每条语音里三种方法的先后顺序固定；第一条不记，留给显卡和模型热身
            sync()
            clock = time.perf_counter()
            methods[name].protect(waveform, sample_rate=16000, referral_bank=bank, seed=args.seed)
            sync()
            if index > 1:
                seconds[name].append(time.perf_counter() - clock)
        print(f"  {index}/{len(rows)}", flush=True)

    result = dict(device=args.device, n_clips=len(rows) - 1, audio_seconds_mean=round(statistics.fmean(
        sf.info(manifest_path.parent / row["wav"]).duration for row in rows[1:]), 3), measured_on=time.strftime("%Y-%m-%d %H:%M"))
    for name in NAMES:
        values = seconds[name]
        result[name] = dict(n=len(values), median=round(statistics.median(values), 3), mean=round(statistics.fmean(values), 3),
                            max=round(max(values), 3), per_clip=[round(value, 3) for value in values])
    (ROOT / args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n== 每条语音的保护耗时 ({result['n_clips']} 条，平均 {result['audio_seconds_mean']:.1f} 秒的语音，{args.device}) ==")
    for name in NAMES:
        print(f"  {name:<12} 中位数 {result[name]['median']:.2f} 秒，平均 {result[name]['mean']:.2f} 秒，最长 {result[name]['max']:.2f} 秒")
    print(f"\n写入 {ROOT / args.out}")


if __name__ == "__main__":
    main()
