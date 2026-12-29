#!/usr/bin/env python
"""逐点对照：自己实现的核心 (stm/core.py) vs 官方实现 (vendor/silence-the-mimic-release)。

用法 (项目根目录)：
    python scripts/verify_against_official.py --utterances 5 --device cpu

同一段语音、同一个随机种子、同一个说话人编码器，分别用两个实现跑保护，比较：
目标说话人是否一致、delta 是否逐点相同、受保护波形是否逐点相同。
CPU 上的运算是可复现的，所以两个实现如果数值上等价，输出应当完全相同 (差异在 1e-6 量级)。
GPU 上编码器内部 (cuDNN LSTM 反向) 有随机性，只能比较统计量，见 scripts/compare_runs.py。
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for folder in (ROOT, ROOT / "vendor" / "silence-the-mimic-release"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import soundfile as sf  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from silence_the_mimic import STM as OfficialSTM  # noqa: E402
from silence_the_mimic.encoders import create_attack_encoder  # noqa: E402
from stm import STM as MySTM  # noqa: E402
from stm.paths import default_bank, default_manifest, freevc_checkpoint  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", default=default_manifest(), help="清单 CSV (默认：有完整数据就用它，否则用样例数据)")
    parser.add_argument("--bank", default=default_bank(), help="参考库 (默认：artifacts/ 下已有的那个)")
    parser.add_argument("--checkpoint", default=freevc_checkpoint(), help="FreeVC 说话人编码器的权重 (默认：优先用 zip 格式的副本)")
    parser.add_argument("--utterances", type=int, default=5)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--set", nargs="*", metavar="KEY=VALUE", help="两边共用的超参数覆盖，如 iterations=20 tv_weight=0")
    args = parser.parse_args()

    import ast
    import dataclasses

    manifest = ROOT / args.manifest
    with manifest.open(encoding="utf-8") as handle:
        rows = [row for row in csv.DictReader(handle) if row["role"] == "test"][: args.utterances]
    bank = torch.load(ROOT / args.bank, map_location="cpu", weights_only=True)
    device = torch.device(args.device)
    encoder = create_attack_encoder("freevc", model_root=str(ROOT / "vendor" / "FreeVC"), checkpoint=str(ROOT / args.checkpoint), device=device)

    overrides = {}
    for item in args.set or []:
        key, _, value = item.partition("=")
        overrides[key.strip()] = ast.literal_eval(value)
    mine = MySTM(encoder, dataclasses.replace(MySTM(encoder).config, **overrides), device=device)
    official = OfficialSTM(encoder, dataclasses.replace(OfficialSTM(encoder).config, **overrides), device=device)

    print(f"{'语音':<26}{'目标一致':>8}{'delta 最大差':>14}{'波形最大差':>12}{'波形余弦':>10}{'耗时 自己/官方 (s)':>22}")
    worst_delta = worst_wave = 0.0
    for row in rows:
        audio, sample_rate = sf.read(manifest.parent / row["wav"], dtype="float32")
        waveform = torch.from_numpy(audio).to(device)
        started = time.perf_counter()
        a = mine.protect(waveform, sample_rate=sample_rate, referral_bank=bank, seed=42)
        mine_seconds = time.perf_counter() - started
        started = time.perf_counter()
        b = official.protect(waveform, sample_rate=sample_rate, referral_bank=bank, seed=42)
        official_seconds = time.perf_counter() - started
        delta_gap = (a.perturbation - b.perturbation).abs().max().item()
        wave_gap = (a.waveform - b.waveform).abs().max().item()
        cosine = F.cosine_similarity(a.waveform.flatten(), b.waveform.flatten(), dim=0).item()
        worst_delta, worst_wave = max(worst_delta, delta_gap), max(worst_wave, wave_gap)
        print(
            f"{row['utt_id']:<26}{'是' if a.target_speaker == b.target_speaker else '否':>8}{delta_gap:>14.2e}{wave_gap:>12.2e}{cosine:>10.8f}"
            f"{mine_seconds:>11.2f} /{official_seconds:>8.2f}"
        )
    print(f"\n最大差异：delta {worst_delta:.2e}，受保护波形 {worst_wave:.2e}  (音频取值范围 [-1, 1])")
    print("结论：" + ("两个实现在这些语音上数值等价。" if worst_wave < 1e-5 else "两个实现存在差异，需要检查。"))


if __name__ == "__main__":
    main()
