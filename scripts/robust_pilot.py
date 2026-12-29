#!/usr/bin/env python
"""改进方法 (README 2.10 节) 的小规模试验：几种设计在同一批语音上比较，用来定最终用的是哪一种。

量的是 FreeVC 说话人编码器上的嵌入位移 1 - cos(e(x), e(x'))：不做处理时有多大，先加混响再克隆时还剩多大
(混响用的是闭环评测里的那一种：混响时间 0.3 s；"远场录音"是混响 → 白噪声 20 dB → MP3)。位移越大，克隆出来的声音离本人越远。
比较四种：
  原方法                直接取 --baseline-run 里已有的受保护语音
  只针对随机混响        每一步只把一个随机混响后的波形送进编码器 (clean_weight = 0)
  干净 + 随机混响       每一步把干净波形和一个随机混响后的波形一起送进编码器 (stm/robust.py 的默认设置，也就是最终采用的)
  白盒参照              每一步都用评测时的那一个混响：攻击者的房间完全已知时能做到多好 (只用来判断还有多少余地)

用法 (项目根目录)：
    python scripts/robust_pilot.py --baseline-run results/official_80 --per-speaker 2 --speakers 8 --device cuda:0
输出 results/robust_pilot.json。
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for folder in (ROOT, ROOT / "vendor" / "silence-the-mimic-release", ROOT / "vendor" / "FreeVC"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from silence_the_mimic.encoders import create_attack_encoder  # noqa: E402  (官方仓库的适配器)
from stm.paths import default_bank, freevc_checkpoint  # noqa: E402
from stm.purifiers import make_context  # noqa: E402
from stm.robust import RobustConfig, RobustSTM  # noqa: E402

MEASURES = ("none", "reverb", "chain-reverb")


class KnownRoom(RobustSTM):
    """白盒参照：混响不再是随机的，每一步都用评测时的那一个 (与 stm/purifiers.py 的 purify_reverb 相同的脉冲响应和处理)。"""

    def __init__(self, speaker_encoder, impulse: np.ndarray, config=None, device="cpu"):
        super().__init__(speaker_encoder, config, device)
        self.impulse = torch.from_numpy(np.asarray(impulse, dtype=np.float32)).to(self.device)

    def _augment(self, waveform: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
        length = self.impulse.numel() - 1
        size = 1 << int(waveform.numel() + length - 1).bit_length()
        reverberated = torch.fft.irfft(torch.fft.rfft(waveform, size) * torch.fft.rfft(self.impulse, size), size)[: waveform.numel()]
        peak = reverberated.abs().max()
        return reverberated / peak if peak > 0.99 else reverberated


def evaluation_impulse(utt_id: str) -> np.ndarray:
    """评测时这条语音会碰到的混响：随机数生成器只由语音编号决定，所以可以原样重算出来。"""
    ctx = make_context(utt_id, "reverb")
    length = int(0.3 * 16000)
    tail = ctx["rng"].standard_normal(length) * np.exp(-6.9 * np.arange(length) / length)
    impulse = tail * np.sqrt(1.0 / float(np.sum(tail**2)))
    impulse[0] += 1.0
    return impulse


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--baseline-run", default="results/official_80", help="原方法的结果目录 (取其中的受保护语音作对照)")
    parser.add_argument("--manifest", default="data/vctk_16k/manifest.csv" if (ROOT / "data/vctk_16k/manifest.csv").is_file() else "sample_data/manifest.csv")
    parser.add_argument("--bank", default=default_bank())
    parser.add_argument("--checkpoint", default=freevc_checkpoint())
    parser.add_argument("--freevc-root", default="vendor/FreeVC")
    parser.add_argument("--out", default="results/robust_pilot.json")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--speakers", type=int, default=8, help="取前几位说话人")
    parser.add_argument("--per-speaker", type=int, default=2, help="每位说话人前几条测试语音")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    from stm.purifiers import PURIFIERS

    manifest_path = ROOT / args.manifest
    with manifest_path.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    base = manifest_path.parent
    order: list[str] = []                       # 测试语音里出现过的说话人，按清单里的顺序
    for row in rows:
        if row["role"] == "test" and row["speaker"] not in order:
            order.append(row["speaker"])
    allowed = set(order[: args.speakers])
    count, chosen = {}, []
    for row in rows:
        if row["role"] == "test" and row["speaker"] in allowed and count.get(row["speaker"], 0) < args.per_speaker:
            count[row["speaker"]] = count.get(row["speaker"], 0) + 1
            chosen.append(row)
    baseline = ROOT / args.baseline_run
    chosen = [row for row in chosen if (baseline / "audio" / f"{row['utt_id']}.wav").is_file()]
    print(f"{len(chosen)} 条语音 ({len({row['speaker'] for row in chosen})} 位说话人)", flush=True)

    device = torch.device(args.device)

    def sync() -> None:
        if device.type == "cuda":
            torch.cuda.synchronize()

    encoder = create_attack_encoder("freevc", model_root=str(ROOT / args.freevc_root), checkpoint=str(ROOT / args.checkpoint), device=device)
    bank = torch.load(ROOT / args.bank, map_location="cpu", weights_only=True)

    def embed(audio: np.ndarray) -> torch.Tensor:
        with torch.no_grad():
            return encoder(torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32)).to(device)).detach().float().cpu().reshape(-1)

    def displacement(first: np.ndarray, second: np.ndarray) -> float:
        return 1.0 - float(F.cosine_similarity(embed(first), embed(second), dim=0))

    def processed(name: str, utt_id: str, audio: np.ndarray) -> np.ndarray:
        """做一步克隆前处理。随机数由语音编号和处理名决定，所以同一条语音的两个版本拿到的是同一份随机数。"""
        context = make_context(utt_id, name, load=lambda path: sf.read(path, dtype="float32")[0])
        return np.asarray(PURIFIERS[name][1](audio, context), dtype=np.float32).reshape(-1)

    def measure(pairs: list[tuple[str, np.ndarray, np.ndarray]]) -> dict:
        values = {name: [] for name in MEASURES}
        for utt_id, clean, protected in pairs:
            values["none"].append(displacement(clean, protected))
            for name in ("reverb", "chain-reverb"):
                first, second = processed(name, utt_id, clean), processed(name, utt_id, protected)
                size = min(first.size, second.size)
                values[name].append(displacement(first[:size], second[:size]))
        return {name: round(float(np.mean(values[name])), 4) for name in MEASURES}

    results = {}
    pairs = []
    for row in chosen:
        clean, _ = sf.read(base / row["wav"], dtype="float32")
        protected, _ = sf.read(baseline / "audio" / f"{row['utt_id']}.wav", dtype="float32")
        pairs.append((row["utt_id"], clean, protected[: clean.size]))
    results["original"] = dict(label="原方法 (80 步)", seconds=None, **measure(pairs))

    designs = (
        ("reverb_only", "只针对随机混响优化", lambda: RobustSTM(encoder, RobustConfig(clean_weight=0.0), device=device)),
        ("clean_plus_reverb", "每一步：干净波形 + 随机混响波形", lambda: RobustSTM(encoder, RobustConfig(), device=device)),
    )
    for key, label, build in designs:
        stm, pairs, seconds = build(), [], []
        for row in chosen:
            clean, _ = sf.read(base / row["wav"], dtype="float32")
            sync()
            clock = time.perf_counter()
            result = stm.protect(torch.from_numpy(np.ascontiguousarray(clean)), sample_rate=16000, referral_bank=bank, seed=args.seed)
            sync()
            seconds.append(time.perf_counter() - clock)
            pairs.append((row["utt_id"], clean, result.waveform.detach().cpu().numpy().reshape(-1)[: clean.size]))
        results[key] = dict(label=label, seconds=round(float(np.mean(seconds)), 3), **measure(pairs))
        print(f"  {label}: 不处理 {results[key]['none']:.3f}，混响后 {results[key]['reverb']:.3f}，远场录音 {results[key]['chain-reverb']:.3f}", flush=True)

    pairs, seconds = [], []
    for row in chosen:
        clean, _ = sf.read(base / row["wav"], dtype="float32")
        stm = KnownRoom(encoder, evaluation_impulse(row["utt_id"]), RobustConfig(clean_weight=0.0), device=device)
        sync()
        clock = time.perf_counter()
        result = stm.protect(torch.from_numpy(np.ascontiguousarray(clean)), sample_rate=16000, referral_bank=bank, seed=args.seed)
        sync()
        seconds.append(time.perf_counter() - clock)
        pairs.append((row["utt_id"], clean, result.waveform.detach().cpu().numpy().reshape(-1)[: clean.size]))
    results["known_room"] = dict(label="白盒参照：每一步都用评测时的那一个混响", seconds=round(float(np.mean(seconds)), 3), **measure(pairs))

    output = dict(n_clips=len(chosen), utterances=[row["utt_id"] for row in chosen], baseline_run=args.baseline_run, seed=args.seed, results=results)
    (ROOT / args.out).parent.mkdir(parents=True, exist_ok=True)
    (ROOT / args.out).write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n== FreeVC 说话人编码器上的嵌入位移 ({len(chosen)} 条的平均；越大越好) ==")
    print(f"  {'设计':<30}{'不做处理':>9}{'混响之后':>9}{'远场录音':>9}{'秒/条':>8}")
    for entry in results.values():
        seconds = f"{entry['seconds']:.1f}" if entry["seconds"] is not None else "  —"
        print(f"  {entry['label']:<30}{entry['none']:>9.3f}{entry['reverb']:>9.3f}{entry['chain-reverb']:>9.3f}{seconds:>8}")
    print(f"\n写入 {ROOT / args.out}")


if __name__ == "__main__":
    main()
