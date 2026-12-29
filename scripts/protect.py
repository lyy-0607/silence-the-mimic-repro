#!/usr/bin/env python
"""给一条 (或一批) 任意格式的录音加上保护：命令行版，不用开网页。

用法 (项目根目录；先运行 scripts/download_models.py 和 scripts/build_bank.py)：
    python scripts/protect.py 录音.m4a                            # 输出 录音_protected.wav (16 kHz)，放在输入文件旁边
    python scripts/protect.py a.wav b.mp3 c.m4a -o protected/     # 一批文件，输出到同一个文件夹
    python scripts/protect.py 录音.wav --iterations 40 --device cpu
    python scripts/protect.py 录音.wav --variant eot              # 两处改进 (README 2.10 节)：eot 抗混响 / multi 两个编码器 / both 两处合在一起

输入可以是 wav / flac / ogg / mp3，也可以是 m4a / webm 这类手机、浏览器的录音 (stm/audio_io.py 负责解码成 16 kHz 单声道)。
里面检测不到说话声的文件会被跳过；电平很低的录音先抬到正常电平再做保护，输出的音量和原来一样。
导出之前会把首尾 16 毫秒换回原始波形 (去掉逆 STFT 的边界尖峰，见 stm/robust.py 的 guard_edges)。
"""

from __future__ import annotations

import argparse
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
from stm.audio_io import MIN_VOICED, SAMPLE_RATE, read_audio, voiced_fraction, working_gain  # noqa: E402
from stm.paths import default_bank, default_manifest, freevc_checkpoint  # noqa: E402
from stm.robust import ECAPA_DIR, build_variant, finish_for_export  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("inputs", nargs="+", help="要保护的音频文件")
    parser.add_argument("-o", "--output", default=None, help="输出文件夹 (多个输入时必填)；不给则放在输入文件旁边")
    parser.add_argument("--iterations", type=int, default=80)
    parser.add_argument("--variant", choices=["eot", "multi", "both"], default=None,
                        help="两处改进 (README 2.10 节)：eot 每一步同时针对干净波形和随机混响波形；multi 同时针对 FreeVC 和 ECAPA-TDNN；both 两处合在一起。"
                             "不给就是论文的方法")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--bank", default=default_bank(), help="参考库 (默认：artifacts/ 下已有的那个)")
    parser.add_argument("--manifest", default=default_manifest(), help="清单 CSV：--variant multi / both 要用注册语音在 ECAPA-TDNN 空间里建参考库")
    parser.add_argument("--freevc-root", default="vendor/FreeVC")
    parser.add_argument("--checkpoint", default=freevc_checkpoint(), help="FreeVC 说话人编码器的权重")
    args = parser.parse_args()

    output_dir = Path(args.output).resolve() if args.output else None
    if output_dir is None and len(args.inputs) > 1:
        raise SystemExit("一次处理多个文件时要给 -o 指定输出文件夹")
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
    bank_path = ROOT / args.bank
    if not bank_path.is_file():
        raise SystemExit(f"缺少参考库 {bank_path}，先运行 scripts/build_bank.py")

    device = torch.device(args.device)
    encoder = create_attack_encoder("freevc", model_root=str(ROOT / args.freevc_root), checkpoint=str(ROOT / args.checkpoint), device=device)
    bank = torch.load(bank_path, map_location="cpu", weights_only=True)
    stm, _, _ = build_variant(args.variant, encoder, bank, device=device, model_dir=ROOT / ECAPA_DIR, manifest_path=ROOT / args.manifest,
                              iterations=args.iterations)

    done = 0
    for name in args.inputs:
        source = Path(name)
        if not source.is_file():
            print(f"[跳过] 找不到 {source}")
            continue
        # 输出文件名：论文的方法是 录音_protected.wav；用了改进就带上方法名，几种方法的输出不会互相覆盖
        suffix = "_protected" + (f"_{args.variant}" if args.variant else "")
        target = (output_dir / f"{source.stem}{suffix}.wav") if output_dir is not None else source.with_name(f"{source.stem}{suffix}.wav")
        try:
            audio = read_audio(source)
        except Exception as error:  # noqa: BLE001
            print(f"[跳过] {source.name}：{error}")
            continue
        voiced = voiced_fraction(audio)
        if audio.size < 1600 or float(np.abs(audio).max()) < 1e-4 or voiced < MIN_VOICED:
            print(f"[跳过] {source.name}：时长 {audio.size / SAMPLE_RATE:.2f} s，有说话声的帧占 {voiced:.0%}，没有可以保护的内容")
            continue
        gain = working_gain(audio)
        waveform = torch.from_numpy(np.ascontiguousarray(audio * gain)).to(device)
        clock = time.perf_counter()
        result = stm.protect(waveform, sample_rate=SAMPLE_RATE, referral_bank=bank, seed=42)
        seconds = time.perf_counter() - clock
        finished, level = finish_for_export(waveform, result.waveform)      # 首尾换回原始波形；仍然越界时整条语音一起降电平
        protected = finished.detach().float().cpu().numpy()[: audio.size] / (gain * level)
        with torch.no_grad():
            moved = float(F.cosine_similarity(encoder(waveform), encoder(torch.from_numpy(np.ascontiguousarray(protected * gain)).to(device)), dim=0))
        sf.write(str(target), protected, SAMPLE_RATE, subtype="PCM_16")
        note = "" if gain == 1.0 else "，输入电平很低 (已先抬到正常电平，输出保持原来音量)"
        if level < 1.0:   # 原始录音本来就顶到满刻度，+3 dB 的扰动把个别采样点推了出去：整条语音一起降了一点电平
            note += f"，峰值超出满刻度 {1.0 / level:.2f} 倍：整条语音降了 {-20 * np.log10(level):.1f} dB (扰动和信号的相对关系不变)"
        method = {None: "论文的方法", "eot": "改进一", "multi": "改进二", "both": "两处合在一起"}[args.variant]
        print(f"[完成] {source.name} -> {target}  |  {method}，{audio.size / SAMPLE_RATE:.2f} s，{seconds:.1f} s，目标说话人 {result.target_speaker}，"
              f"编码器相似度 {moved:.3f}{note}")
        done += 1
    print(f"共保护 {done} 个文件")
    if done == 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
