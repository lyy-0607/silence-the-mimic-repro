#!/usr/bin/env python
"""Seed-VC 语音转换：闭环评测里的第二个克隆模型 (STM 没有针对它做过优化，相当于黑盒攻击者)。

Seed-VC 的官方 PyPI 包 (seed-vc) 要求 numpy<2，和主环境冲突，所以这个脚本在独立的虚拟环境里运行：
    .venv_seedvc\\Scripts\\python.exe scripts\\seedvc_convert.py --jobs <清单 csv>

清单 csv 每行一次转换：source (提供内容的语音), reference (提供音色的参考语音), output (输出的 wav)。
已经存在的输出会被跳过，所以可以中断续跑。输出是 22.05 kHz 的单声道；之后由 scripts/clone_eval.py
所在的主环境里的 scripts/second_cloning_eval.py 用说话人验证模型打分。

模型用官方的离线转换配置：seed-uvit-whisper-small-wavenet (98M 参数，Whisper-small 提取内容，
CAMPPlus 提取音色，BigVGAN 做声码器)，扩散 25 步、CFG 0.7，不启用音高条件。
权重第一次运行时下载到 pretrained_models/seed-vc/ (国内默认走 hf-mirror.com，可用环境变量 HF_ENDPOINT 改)。
"""

from __future__ import annotations

import argparse
import csv
import os
import time
import warnings
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "pretrained_models" / "seed-vc"

DIFFUSION_STEPS = 25
CFG_RATE = 0.7
BIGVGAN_22K = "nvidia/bigvgan_v2_22khz_80band_256x"


def load_converter(device: str):
    """加载离线转换要用的模型，返回一个 SeedVCWrapper。

    没有直接调用 SeedVCWrapper()：它的 __init__ 还会加载只在 f0_condition=True 时用到的音高模型、
    44.1 kHz 声码器和音高提取器 (约 2 GB)。这里只初始化非音高路径用到的部分，
    转换本身仍然调用包里原样的 convert_voice。
    """
    import importlib.resources

    import torch
    from seed_vc.modules.bigvgan import bigvgan
    from seed_vc.modules.campplus.DTDNN import CAMPPlus
    from seed_vc.seed_vc_wrapper import SeedVCWrapper

    wrapper = SeedVCWrapper.__new__(SeedVCWrapper)
    wrapper.device = torch.device(device)
    wrapper._load_base_model()

    # 音色编码器 CAMPPlus：用包里自带的那份权重 (与 funasr/campplus 上的 campplus_cn_common.bin 同名)
    campplus = importlib.resources.files("seed_vc").joinpath("campplus_cn_common.bin")
    wrapper.campplus_model = CAMPPlus(feat_dim=80, embedding_size=192)
    wrapper.campplus_model.load_state_dict(torch.load(str(campplus), map_location="cpu"))
    wrapper.campplus_model.eval().to(wrapper.device)

    wrapper.bigvgan_model = bigvgan.BigVGAN.from_pretrained(BIGVGAN_22K, use_cuda_kernel=False)
    wrapper.bigvgan_model.remove_weight_norm()
    wrapper.bigvgan_model = wrapper.bigvgan_model.eval().to(wrapper.device)

    wrapper.overlap_frame_len = 16
    wrapper.bitrate = "320k"
    return wrapper


def convert(wrapper, source: str, reference: str, steps: int, cfg: float, length_adjust: float):
    """转一条语音。convert_voice 是生成器函数：stream_output=False 时不产出数据，而是用 return 把整段音频带出来。"""
    generator = wrapper.convert_voice(
        source, reference, diffusion_steps=steps, length_adjust=length_adjust, inference_cfg_rate=cfg, f0_condition=False, stream_output=False
    )
    try:
        next(generator)
    except StopIteration as stop:
        return stop.value
    raise RuntimeError("convert_voice 在 stream_output=False 时不应产出数据")


def job_key(path: Path) -> str:
    """每条转换的标识：项目内的相对路径 (项目外就用绝对路径)，用来派生随机种子。"""
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--jobs", required=True, help="清单 csv：source, reference, output")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--steps", type=int, default=DIFFUSION_STEPS, help="扩散步数")
    parser.add_argument("--cfg", type=float, default=CFG_RATE, help="classifier-free guidance 的强度")
    parser.add_argument("--seed", type=int, default=0, help="扩散起点噪声的随机种子基数；每条转换按输出路径再派生，保证可复现")
    parser.add_argument("--limit", type=int, default=0, help="最多转多少条 (0 = 全部)")
    parser.add_argument("--check", action="store_true", help="只加载模型、报告显存占用，不做转换 (用来检查环境)")
    args = parser.parse_args()
    jobs_path = Path(args.jobs).resolve()   # 加载模型时会切换工作目录

    CACHE.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(CACHE / "hf_home"))
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    warnings.filterwarnings("ignore", message="Couldn't find ffmpeg")
    os.chdir(CACHE)   # Seed-VC 把 DiT 权重下载到当前目录的 checkpoints/
    print(f"加载 Seed-VC (权重目录 {CACHE}) ...", flush=True)
    started = time.time()
    import soundfile as sf
    import torch

    wrapper = load_converter(args.device)
    print(f"  加载完成，{time.time() - started:.0f}s，显存占用 {torch.cuda.max_memory_allocated(args.device) / 2**20:.0f} MiB", flush=True)
    if args.check:
        return

    with jobs_path.open(newline="", encoding="utf-8") as handle:
        jobs = [row for row in csv.DictReader(handle) if not Path(row["output"]).is_file()]   # 中断续跑
    if args.limit:
        jobs = jobs[: args.limit]
    if not jobs:
        print("没有要转换的语音", flush=True)
        return
    for row in jobs:   # 加载模型时已经切换了工作目录，先把路径都变成绝对的
        for key in ("source", "reference", "output"):
            row[key] = str(Path(row[key]).resolve())

    seconds: list[float] = []
    timing = jobs_path.with_suffix(".timing.csv")   # 每条转换的耗时，汇总时要用
    new_file = not timing.is_file() or timing.stat().st_size == 0   # 进程被中断时可能留下一个空文件
    with timing.open("a", newline="", encoding="utf-8") as log:
        writer = csv.writer(log)
        if new_file:
            writer.writerow(["output", "seconds"])
        for index, row in enumerate(jobs, 1):
            output = Path(row["output"])
            output.parent.mkdir(parents=True, exist_ok=True)
            torch.manual_seed(args.seed + zlib.crc32(job_key(output).encode()))
            if torch.device(args.device).type == "cuda":
                torch.cuda.synchronize()
            clock = time.perf_counter()
            audio = convert(wrapper, row["source"], row["reference"], args.steps, args.cfg, 1.0)
            if torch.device(args.device).type == "cuda":
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - clock
            seconds.append(elapsed)
            sf.write(output, audio, 22050, subtype="PCM_16")
            writer.writerow([job_key(output), f"{elapsed:.4f}"])
            if index % 50 == 0 or index == len(jobs):
                print(f"  {index}/{len(jobs)} 条 | 最近 50 条平均 {sum(seconds[-50:]) / len(seconds[-50:]):.2f} s/条 | 累计 {time.time() - started:.0f}s", flush=True)


if __name__ == "__main__":
    main()
