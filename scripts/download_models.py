#!/usr/bin/env python
"""下载运行所需的模型权重和第三方代码（助教/新机器上只需跑一次）。

用法 (项目根目录)：
    python scripts/download_models.py                 # 源码 + 两个小权重 (必下)
    python scripts/download_models.py --only freevc-full   # 完整 FreeVC 权重 1.7 GB (仅闭环评测需要)
    python scripts/download_models.py --only sv-models     # 另外两个说话人验证模型 (约 425 MB，仅 scripts/sv_models_eval.py 需要)

会下载：
  1. FreeVC 的源码 + 说话人编码器权重 pretrained_bak_5805000.pt (校验后另存一份 zip 格式的 .zip.pt)
       -> vendor/FreeVC/                              (来源：GitHub OlaWod/FreeVC，经 jsDelivr 加速；MIT)
  2. SpeechBrain ECAPA-TDNN 说话人验证模型
       -> pretrained_models/spkrec-ecapa-voxceleb/   (来源：Hugging Face speechbrain/spkrec-ecapa-voxceleb)
  3. (可选) 完整 FreeVC 权重 freevc.pth + WavLM-Large.pt
       -> pretrained_models/FreeVC/                   (来源：Hugging Face Pranjal4554/FreeVC 的转存)
  4. (可选) 另外两个说话人验证模型：SpeechBrain 的 x-vector、Transformers 的 WavLM
       -> pretrained_models/spkrec-xvect-voxceleb/、pretrained_models/wavlm-base-plus-sv/
 国内网络会自动改用 hf-mirror.com 镜像。
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/131.0 Safari/537.36"

FREEVC_FILES = (
    # 说话人编码器 (保护算法要用)
    "speaker_encoder/voice_encoder.py", "speaker_encoder/audio.py", "speaker_encoder/hparams.py", "speaker_encoder/params_data.py",
    # 完整的 FreeVC 语音转换模型 (闭环评测 scripts/clone_eval.py 要用)
    "models.py", "modules.py", "commons.py", "mel_processing.py", "utils.py", "convert.py", "LICENSE",
    "configs/freevc.json", "wavlm/__init__.py", "wavlm/WavLM.py", "wavlm/modules.py",
    "hifigan/__init__.py", "hifigan/models.py", "hifigan/config.json", "hifigan/generator_v1.txt",
)
# FreeVC 的源码在 GitHub 上，经 jsDelivr 的 CDN 取。CDN 时快时慢 (同一天里实测一次 1 分钟、一次半小时)，
# 所以准备几个等价的入口，先探一下哪个快就用哪个，失败了再换下一个
FREEVC_BASES = (
    "https://cdn.jsdelivr.net/gh/OlaWod/FreeVC@main/{}",
    "https://fastly.jsdelivr.net/gh/OlaWod/FreeVC@main/{}",
    "https://gcore.jsdelivr.net/gh/OlaWod/FreeVC@main/{}",
    "https://raw.githubusercontent.com/OlaWod/FreeVC/main/{}",
)
FREEVC_CKPT_PATH = "speaker_encoder/ckpt/pretrained_bak_5805000.pt"
FREEVC_CKPT_SHA256_PREFIX = "bc7ff82ef75becd4"  # 复现实验用的那份权重的 sha256 前 16 位
# 完整 FreeVC 的权重 (约 1.7 GB)，Hugging Face 上的转存；只有闭环评测需要
FREEVC_FULL_REPO = "Pranjal4554/FreeVC"
FREEVC_FULL_FILES = ("freevc.pth", "WavLM-Large.pt")
ECAPA_REPO = "speechbrain/spkrec-ecapa-voxceleb"
ECAPA_FILES = ("hyperparams.yaml", "embedding_model.ckpt", "classifier.ckpt", "mean_var_norm_emb.ckpt", "label_encoder.txt")
ECAPA_ENDPOINTS = ("https://huggingface.co", "https://hf-mirror.com")
# 另外两个说话人验证模型 -> pretrained_models/<仓库名>/ (只有 scripts/sv_models_eval.py 需要)
SV_MODEL_FILES = {
    "speechbrain/spkrec-xvect-voxceleb": ("hyperparams.yaml", "embedding_model.ckpt", "mean_var_norm_emb.ckpt", "classifier.ckpt", "label_encoder.txt"),
    "microsoft/wavlm-base-plus-sv": ("config.json", "preprocessor_config.json", "pytorch_model.bin"),
}


def fetch(urls, destination: Path, attempts: int = 2) -> None:
    """下载一个文件。urls 是一个地址或一组等价的地址：按顺序试，每个最多重试 attempts 次，成功一个就停。"""
    if isinstance(urls, str):
        urls = (urls,)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file() and destination.stat().st_size > 0:
        print(f"  已存在 {destination.relative_to(ROOT)}")
        return
    partial = destination.with_suffix(destination.suffix + ".part")
    last_error = None
    for url in urls:
        for attempt in range(1, attempts + 1):
            try:
                request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
                with urllib.request.urlopen(request, timeout=30) as response, partial.open("wb") as handle:
                    while True:
                        chunk = response.read(1 << 20)
                        if not chunk:
                            break
                        handle.write(chunk)
                partial.replace(destination)
                print(f"  下载 {destination.relative_to(ROOT)}  ({destination.stat().st_size / 1e6:.1f} MB)")
                return
            except Exception as error:  # 网络抖动就重试，还不行就换下一个入口
                last_error = error
                print(f"  {destination.name}: 第 {attempt} 次失败 ({type(error).__name__})，重试 ...")
        print(f"  {destination.name}: 换下一个下载地址 ...")
    raise SystemExit(f"下载失败: {destination.name}\n  试过的地址: {', '.join(urls)}\n  最后的错误: {last_error}")


def rank_freevc_bases() -> list[str]:
    """挨个探一下 FreeVC 的几个下载入口 (取一个很小的文件)，按响应快慢排序；连不上的排在最后。"""
    scored = []
    for base in FREEVC_BASES:
        try:
            request = urllib.request.Request(base.format("LICENSE"), headers={"User-Agent": USER_AGENT})
            started = time.time()
            with urllib.request.urlopen(request, timeout=8) as response:
                response.read(256)
            scored.append((time.time() - started, base))
        except Exception as error:  # noqa: BLE001
            print(f"  {base.split('/')[2]} 不通 ({type(error).__name__})")
            scored.append((float("inf"), base))
    order = [base for _, base in sorted(scored, key=lambda item: item[0])]
    print(f"  使用 {order[0].split('/')[2]}")
    return order


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_freevc() -> None:
    target = ROOT / "vendor" / "FreeVC"
    print("FreeVC 源码 + 说话人编码器:")
    # 只在确实有东西要下载时才去探哪个入口快 (文件都齐了就不用联网)
    missing = any(not (target / name).is_file() for name in (*FREEVC_FILES, FREEVC_CKPT_PATH))
    bases = rank_freevc_bases() if missing else FREEVC_BASES
    for name in FREEVC_FILES:
        fetch([base.format(name) for base in bases], target / name)
    (target / "speaker_encoder" / "__init__.py").touch()
    checkpoint = target / FREEVC_CKPT_PATH
    fetch([base.format(FREEVC_CKPT_PATH) for base in bases], checkpoint)
    digest = sha256(checkpoint)
    if digest.startswith(FREEVC_CKPT_SHA256_PREFIX):
        print(f"  权重校验通过 sha256 = {digest}")
    else:
        print(f"  警告：权重 sha256 = {digest}，与复现时使用的权重不一致")
    repackage_checkpoint(checkpoint, digest)


def repackage_checkpoint(checkpoint: Path, digest: str) -> None:
    """把说话人编码器的权重另存一份 zip 格式的 (pretrained_bak_5805000.zip.pt)，张量完全相同。

    下载下来的是 PyTorch 1.6 以前的旧格式，torch 2.16 起在安全模式 (weights_only=True) 下读不了旧格式，
    而官方适配器和 FreeVC 自己的加载代码都是安全模式 (报 UnpicklingError)。stm/paths.py 的 freevc_checkpoint()
    会优先加载这份副本。
    """
    target = checkpoint.with_name(f"{checkpoint.stem}.zip{checkpoint.suffix}")
    if target.is_file() and target.stat().st_mtime >= checkpoint.stat().st_mtime:
        print(f"  已有 zip 格式的副本 {target.name}")
        return
    if not digest.startswith(FREEVC_CKPT_SHA256_PREFIX):
        # 下面要关掉安全模式才能读旧格式，所以只转换校验过的那一份
        print("  权重与复现时用的不一致，不另存 zip 格式的副本")
        return
    import torch

    state = torch.load(checkpoint, map_location="cpu", weights_only=False)  # 旧格式只能这样读；sha256 已经校验过
    torch.save(state, target)
    torch.load(target, map_location="cpu", weights_only=True)  # 自检：新格式必须能在安全模式下读回
    print(f"  已另存 zip 格式的副本 {target.name} (新版 torch 只能读这一份)")


def download_freevc_full() -> None:
    """完整 FreeVC (WavLM 内容编码器 + 解码器)，只有闭环评测 scripts/clone_eval.py 需要。"""
    target = ROOT / "pretrained_models" / "FreeVC"
    print("完整 FreeVC 权重 (约 1.7 GB，国内网络可能要几十分钟):")
    endpoint = pick_endpoint()
    for name in FREEVC_FULL_FILES:
        fetch(f"{endpoint}/{FREEVC_FULL_REPO}/resolve/main/{name}", target / name)


def pick_endpoint() -> str:
    """先快速探测哪个 Hugging Face 端点能用 (国内通常是 hf-mirror.com)。"""
    for endpoint in ECAPA_ENDPOINTS:
        try:
            request = urllib.request.Request(f"{endpoint}/{ECAPA_REPO}/raw/main/hyperparams.yaml", headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(request, timeout=8) as response:
                response.read(200)
            print(f"  使用 {endpoint}")
            return endpoint
        except Exception as error:
            print(f"  {endpoint} 不通 ({type(error).__name__})，换下一个 ...")
    raise SystemExit("所有 Hugging Face 端点都连不上，请手动下载 " + f"{ECAPA_REPO} 到 pretrained_models/")


def download_ecapa() -> None:
    target = ROOT / "pretrained_models" / "spkrec-ecapa-voxceleb"
    print("SpeechBrain ECAPA-TDNN:")
    endpoint = pick_endpoint()
    for name in ECAPA_FILES:
        fetch(f"{endpoint}/{ECAPA_REPO}/resolve/main/{name}", target / name)
    print("  ECAPA 下载完成")


def download_sv_models() -> None:
    """另外两个说话人验证模型：结论不只依赖 ECAPA-TDNN 一个模型。"""
    endpoint = pick_endpoint()
    for repo, names in SV_MODEL_FILES.items():
        print(f"{repo}:")
        for name in names:
            fetch(f"{endpoint}/{repo}/resolve/main/{name}", ROOT / "pretrained_models" / repo.split("/")[-1] / name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", choices=["freevc", "ecapa", "freevc-full", "sv-models"], help="只下载其中一项 (默认下载前两项)")
    args = parser.parse_args()
    if args.only in (None, "freevc"):
        download_freevc()
    if args.only in (None, "ecapa"):
        download_ecapa()
    if args.only == "freevc-full":
        download_freevc_full()
    if args.only == "sv-models":
        download_sv_models()


if __name__ == "__main__":
    sys.exit(main())
