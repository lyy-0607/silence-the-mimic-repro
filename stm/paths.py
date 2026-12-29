"""脚本共用的默认路径：有完整数据 (data/vctk_16k) 就用它，否则退回到仓库自带的样例数据 (sample_data)。

这样助教克隆仓库后不必下载 13 GB 的 VCTK，也能按 README 的最短路径把全流程跑通。
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FULL_MANIFEST = "data/vctk_16k/manifest.csv"
SAMPLE_MANIFEST = "sample_data/manifest.csv"
FULL_BANK = "artifacts/freevc_bank.pt"
SAMPLE_BANK = "artifacts/sample_bank.pt"

# FreeVC 说话人编码器的权重。下载下来的是 PyTorch 1.6 以前的旧格式，torch 2.16 起在安全模式 (weights_only=True)
# 下读不了这种格式，而官方适配器和 FreeVC 自己的加载代码用的都是安全模式。所以 scripts/download_models.py
# 在下载并校验之后，会把同一份权重另存成 zip 格式的副本，这里优先用它；没有副本时退回原文件 (旧版 torch 能读)。
FREEVC_CHECKPOINT_DIR = "vendor/FreeVC/speaker_encoder/ckpt"
FREEVC_CHECKPOINT = f"{FREEVC_CHECKPOINT_DIR}/pretrained_bak_5805000.pt"
FREEVC_CHECKPOINT_ZIP = f"{FREEVC_CHECKPOINT_DIR}/pretrained_bak_5805000.zip.pt"


def default_manifest() -> str:
    return FULL_MANIFEST if (ROOT / FULL_MANIFEST).is_file() else SAMPLE_MANIFEST


def default_bank() -> str:
    """参考库：优先用完整数据的；没有就看样例数据的；都没有就返回完整数据的路径 (之后会报错提示先建库)。"""
    for candidate in (FULL_BANK, SAMPLE_BANK):
        if (ROOT / candidate).is_file():
            return candidate
    return FULL_BANK


def freevc_checkpoint() -> str:
    """FreeVC 说话人编码器的权重路径：有 zip 格式的副本就用它，否则用下载下来的原文件。"""
    if (ROOT / FREEVC_CHECKPOINT_ZIP).is_file():
        return FREEVC_CHECKPOINT_ZIP
    return FREEVC_CHECKPOINT
