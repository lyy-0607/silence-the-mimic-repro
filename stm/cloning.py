"""FreeVC 完整模型 (语音克隆系统) 的加载与推理 —— 用于闭环评测和网页演示 (非核心部分)。

推理流程与 FreeVC 官方 convert.py 一致：WavLM 提取内容，说话人编码器提取参考语音的音色，解码器合成。
权重 (freevc.pth 约 473 MB、WavLM-Large.pt 约 1.26 GB) 需要先运行 scripts/download_models.py --only freevc-full。
"""

from __future__ import annotations

import ctypes
import sys
import types
from pathlib import Path
from typing import NoReturn

import librosa
import numpy as np
import torch

from .paths import freevc_checkpoint

ROOT = Path(__file__).resolve().parents[1]
FREEVC_DIR = ROOT / "vendor" / "FreeVC"
WEIGHTS_DIR = ROOT / "pretrained_models" / "FreeVC"
CHECKPOINT = ROOT / freevc_checkpoint()
WEIGHT_FILES = ("freevc.pth", "WavLM-Large.pt")
SAMPLE_RATE = 16000


def exit_now(code: int = 0) -> NoReturn:
    """结果全部写完之后结束进程，给加载过完整 FreeVC 的脚本在 main() 之后调用。

    Windows 上在显卡上跑过完整 FreeVC 之后，进程退出时显卡运行库会崩溃：退出码是 0xC0000409 (Git Bash 里显示成 127)，
    发生在 Python 代码全部执行完、结果文件都写完之后，所以不影响结果，但会把用 "&&" 串起来的命令打断。
    试过先释放模型、手动垃圾回收、重置 CUDA 设备，都没有用；有效的办法是输出落盘之后不经过 DLL 卸载，直接结束进程。
    只在 Windows 且本进程用过 CUDA 时这样做，其他情况就是普通的 sys.exit。
    """
    sys.stdout.flush()
    sys.stderr.flush()
    if sys.platform == "win32" and torch.cuda.is_initialized():
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        kernel32.TerminateProcess.argtypes = [ctypes.c_void_p, ctypes.c_uint]
        if kernel32.TerminateProcess(kernel32.GetCurrentProcess(), code):
            import time

            time.sleep(5)   # 正常不会走到这里：TerminateProcess 返回之后进程马上结束
        raise OSError(ctypes.get_last_error(), "TerminateProcess 失败")
    sys.exit(code)


def cloning_available(weights_dir: Path = WEIGHTS_DIR) -> bool:
    """两份权重都在才算可用；没有时相关功能自动关闭，不影响保护功能本身。"""
    return all((Path(weights_dir) / name).is_file() for name in WEIGHT_FILES)


class FreeVC:
    def __init__(self, weights_dir: Path = WEIGHTS_DIR, checkpoint: Path = CHECKPOINT, device: torch.device | str = "cpu"):
        for folder in (FREEVC_DIR, ROOT / "vendor" / "silence-the-mimic-release"):
            if str(folder) not in sys.path:
                sys.path.insert(0, str(folder))
        import logging

        logging.getLogger("numba").setLevel(logging.WARNING)   # FreeVC 的 utils 会把它调成 DEBUG，日志会刷屏
        from models import SynthesizerTrn
        from silence_the_mimic.encoders import create_encoder
        from wavlm import WavLM
        import utils as freevc_utils

        self.device = torch.device(device)
        hps = freevc_utils.get_hparams_from_file(str(FREEVC_DIR / "configs" / "freevc.json"))
        assert hps.data.sampling_rate == SAMPLE_RATE and hps.model.use_spk
        self.net_g = SynthesizerTrn(
            hps.data.filter_length // 2 + 1, hps.train.segment_size // hps.data.hop_length, **hps.model
        ).to(self.device).eval()
        self.net_g.load_state_dict(torch.load(Path(weights_dir) / "freevc.pth", map_location="cpu", weights_only=True)["model"])
        # 两份权重都能在安全模式 (weights_only=True) 下加载；WavLM 的配置存成了普通字典，转成属性对象
        wavlm_state = torch.load(Path(weights_dir) / "WavLM-Large.pt", map_location="cpu", weights_only=True)
        cfg = wavlm_state["cfg"]
        if isinstance(cfg, dict):
            cfg = types.SimpleNamespace(**cfg)
        self.cmodel = WavLM(cfg).to(self.device).eval()
        self.cmodel.load_state_dict(wavlm_state["model"])
        self.speaker = create_encoder("freevc", model_root=str(FREEVC_DIR), checkpoint=str(checkpoint), device=self.device)

    @torch.no_grad()
    def convert(self, source: np.ndarray, reference: np.ndarray) -> np.ndarray:
        """把 source 的内容用 reference 的音色说出来，返回 16 kHz float32 波形。"""
        reference, _ = librosa.effects.trim(reference, top_db=20)      # 与 convert.py 相同的参考语音预处理
        if reference.size < SAMPLE_RATE // 4:
            raise ValueError("参考语音太短，FreeVC 无法提取音色")
        g_tgt = self.speaker(torch.from_numpy(reference).to(self.device)).unsqueeze(0)
        wav = torch.from_numpy(source).unsqueeze(0).to(self.device)
        content = self.cmodel.extract_features(wav.squeeze(1))[0].transpose(1, 2)
        audio = self.net_g.infer(content, g=g_tgt)[0][0].float().cpu().numpy()
        return np.clip(audio, -1.0, 1.0)
