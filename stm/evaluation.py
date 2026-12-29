"""评测工具 (非核心部分)。

- SpeakerVerifier : SpeechBrain 的 ECAPA-TDNN (VoxCeleb 训练) 说话人验证模型，
                    输出 L2 归一化嵌入，用余弦相似度比较两段语音是否像同一个人
- pesq_wb / stoi_score : 音质指标
- eer_threshold : 在干净语音上标定说话人验证的判定阈值 (EER)
- wilson : 比例的 95% 置信区间 (Wilson 区间)
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

SAMPLE_RATE = 16000


class SpeakerVerifier:
    def __init__(self, model_dir, device="cpu"):
        import os

        # 权重就在本地目录里，不需要访问 Hugging Face Hub；显式离线，免得网络不通时卡在连接超时上
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        from speechbrain.utils.fetching import LocalStrategy

        try:  # SpeechBrain 1.2 起改名；这里两种都支持
            from speechbrain.inference.speakers import SpeechBrain as EncoderClassifier
        except ImportError:
            from speechbrain.inference.speaker import EncoderClassifier

        model_dir = str(model_dir)
        # hyperparams.yaml 里权重路径写的是 Hub 仓库名，这里覆盖成本地目录；
        # NO_LINK = 直接用源目录里的文件 (Windows 普通权限建不了符号链接)
        self.model = EncoderClassifier.from_hparams(
            source=model_dir,
            savedir=model_dir,
            overrides={"pretrained_path": model_dir},
            run_opts={"device": device},
            local_strategy=LocalStrategy.NO_LINK,
        )
        self.model.eval()
        self.device = next(self.model.parameters()).device

    @torch.no_grad()
    def embed(self, waveform) -> torch.Tensor:
        """输入 16 kHz 波形 [T] (tensor 或 ndarray)，输出 L2 归一化嵌入 [192]。"""
        if not torch.is_tensor(waveform):
            waveform = torch.from_numpy(np.asarray(waveform, dtype="float32"))
        waveform = waveform.detach().to(self.device).float().reshape(1, -1)
        embedding = self.model.encode_batch(waveform).reshape(-1)
        return F.normalize(embedding, dim=0)


def _align(reference, degraded):
    reference = np.asarray(reference, dtype="float64")
    degraded = np.asarray(degraded, dtype="float64")
    length = min(reference.size, degraded.size)
    return reference[:length], degraded[:length]


def pesq_wb(reference, degraded) -> float:
    """宽带 PESQ (16 kHz)，范围约 -0.5 ~ 4.5。输入异常时返回 nan。"""
    reference, degraded = _align(reference, degraded)
    try:
        from pesq import pesq as _pesq

        return float(_pesq(SAMPLE_RATE, reference, degraded, "wb"))
    except Exception:
        return float("nan")


def stoi_score(reference, degraded) -> float:
    """STOI，范围 0 ~ 1。输入异常时返回 nan。"""
    reference, degraded = _align(reference, degraded)
    try:
        from pystoi import stoi as _stoi

        return float(_stoi(reference, degraded, SAMPLE_RATE, extended=False))
    except Exception:
        return float("nan")


def eer_threshold(positive: np.ndarray, negative: np.ndarray) -> tuple[float, float]:
    """返回 (阈值, EER)：相似度 >= 阈值判为"同一说话人"，阈值取 FAR 与 FRR 相等处。"""
    positive = np.asarray(positive, dtype="float64")
    negative = np.asarray(negative, dtype="float64")
    scores = np.concatenate([positive, negative])
    labels = np.concatenate([np.ones(positive.size), np.zeros(negative.size)])
    order = np.argsort(-scores, kind="stable")
    scores, labels = scores[order], labels[order]
    true_positive = np.cumsum(labels)
    false_positive = np.cumsum(1.0 - labels)
    false_negative = true_positive[-1] - true_positive
    far = false_positive / false_positive[-1]
    frr = false_negative / (true_positive[-1] + false_negative[-1])
    index = int(np.argmin(np.abs(far - frr)))
    return float(scores[index]), float(0.5 * (far[index] + frr[index]))


def wilson(successes: int, total: int, z: float = 1.96) -> list[float]:
    """比例 successes/total 的 Wilson 置信区间；样本太少时返回 nan。"""
    if total == 0:
        return [float("nan"), float("nan")]
    proportion = successes / total
    denominator = 1 + z**2 / total
    centre = (proportion + z**2 / (2 * total)) / denominator
    spread = z * np.sqrt(proportion * (1 - proportion) / total + z**2 / (4 * total**2)) / denominator
    return [round(centre - spread, 4), round(centre + spread, 4)]
