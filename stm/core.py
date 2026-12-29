"""Silence-the-Mimic (STM) 核心算法 —— 按论文 arXiv 2610.00662 第 III 节 (Algorithm 1) 实现。

一句话概括：在"对数幅度谱"上优化一个扰动 delta，让说话人编码器把受保护语音听成另一个目标说话人；
每一步更新之后都把 delta 硬性裁剪回心理声学可行域，所以扰动始终落在人耳听不出来的范围内；相位自始至终不变。

与论文的对应关系 (讲的时候可以按这个顺序说)：
  protect         Algorithm 1 的主循环：初始化 delta -> 重复 80 步 {重建, 编码, 算损失, 求梯度更新, 投影}
  _prepare        式 (1)(2)  STFT 拆成幅度和相位；心理声学模型给出掩蔽阈值；得到 delta 的逐点上下界
  _select_target  III-C       从参考库里选"与原说话人距离第 5 远"的说话人当目标
  _reconstruct    式 (4)      对数幅度 + delta -> 线性幅度 -> 配回原相位 -> iSTFT 回时域
  _loss           式 (3)(5)   L1 距离 + (1 - 余弦相似度) + 多步 TV

单位约定 (论文 IV-D + 官方实现细节)：
  - 幅度先放大 1e4 做归一化 STFT (normalized=True)，这是调用心理声学模型的数值约定
  - 对数幅度是以 10 为底的 log10(|X| + 1e-5)，不是 20*log10；所以 0.15 约等于 +3 dB
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .config import STMConfig
from .psychoacoustics import masking_threshold


@dataclass(frozen=True)
class STMResult:
    """protect() 的返回值。张量都在 STM 所用的设备上。"""

    waveform: torch.Tensor         # 受保护音频, float32, 形状同输入, 不带梯度
    perturbation: torch.Tensor     # 优化得到的 delta, 形状 [频点数, 帧数], 单位 log10 幅度
    lower_bound: torch.Tensor      # delta 的逐点下界 (同形状)
    upper_bound: torch.Tensor      # delta 的逐点上界 (同形状)
    target_speaker: str | None     # 从参考库选中的目标说话人; 直接传 target_embedding 时为 None


class STM:
    """对单条语音做反克隆保护。

        result = STM(encoder).protect(wav, sample_rate=16000, referral_bank=bank)

    encoder: 可调用对象, 输入 1-D float32 波形, 输出 1-D 说话人嵌入 (必须带梯度)。
    """

    def __init__(self, speaker_encoder, config: STMConfig | None = None, device="cpu"):
        if not callable(speaker_encoder):
            raise TypeError("speaker_encoder 必须可调用")
        self.encoder = speaker_encoder
        self.config = config or STMConfig()
        self.device = torch.device(device)

    # ------------------------------------------------------------------ 脚手架：输入校验
    def _validate(self, waveform, sample_rate, referral_bank, target_embedding) -> None:
        cfg = self.config
        if isinstance(sample_rate, bool) or not isinstance(sample_rate, int) or sample_rate <= 0:
            raise ValueError("sample_rate must be a positive integer")
        if not torch.is_tensor(waveform) or waveform.ndim != 1:
            raise ValueError("waveform must be a 1-D torch.Tensor")
        if waveform.dtype != torch.float32:
            raise ValueError("waveform must be float32")
        if waveform.numel() == 0 or not torch.isfinite(waveform).all():
            raise ValueError("waveform must be non-empty and finite")
        if waveform.abs().max() > 1.0:
            raise ValueError("waveform must lie in [-1, 1]")
        if waveform.numel() <= cfg.n_fft // 2:
            raise ValueError("audio too short for STFT reflection padding")
        frames = waveform.numel() // cfg.hop_length + 1
        if cfg.tv_weight > 0 and frames <= max(cfg.tv_lags):
            raise ValueError(
                f"audio too short: {frames} frames cannot cover the configured TV lags {cfg.tv_lags}"
            )
        if (referral_bank is None) == (target_embedding is None):
            raise ValueError("provide exactly one of referral_bank / target_embedding")
        if referral_bank is not None:
            if len(referral_bank) < cfg.target_rank:
                raise ValueError(f"referral_bank requires at least {cfg.target_rank} speakers")
            for name, embedding in referral_bank.items():
                if not isinstance(name, str):
                    raise TypeError("referral-bank speaker names must be strings")
                if not torch.is_tensor(embedding) or embedding.ndim != 1:
                    raise ValueError(f"bank embedding {name!r} must be a 1-D tensor")
        elif not torch.is_tensor(target_embedding) or target_embedding.ndim != 1:
            raise ValueError("target_embedding must be a 1-D tensor")

    @property
    def _stft_kwargs(self) -> dict:
        """STFT / iSTFT 共用的参数；两边必须一致才能完美重建。"""
        cfg = self.config
        return dict(
            n_fft=cfg.n_fft,
            hop_length=cfg.hop_length,
            window=torch.hann_window(cfg.n_fft),
            center=True,
            normalized=True,
        )

    def _embedding(self, waveform) -> torch.Tensor:
        """过一次说话人编码器，并检查输出是合法的嵌入。"""
        embedding = self.encoder(waveform)
        if not torch.is_tensor(embedding) or embedding.numel() == 0:
            raise ValueError("speaker_encoder must return a nonempty Tensor")
        if not embedding.is_floating_point() or not torch.isfinite(embedding).all():
            raise ValueError("speaker_encoder returned an invalid embedding")
        if embedding.device != waveform.device:
            raise ValueError("embedding and waveform must be on the same device")
        return embedding

    # ------------------------------------------------------------------ 主流程：Algorithm 1
    @torch.enable_grad()
    def protect(
        self,
        waveform,
        *,
        sample_rate: int,
        referral_bank: dict | None = None,
        target_embedding=None,
        seed: int = 42,
    ) -> STMResult:
        cfg = self.config
        self._validate(waveform, sample_rate, referral_bank, target_embedding)
        waveform = waveform.detach().to(self.device)

        # ---- 式 (1)(2)：频域表示 + 可行域 (TODO 1)
        log_magnitude, phase, lower, upper = self._prepare(waveform, sample_rate)

        # ---- 目标：要么直接给定，要么从参考库按"距离第 5 远"选一个 (TODO 3)。这一步不需要梯度
        with torch.no_grad():
            original = self._embedding(waveform)
            if referral_bank is not None:
                target_name, target = self._select_target(original, referral_bank)
            else:
                target_name = None
                target = target_embedding.detach().to(self.device).float()
                if target.shape != original.shape or not torch.isfinite(target).all():
                    raise ValueError("target_embedding must match the encoder's output shape")

        # ---- 初始化 delta：一个很小的随机起点 (标准差 1e-3)。只用局部随机数生成器，不碰全局随机状态，
        #      所以同一段语音、同一个 seed 的结果可以完全复现
        generator = torch.Generator(device="cpu").manual_seed(seed)
        # 按谱的内存布局抽噪声 (与官方实现一致)：torch.empty_like 会沿用 STFT 输出的步长
        noise = torch.empty_like(log_magnitude, device="cpu").normal_(generator=generator)
        delta = (noise * cfg.noise_std).to(self.device).requires_grad_(True)

        # ---- 论文 IV-D：Adam 优化器，学习率 1；每步再把学习率乘 lr_gamma
        optimizer = torch.optim.Adam([delta], lr=cfg.learning_rate)
        scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=cfg.lr_gamma)

        for _ in range(cfg.iterations):
            # ① 由当前 delta 重建受扰波形 (相位不变) -> 过编码器 (TODO 2)
            embedding = self._embedding(self._reconstruct(log_magnitude, phase, delta, waveform.numel()))
            if not embedding.requires_grad:
                raise ValueError("encoder returned a detached embedding; gradient cannot reach delta")
            # ② 损失：让嵌入远离原说话人、靠近目标说话人 (TODO 4)
            loss = self._loss(embedding, target, delta)
            if not torch.isfinite(loss):
                raise ValueError("STM loss became nonfinite")
            # ③ 只对 delta 求梯度 (编码器参数的 .grad 不会被写入)，走一步 Adam，学习率衰减一步
            gradient, = torch.autograd.grad(loss, delta)
            if not torch.isfinite(gradient).all():
                raise ValueError("STM gradient became nonfinite")
            optimizer.zero_grad()
            delta.grad = gradient
            optimizer.step()
            scheduler.step()
            # ④ 投影：把 delta 硬裁剪回可行域 (式 (2)) —— 这一步保证"听不出来"是硬约束而不是软惩罚
            with torch.no_grad():
                delta.copy_(torch.clamp(delta, lower, upper))

        # ---- 循环结束：用最后一次投影之后的 delta 再重建一次，作为输出
        with torch.no_grad():
            protected = self._reconstruct(log_magnitude, phase, delta, waveform.numel())
        return STMResult(
            waveform=protected.detach(),
            perturbation=delta.detach(),
            lower_bound=lower,
            upper_bound=upper,
            target_speaker=target_name,
        )

    # ------------------------------------------------------------------ 方法本体
    def _prepare(self, waveform: torch.Tensor, sample_rate: int):
        """式 (1)(2)：STFT -> 幅度/相位 -> 掩蔽阈值 -> delta 的逐点上下界。

        返回 (log_magnitude, phase, lower, upper)，四个都是 [n_fft//2+1, 帧数]，放在 self.device 上。
        """
        cfg = self.config

        # (a) 波形放大 1e4 后做 STFT。心理声学模型 masking_threshold 只接受 CPU 上的复数谱，
        #     而且依赖这个数值尺度 (它的"安静阈值"是绝对幅度)，所以放大倍数和 normalized=True 都不能改
        spectra = torch.stft(
            waveform.detach().cpu() * cfg.scale_factor, return_complex=True, **self._stft_kwargs
        )

        # (b) 幅度和相位。相位只在这里算一次，之后整个优化过程原样使用 (论文：相位固定)
        magnitude = spectra.abs() / cfg.scale_factor
        phase = torch.angle(spectra)

        # (c) 掩蔽阈值：每个时频格子上"再响一点就会被听到"的幅度。
        #     幅度低于阈值的格子已被邻近更强的成分掩蔽，记为 inaudible；其余记为 audible
        threshold = masking_threshold(spectra, sample_rate) / cfg.scale_factor
        inaudible = (magnitude < threshold).float()
        audible = 1.0 - inaudible

        # (d) 对数幅度 (以 10 为底)
        log_magnitude = torch.log10(magnitude + cfg.log_epsilon)
        log_threshold = torch.log10(threshold + cfg.log_epsilon)

        # (e) delta 的逐点上下界 (单位：log10 幅度)
        #     不可听格子：最多抬到掩蔽阈值 (上界 = 到阈值的对数距离，自然 >= 0)，往下最多压 4 个数量级
        #     可听格子：  只能在原幅度上下 0.15 以内 (约 +-3 dB)
        headroom = (log_threshold - log_magnitude).clamp_min(0.0)
        upper = headroom + audible * cfg.audible_headroom
        lower = cfg.inaudible_floor * inaudible + cfg.audible_floor * audible

        if not torch.isfinite(upper).all() or not torch.isfinite(lower).all():
            raise ValueError("Nonfinite psychoacoustic bounds")
        if (lower > upper).any():
            raise ValueError("Configuration produces an empty feasible interval")
        return (
            log_magnitude.to(self.device),
            phase.to(self.device),
            lower.to(self.device),
            upper.to(self.device),
        )

    def _reconstruct(self, log_magnitude, phase, delta, length: int) -> torch.Tensor:
        """式 (4)：对数幅度 + 扰动 -> 线性幅度 -> 配回原相位 -> iSTFT 回时域。

        返回 1-D float32 [length]，梯度会传回 delta。
        """
        window = torch.hann_window(self.config.n_fft, device=log_magnitude.device)
        magnitude = torch.pow(10, log_magnitude + delta)
        spectra = magnitude * torch.exp(1j * phase)
        return torch.istft(
            spectra,
            n_fft=self.config.n_fft,
            hop_length=self.config.hop_length,
            window=window,
            center=True,
            normalized=True,
            return_complex=False,
            length=length,
        )

    def _select_target(self, original: torch.Tensor, referral_bank: dict):
        """III-C：目标说话人 = 参考库里与原说话人嵌入 MSE 距离第 5 大的那个。

        为什么是第 5 远而不是最远：太远的目标会把扰动推得太狠、音质变差；论文 IV-F 的实验说明
        选一个"够远但仍是真实说话人"的目标，音质明显更好。
        返回 (说话人名字, 目标嵌入)。排序用稳定排序，距离完全相同时保持参考库的插入顺序。
        """
        names = list(referral_bank)
        distances = []
        candidates = {}
        for name in names:
            candidate = referral_bank[name].detach().to(original.device).float()
            if candidate.shape != original.shape or not torch.isfinite(candidate).all():
                raise ValueError(f"invalid referral embedding for {name}")
            candidates[name] = candidate
            distances.append(F.mse_loss(candidate, original).item())
        order = sorted(range(len(names)), key=distances.__getitem__, reverse=True)
        chosen = names[order[self.config.target_rank - 1]]
        return chosen, candidates[chosen]

    def _loss(self, embedding_adv, target_embedding, delta) -> torch.Tensor:
        """式 (3)(5)：L = ||e_adv - e_target||_1 + (1 - cos(e_adv, e_target)) + lambda * sum_k TV_k(delta)

        - 前两项把受保护语音的嵌入推向目标说话人 (L1 管方向上的距离，余弦管角度)
        - TV 项惩罚 delta 沿时间方向的一阶差分：对每个滞后 k，取 |delta[:, k:] - delta[:, :-k]| 的均值。
          没有它，扰动会在相邻帧之间剧烈跳动，听起来像突兀的噪声 (论文表 VI)；所以只对 FreeVC/QuickVC 用
        """
        cfg = self.config
        cosine = F.cosine_similarity(embedding_adv, target_embedding, dim=-1).mean()
        loss = F.l1_loss(embedding_adv, target_embedding) + (1 - cosine)
        if cfg.tv_weight > 0:
            for lag in cfg.tv_lags:
                loss = loss + cfg.tv_weight * torch.mean(torch.abs(delta[:, lag:] - delta[:, :-lag]))
        return loss
