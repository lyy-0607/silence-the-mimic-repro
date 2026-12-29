"""在论文方法的基础上做的两处改进。可行域 (心理声学掩蔽)、损失的每一项和输出形式都与原方法相同，
改的只是"每一步把什么样的波形送进编码器"和"针对哪几个编码器"。stm/core.py 保持不动，它仍然是论文方法的复现。

RobustSTM —— 每一步把两个波形送进编码器：重建出来的干净波形，和它卷上一段随机混响之后的样子。
    原方法每一步只拿干净的受保护波形去算损失，所以扰动只对"干净输入"成立；攻击者先加混响再克隆，嵌入就被推不了那么远了
    (README 2.2 节：混响下保护成功率 86.4%，是 25 种处理里最低的)。让每一步的混响都不一样，
    扰动就得对一整类混响都成立。这是对抗样本里的 expectation over transformation (EOT)；
    干净波形那一项每一步都保留，是为了不牺牲"不做处理"时的效果 (只针对混响优化时，不处理时的位移会掉很多，见 README 2.9 节)。
MultiSTM —— 同时针对几个说话人编码器优化，损失是各个编码器的损失之和。
    原方法只针对 FreeVC 的说话人编码器 (白盒)，换一个克隆模型效果就差很多 (README 2.7 节：Seed-VC 上 41.5%)。
    目标说话人仍按论文的规则在第一个编码器 (FreeVC) 的空间里选，其余编码器把嵌入推向同一位目标说话人。
    MultiConfig.second_weight 是第二个及以后各个编码器在损失里的权重 (第一个编码器是 1)，默认等权相加。
CombinedSTM —— 两处改进合在一起：每一步把"干净"和"加了随机混响"两种波形分别送进每个编码器。

另外还有一个与优化无关的小修正 guard_edges：逆 STFT 会让少数受保护语音的最后几个采样点远超满刻度 (论文的方法和官方实现都有)，
导出之前把首尾 16 毫秒换回原始波形就没有了。它不改变优化出来的扰动，只在导出和评测时用 (README 2.10 节)。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .config import STMConfig
from .core import STM, STMResult

SAMPLE_RATE = 16000


@dataclass(frozen=True)
class RobustConfig(STMConfig):
    clean_weight: float = 1.0                      # 干净波形那一项在损失里的权重；设为 0 就是只针对随机混响优化
    t60_range: tuple[float, float] = (0.1, 0.5)    # 混响时间 (秒) 的抽样范围；2.2 节里评测用的 0.3 s 落在这个范围里
    tail_ratio: float = 1.0                        # 混响尾巴的能量是直达声的多少倍 (与 stm/purifiers.py 里的混响相同)


@dataclass(frozen=True)
class MultiConfig(STMConfig):
    second_weight: float = 1.0                     # 第二个及以后各个编码器的损失权重 (第一个编码器 FreeVC 的是 1)


@dataclass(frozen=True)
class CombinedConfig(RobustConfig, MultiConfig):
    """两处改进合在一起用的配置：既有随机混响 (RobustConfig)，又有多个编码器 (MultiConfig)。"""


def _optimize(stm: STM, waveform, log_magnitude, phase, lower, upper, targets: list[tuple[torch.Tensor, str | None]], seed: int,
              weights: list[float], embed) -> torch.Tensor:
    """与 STM.protect 相同的主循环 (初始化、Adam、每步衰减、硬裁剪)，只是"把波形送进哪些编码器"交给 embed 决定。

    embed(重建出来的波形, 随机数生成器) 返回一组嵌入，与 targets 里的目标嵌入一一对应；
    损失是各组 "L1 + (1 - cos)" 的加权和，再加一次 TV 项。
    """
    cfg = stm.config
    generator = torch.Generator(device="cpu").manual_seed(seed)
    noise = torch.empty_like(log_magnitude, device="cpu").normal_(generator=generator)
    delta = (noise * cfg.noise_std).to(stm.device).requires_grad_(True)
    optimizer = torch.optim.Adam([delta], lr=cfg.learning_rate)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=cfg.lr_gamma)
    for _ in range(cfg.iterations):
        embeddings = embed(stm._reconstruct(log_magnitude, phase, delta, waveform.numel()), generator)
        loss = sum(weight * (F.l1_loss(embedding, target) + (1 - F.cosine_similarity(embedding, target, dim=-1).mean()))
                   for weight, embedding, (target, _) in zip(weights, embeddings, targets))
        if cfg.tv_weight > 0:
            for lag in cfg.tv_lags:
                loss = loss + cfg.tv_weight * torch.mean(torch.abs(delta[:, lag:] - delta[:, :-lag]))
        if not torch.isfinite(loss):
            raise ValueError("STM loss became nonfinite")
        gradient, = torch.autograd.grad(loss, delta)   # 只对 delta 求梯度，编码器的参数不会被写入
        if not torch.isfinite(gradient).all():
            raise ValueError("STM gradient became nonfinite")
        optimizer.zero_grad()
        delta.grad = gradient
        optimizer.step()
        scheduler.step()
        with torch.no_grad():
            delta.copy_(torch.clamp(delta, lower, upper))   # 硬裁剪回可行域：扰动始终听不出来
    return delta


class RobustSTM(STM):
    def __init__(self, speaker_encoder, config: RobustConfig | None = None, device="cpu"):
        super().__init__(speaker_encoder, config or RobustConfig(), device)

    def _augment(self, waveform: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
        """给波形卷积上一段随机混响 (可微，梯度能传回扰动)。混响时间是指数衰减的噪声脉冲响应，卷积之后总能量不变。"""
        cfg = self.config
        length = int(round(float(cfg.t60_range[0] + (cfg.t60_range[1] - cfg.t60_range[0]) * torch.rand(1, generator=generator)) * SAMPLE_RATE))
        tail = torch.randn(length, generator=generator).to(waveform.device)
        tail = tail * torch.exp(-6.9 * torch.arange(length, device=waveform.device, dtype=torch.float32) / length)
        tail = tail * (cfg.tail_ratio ** 0.5 / tail.norm())          # 尾巴的能量是直达声的 tail_ratio 倍
        impulse = torch.cat([torch.ones(1, device=waveform.device), tail])
        size = 1 << int(waveform.numel() + length - 1).bit_length()
        spectrum = torch.fft.rfft(waveform, size) * torch.fft.rfft(impulse, size)
        return torch.fft.irfft(spectrum, size)[: waveform.numel()] / float(np.sqrt(1.0 + cfg.tail_ratio))

    @torch.enable_grad()
    def protect(self, waveform, *, sample_rate: int, referral_bank: dict | None = None, target_embedding=None, seed: int = 42) -> STMResult:
        self._validate(waveform, sample_rate, referral_bank, target_embedding)
        waveform = waveform.detach().to(self.device)
        log_magnitude, phase, lower, upper = self._prepare(waveform, sample_rate)
        with torch.no_grad():
            original = self._embedding(waveform)
            if referral_bank is not None:
                target_name, target = self._select_target(original, referral_bank)
            else:
                target_name = None
                target = target_embedding.detach().to(self.device).float()
                if target.shape != original.shape or not torch.isfinite(target).all():
                    raise ValueError("target_embedding must match the encoder's output shape")
        # 两个波形针对同一个目标说话人：损失 = clean_weight × 干净波形上的损失 + 混响波形上的损失
        delta = _optimize(self, waveform, log_magnitude, phase, lower, upper, [(target, target_name)] * 2, seed,
                          [self.config.clean_weight, 1.0],
                          lambda rebuilt, generator: [self._embedding(rebuilt), self._embedding(self._augment(rebuilt, generator))])
        with torch.no_grad():
            protected = self._reconstruct(log_magnitude, phase, delta, waveform.numel())
        return STMResult(waveform=protected.detach(), perturbation=delta.detach(), lower_bound=lower, upper_bound=upper, target_speaker=target_name)


class MultiSTM(STM):
    """encoders[0] 必须是 FreeVC 的说话人编码器 (目标说话人在它的空间里选)；banks[k] 是第 k 个编码器空间里的参考库，说话人集合要相同。"""
    augment = False   # 每一步除了干净波形，是否还把加了随机混响的波形送进编码器 (CombinedSTM 打开)

    def __init__(self, encoders, banks, config: MultiConfig | None = None, device="cpu"):
        if len(encoders) < 2 or len(banks) != len(encoders):
            raise ValueError("MultiSTM needs at least two encoders and one referral bank per encoder")
        if any(set(bank) != set(banks[0]) for bank in banks):
            raise ValueError("all referral banks must cover the same speakers")
        super().__init__(encoders[0], config or MultiConfig(), device)
        self.encoders, self.banks = list(encoders), list(banks)

    def _embed(self, rebuilt, generator):
        """前 len(encoders) 个是干净波形在各个编码器里的嵌入；augment 打开时，后面是同一段随机混响波形在各个编码器里的嵌入。"""
        waveforms = [rebuilt] + ([self._augment(rebuilt, generator)] if self.augment else [])
        return [encoder(waveform) for waveform in waveforms for encoder in self.encoders]

    @torch.enable_grad()
    def protect(self, waveform, *, sample_rate: int, referral_bank: dict | None = None, target_embedding=None, seed: int = 42) -> STMResult:
        self._validate(waveform, sample_rate, self.banks[0] if referral_bank is None else referral_bank, None)
        waveform = waveform.detach().to(self.device)
        log_magnitude, phase, lower, upper = self._prepare(waveform, sample_rate)
        with torch.no_grad():
            target_name, _ = self._select_target(self._embedding(waveform), self.banks[0])
            targets = [(bank[target_name].detach().to(self.device).float(), target_name) for bank in self.banks]
        weights = [1.0] + [self.config.second_weight] * (len(targets) - 1)
        if self.augment:   # 两种波形针对同一个目标说话人：损失 = clean_weight × 干净波形上的损失 + 混响波形上的损失
            targets = targets + targets
            weights = [self.config.clean_weight * weight for weight in weights] + weights
        delta = _optimize(self, waveform, log_magnitude, phase, lower, upper, targets, seed, weights, self._embed)
        with torch.no_grad():
            protected = self._reconstruct(log_magnitude, phase, delta, waveform.numel())
        return STMResult(waveform=protected.detach(), perturbation=delta.detach(), lower_bound=lower, upper_bound=upper, target_speaker=target_name)


class CombinedSTM(MultiSTM):
    """两处改进合在一起：每一步把"干净"和"加了随机混响"两种波形分别送进每个编码器，损失是全部各项之和。"""
    augment = True
    _augment = RobustSTM._augment

    def __init__(self, encoders, banks, config: CombinedConfig | None = None, device="cpu"):
        super().__init__(encoders, banks, config or CombinedConfig(), device)


def differentiable_verifier(model_dir, device):
    """把 SpeechBrain 的说话人验证模型包装成编码器：输入 1-D 波形，输出 L2 归一化的嵌入，梯度能传回波形。

    模型保持 eval 模式，参数不会被改：主循环里只用 torch.autograd.grad 对扰动求梯度。嵌入与 stm.evaluation.SpeakerVerifier.embed 完全一致。
    """
    from .evaluation import SpeakerVerifier

    verifier = SpeakerVerifier(model_dir, device=str(device) if isinstance(device, torch.device) else device)   # SpeechBrain 要字符串

    def encode(waveform):
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)
        lengths = torch.ones(waveform.size(0), device=waveform.device)
        embedding = verifier.model.encode_batch(waveform, lengths, normalize=False).reshape(-1)
        return F.normalize(embedding, dim=0)

    return encode


def ecapa_referral_bank(model_dir, manifest_path, device) -> dict[str, torch.Tensor]:
    """ECAPA-TDNN 空间里的参考库：清单里 role = bank 的那一行 (每位说话人的注册语音) 在 ECAPA-TDNN 里的嵌入。

    scripts/sv_models_eval.py 算过并缓存 (artifacts/embeddings/ecapa.npz) 就直接读缓存；没有缓存就现算，
    一百来条语音，显卡上只要几秒钟。结果与缓存里的逐点一致 (同一个模型、同一种调用方式)。
    """
    import csv

    import soundfile as sf

    from .sv_models import CACHE_DIR, key_of, load_table

    manifest_path = Path(manifest_path)
    with manifest_path.open(encoding="utf-8") as handle:
        rows = [row for row in csv.DictReader(handle) if row["role"] == "bank"]
    if not rows:
        raise ValueError(f"{manifest_path} 里没有 role = bank 的语音，没法在 ECAPA-TDNN 空间里建参考库")
    table = load_table(CACHE_DIR / "ecapa.npz")
    encode, bank = None, {}
    for row in rows:
        path = manifest_path.parent / row["wav"]
        vector = table.get(key_of(path))
        if vector is None:
            encode = encode or differentiable_verifier(model_dir, device)
            audio, _ = sf.read(path, dtype="float32")
            with torch.no_grad():
                vector = encode(torch.from_numpy(np.ascontiguousarray(audio)).to(device)).float().cpu().numpy()
        bank[row["speaker"]] = torch.from_numpy(np.array(vector, dtype=np.float32))   # np.array：从缓存里读出来的数组是只读的
    return bank


N_FFT, EDGE_SAMPLES = 512, 256   # STFT 的窗长；导出前原样保留的首尾长度 (半个窗，16 毫秒)


def guard_edges(waveform: torch.Tensor, protected: torch.Tensor, samples: int = EDGE_SAMPLES) -> torch.Tensor:
    """导出前把受保护波形的首尾各 samples 个采样点换回原始波形。

    逆 STFT 在信号的首尾不能完全重叠相加，那两段里的扰动会被放大：少数语音的最后几个采样点远超满刻度
    (官方实现也是这样，位置和幅度见 scripts/edge_guard_locate.py)。首尾 30 毫秒里的扰动本来就很小的 (最大幅度的中位数约 0.005，
    语音的中间部分是 0.15)，换回原始波形等于不给这两段加扰动，对保护效果的影响见 scripts/edge_guard_check.py 的验证结果。
    """
    guarded = protected.clone()
    count = min(samples, waveform.numel() // 4, protected.numel() // 4)   # 很短的录音：首尾合起来不超过一半
    if count > 0:
        guarded[..., :count] = waveform[..., :count]
        guarded[..., -count:] = waveform[..., -count:]
    return guarded


def finish_for_export(waveform: torch.Tensor, protected: torch.Tensor) -> tuple[torch.Tensor, float]:
    """导出之前的两步收尾，返回 (受保护波形, 整体电平的倍数)。

    一是 guard_edges：首尾换回原始波形，去掉逆 STFT 的边界尖峰。
    二是峰值仍然超过 1 时 (原始录音本来就顶到满刻度，+3 dB 的扰动会把它推出去，这是方法本身的性质)，把整条语音按比例降电平，
    而不是把超出的采样点削平：扰动和信号的相对关系保持不变，输出要和原始语音对比时，原始语音也乘上同一个倍数。
    """
    guarded = guard_edges(waveform, protected)
    peak = float(guarded.abs().max()) if guarded.numel() else 0.0
    return (guarded / peak, 1.0 / peak) if peak > 1.0 else (guarded, 1.0)


def common_speakers(bank: dict, bank_second: dict) -> tuple[dict, dict]:
    """两个编码器空间里的参考库，各只留下两边都有的说话人。本来就一致时原样返回 (不复制)。

    两边本来就用同一份清单建库时，这里什么都不改。会不一致的是部署包：它带着完整数据 (104 位说话人) 的 FreeVC 参考库，
    清单却是 12 位说话人的样例数据，第二个编码器的参考库只能按清单来建。这时两种方法都只用这 12 位说话人选目标，
    论文的方法不受影响 (它只用 FreeVC 的参考库)。
    """
    common = set(bank) & set(bank_second)
    if not common:
        raise ValueError("FreeVC 的参考库和清单里没有共同的说话人，没法给第二个编码器建参考库")
    if len(common) == len(bank) and len(common) == len(bank_second):
        return bank, bank_second
    return ({name: bank[name] for name in bank if name in common}, {name: bank_second[name] for name in bank_second if name in common})


# 名字 -> (类, 配置类)。None 是论文的方法，其余是本文件里的三种改进。
VARIANTS = {None: (STM, STMConfig), "eot": (RobustSTM, RobustConfig), "multi": (MultiSTM, MultiConfig), "both": (CombinedSTM, CombinedConfig)}
ECAPA_DIR = Path("pretrained_models") / "spkrec-ecapa-voxceleb"


def build_variant(variant: str | None, encoder, bank, *, device="cpu", second=None, bank_second=None, model_dir=None, manifest_path=None, **settings):
    """按名字构造保护方法，给命令行 (scripts/protect.py) 和网页 (app.py) 用；settings 是配置里的字段，如 iterations=80。

    multi 和 both 还要用 ECAPA-TDNN 这个编码器和它在 ECAPA-TDNN 空间里的参考库：调用方可以把上一次返回的 second、bank_second 传进来
    (模型只加载一次)；没传就在这里建。返回 (方法, second, bank_second)，后两个给下一次调用复用。
    """
    if variant not in VARIANTS:
        raise ValueError(f"不认识的改进方法 {variant!r}，可选 {sorted(str(key) for key in VARIANTS)}")
    cls, config_cls = VARIANTS[variant]
    config = config_cls(**settings)
    if variant in ("multi", "both"):
        if second is None:
            second = differentiable_verifier(model_dir or ECAPA_DIR, device)
        if bank_second is None:
            bank_second = ecapa_referral_bank(model_dir or ECAPA_DIR, manifest_path, device)
            if set(bank_second) != set(bank):
                print(f"FreeVC 的参考库 ({len(bank)} 位说话人) 和清单 ({len(bank_second)} 位说话人) 不一样，"
                      f"只用两边都有的 {len(set(bank) & set(bank_second))} 位说话人选目标", flush=True)
        bank, bank_second = common_speakers(bank, bank_second)
        return cls([encoder, second], [bank, bank_second], config, device=device), second, bank_second
    return cls(encoder, config, device=device), second, bank_second
