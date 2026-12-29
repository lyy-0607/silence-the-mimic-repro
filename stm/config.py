"""STM 超参数。每一项都注明出处：

  [论文]  arXiv 2610.00662 第 IV-D 节 (Implementation details) 明确给出
  [仓库]  论文正文没写、取自官方仓库 silence_the_mimic/core.py 的 STMConfig 默认值
          (复现数值要用到，属于"可以直接看官方仓库"的部分)
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class STMConfig:
    # ---- 优化 ----
    iterations: int = 80          # [论文] T_iter
    learning_rate: float = 1.0    # [论文] Adam 学习率 (beta 取 PyTorch 默认 0.9/0.999)
    lr_gamma: float = 0.9         # [仓库] 每步学习率指数衰减
    noise_std: float = 1e-3       # [仓库] 扰动 delta 初始化 ~ N(0, noise_std^2)

    # ---- 频域表示 ----
    n_fft: int = 512              # [论文] FFT 点数
    hop_length: int = 256         # [论文] 50% 重叠, Hann 窗
    scale_factor: float = 1e4     # [仓库] 波形先乘 1e4 再做 STFT (心理声学模型要求的数值尺度)
    log_epsilon: float = 1e-5     # [仓库] log10(|X| + eps)

    # ---- 可行域 (论文式 (2))，单位都是 log10 幅度 ----
    audible_headroom: float = 0.15    # [论文] 可听频点允许的最大上抬 h_audible_head
    audible_floor: float = -0.15      # [论文] 可听频点允许的最大下压 h_audible_floor
    inaudible_floor: float = -4.0     # [仓库] 论文写的是 -inf (不限)；官方实现取 -4，即最多衰减 4 个数量级
    # 不可听频点的上界论文定义为 h_inaudible_head = Y_mask - Y_spec (到掩蔽阈值的距离)，在 TODO 1 里算

    # ---- 损失 (论文式 (5)) ----
    tv_weight: float = 0.2        # [论文] FreeVC/QuickVC 编码器要加 TV 项; 权重取官方默认值
    tv_lags: tuple[int, ...] = (1, 2, 3, 4)   # [仓库] TV 一阶差分的滞后帧数

    # ---- 目标选择 ----
    target_rank: int = 6          # [论文] 取 MSE 距离第 5 大的说话人 => 降序下标 5 (从 0 计)
