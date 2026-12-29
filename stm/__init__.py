"""Silence-the-Mimic 复现项目：核心算法 (stm.core) + 超参数 (stm.config)。"""

from .config import STMConfig
from .core import STM, STMResult

__all__ = ["STM", "STMConfig", "STMResult"]
