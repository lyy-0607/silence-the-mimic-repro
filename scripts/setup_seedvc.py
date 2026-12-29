#!/usr/bin/env python
"""建立 Seed-VC (第二个克隆模型) 的独立虚拟环境 .venv_seedvc，主环境 .venv 不受影响。

用法 (项目根目录；用哪个 python 建环境都行，需要 3.10–3.12；约 3 GB，其中 torch 2.5 GB)：
    python scripts/setup_seedvc.py

做三件事：
  1. 新建 .venv_seedvc；
  2. 按 requirements-seedvc.txt 安装 (torch 的 CUDA 版本从 PyTorch 的索引取，国内换南京大学镜像；其余包国内换清华镜像)；
  3. 安装 seed-vc 本身 (官方 PyPI 包，0.4.3)。只装它、不装它声明的全部依赖 (--no-deps)：
     那里面有训练、实时推理、界面用的几十个包，推理用不到，而且有的在 Windows 上装不上。
之后运行 scripts/second_cloning_eval.py，第一次会下载约 1.9 GB 权重到 pretrained_models/seed-vc/。
"""

from __future__ import annotations

import subprocess
import sys
import urllib.request
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VENV = ROOT / ".venv_seedvc"
PYPI_INDEXES = (("https://pypi.org/simple", "PyPI"), ("https://pypi.tuna.tsinghua.edu.cn/simple", "清华镜像"))
TORCH_INDEXES = (("https://download.pytorch.org/whl/cu124", "PyTorch 官方"), ("https://mirror.nju.edu.cn/pytorch/whl/cu124", "南京大学镜像"))


def reachable(url: str) -> bool:
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=10) as response:
            response.read(200)
        return True
    except Exception:
        return False


def pick(candidates, probe: str) -> str:
    """国内网络先试官方源，不通就换镜像。"""
    for url, name in candidates:
        if reachable(f"{url}/{probe}"):
            print(f"  使用 {name}：{url}")
            return url
        print(f"  {name} 不通 ({url})，换下一个 ...")
    raise SystemExit(f"连不上任何软件源，请手动安装：见 {ROOT / 'requirements-seedvc.txt'}")


def main() -> None:
    python = VENV / ("Scripts" if sys.platform == "win32" else "bin") / ("python.exe" if sys.platform == "win32" else "python")
    if python.is_file():
        print(f"{VENV} 已存在，跳过创建 (要重建请先删掉它)")
    else:
        print(f"新建虚拟环境 {VENV} ...")
        venv.EnvBuilder(with_pip=True).create(VENV)

    pypi = pick(PYPI_INDEXES, "numpy/")
    torch_index = pick(TORCH_INDEXES, "torch/")
    requirements = ROOT / "requirements-seedvc.txt"
    print(f"\n安装依赖 (torch 2.5 GB，可能要十分钟) ...", flush=True)
    subprocess.run([str(python), "-m", "pip", "install", "-r", str(requirements), "--index-url", pypi, "--extra-index-url", torch_index], check=True)
    print("\n安装 seed-vc 本体 ...", flush=True)
    subprocess.run([str(python), "-m", "pip", "install", "--no-deps", "seed-vc==0.4.3", "--index-url", pypi], check=True)

    print("\n检查环境 ...")
    subprocess.run([str(python), "-c", "import torch, torchaudio, transformers, numpy, seed_vc; "
                     "print(f'torch {torch.__version__}，CUDA 可用：{torch.cuda.is_available()}；transformers {transformers.__version__}；numpy {numpy.__version__}')"], check=True)
    print(f"\n完成。下一步 (项目根目录)：\n  python scripts/second_cloning_eval.py --run results/official_80")


if __name__ == "__main__":
    main()
