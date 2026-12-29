#!/usr/bin/env python
"""用另外的说话人验证模型给闭环评测的克隆结果重新打分：主实验的结论是不是只对 ECAPA-TDNN 一个模型成立？

用法 (项目根目录)：
    python scripts/download_models.py --only sv-models
    python scripts/sv_models_eval.py --run results/official_80                                    # clone/ 下的全部处理
    python scripts/sv_models_eval.py --run results/official_80 --dir seedvc --models ecapa xvect wavlm campp

阈值和主实验一样取 VCTK 上的 EER (每条干净的测试语音对 104 位说话人的注册语音)，标定结果存在
artifacts/sv_models_thresholds.json。输出 <run>/<dir>/sv_models.csv (逐条分数) 和 sv_models_summary.json。
wavlm 和 campp 的嵌入要在 Seed-VC 的独立环境里算 (需要 .venv_seedvc)；没有这个环境时只用 --models xvect。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for folder in (ROOT, ROOT / "vendor" / "silence-the-mimic-release"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

from stm.paths import default_manifest  # noqa: E402
from stm.sv_models import MODEL_INFO, format_table, rescore  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", nargs="+", required=True, help="clone_eval.py 的输出所在的 run 目录，可以给多个")
    parser.add_argument("--dir", default="clone", help="run 目录下要打分的子目录 (clone 或 seedvc)")
    parser.add_argument("--models", nargs="+", default=["xvect", "wavlm"], choices=sorted(MODEL_INFO))
    parser.add_argument("--manifest", default=default_manifest(), help="清单 CSV (默认：有完整数据就用它，否则用样例数据)")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    for name in args.run:
        run = ROOT / name
        print(f"\n===== {name} / {args.dir} =====", flush=True)
        summary = rescore(run, args.dir, args.models, args.manifest, args.device)
        print("\n== 不同说话人验证模型下的被拒率 (参考=干净 → 参考=受保护) ==")
        print(format_table(summary, args.models))


if __name__ == "__main__":
    main()
