#!/usr/bin/env python
"""打包部署用的压缩包：代码 + 模型权重 + 样例数据 + 参考库，上传到云上后不需要再联网下载。

用法 (项目根目录)：
    python scripts/make_deploy_bundle.py            # 输出 dist/stm_deploy.zip
    python scripts/make_deploy_bundle.py --with-sample-results

需要先运行过 scripts/download_models.py 和 (样例数据的) scripts/build_bank.py。
"""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# 只在 CODE_PATHS / BUNDLE_PATHS 列出的目录内部生效 (跳过其中的 .venv、缓存、结果等)。vendor/ 本身不能写进来：
# vendor/silence-the-mimic-release (官方适配器) 是网页启动必需的，写进来会被整目录跳过，云上启动时报找不到 silence_the_mimic。
SKIP_DIRS = {".venv", "__pycache__", "data", "results", "artifacts", ".git", "dist", "pretrained_models"}
SKIP_SUFFIXES = (".pyc", ".part")

CODE_PATHS = (
    "README.md", "DEPLOY.md", "requirements.txt", "requirements-seedvc.txt", "app.py",
    "stm", "tests", "scripts", "sample_data",
    "vendor/silence-the-mimic-release",
)
BUNDLE_PATHS = (
    "pretrained_models/spkrec-ecapa-voxceleb",
    "vendor/FreeVC/speaker_encoder",
    "artifacts/freevc_bank.pt", "artifacts/sv_threshold.json",
)


def add(folder: Path, apply_skip_rules: bool = True) -> list[tuple[Path, str]]:
    files = []
    if folder.is_file():
        return [(folder, folder.relative_to(ROOT).as_posix())]
    for path in sorted(folder.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(ROOT)
        if ".git" in relative.parts:   # 克隆下来的模型目录里带着 .git，里面是权重的另一份副本
            continue
        if apply_skip_rules and (
            any(part in SKIP_DIRS for part in relative.parts[:-1])
            or path.suffix in SKIP_SUFFIXES
            or path.name.endswith(".part")
        ):
            continue
        files.append((path, relative.as_posix()))
    return files


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", default="dist/stm_deploy.zip")
    parser.add_argument("--with-sample-results", action="store_true", help="附带样例数据上的结果图表")
    args = parser.parse_args()

    selected: dict[str, Path] = {}
    for name in CODE_PATHS:
        path = ROOT / name
        if not path.exists():
            print(f"  跳过 (不存在): {name}")
            continue
        for file, relative in add(path):
            selected[relative] = file
    for name in BUNDLE_PATHS:
        path = ROOT / name
        if not path.exists():
            print(f"  缺少 {name}：先运行 scripts/download_models.py 和 scripts/build_bank.py")
            continue
        for file, relative in add(path, apply_skip_rules=False):
            selected[relative] = file
    if args.with_sample_results:
        for file, relative in add(ROOT / "results" / "sample_mine", apply_skip_rules=False):
            if not relative.endswith(".wav"):
                selected[relative] = file

    output = ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        for relative, file in sorted(selected.items()):
            archive.write(file, relative)
    print(f"打包 {len(selected)} 个文件, {output.stat().st_size / 1e6:.1f} MB -> {output}")
    # 启动网页缺一不可的三样东西；漏了云上会报 ImportError，这里当场拦住
    for required in ("vendor/silence-the-mimic-release/silence_the_mimic/encoders.py", "vendor/FreeVC/speaker_encoder/voice_encoder.py",
                     "pretrained_models/spkrec-ecapa-voxceleb/embedding_model.ckpt"):
        if required not in selected:
            raise SystemExit(f"部署包里缺少 {required}，云上启动不了；检查 scripts/make_deploy_bundle.py 里的打包清单")


if __name__ == "__main__":
    main()
