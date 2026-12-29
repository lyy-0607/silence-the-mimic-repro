#!/usr/bin/env python
"""建参考库：用 FreeVC 说话人编码器给每个说话人的 bank 语音算嵌入。

用法 (项目根目录)：
    python scripts/build_bank.py --device cuda:0        # 权重默认用 vendor/FreeVC/speaker_encoder/ckpt/ 下的那份
输出 artifacts/freevc_bank.pt (dict: 说话人 -> 嵌入) 和同名 .json 记录 (权重哈希等)。
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for folder in (ROOT, ROOT / "vendor" / "silence-the-mimic-release"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import soundfile as sf  # noqa: E402
import torch  # noqa: E402

from silence_the_mimic.encoders import create_encoder  # noqa: E402  (官方仓库的适配器)
from stm.paths import default_manifest, freevc_checkpoint  # noqa: E402


def parse_overrides(items: list[str] | None) -> dict:
    import ast

    overrides = {}
    for item in items or []:
        key, _, value = item.partition("=")
        overrides[key.strip()] = ast.literal_eval(value)
    return overrides


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", default=default_manifest(), help="清单 CSV (默认：有完整数据就用它，否则用仓库自带的样例数据)")
    parser.add_argument("--freevc-root", default="vendor/FreeVC", help="含 speaker_encoder/ 的目录")
    parser.add_argument("--checkpoint", default=freevc_checkpoint(), help="FreeVC 说话人编码器的权重 (默认：优先用 zip 格式的副本)")
    parser.add_argument("--output", default="artifacts/freevc_bank.pt")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--limit-speakers", type=int, default=0, help="只用前 N 个说话人 (0 = 全部)")
    parser.add_argument("--set", nargs="*", metavar="KEY=VALUE", help="附加到记录里的实验设置")
    args = parser.parse_args()

    manifest_path = ROOT / args.manifest
    with manifest_path.open(encoding="utf-8") as handle:
        rows = [row for row in csv.DictReader(handle) if row["role"] == "bank"]
    if args.limit_speakers:
        rows = rows[: args.limit_speakers]
    if len(rows) < 6:
        raise SystemExit("参考库至少需要 6 个说话人")

    device = torch.device(args.device)
    encoder = create_encoder(
        "freevc", model_root=str(ROOT / args.freevc_root), checkpoint=str(ROOT / args.checkpoint), device=device
    )

    bank: dict[str, torch.Tensor] = {}
    started = time.time()
    with torch.no_grad():
        for index, row in enumerate(rows, 1):
            audio, sample_rate = sf.read(manifest_path.parent / row["wav"], dtype="float32")
            assert sample_rate == 16000, sample_rate
            bank[row["speaker"]] = encoder(torch.from_numpy(audio).to(device)).detach().float().cpu()
            if index % 20 == 0 or index == len(rows):
                print(f"  {index}/{len(rows)} 个说话人  {time.time() - started:.0f}s", flush=True)

    output = ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(bank, output)
    receipt = dict(
        speakers=len(bank),
        embedding_dim=next(iter(bank.values())).numel(),
        encoder=encoder.provenance,
        manifest=str(args.manifest),
        settings=parse_overrides(args.set),
    )
    output.with_suffix(".json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"参考库: {output} | {len(bank)} 个说话人 | 维度 {receipt['embedding_dim']} | 用时 {time.time() - started:.0f}s")


if __name__ == "__main__":
    main()
