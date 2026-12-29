#!/usr/bin/env python
"""对测试语音逐条做保护 (调用核心算法)，保存受保护音频和逐条记录；可中断续跑。

用法 (项目根目录)：
    # 你自己实现的核心
    python scripts/run_experiment.py --engine mine --out results/mine_80 --device cuda:0
    # 官方实现，当作对照
    python scripts/run_experiment.py --engine official --out results/official_80 --device cuda:0
    # 消融实验：改超参数
    python scripts/run_experiment.py --engine mine --set iterations=40 --out results/mine_40
    # 两处改进 (README 2.10 节)：迭代时每一步同时优化干净波形和一个随机混响波形 / 同时针对两个说话人编码器 / 两处合在一起
    python scripts/run_experiment.py --engine mine --variant eot --out results/mine_eot --device cuda:0
    python scripts/run_experiment.py --engine mine --variant multi --out results/mine_multi --device cuda:0
    python scripts/run_experiment.py --engine mine --variant both --out results/mine_both --device cuda:0
    # 改进二的权重：第二个编码器在损失里的权重 (默认 1，即等权相加)
    python scripts/run_experiment.py --engine mine --variant multi --set second_weight=0.5 --per-speaker 1 --out results/mine_multi_w05 --device cuda:0
    # 每位说话人的第一条测试语音都是 2 秒的短句，改进在它上面看不出差别时，用 --skip 1 取后面的
    python scripts/run_experiment.py --engine mine --variant both --set second_weight=0.5 --skip 1 --per-speaker 4 --out results/mine_both_w05 --device cuda:0

每条语音的记录写在 <out>/records/<utt_id>.json，受保护音频写在 <out>/audio/<utt_id>.wav (float)。
指标计算另见 scripts/evaluate.py。
"""

from __future__ import annotations

import argparse
import ast
import csv
import dataclasses
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for folder in (ROOT, ROOT / "vendor" / "silence-the-mimic-release"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from silence_the_mimic.encoders import create_attack_encoder  # noqa: E402  (官方仓库的适配器)
from stm.paths import default_bank, default_manifest, freevc_checkpoint  # noqa: E402


def load_engine(name: str):
    """返回 (STM 类, STMConfig 类)。mine = stm/core.py (自己实现)，official = 官方仓库 (对照)。"""
    if name == "mine":
        from stm import STM, STMConfig
    elif name == "official":
        from silence_the_mimic import STM, STMConfig
    else:
        raise SystemExit("--engine 只能是 mine 或 official")
    return STM, STMConfig


def apply_overrides(config, items: list[str] | None):
    known = {field.name for field in dataclasses.fields(config)}
    changes = {}
    for item in items or []:
        key, _, value = item.partition("=")
        key = key.strip()
        if key not in known:
            raise SystemExit(f"未知超参数 {key!r}，可选: {sorted(known)}")
        changes[key] = ast.literal_eval(value)
    return dataclasses.replace(config, **changes)


def embedding_bank(model: str, manifest_path: Path, device) -> dict[str, torch.Tensor]:
    """另一个编码器空间里的参考库：各位说话人注册语音的嵌入。目前只有 ECAPA-TDNN (见 stm/robust.py 的 ecapa_referral_bank)。"""
    if model != "ecapa":
        raise SystemExit(f"--variant multi / both 目前只支持再加一个 ECAPA-TDNN 编码器，不认识 {model!r}")
    from stm.robust import ecapa_referral_bank

    return ecapa_referral_bank(ROOT / "pretrained_models" / "spkrec-ecapa-voxceleb", manifest_path, device)


def select_rows(rows: list[dict], speakers: int, per_speaker: int, skip: int = 0) -> list[dict]:
    """每位说话人按清单里的顺序，先跳过前 skip 条测试语音，再取 per_speaker 条。"""
    test = [row for row in rows if row["role"] == "test"]
    order: list[str] = []
    for row in test:
        if row["speaker"] not in order:
            order.append(row["speaker"])
    order = order[:speakers] if speakers else order
    allowed = set(order)
    counts: dict[str, int] = {}
    selected = []
    for row in test:
        speaker = row["speaker"]
        if speaker not in allowed:
            continue
        index = counts.get(speaker, 0)
        counts[speaker] = index + 1
        if skip <= index < skip + per_speaker:
            selected.append(row)
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--engine", choices=["mine", "official"], default="mine")
    parser.add_argument("--variant", choices=["eot", "multi", "both"], default=None,
                        help="在自己的实现上做改进 (README 2.10 节)：eot = 每一步同时针对干净波形和一个随机混响波形优化；"
                             "multi = 同时针对 FreeVC 和 ECAPA-TDNN 两个编码器优化；both = 两处合在一起")
    parser.add_argument("--manifest", default=default_manifest(), help="清单 CSV (默认：有完整数据就用它，否则用样例数据)")
    parser.add_argument("--bank", default=default_bank(), help="参考库 (默认：artifacts/ 下已有的那个)")
    parser.add_argument("--freevc-root", default="vendor/FreeVC")
    parser.add_argument("--checkpoint", default=freevc_checkpoint(), help="FreeVC 说话人编码器的权重 (默认：优先用 zip 格式的副本)")
    parser.add_argument("--out", required=True, help="结果目录，如 results/mine_80")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--speakers", type=int, default=0, help="只用前 N 个说话人 (0 = 全部)")
    parser.add_argument("--per-speaker", type=int, default=5)
    parser.add_argument("--skip", type=int, default=0,
                        help="每位说话人先跳过前几条测试语音再取。默认的 104 条 (每人第一条) 都是 2 秒的“Please call Stella.”，改进在它上面看不出差别时用 --skip 1")
    parser.add_argument("--limit", type=int, default=0, help="最多处理多少条 (0 = 不限)，用于冒烟测试")
    parser.add_argument("--set", nargs="*", metavar="KEY=VALUE", help="覆盖超参数，如 iterations=40 tv_weight=0")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    STM, STMConfig = load_engine(args.engine)
    if args.variant:
        if args.engine != "mine":
            raise SystemExit("--variant 只能配合 --engine mine 使用")
        from stm.robust import CombinedConfig, CombinedSTM, MultiConfig, MultiSTM, RobustConfig, RobustSTM

        STM, STMConfig = {"eot": (RobustSTM, RobustConfig), "multi": (MultiSTM, MultiConfig), "both": (CombinedSTM, CombinedConfig)}[args.variant]
    config = apply_overrides(STMConfig(), args.set)

    manifest_path = ROOT / args.manifest
    with manifest_path.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    rows = select_rows(rows, args.speakers, args.per_speaker, args.skip)
    if args.limit:
        rows = rows[: args.limit]

    bank = torch.load(ROOT / args.bank, map_location="cpu", weights_only=True)
    if not isinstance(bank, dict) or not all(isinstance(v, torch.Tensor) for v in bank.values()):
        raise SystemExit("参考库格式不对：应是 说话人 -> 嵌入 的字典")

    device = torch.device(args.device)
    is_cuda = device.type == "cuda"
    encoder = create_attack_encoder(
        "freevc", model_root=str(ROOT / args.freevc_root), checkpoint=str(ROOT / args.checkpoint), device=device
    )
    extra_encoders = []
    if args.variant in ("multi", "both"):
        second_dir = ROOT / "pretrained_models" / "spkrec-ecapa-voxceleb"
        from stm.robust import differentiable_verifier

        stm = STM([encoder, differentiable_verifier(second_dir, device=device)], [bank, embedding_bank("ecapa", manifest_path, device)], config, device=device)
        extra_encoders.append("ecapa")
    else:
        stm = STM(encoder, config, device=device)

    out = ROOT / args.out
    records_dir, audio_dir = out / "records", out / "audio"
    records_dir.mkdir(parents=True, exist_ok=True)
    audio_dir.mkdir(parents=True, exist_ok=True)
    settings = dict(engine=args.engine, device=args.device, seed=args.seed, n_utterances=len(rows),
                    speakers=len({row["speaker"] for row in rows}),
                    config=dataclasses.asdict(config), bank=str(args.bank), variant=args.variant, extra_encoders=extra_encoders,
                    checkpoint_sha256=encoder.provenance["checkpoint_sha256"])
    (out / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")

    def sync() -> None:
        if is_cuda:
            torch.cuda.synchronize()

    done, skipped = 0, 0
    total_seconds = 0.0
    started = time.time()
    for index, row in enumerate(rows, 1):
        record_path = records_dir / f"{row['utt_id']}.json"
        if record_path.exists() and (audio_dir / f"{row['utt_id']}.wav").exists():
            skipped += 1
            continue
        audio, sample_rate = sf.read(manifest_path.parent / row["wav"], dtype="float32")
        assert sample_rate == 16000, sample_rate
        waveform = torch.from_numpy(audio).to(device)

        sync()
        clock = time.perf_counter()
        result = stm.protect(waveform, sample_rate=16000, referral_bank=bank, seed=args.seed)
        sync()
        protect_seconds = time.perf_counter() - clock

        protected = result.waveform.detach().float().cpu()
        sf.write(audio_dir / f"{row['utt_id']}.wav", protected.numpy(), 16000, subtype="FLOAT")
        with torch.no_grad():
            clean_embedding = encoder(waveform).detach().float().cpu()
            protected_embedding = encoder(protected.to(device)).detach().float().cpu()
        noise = protected.numpy() - audio[: protected.numel()]
        record = dict(
            utt_id=row["utt_id"],
            speaker=row["speaker"],
            target_speaker=result.target_speaker,
            seconds=round(audio.size / 16000, 3),
            protect_seconds=round(protect_seconds, 4),
            freevc_cos_clean_protected=round(float(F.cosine_similarity(clean_embedding, protected_embedding, dim=0)), 5),
            freevc_to_self_after=round(float(F.cosine_similarity(protected_embedding, bank[row["speaker"]], dim=0)), 5),
            freevc_to_target_before=round(float(F.cosine_similarity(clean_embedding, bank[result.target_speaker], dim=0)), 5),
            freevc_to_target_after=round(float(F.cosine_similarity(protected_embedding, bank[result.target_speaker], dim=0)), 5),
            snr_db=round(float(10 * torch.log10((waveform.cpu() ** 2).sum() / max((torch.from_numpy(noise) ** 2).sum().item(), 1e-20))), 3),
            peak=round(float(protected.abs().max()), 5),
        )
        record_path.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
        done += 1
        total_seconds += protect_seconds
        if done % 10 == 0 or done == 1 or index == len(rows):
            elapsed = time.time() - started
            remaining = (len(rows) - index) * (elapsed / max(done, 1))
            print(
                f"  {index}/{len(rows)} | 本次 {done} 条, 平均 {total_seconds / done:.2f} s/条 | "
                f"cos(clean, prot) {record['freevc_cos_clean_protected']:.3f} | 预计还需 {remaining / 60:.1f} 分钟",
                flush=True,
            )

    records = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(records_dir.glob("*.json"))]
    if records:
        with (out / "records.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(records[0].keys()))
            writer.writeheader()
            writer.writerows(records)
    print(f"完成：新处理 {done} 条，跳过已有 {skipped} 条 | 结果目录 {out}")


if __name__ == "__main__":
    main()
