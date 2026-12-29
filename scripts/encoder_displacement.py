#!/usr/bin/env python
"""机理分析：同一份扰动，在五个说话人编码器上各把嵌入推了多远。

STM 只针对 FreeVC 的说话人编码器优化。2.7 节里保护迁移不到 Seed-VC 上，这里从嵌入空间看原因：
对 520 条语音的原始 x 和受保护 x'，分别过五个编码器，量
  - 相似度 cos(e(x), e(x')) 的平均值 (越低 = 推得越远)
  - 归一化位移：||e(x') - e(x)|| 除以这个嵌入空间里"不同说话人之间的平均距离"，即相当于跨过了多少个说话人间距
  - 自然波动：||e(x) - 本人注册语音|| 的平均值 (同一个人两条语音之间的距离)，位移是它的多少倍
  - 最近邻改变率：受保护语音在这个空间里最近的注册说话人不再是本人的比例 (原始语音作为对照)

用法 (项目根目录)：
    python scripts/encoder_displacement.py --run results/official_80 --device cuda:0
输出 <run>/encoder_displacement.json。
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for folder in (ROOT, ROOT / "vendor" / "silence-the-mimic-release", ROOT / "vendor" / "FreeVC"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402

from silence_the_mimic.encoders import create_attack_encoder  # noqa: E402  (官方仓库的适配器)
from stm.paths import default_manifest, freevc_checkpoint  # noqa: E402
from stm.sv_models import CACHE_DIR, MODEL_INFO, MultiVerifier, key_of, load_table, save_table  # noqa: E402

OTHERS = ("ecapa", "xvect", "wavlm", "campp")


def stats(clean: np.ndarray, protected: np.ndarray, enrolled: np.ndarray, own: np.ndarray, target: np.ndarray) -> dict:
    """clean、protected: [N, D] 每条语音的嵌入；enrolled: [S, D] 注册语音；own、target: [N] 本人、目标说话人在 enrolled 里的下标。"""
    index = np.arange(len(clean))
    between = enrolled @ enrolled.T
    off_diagonal = ~np.eye(len(enrolled), dtype=bool)
    speaker_distance = float(np.sqrt(np.maximum(2 - 2 * between[off_diagonal], 0)).mean())   # 不同说话人注册语音之间的平均距离
    displacement = np.linalg.norm(protected - clean, axis=1)
    within = np.linalg.norm(clean - enrolled[own], axis=1)                                  # 同一个人：测试语音到注册语音的距离
    nearest_clean = (clean @ enrolled.T).argmax(axis=1)
    nearest_protected = (protected @ enrolled.T).argmax(axis=1)
    to_target_clean = (clean * enrolled[target]).sum(axis=1)
    to_target_protected = (protected * enrolled[target]).sum(axis=1)
    own_clean = (clean * enrolled[own]).sum(axis=1)
    own_protected = (protected * enrolled[own]).sum(axis=1)
    return dict(
        n=int(len(clean)),
        cosine_clean_protected=round(float((clean * protected).sum(axis=1).mean()), 4),
        cosine_to_own_clean=round(float(own_clean.mean()), 4),
        cosine_to_own_protected=round(float(own_protected.mean()), 4),
        cosine_to_target_clean=round(float(to_target_clean.mean()), 4),
        cosine_to_target_protected=round(float(to_target_protected.mean()), 4),
        displacement_mean=round(float(displacement.mean()), 4),
        speaker_distance=round(speaker_distance, 4),
        displacement_over_speaker_distance=round(float(displacement.mean() / speaker_distance), 4),
        within_speaker_distance=round(float(within.mean()), 4),
        displacement_over_within=round(float(displacement.mean() / max(within.mean(), 1e-9)), 3),
        nearest_changed_clean=round(float((nearest_clean != own).mean()), 4),
        nearest_changed_protected=round(float((nearest_protected != own).mean()), 4),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True)
    parser.add_argument("--manifest", default=default_manifest())
    parser.add_argument("--bank", default="artifacts/freevc_bank.pt", help="FreeVC 编码器空间里的参考库")
    parser.add_argument("--checkpoint", default=freevc_checkpoint())
    parser.add_argument("--freevc-root", default="vendor/FreeVC")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--subset", default=None, help="只统计另一个结果文件夹里也有的语音 (在同一批语音上比较不同的方法)；结果写到 encoder_displacement_subset.json")
    args = parser.parse_args()

    run = (ROOT / args.run).resolve()
    records = [json.loads(path.read_text(encoding="utf-8")) for path in sorted((run / "records").glob("*.json"))]
    manifest_path = ROOT / args.manifest
    with manifest_path.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    test = {row["utt_id"]: manifest_path.parent / row["wav"] for row in rows if row["role"] == "test"}
    records = [record for record in records if record["utt_id"] in test and (run / "audio" / f"{record['utt_id']}.wav").is_file()]
    if not records:
        raise SystemExit(f"{run} 里没有可用的记录 (records/ 和 audio/)：先运行 scripts/run_experiment.py --out {run.name}")
    output = run / "encoder_displacement.json"
    if args.subset:
        kept = {path.stem for path in ((ROOT / args.subset).resolve() / "records").glob("*.json")}
        records = [record for record in records if record["utt_id"] in kept]
        output = run / "encoder_displacement_subset.json"
        print(f"只统计 {args.subset} 里也有的 {len(records)} 条语音", flush=True)
    clean_paths = [test[record["utt_id"]] for record in records]
    protected_paths = [run / "audio" / f"{record['utt_id']}.wav" for record in records]
    print(f"{run.name}: {len(records)} 条语音", flush=True)

    # ---- FreeVC 的攻击编码器 (STM 优化的对象)
    device = torch.device(args.device)
    encoder = create_attack_encoder("freevc", model_root=str(ROOT / args.freevc_root), checkpoint=str(ROOT / args.checkpoint), device=device)

    def freevc_embedding(path: Path) -> np.ndarray:
        audio = sf.read(path, dtype="float32")[0]
        with torch.no_grad():
            return encoder(torch.from_numpy(np.ascontiguousarray(audio)).to(device)).detach().float().cpu().numpy().reshape(-1)

    bank = torch.load(ROOT / args.bank, map_location="cpu", weights_only=True)
    speakers = sorted(bank)
    tables: dict[str, dict[str, np.ndarray]] = {
        "freevc": {key_of(path): freevc_embedding(path) for path in clean_paths + protected_paths}
    }
    enrollment = {"freevc": np.stack([bank[speaker].numpy() for speaker in speakers])}
    save_table(CACHE_DIR / "freevc.npz", {**load_table(CACHE_DIR / "freevc.npz"), **tables["freevc"]})

    # ---- 另外四个说话人验证模型
    verifier = MultiVerifier(list(OTHERS), device=args.device)
    bank_paths = {row["speaker"]: manifest_path.parent / row["wav"] for row in rows if row["role"] == "bank"}
    others = verifier.embeddings([bank_paths[speaker] for speaker in speakers] + clean_paths + protected_paths)
    for model in OTHERS:
        tables[model] = others[model]
        enrollment[model] = np.stack([others[model][key_of(bank_paths[speaker])] for speaker in speakers])
    index_of = {speaker: index for index, speaker in enumerate(speakers)}
    own = np.array([index_of[record["speaker"]] for record in records])
    target = np.array([index_of[record["target_speaker"]] for record in records])

    results = {}
    for model, table in tables.items():
        clean = np.stack([table[key_of(path)] for path in clean_paths])
        protected = np.stack([table[key_of(path)] for path in protected_paths])
        results[model] = dict(name="FreeVC 说话人编码器 (STM 针对它优化)" if model == "freevc" else MODEL_INFO[model][0],
                              **stats(clean, protected, enrollment[model], own, target))
    output.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n== 同一份扰动在各编码器里把嵌入推了多远 ({len(records)} 条) ==")
    print(f"  {'编码器':<34}{'cos(x, x′)':>11}{'位移/说话人间距':>15}{'位移/本人自然波动':>17}{'最近邻改变率':>13}")
    for model, entry in results.items():
        print(f"  {entry['name']:<34}{entry['cosine_clean_protected']:>11.3f}{entry['displacement_over_speaker_distance']:>15.3f}"
              f"{entry['displacement_over_within']:>17.2f}{entry['nearest_changed_protected']:>13.1%}")
    print(f"\n写入 {output}")


if __name__ == "__main__":
    main()
