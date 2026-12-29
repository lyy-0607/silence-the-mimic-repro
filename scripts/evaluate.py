#!/usr/bin/env python
"""评测一次保护实验：说话人验证相似度、直接验证的被拒率、PESQ、STOI、耗时。

用法 (项目根目录)：
    python scripts/evaluate.py --run results/official_80 --device cuda:0

做法：
  1. 用 ECAPA-TDNN 给每个说话人的 bank 语音 (注册语音)、测试语音 (干净)、受保护语音各算一个嵌入
  2. 在干净语音上标定判定阈值：同一说话人的 (注册, 干净测试) 对为正例，不同说话人的为负例，取 EER 处
  3. 受保护语音与注册语音的相似度低于阈值 => 说话人验证系统拒绝
注意：第 3 步不经过克隆，所以 summary.json 里的 protection_rate (历史上叫这个名字) 不是论文口径的保护成功率，
论文的保护成功率是"受保护语音 -> 克隆 -> 验证"的闭环结果，由 scripts/clone_eval.py 计算 (见 README 2.1 和 2.5 节)。
输出 <run>/metrics.csv (逐条) 和 <run>/summary.json (汇总)。
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402

from stm.evaluation import SpeakerVerifier, eer_threshold, pesq_wb, stoi_score  # noqa: E402
from stm.paths import default_manifest  # noqa: E402


def wilson(successes: int, total: int, z: float = 1.96) -> list[float]:
    """比例的 Wilson 95% 置信区间。"""
    if total == 0:
        return [float("nan"), float("nan")]
    proportion = successes / total
    denominator = 1 + z**2 / total
    centre = (proportion + z**2 / (2 * total)) / denominator
    spread = z * math.sqrt(proportion * (1 - proportion) / total + z**2 / (4 * total**2)) / denominator
    return [centre - spread, centre + spread]


def mean(values: list[float]) -> float:
    values = [value for value in values if not math.isnan(value)]
    return round(statistics.fmean(values), 4) if values else float("nan")


def std(values: list[float]) -> float:
    values = [value for value in values if not math.isnan(value)]
    return round(statistics.stdev(values), 4) if len(values) > 1 else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, help="run_experiment.py 的输出目录")
    parser.add_argument("--manifest", default=default_manifest(), help="清单 CSV (默认：有完整数据就用它，否则用样例数据)")
    parser.add_argument("--ecapa-dir", default="pretrained_models/spkrec-ecapa-voxceleb")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    run = ROOT / args.run
    records = [json.loads(path.read_text(encoding="utf-8")) for path in sorted((run / "records").glob("*.json"))]
    if not records:
        raise SystemExit(f"{run / 'records'} 里没有记录，先跑 scripts/run_experiment.py")
    manifest_path = ROOT / args.manifest
    with manifest_path.open(encoding="utf-8") as handle:
        manifest = list(csv.DictReader(handle))
    enrollment = {row["speaker"]: manifest_path.parent / row["wav"] for row in manifest if row["role"] == "bank"}
    clean_path = {row["utt_id"]: manifest_path.parent / row["wav"] for row in manifest if row["role"] == "test"}

    ecapa_dir = ROOT / args.ecapa_dir
    if not (ecapa_dir / "hyperparams.yaml").is_file():
        raise SystemExit(f"找不到 ECAPA 模型 {ecapa_dir}，先运行 scripts/download_models.py")
    verifier = SpeakerVerifier(ecapa_dir, device=args.device)
    speakers = sorted(enrollment)

    def load(path: Path) -> np.ndarray:
        audio, sample_rate = sf.read(path, dtype="float32")
        assert sample_rate == 16000, sample_rate
        return audio

    print("计算 ECAPA 嵌入 ...", flush=True)
    enrollment_embeddings = torch.stack([verifier.embed(load(enrollment[speaker])) for speaker in speakers])
    index_of = {speaker: index for index, speaker in enumerate(speakers)}
    clean_audio = {record["utt_id"]: load(clean_path[record["utt_id"]]) for record in records}
    protected_audio = {record["utt_id"]: load(run / "audio" / f"{record['utt_id']}.wav") for record in records}
    clean_embeddings = torch.stack([verifier.embed(clean_audio[record["utt_id"]]) for record in records])
    protected_embeddings = torch.stack([verifier.embed(protected_audio[record["utt_id"]]) for record in records])

    # 干净语音上的标定：每条测试语音对所有说话人的注册语音
    clean_similarity = (clean_embeddings @ enrollment_embeddings.T).cpu()          # [N, S]
    protected_similarity = (protected_embeddings @ enrollment_embeddings.T).cpu()  # [N, S]
    own = torch.tensor([index_of[record["speaker"]] for record in records])
    rows_index = torch.arange(len(records))
    positive = clean_similarity[rows_index, own].numpy()
    negative = clean_similarity.clone()
    negative[rows_index, own] = float("nan")
    negative = negative[~torch.isnan(negative)].numpy()
    threshold, eer = eer_threshold(positive, negative)
    print(f"ECAPA 判定阈值 (EER 处): {threshold:.4f} | EER {eer:.4f} | 正例 {positive.size} 对, 负例 {negative.size} 对")
    # 阈值也存一份给网页演示 (app.py) 和闭环评测 (clone_eval.py) 用；只保留标定样本最多的那份，避免被小样本覆盖
    calibration = ROOT / "artifacts" / "sv_threshold.json"
    previous = json.loads(calibration.read_text(encoding="utf-8")) if calibration.is_file() else {}
    if positive.size >= previous.get("n_positive", 0):
        calibration.parent.mkdir(parents=True, exist_ok=True)
        calibration.write_text(
            json.dumps(dict(threshold=threshold, eer=eer, n_positive=int(positive.size), n_negative=int(negative.size),
                            sv_model="ECAPA-TDNN (speechbrain/spkrec-ecapa-voxceleb)", calibrated_on=str(args.manifest)), indent=2),
            encoding="utf-8",
        )

    metrics = []
    for position, record in enumerate(records):
        clean = clean_audio[record["utt_id"]]
        protected = protected_audio[record["utt_id"]]
        target = record.get("target_speaker")
        metrics.append(
            dict(
                utt_id=record["utt_id"],
                speaker=record["speaker"],
                target_speaker=target,
                seconds=record["seconds"],
                protect_seconds=record["protect_seconds"],
                sv_clean=round(float(clean_similarity[position, own[position]]), 5),
                sv_protected=round(float(protected_similarity[position, own[position]]), 5),
                rejected=int(float(protected_similarity[position, own[position]]) < threshold),
                sv_target_clean=round(float(clean_similarity[position, index_of[target]]), 5) if target in index_of else float("nan"),
                sv_target_protected=round(float(protected_similarity[position, index_of[target]]), 5) if target in index_of else float("nan"),
                pesq_wb=pesq_wb(clean, protected),
                stoi=stoi_score(clean, protected),
                snr_db=record.get("snr_db", float("nan")),
                freevc_cos_clean_protected=record.get("freevc_cos_clean_protected", float("nan")),
            )
        )

    with (run / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(metrics[0].keys()))
        writer.writeheader()
        writer.writerows(metrics)

    rejected = sum(row["rejected"] for row in metrics)
    clean_rejected = int((clean_similarity[rows_index, own].numpy() < threshold).sum())
    column = lambda key: [row[key] for row in metrics]  # noqa: E731
    summary = dict(
        run=str(args.run),
        n_utterances=len(metrics),
        n_speakers=len({row["speaker"] for row in metrics}),
        settings=json.loads((run / "settings.json").read_text(encoding="utf-8")) if (run / "settings.json").is_file() else {},
        sv_model="ECAPA-TDNN (speechbrain/spkrec-ecapa-voxceleb)",
        sv_threshold=round(threshold, 5),
        sv_eer_clean=round(eer, 5),
        protection_rate=round(rejected / len(metrics), 4),
        protection_rate_ci95=[round(value, 4) for value in wilson(rejected, len(metrics))],
        clean_rejection_rate=round(clean_rejected / len(metrics), 4),
        sv_clean_mean=mean(column("sv_clean")),
        sv_protected_mean=mean(column("sv_protected")),
        sv_protected_std=std(column("sv_protected")),
        sv_target_clean_mean=mean(column("sv_target_clean")),
        sv_target_protected_mean=mean(column("sv_target_protected")),
        pesq_wb_mean=mean(column("pesq_wb")),
        pesq_wb_std=std(column("pesq_wb")),
        stoi_mean=mean(column("stoi")),
        stoi_std=std(column("stoi")),
        snr_db_mean=mean(column("snr_db")),
        audio_seconds_mean=mean(column("seconds")),
        protect_seconds_mean=mean(column("protect_seconds")),
        protect_seconds_median=round(statistics.median(column("protect_seconds")), 4),
    )
    (run / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    low, high = summary["protection_rate_ci95"]
    print(
        f"\n== {args.run} ==\n"
        f"  语音 {summary['n_utterances']} 条 / {summary['n_speakers']} 个说话人, 迭代 {summary['settings'].get('config', {}).get('iterations', '?')}\n"
        f"  直接验证的被拒率 (不经过克隆，不是论文口径，见 README 2.5 节): {summary['protection_rate']:.1%}  [{low:.1%}, {high:.1%}]\n"
        f"  SV 相似度  干净 {summary['sv_clean_mean']:.3f} -> 受保护 {summary['sv_protected_mean']:.3f}   (干净语音误拒率 {summary['clean_rejection_rate']:.1%})\n"
        f"  与目标说话人相似度  干净 {summary['sv_target_clean_mean']:.3f} -> 受保护 {summary['sv_target_protected_mean']:.3f}\n"
        f"  PESQ {summary['pesq_wb_mean']:.3f} +- {summary['pesq_wb_std']:.3f} | STOI {summary['stoi_mean']:.3f} +- {summary['stoi_std']:.3f} | SNR {summary['snr_db_mean']:.1f} dB\n"
        f"  耗时 平均 {summary['protect_seconds_mean']:.2f} s/条 (语音平均 {summary['audio_seconds_mean']:.2f} s)"
    )


if __name__ == "__main__":
    main()
