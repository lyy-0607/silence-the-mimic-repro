#!/usr/bin/env python
"""闭环评测 (论文 Table I / Table III 的口径)：受保护语音 -> FreeVC 克隆 -> 说话人验证。

用法 (项目根目录；先运行 scripts/download_models.py --only freevc-full 和 scripts/evaluate.py)：
    python scripts/clone_eval.py --run results/official_80 --device cuda:0                  # 表 I：保护成功率
    python scripts/clone_eval.py --run results/official_80 --purify paper                   # 表 III：四种净化操作
    python scripts/clone_eval.py --run results/official_80 --purify real                    # 真实场景转码 (MP3 / 电话 mu-law)
    python scripts/clone_eval.py --run results/official_80 --purify extended               # 扩充的 18 种处理 (低码率转码 / 信号处理 / 复合链路)
    python scripts/clone_eval.py --run results/official_80 --purify all

对每条测试语音 x (说话人 v)：
  参考语音 = 干净的 x          -> FreeVC 把"内容来源"转换成 v 的音色   [对照组 clean]
  参考语音 = 受保护的 x (STM)  -> 同上                                 [实验组 protected]
  内容来源 = 另一位说话人的一条测试语音 (规则：说话人顺序里的下一位)
  --purify 会给参考语音先加一步处理 (量化 / 重采样 / ...)，对应论文的"净化攻击"；全部处理见 stm/purifiers.py。
再用 ECAPA-TDNN 判断转换结果是不是 v：相似度 < 阈值 => 拒绝 => 保护成功。
阈值沿用 scripts/evaluate.py 在干净语音上标定的 artifacts/sv_threshold.json。

输出 <run>/clone/ 下的 metrics.csv、summary.json，以及 clean / protected 两种条件的转换音频；
summary.json 汇总 metrics.csv 里已有的全部处理 (中断续跑或分几次跑不同的 --purify 之后仍然完整)。

注意：FreeVC 的推理是随机的 —— 它在合成前会从先验里采样潜变量 (vendor/FreeVC/models.py 第 76 行)，
所以同一条语音两次克隆的结果并不相同，克隆结果与本人的相似度会有 ±0.05 左右的波动；
汇总到几百条语音之后，保护成功率的波动在 1–2 个百分点以内 (summary.json 里给出了 95% 置信区间)。
想要可复现 (例如在 CPU 上) 就加 --seed，每条记录的采样会按记录固定下来。
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import os
import statistics
import sys
import time
import types
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FREEVC = ROOT / "vendor" / "FreeVC"
for folder in (ROOT / "vendor" / "silence-the-mimic-release", ROOT, FREEVC):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from silence_the_mimic.encoders import create_encoder  # noqa: E402  (官方仓库的适配器，等价于 FreeVC 的 embed_utterance)
from stm.evaluation import SpeakerVerifier, wilson  # noqa: E402
from stm.paths import default_bank, default_manifest, freevc_checkpoint  # noqa: E402
from stm.cloning import FreeVC, exit_now  # noqa: E402
from stm.purifiers import PURIFIERS, PURIFY_SETS, make_context  # noqa: E402

SAMPLE_RATE = 16000


# ---------------------------------------------------------------- 工具
def mean(values) -> float:
    values = [float(value) for value in values if value is not None and not math.isnan(float(value))]
    return round(statistics.fmean(values), 4) if values else float("nan")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, help="run_experiment.py 的输出目录 (其中的受保护音频作为克隆参考)")
    parser.add_argument("--purify", default="none",
                        help="克隆前对参考语音做的处理：stm/purifiers.py 里登记的名字或分组名 (paper / real / transcode / processing / chain / extended / all)，"
                             "逗号分隔可以给多个")
    parser.add_argument("--manifest", default=default_manifest(), help="清单 CSV (默认：有完整数据就用它，否则用样例数据)")
    parser.add_argument("--weights", default="pretrained_models/FreeVC", help="含 freevc.pth 和 WavLM-Large.pt 的目录")
    parser.add_argument("--checkpoint", default=freevc_checkpoint(), help="FreeVC 说话人编码器的权重 (默认：优先用 zip 格式的副本)")
    parser.add_argument("--ecapa-dir", default="pretrained_models/spkrec-ecapa-voxceleb")
    parser.add_argument("--bank", default=default_bank(), help="参考库 (默认：artifacts/ 下已有的那个)")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--limit", type=int, default=0, help="最多处理多少条语音 (0 = 全部)")
    parser.add_argument("--keep-audio", type=int, default=100000, help="每种条件最多保存多少条转换音频")
    parser.add_argument("--seed", type=int, default=None, help="固定 FreeVC 采样用的随机种子 (按每条记录派生)；不给则每次运行都不同")
    args = parser.parse_args()
    groups = [name for name in args.purify.split(",") if name]
    unknown = [name for name in groups if name not in PURIFY_SETS and name not in PURIFIERS]
    if unknown:
        raise SystemExit(f"不认识的处理或分组：{unknown}；分组有 {sorted(PURIFY_SETS)}，单个处理见 stm/purifiers.py")
    purifiers = list(dict.fromkeys(name for group in groups for name in PURIFY_SETS.get(group, (group,))))

    run = ROOT / args.run
    records = [json.loads(path.read_text(encoding="utf-8")) for path in sorted((run / "records").glob("*.json"))]
    if args.limit:
        records = records[: args.limit]
    if not records:
        raise SystemExit(f"{run / 'records'} 里没有记录")
    weights = ROOT / args.weights
    for name in ("freevc.pth", "WavLM-Large.pt"):
        if not (weights / name).is_file():
            raise SystemExit(f"缺少 {weights / name}，先运行 scripts/download_models.py --only freevc-full")
    calibration = ROOT / "artifacts" / "sv_threshold.json"
    if not calibration.is_file():
        raise SystemExit("缺少 artifacts/sv_threshold.json，先运行 scripts/evaluate.py 标定说话人验证阈值")
    threshold = json.loads(calibration.read_text(encoding="utf-8"))["threshold"]

    manifest_path = ROOT / args.manifest
    with manifest_path.open(encoding="utf-8") as handle:
        manifest = list(csv.DictReader(handle))

    def load(relative: str) -> np.ndarray:
        audio, sample_rate = sf.read(manifest_path.parent / relative, dtype="float32")
        assert sample_rate == SAMPLE_RATE, sample_rate
        return audio

    enrollment_path = {row["speaker"]: row["wav"] for row in manifest if row["role"] == "bank"}
    test_path = {row["utt_id"]: row["wav"] for row in manifest if row["role"] == "test"}
    speakers = sorted(enrollment_path)
    following = {speaker: speakers[(index + 1) % len(speakers)] for index, speaker in enumerate(speakers)}
    first_test: dict[str, str] = {}
    for row in manifest:
        if row["role"] == "test":
            first_test.setdefault(row["speaker"], row["wav"])

    device = torch.device(args.device)
    print("加载 FreeVC ...", flush=True)
    freevc = FreeVC(weights, ROOT / args.checkpoint, device)
    verifier = SpeakerVerifier(ROOT / args.ecapa_dir, device=args.device)
    bank = torch.load(ROOT / args.bank, map_location="cpu", weights_only=True)
    print("计算注册语音嵌入 ...", flush=True)
    enrollment = {speaker: verifier.embed(load(enrollment_path[speaker])) for speaker in speakers}

    out = run / "clone"
    for base in ("clean", "protected"):
        for name in ("none",) + tuple(purifiers):
            (out / "audio" / f"{base}+{name}").mkdir(parents=True, exist_ok=True)
    metrics_path = out / "metrics.csv"
    fieldnames = ["utt_id", "speaker", "target_speaker", "source_speaker", "base", "purify", "convert_seconds",
                  "reference_clipped",
                  "sv_victim", "rejected", "sv_target", "sv_source", "freevc_victim", "freevc_target"]
    rows: list[dict] = []
    if metrics_path.is_file():   # 支持中断续跑
        with metrics_path.open(encoding="utf-8") as handle:
            rows = [{key: (int(value) if key == "rejected" else value) for key, value in row.items()} for row in csv.DictReader(handle)]
    done = {(row["utt_id"], row["base"], row["purify"]) for row in rows}
    skipped: list[tuple[str, str, str]] = []   # 因为内存不足被跳过的条目
    saved: dict[str, int] = {}

    is_cuda = device.type == "cuda"
    started = time.time()
    for index, record in enumerate(records, 1):
        victim, utt_id = record["speaker"], record["utt_id"]
        target = record.get("target_speaker")
        source_speaker = following[victim]
        source = load(first_test[source_speaker])
        bases = {"clean": load(test_path[utt_id])}
        bases["protected"], _ = sf.read(run / "audio" / f"{utt_id}.wav", dtype="float32")
        for base in ("clean", "protected"):
            for name in ("none",) + tuple(purifiers):
                if (utt_id, base, name) in done:
                    continue
                try:
                    reference = bases[base]
                    if name != "none":
                        context = make_context(utt_id, name, speaker=victim, load=load, speakers=speakers, first_test=first_test,
                                               seed=args.seed or 0)   # 处理里的随机数 (噪声、混响、Griffin-Lim 的初相) 按语音和处理固定
                        reference = PURIFIERS[name][1](bases[base], context)
                    if is_cuda:
                        torch.cuda.synchronize()
                    clock = time.perf_counter()
                    if args.seed is not None:
                        # FreeVC 合成前会随机采样潜变量；种子按记录派生，中断续跑时同一条记录仍得到同一个克隆结果
                        torch.manual_seed(args.seed + zlib.crc32(f"{utt_id}|{base}|{name}".encode()))
                    clipped = 0
                    try:
                        converted = freevc.convert(source, reference)
                    except ValueError:
                        # 受保护语音的最后几个采样点可能远超满刻度 (逆 STFT 的边界效应，见 README 第 7 节)，裁静音时会只剩这几个点，
                        # FreeVC 拒绝这样的参考。按 16 位导出的做法先限幅到 ±1 再克隆，并在 metrics.csv 里记下 reference_clipped = 1。
                        reference = np.clip(reference, -1.0, 1.0)
                        clipped = 1
                        converted = freevc.convert(source, reference)
                    if is_cuda:
                        torch.cuda.synchronize()
                    seconds = time.perf_counter() - clock
                    if saved.get(f"{base}+{name}", 0) < args.keep_audio:
                        sf.write(out / "audio" / f"{base}+{name}" / f"{utt_id}.wav", converted, SAMPLE_RATE, subtype="PCM_16")
                        saved[f"{base}+{name}"] = saved.get(f"{base}+{name}", 0) + 1
                    embedding = verifier.embed(converted)
                    with torch.no_grad():
                        attack = F.normalize(freevc.speaker(torch.from_numpy(converted).to(device)), dim=0).cpu()
                    sv_victim = float(F.cosine_similarity(embedding, enrollment[victim], dim=0))
                    rows.append(
                        dict(
                            utt_id=utt_id,
                            speaker=victim,
                            target_speaker=target,
                            source_speaker=source_speaker,
                            base=base,
                            purify=name,
                            convert_seconds=round(seconds, 4),
                            reference_clipped=clipped,
                            sv_victim=round(sv_victim, 5),
                            rejected=int(sv_victim < threshold),
                            sv_target=round(float(F.cosine_similarity(embedding, enrollment[target], dim=0)), 5) if target in enrollment else float("nan"),
                            sv_source=round(float(F.cosine_similarity(embedding, enrollment[source_speaker], dim=0)), 5),
                            freevc_victim=round(float(F.cosine_similarity(attack, bank[victim], dim=0)), 5),
                            freevc_target=round(float(F.cosine_similarity(attack, bank[target], dim=0)), 5) if target in bank else float("nan"),
                        )
                    )
                except MemoryError:
                    # 长语音的 Griffin-Lim 重建一次要占几 GB 内存，别的程序占着内存时可能分配失败。
                    # 跳过这一条继续跑；跑完之后再运行一遍同样的命令，就只会补上这些条目。
                    skipped.append((utt_id, base, name))
                    torch.cuda.empty_cache()
                    print(f"  内存不足，跳过 {utt_id} {base} {name}", flush=True)
        if index % 10 == 0 or index == len(records):
            with metrics_path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(rows)
            print(f"  {index}/{len(records)} 条语音 | {time.time() - started:.0f}s", flush=True)

    if skipped:
        print(flush=True)
        print(f"有 {len(skipped)} 条因为内存不足被跳过，内存空出来之后再运行一遍同样的命令即可补上。", flush=True)

    summary = dict(run=str(args.run), sv_threshold=round(threshold, 5), source_rule="next speaker's first test utterance",
                   purify=args.purify, purifiers=list(purifiers), seed=args.seed)
    names = list(dict.fromkeys(row["purify"] for row in rows))   # 按 metrics.csv 里出现的顺序
    for name in names:
        entry = {}
        for base in ("clean", "protected"):
            subset = [row for row in rows if row["base"] == base and row["purify"] == name]
            if not subset:
                continue
            rejected = sum(int(row["rejected"]) for row in subset)
            entry[base] = dict(
                n=len(subset),
                rejection_rate=round(rejected / len(subset), 4),
                rejection_rate_ci95=wilson(rejected, len(subset)),
                sv_victim_mean=mean(row["sv_victim"] for row in subset),
                sv_target_mean=mean(row["sv_target"] for row in subset),
                sv_source_mean=mean(row["sv_source"] for row in subset),
                freevc_victim_mean=mean(row["freevc_victim"] for row in subset),
                freevc_target_mean=mean(row["freevc_target"] for row in subset),
            )
        summary[name] = entry
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n== 闭环评测 {args.run}：参考语音 -> FreeVC 克隆 -> ECAPA 验证 (阈值 {threshold:.3f}) ==")
    print(f"  {'参考语音的克隆前处理':<28}{'参考=干净: 被拒绝':<20}{'参考=受保护: 被拒绝 (保护成功率)':<34}与本人相似度 干净 -> 受保护")
    for name in names:
        entry = summary.get(name, {})
        clean, prot = entry.get("clean"), entry.get("protected")
        if not clean or not prot:
            continue
        low, high = prot["rejection_rate_ci95"]
        label = "无" if name == "none" else PURIFIERS[name][0]
        print(
            f"  {label:<28}{clean['rejection_rate']:>8.1%}{'':<11}"
            f"{prot['rejection_rate']:>10.1%}  [{low:.1%}, {high:.1%}]{'':<6}"
            f"{clean['sv_victim_mean']:.3f} -> {prot['sv_victim_mean']:.3f}"
        )


if __name__ == "__main__":
    main()
    exit_now()   # 结果都已落盘；显卡上直接结束进程，见 stm/cloning.py 里的说明
