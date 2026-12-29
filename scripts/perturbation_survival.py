#!/usr/bin/env python
"""机理分析：克隆前的处理把扰动破坏了多少，破坏的是哪一部分。

记 x 为干净语音，x' = x + 扰动 为受保护语音，P 是一种克隆前处理。闭环评测 (README 2.2 节) 只告诉我们 P 之后保护还剩多少；
这里看中间那一步：P(x') - P(x) 这个"处理之后还剩的扰动"，和原来的扰动 x' - x 差在哪里。
每条语音在干净和受保护两个版本上过同一份处理 (噪声、混响、Griffin-Lim 的初相都和闭环评测时一样)。

把时频格子按 STM 自己的心理声学模型分成两类：幅度不低于掩蔽阈值的叫可听，低于的叫不可听 (和 stm/core.py 里的划法相同)。
扰动能量取"扰动波形的 STFT 功率"。每种处理统计：
  存活率        处理后扰动能量 / 处理前扰动能量，全部格子、可听格子、不可听格子各算一次
  形状相关      处理前后的两段扰动 (波形，以及 STFT) 的余弦相似度：剩下的还是不是原来那个扰动。
                改动了时间或频率位置的处理 (去掉静音段、变调) 这一项没有意义，记 null
  编码器保留率  (1 - cos(e(P(x)), e(P(x')))) / (1 - cos(e(x), e(x')))，e 是 FreeVC 的说话人编码器 (STM 优化的对象)：
                处理之后嵌入还被推开原来的几成
不加处理时另外统计扰动落在哪里：能量在可听 / 不可听格子里的占比、顶到可行域边界的格子占多少、按频带的分布。

用法 (项目根目录)：
    python scripts/perturbation_survival.py --run results/official_80 --per-speaker 2 --device cuda:0
输出 <run>/clone/perturbation_survival.csv (逐条)、perturbation_survival.json (每种处理的平均值，以及和闭环结果的相关系数)。
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import multiprocessing
import os
import statistics
import sys
from pathlib import Path

# 数值库每个线程预留一块缓冲区，多进程时白占内存还互相抢核；处理函数都是单线程计算，所以每个进程只留 1 个线程
for _variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_variable, "1")

ROOT = Path(__file__).resolve().parents[1]
for folder in (ROOT, ROOT / "vendor" / "silence-the-mimic-release", ROOT / "vendor" / "FreeVC"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

SAMPLE_RATE, N_FFT, HOP = 16000, 512, 256
HEAVY = ("griffinlim", "chain-strong")             # Griffin-Lim 重建占内存，只开一个进程
UNALIGNED = ("vad-trim", "ps+2", "chain-edit")     # 改动了时间或频率位置，"形状"类的指标没有意义
BANDS = (0, 250, 500, 1000, 2000, 4000, 6000, 8000)  # Hz，统计扰动的频带分布用
WORKER: dict = {}


def light_purifiers():
    """按文件路径加载 stm/purifiers.py：常规 import 会先执行 stm/__init__.py 把 torch 导入子进程。"""
    spec = importlib.util.spec_from_file_location("stm_purifiers_light", ROOT / "stm" / "purifiers.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ------------------------------------------------------------------ 主进程：扰动落在哪里 (需要 torch 和心理声学模型)
def placement(waveform, protected) -> dict:
    """不加处理时，这条语音的扰动落在哪些时频格子里。划法和可行域都与 stm/core.py 的 _prepare 相同。"""
    import numpy as np
    import torch

    from stm.psychoacoustics import masking_threshold

    def spectra(audio):
        return torch.stft(audio * 1e4, n_fft=N_FFT, hop_length=HOP, window=torch.hann_window(N_FFT), center=True, normalized=True,
                          return_complex=True)

    clean, moved = spectra(waveform), spectra(protected)
    magnitude = clean.abs() / 1e4
    threshold = masking_threshold(clean, SAMPLE_RATE) / 1e4
    inaudible = magnitude < threshold
    audible = ~inaudible
    log_magnitude = torch.log10(magnitude + 1e-5)
    delta = torch.log10(moved.abs() / 1e4 + 1e-5) - log_magnitude          # 扰动，单位 log10 幅度
    headroom = (torch.log10(threshold + 1e-5) - log_magnitude).clamp_min(0.0)
    upper = headroom + audible * 0.15
    lower = -4.0 * inaudible + audible * -0.15

    power = spectra(protected - waveform).abs() ** 2                      # 扰动波形的功率谱
    total = float(power.sum())
    bins = np.fft.rfftfreq(N_FFT, 1 / SAMPLE_RATE)
    band_power = [float(power[(bins >= low) & (bins < high)].sum()) / total for low, high in zip(BANDS, BANDS[1:])]
    band_signal = [float(magnitude[(bins >= low) & (bins < high)].pow(2).sum()) / float(magnitude.pow(2).sum()) for low, high in zip(BANDS, BANDS[1:])]
    return dict(
        audible_cells=float(audible.float().mean()),
        perturb_power_audible=float(power[audible].sum()) / total,
        signal_power_audible=float(magnitude[audible].pow(2).sum()) / float(magnitude.pow(2).sum()),
        audible_at_upper=float(((delta >= upper - 0.02) & audible).sum() / audible.sum()),
        audible_at_lower=float(((delta <= lower + 0.02) & audible).sum() / audible.sum()),
        audible_delta_mean=float(delta[audible].mean()),
        audible_delta_positive=float((delta[audible] > 0).float().mean()),
        inaudible_raised_to_threshold=float(((delta >= upper - 0.02) & inaudible).sum() / inaudible.sum()),
        inaudible_pushed_to_floor=float(((delta <= lower + 0.02) & inaudible).sum() / inaudible.sum()),
        perturb_band=band_power,
        signal_band=band_signal,
    ), inaudible.numpy()


# ------------------------------------------------------------------ 子进程：做处理，算存活率和形状相关
def init_worker(manifest: str, masks: dict, scratch: str) -> None:
    WORKER["purifiers"] = light_purifiers()
    with open(manifest, encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    base = Path(manifest).resolve().parent
    WORKER["test"] = {row["utt_id"]: base / row["wav"] for row in rows if row["role"] == "test"}
    WORKER["speakers"] = sorted({row["speaker"] for row in rows if row["role"] == "bank"})
    first_test: dict[str, Path] = {}
    for row in rows:
        if row["role"] == "test":
            first_test.setdefault(row["speaker"], base / row["wav"])
    WORKER["first_test"] = first_test
    WORKER["masks"] = masks
    WORKER["scratch"] = Path(scratch)


def estimate_lag(reference, processed, max_lag: int = 2400) -> int:
    """处理后的信号相对原信号延迟了多少个采样点 (编解码器会带来几十毫秒的延时)。"""
    import numpy as np
    from scipy.signal import correlate

    size = min(reference.size, processed.size)
    first = reference[:size].astype(np.float64)
    second = processed[:size].astype(np.float64)
    first, second = first - first.mean(), second - second.mean()
    correlation = correlate(first, second, mode="full", method="fft")
    lags = np.arange(-(size - 1), size)
    window = np.abs(lags) <= max_lag
    return -int(lags[window][np.argmax(correlation[window])])


def evaluate(task: tuple[str, str, str, str]) -> dict:
    import librosa
    import numpy as np
    import soundfile as sf

    name, utt_id, speaker, protected_path = task
    purifiers = WORKER["purifiers"]

    def load(path) -> np.ndarray:
        return sf.read(path, dtype="float32")[0]

    def process(audio) -> np.ndarray:
        """做一步处理。每次都新建 ctx：噪声、混响、Griffin-Lim 的初相都由 ctx 里的随机数生成器决定，生成器用一次就往前走，
        同一条语音的干净版和受保护版必须拿到同一份随机数，相减之后才能把处理本身抵消掉、只剩扰动 (和闭环评测里的做法一致)。"""
        context = purifiers.make_context(utt_id, name, speaker=speaker, load=load, speakers=WORKER["speakers"], first_test=WORKER["first_test"])
        return np.asarray(purifiers.PURIFIERS[name][1](audio, context), dtype=np.float32).reshape(-1)

    clean, protected = load(WORKER["test"][utt_id]), load(protected_path)
    if name == "vad-trim":   # 静音段被丢掉了：按干净语音的语音区间裁剪，两个版本用同一组区间
        intervals = librosa.effects.split(clean, top_db=30)
        processed_clean = np.concatenate([clean[start:stop] for start, stop in intervals])
        processed_protected = np.concatenate([protected[start:stop] for start, stop in intervals])
    else:
        processed_clean, processed_protected = process(clean), process(protected)

    result = dict(utt_id=utt_id, purify=name)
    lag = 0 if name in UNALIGNED else estimate_lag(clean, processed_clean)
    result["lag_samples"] = lag
    start_clean, start_processed = max(0, -lag), max(0, lag)      # 把两边起点对到同一时刻
    count = min(clean.size - start_clean, protected.size - start_clean, processed_clean.size - start_processed,
                processed_protected.size - start_processed)
    if count <= N_FFT:
        return dict(utt_id=utt_id, purify=name, failed=True)
    if name == "vad-trim":   # 处理前的扰动也只算保留下来的语音区间，两边才可比
        kept = np.concatenate([(protected - clean)[start:stop] for start, stop in intervals])
    else:
        kept = (protected - clean)[start_clean:start_clean + count]
    if kept.size <= N_FFT:
        return dict(utt_id=utt_id, purify=name, failed=True)
    before = kept                                      # 处理前的扰动
    after = processed_protected[start_processed:start_processed + count] - processed_clean[start_processed:start_processed + count]   # 处理后还剩的扰动

    def stft(audio):
        return librosa.stft(audio, n_fft=N_FFT, hop_length=HOP, window="hann", center=True)

    complex_before, complex_after = stft(before), stft(after)
    power_before, power_after = np.abs(complex_before) ** 2, np.abs(complex_after) ** 2
    result["survival_all"] = float(power_after.sum() / power_before.sum())
    frames = min(power_before.shape[1], power_after.shape[1])
    mask = np.unpackbits(WORKER["masks"][utt_id][0])[: int(np.prod(WORKER["masks"][utt_id][1]))].astype(bool).reshape(WORKER["masks"][utt_id][1])
    offset = int(round(start_clean / HOP))
    if name not in UNALIGNED and offset + frames <= mask.shape[1] and frames > 0:
        audible = ~mask[:, offset:offset + frames]
        before_audible, after_audible = float(power_before[audible].sum()), float(power_after[audible].sum())
        before_inaudible, after_inaudible = float(power_before[~audible].sum()), float(power_after[~audible].sum())
        result["survival_audible"] = after_audible / before_audible if before_audible > 0 else float("nan")
        result["survival_inaudible"] = after_inaudible / before_inaudible if before_inaudible > 0 else float("nan")
        result["perturb_power_audible_before"] = before_audible / (before_audible + before_inaudible)
    if name not in UNALIGNED:
        norm_before, norm_after = np.linalg.norm(before), np.linalg.norm(after)
        result["cos_waveform"] = float(np.dot(before, after) / (norm_before * norm_after)) if norm_before > 0 and norm_after > 0 else float("nan")
        flat_before, flat_after = complex_before[:, :frames].ravel(), complex_after.ravel()
        result["cos_stft"] = float(np.real(np.vdot(flat_before, flat_after)) / (np.linalg.norm(flat_before) * np.linalg.norm(flat_after)))
        energy_before = float(np.vdot(flat_before, flat_before).real)
        # 原扰动还保留几成：把处理后的扰动投影到原扰动上。处理自己带来的失真 (量化噪声、混响尾音) 和原扰动无关，不会算进这一项
        result["projection"] = float(np.real(np.vdot(flat_before, flat_after)) / energy_before) if energy_before > 0 else float("nan")
        residual = flat_after - result["projection"] * flat_before
        result["extra_energy"] = float(np.vdot(residual, residual).real / energy_before) if energy_before > 0 else float("nan")

    folder = WORKER["scratch"] / name
    folder.mkdir(parents=True, exist_ok=True)
    np.savez(folder / f"{utt_id}.npz", clean=processed_clean, protected=processed_protected)
    return result


def evaluate_safely(task) -> dict:
    try:
        return evaluate(task)
    except MemoryError:
        return dict(utt_id=task[1], purify=task[0], failed=True)


# ------------------------------------------------------------------ 汇总
def mean(values) -> float:
    values = [float(value) for value in values if value is not None and value == value]
    return round(statistics.fmean(values), 4) if values else float("nan")


def spearman(pairs) -> float:
    """两组数的等级相关系数 (斯皮尔曼)。"""
    ranks: dict = {}
    for column in range(2):
        order = sorted(range(len(pairs)), key=lambda index: pairs[index][column])
        rank = [0.0] * len(pairs)
        position = 0
        while position < len(order):
            stop = position
            while stop + 1 < len(order) and pairs[order[stop + 1]][column] == pairs[order[position]][column]:
                stop += 1
            for index in order[position:stop + 1]:
                rank[index] = (position + stop) / 2 + 1
            position = stop + 1
        ranks[column] = rank
    first, second = ranks[0], ranks[1]
    mean_first, mean_second = statistics.fmean(first), statistics.fmean(second)
    covariance = sum((a - mean_first) * (b - mean_second) for a, b in zip(first, second))
    return covariance / math.sqrt(sum((a - mean_first) ** 2 for a in first) * sum((b - mean_second) ** 2 for b in second))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True)
    parser.add_argument("--manifest", default="data/vctk_16k/manifest.csv" if (ROOT / "data/vctk_16k/manifest.csv").is_file() else "sample_data/manifest.csv")
    parser.add_argument("--per-speaker", type=int, default=2, help="每位说话人取前几条测试语音")
    parser.add_argument("--checkpoint", default=None, help="FreeVC 说话人编码器的权重 (默认见 stm/paths.py)")
    parser.add_argument("--device", default=None, help="默认有显卡用 cuda:0，否则用 cpu")
    parser.add_argument("--workers", type=int, default=max(1, min(3, (os.cpu_count() or 2) - 2)))
    args = parser.parse_args()

    import numpy as np
    import soundfile as sf
    import torch
    import torch.nn.functional as F

    from silence_the_mimic.encoders import create_attack_encoder
    from stm.paths import freevc_checkpoint

    args.device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    run = (ROOT / args.run).resolve()
    clone = run / "clone"
    scratch = clone / "survival"
    records = [json.loads(path.read_text(encoding="utf-8")) for path in sorted((run / "records").glob("*.json"))]
    manifest_path = ROOT / args.manifest
    with manifest_path.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    test = {row["utt_id"]: manifest_path.parent / row["wav"] for row in rows if row["role"] == "test"}
    chosen, count = [], {}
    for record in records:
        if record["utt_id"] not in test or not (run / "audio" / f"{record['utt_id']}.wav").is_file():
            continue
        if count.get(record["speaker"], 0) < args.per_speaker:
            count[record["speaker"]] = count.get(record["speaker"], 0) + 1
            chosen.append(record)
    summary = json.loads((clone / "summary.json").read_text(encoding="utf-8"))
    names = [name for name in light_purifiers().PURIFIERS if name in summary and "protected" in summary[name]]
    print(f"{run.name}：{len(names)} 种处理 × {len(chosen)} 条语音", flush=True)

    # ---- 1) 不加处理时扰动落在哪里；顺便把"可听 / 不可听"的划分交给子进程
    print("计算掩蔽阈值和扰动的落点 ...", flush=True)
    placement_rows, masks = [], {}
    for record in chosen:
        clean, _ = sf.read(test[record["utt_id"]], dtype="float32")
        protected, _ = sf.read(run / "audio" / f"{record['utt_id']}.wav", dtype="float32")
        length = min(clean.size, protected.size)
        entry, mask = placement(torch.from_numpy(np.ascontiguousarray(clean[:length])), torch.from_numpy(np.ascontiguousarray(protected[:length])))
        placement_rows.append(dict(utt_id=record["utt_id"], speaker=record["speaker"], seconds=round(length / SAMPLE_RATE, 3), **entry))
        masks[record["utt_id"]] = (np.packbits(mask.ravel()), mask.shape)
    with (clone / "perturbation_placement.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(placement_rows[0]))
        writer.writeheader()
        for row in placement_rows:
            writer.writerow({key: (json.dumps(value) if isinstance(value, list) else value) for key, value in row.items()})

    # ---- 2) 每种处理之后扰动还剩多少 (多进程，逐条写 jsonl，可中断续跑)
    partial = clone / "perturbation_survival.partial.jsonl"
    done: dict[tuple[str, str], dict] = {}
    if partial.is_file():
        with partial.open(encoding="utf-8") as handle:
            done = {(row["purify"], row["utt_id"]): row for row in map(json.loads, handle) if not row.get("failed")}
    wanted = [(name, record["utt_id"], record["speaker"], str(run / "audio" / f"{record['utt_id']}.wav")) for name in names for record in chosen]
    print(f"做处理并计算存活率：待算 {sum((name, utt_id) not in done for name, utt_id, _, _ in wanted)} 条", flush=True)
    with partial.open("a", encoding="utf-8") as sink:
        for group, workers in (([name for name in names if name not in HEAVY], args.workers), ([name for name in names if name in HEAVY], 1)):
            tasks = [task for task in wanted if task[0] in group and (task[0], task[1]) not in done]
            if not tasks:
                continue
            print(f"  {len(tasks)} 条，{workers} 个进程", flush=True)
            with multiprocessing.Pool(workers, initializer=init_worker, initargs=(str(manifest_path), masks, str(scratch))) as pool:
                for index, result in enumerate(pool.imap_unordered(evaluate_safely, tasks, chunksize=4), 1):
                    if not result.get("failed"):
                        done[(result["purify"], result["utt_id"])] = result
                        sink.write(json.dumps(result) + "\n")
                    if index % 400 == 0 or index == len(tasks):
                        sink.flush()
                        print(f"  {index}/{len(tasks)}", flush=True)
    partial.unlink()

    # ---- 3) FreeVC 编码器：处理之后嵌入还被推开多少
    print("计算编码器保留率 ...", flush=True)
    device = torch.device(args.device)
    encoder = create_attack_encoder("freevc", model_root=str(ROOT / "vendor" / "FreeVC"), checkpoint=str(ROOT / (args.checkpoint or freevc_checkpoint())),
                                    device=device)

    def embed(audio) -> torch.Tensor:
        with torch.no_grad():
            return encoder(torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32)).to(device)).detach().float().cpu().reshape(-1)

    def cosine(first, second) -> float:
        return float(F.cosine_similarity(first, second, dim=0))

    base = {}
    for record in chosen:
        clean, _ = sf.read(test[record["utt_id"]], dtype="float32")
        protected, _ = sf.read(run / "audio" / (record["utt_id"] + ".wav"), dtype="float32")
        base[record["utt_id"]] = 1.0 - cosine(embed(clean), embed(protected))
    for name in names:
        folder = scratch / name
        for path in sorted(folder.glob("*.npz")):
            if (name, path.stem) not in done:
                continue
            with np.load(path) as data:
                moved = 1.0 - cosine(embed(data["clean"]), embed(data["protected"]))
            done[(name, path.stem)]["encoder_moved"] = moved
            done[(name, path.stem)]["encoder_retention"] = moved / base[path.stem] if base[path.stem] > 1e-6 else float("nan")
        for path in folder.glob("*.npz"):
            path.unlink()
        folder.rmdir()
    if scratch.is_dir():
        scratch.rmdir()

    # ---- 4) 汇总，并和闭环结果对照
    PURIFIERS = light_purifiers().PURIFIERS
    rows_out = [dict(row, encoder_moved_base=base[row["utt_id"]], encoder_retention_base=1.0) for row in done.values()]
    with (clone / "perturbation_survival.csv").open("w", newline="", encoding="utf-8") as handle:
        fields = ["utt_id", "purify", "lag_samples", "survival_all", "survival_audible", "survival_inaudible", "perturb_power_audible_before",
                  "cos_waveform", "cos_stft", "projection", "extra_energy", "encoder_moved_base", "encoder_moved", "encoder_retention_base", "encoder_retention"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows_out)

    keys = ("lag_samples", "survival_all", "survival_audible", "survival_inaudible", "perturb_power_audible_before", "cos_waveform", "cos_stft",
            "projection", "extra_energy", "encoder_moved", "encoder_retention")
    results = {}
    for name in names:
        subset = [row for row in rows_out if row["purify"] == name]
        if not subset:
            continue
        entry = {"label": PURIFIERS[name][0], "n": len(subset)}
        entry.update({key: mean(row.get(key) for row in subset) for key in keys})
        entry["encoder_retention_median"] = round(statistics.median(row["encoder_retention"] for row in subset if row.get("encoder_retention") == row.get("encoder_retention")), 4) if any(row.get("encoder_retention") == row.get("encoder_retention") for row in subset) else float("nan")
        closed = summary[name]
        entry["closed_loop"] = dict(clean=closed["clean"]["rejection_rate"], protected=closed["protected"]["rejection_rate"],
                                    gain=round(closed["protected"]["rejection_rate"] - closed["clean"]["rejection_rate"], 4))
        results[name] = entry

    none = summary["none"]
    results = {"none": dict(label="无", n=len(chosen), lag_samples=0, survival_all=1.0, survival_audible=1.0, survival_inaudible=1.0, cos_waveform=1.0,
                            cos_stft=1.0, projection=1.0, extra_energy=0.0, encoder_retention=1.0, encoder_moved=mean(base.values()),
                            closed_loop=dict(clean=none["clean"]["rejection_rate"], protected=none["protected"]["rejection_rate"],
                                             gain=round(none["protected"]["rejection_rate"] - none["clean"]["rejection_rate"], 4))),
               **results}
    correlation = {}
    for metric in ("survival_all", "survival_audible", "cos_stft", "projection", "encoder_retention"):
        for outcome in ("protected", "gain"):
            pairs = [(results[name][metric], results[name]["closed_loop"][outcome]) for name in results
                     if results[name][metric] == results[name][metric]]
            correlation[f"{metric}__vs__{outcome}"] = dict(n=len(pairs), spearman=round(spearman(pairs), 3))
    averaged = {key: mean(row[key] for row in placement_rows) for key in placement_rows[0] if isinstance(placement_rows[0][key], float)}
    averaged["perturb_band"] = [round(value, 4) for value in map(statistics.fmean, zip(*[row["perturb_band"] for row in placement_rows]))]
    averaged["signal_band"] = [round(value, 4) for value in map(statistics.fmean, zip(*[row["signal_band"] for row in placement_rows]))]
    averaged["bands_hz"] = list(BANDS)

    def without_nan(value):
        if isinstance(value, float) and value != value:
            return None
        if isinstance(value, dict):
            return {key: without_nan(item) for key, item in value.items()}
        if isinstance(value, list):
            return [without_nan(item) for item in value]
        return value

    (clone / "perturbation_survival.json").write_text(
        json.dumps(without_nan(dict(n_clips=len(chosen), placement=averaged, processing=results, correlation=correlation)), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    def fmt(value, digits=3):
        return f"{value:.{digits}f}" if value is not None and value == value else "  — "

    print(f"\n== 处理之后扰动还剩多少 ({len(chosen)} 条语音的平均) ==")
    print("  处理 | 扰动保留比例 | 存活率 可听/不可听 | 形状相关 STFT/波形 | 编码器保留率 | 闭环：受保护 / 干净 (提升)")
    for name, entry in results.items():
        closed = entry["closed_loop"]
        print(f"  {entry['label']} | {fmt(entry['projection'])} | {fmt(entry['survival_audible'])} / {fmt(entry['survival_inaudible'])} | "
              f"{fmt(entry['cos_stft'])} / {fmt(entry['cos_waveform'])} | {fmt(entry['encoder_retention'])} | "
              f"{closed['protected']:.1%} / {closed['clean']:.1%} ({closed['gain'] * 100:+.0f})")
    print("\n== 不加处理时扰动落在哪里 ==")
    print(f"  可听格子占 {averaged['audible_cells']:.1%}；扰动能量的 {averaged['perturb_power_audible']:.1%} 在可听格子里 (信号能量是 {averaged['signal_power_audible']:.1%})")
    print(f"  可听格子里顶到上界的占 {averaged['audible_at_upper']:.1%}、顶到下界的占 {averaged['audible_at_lower']:.1%}；"
          f"不可听格子里抬到掩蔽阈值的占 {averaged['inaudible_raised_to_threshold']:.1%}")
    print("  扰动能量按频带 (Hz: " + "/".join(map(str, BANDS)) + "): " + " ".join(f"{value:.1%}" for value in averaged["perturb_band"]))
    print("  信号能量按频带:                        " + " ".join(f"{value:.1%}" for value in averaged["signal_band"]))
    print("\n== 各种指标和闭环结果之间的等级相关 ==")
    for key, value in correlation.items():
        rho = f"{value['spearman']:+.2f}" if value["spearman"] == value["spearman"] else "—"
        print(f"  {key:<40} n = {value['n']:<3} ρ = {rho}")
    print(f"\n结果写到 {clone / 'perturbation_survival.json'}")


if __name__ == "__main__":
    main()
