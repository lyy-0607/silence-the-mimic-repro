#!/usr/bin/env python
"""统计每种克隆前处理的"代价"：对正常语音的音质损伤 (PESQ、STOI) 和转码后的实际码率。

用法 (项目根目录)：
    python scripts/purify_quality.py --run results/official_80

对 run 里的每条测试语音，在干净和受保护两种版本上各做一遍处理，和处理前比较：
  PESQ、STOI 以 16 kHz 的原信号为参考；"去掉全部静音段"把原信号按同样的区间裁剪后再比较。
  "升高 2 个半音"和含它的复合处理改变了语音本身，这两个指标不反映损伤，记为 null。
码率 = 编码后的字节数 × 8 ÷ 时长 (含文件头)；不是转码的处理记为 null。
带随机性的处理 (噪声、混响、Griffin-Lim 的初相) 按语音固定种子，和闭环评测时用的是同一份。
结果写到 <run>/clone/purify_quality.json，供 scripts/clone_figures.py 画图和 README 引用。
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import multiprocessing
import os
import statistics
import sys
from pathlib import Path

# 数值库默认给每个 CPU 线程都开一块缓冲区：在 32 线程的机器上，每个进程光这样就会预留 1.6 GB 内存，
# 而且几个进程各开 32 个线程只会互相抢核。PESQ、重采样是单线程计算，所以每个进程默认只留 1 个线程
# (Griffin-Lim 重建例外，它靠多线程加速：只跑它的那一步可以在环境变量里把线程数调高)。
# 必须在导入 numpy 之前设置；子进程会重新导入本文件，所以对它们同样生效。
for _variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_variable, "1")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PITCH_CHANGED = ("ps+2", "chain-edit")   # 这两种处理下 PESQ / STOI 没有意义
# Griffin-Lim 重建把梅尔谱映回线性谱时，一条 30 秒的语音一次要占几 GB 内存，所以含它的处理只开一个进程
HEAVY = ("griffinlim", "chain-strong")
WORKER: dict = {}


def light_purifiers():
    """按文件路径加载 stm/purifiers.py。

    常规的 import 会先执行 stm/__init__.py，把 torch (连同显卡的运行库) 导入进来；
    这个脚本会开多个进程，每个都导入 torch 会白占几 GB 内存，而处理函数本身只用到 numpy / librosa / soundfile。
    """
    spec = importlib.util.spec_from_file_location("stm_purifiers_light", ROOT / "stm" / "purifiers.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def init_worker(manifest: str) -> None:
    """每个进程读一遍清单，并加载处理函数。"""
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


def evaluate(task: tuple[str, str, str, str]) -> dict:
    """(处理名, utt_id, speaker, 受保护音频路径) -> 这种处理在这条语音上的指标。"""
    import librosa
    import numpy as np
    import soundfile as sf

    from pesq import pesq as pesq_fn
    from pystoi import stoi as stoi_fn

    purifiers = WORKER["purifiers"]
    PURIFIERS, encoded_bytes, make_context = purifiers.PURIFIERS, purifiers.encoded_bytes, purifiers.make_context

    def metrics(reference, degraded):   # 与 stm.evaluation.pesq_wb / stoi_score 相同：按较短的长度截齐再算
        length = min(reference.size, degraded.size)
        reference, degraded = reference[:length].astype(np.float64), degraded[:length].astype(np.float64)
        return float(pesq_fn(16000, reference, degraded, "wb")), float(stoi_fn(reference, degraded, 16000, extended=False))

    name, utt_id, speaker, protected_path = task

    def load(path) -> np.ndarray:
        return sf.read(path, dtype="float32")[0]

    context = make_context(utt_id, name, speaker=speaker, load=load, speakers=WORKER["speakers"], first_test=WORKER["first_test"])
    result = dict(utt_id=utt_id, purify=name)
    for kind, path in (("clean", WORKER["test"][utt_id]), ("protected", protected_path)):
        original = load(path)
        processed = PURIFIERS[name][1](original, context)
        if name == "vad-trim":   # 长度变了：让参考信号只保留同样的语音区间
            original = np.concatenate([original[start:stop] for start, stop in librosa.effects.split(original, top_db=30)])
        result[kind] = (None, None) if name in PITCH_CHANGED else metrics(original, processed)
    clean = load(WORKER["test"][utt_id])
    result["bytes"] = encoded_bytes(clean, name)
    result["seconds"] = clean.size / 16000
    return result


def evaluate_safely(task) -> dict:
    """子进程里算一条；内存不够 (MemoryError) 不算出错，标记之后由主进程单独重试。"""
    try:
        return evaluate(task)
    except MemoryError:
        return dict(utt_id=task[1], purify=task[0], failed=True)


def spread(values: list[float]) -> float:
    return round(statistics.pstdev(values), 4) if values else float("nan")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True)
    parser.add_argument("--manifest", default="data/vctk_16k/manifest.csv" if (ROOT / "data/vctk_16k/manifest.csv").is_file() else "sample_data/manifest.csv")
    parser.add_argument("--purify", default="", help="逗号分隔；不给就取 <run>/clone/summary.json 里的全部处理 (没有音质统计的才重算)")
    # 默认最多 4 个进程：PESQ 是单线程的，进程多了不会快多少，却会挤占同时运行的显卡评测的内存
    parser.add_argument("--workers", type=int, default=max(1, min(4, (os.cpu_count() or 2) - 2)))
    args = parser.parse_args()

    run = ROOT / args.run
    clone = run / "clone"
    output = clone / "purify_quality.json"
    quality = json.loads(output.read_text(encoding="utf-8")) if output.is_file() else {}
    if args.purify:
        names = [name for name in args.purify.split(",") if name]
    else:
        summary = json.loads((clone / "summary.json").read_text(encoding="utf-8"))
        names = [name for name, entry in summary.items() if name != "none" and isinstance(entry, dict) and "protected" in entry and name not in quality]
    records = [json.loads(path.read_text(encoding="utf-8")) for path in sorted((run / "records").glob("*.json"))]
    # 逐条结果边算边写到一个 jsonl 里：中断之后再运行会跳过已经算过的条目
    partial = clone / "purify_quality.partial.jsonl"
    done: dict[tuple[str, str], dict] = {}
    if partial.is_file():
        with partial.open(encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                if not row.get("failed"):
                    done[(row["purify"], row["utt_id"])] = row
    wanted = [(name, record["utt_id"], record["speaker"], str(run / "audio" / f"{record['utt_id']}.wav")) for name in names for record in records]
    remaining = sum((name, utt_id) not in done for name, utt_id, _, _ in wanted)
    print(f"{run.name}：{len(names)} 种处理 × {len(records)} 条语音，已有 {len(wanted) - remaining} 条，待算 {remaining} 条", flush=True)
    with partial.open("a", encoding="utf-8") as sink:
        for group, workers in (([name for name in names if name not in HEAVY], args.workers), ([name for name in names if name in HEAVY], 1)):
            tasks = [task for task in wanted if task[0] in group and (task[0], task[1]) not in done]
            if not tasks:
                continue
            print(f"  {len(tasks)} 条，{workers} 个进程", flush=True)
            failed: list[tuple] = []
            with multiprocessing.Pool(workers, initializer=init_worker, initargs=(str(ROOT / args.manifest),)) as pool:
                for index, result in enumerate(pool.imap_unordered(evaluate_safely, tasks, chunksize=8), 1):
                    if result.get("failed"):
                        failed.append(next(task for task in tasks if (task[0], task[1]) == (result["purify"], result["utt_id"])))
                        continue
                    done[(result["purify"], result["utt_id"])] = result
                    sink.write(json.dumps(result) + "\n")
                    if index % 2000 == 0 or index == len(tasks):
                        sink.flush()
                        print(f"  {index}/{len(tasks)}", flush=True)
            for task in failed:   # 内存不够的那几条，等子进程都退出之后在主进程里单独重试
                print(f"  重试 {task[0]} / {task[1]} ...", flush=True)
                result = evaluate(task)
                done[(result["purify"], result["utt_id"])] = result
                sink.write(json.dumps(result) + "\n")
                sink.flush()
    partial.unlink()
    results = list(done.values())

    PURIFIERS = light_purifiers().PURIFIERS

    for name in names:
        subset = [row for row in results if row["purify"] == name]
        entry = {"label": PURIFIERS[name][0]}
        sizes = [row["bytes"] for row in subset if row["bytes"] is not None]
        entry["kbps"] = round(sum(sizes) * 8 / sum(row["seconds"] for row in subset) / 1000, 1) if sizes else None
        for kind in ("clean", "protected"):
            pesq = [row[kind][0] for row in subset if row[kind][0] is not None]
            stoi = [row[kind][1] for row in subset if row[kind][1] is not None]
            entry[kind] = dict(pesq_mean=round(statistics.fmean(pesq), 4) if pesq else None, pesq_std=spread(pesq),
                               stoi_mean=round(statistics.fmean(stoi), 4) if stoi else None, stoi_std=spread(stoi))
        quality[name] = entry
    (clone / "purify_quality.json").write_text(json.dumps(quality, ensure_ascii=False, indent=2), encoding="utf-8")
    names = [name for name in PURIFIERS if name in quality]   # 表里列出已有的全部处理

    def fmt(value, digits=3):
        return f"{value:.{digits}f}" if value is not None else "—"

    print(f"\n== 克隆前处理的代价 ==")
    print(f"  {'处理':<34}{'码率 kbps':>9}{'PESQ 干净':>10}{'STOI 干净':>10}{'PESQ 受保护':>11}{'STOI 受保护':>11}")
    for name in names:
        entry = quality[name]
        rate = f"{entry['kbps']:.1f}" if entry["kbps"] is not None else "—"
        print(f"  {entry['label']:<34}{rate:>9}{fmt(entry['clean']['pesq_mean']):>10}{fmt(entry['clean']['stoi_mean']):>10}"
              f"{fmt(entry['protected']['pesq_mean']):>11}{fmt(entry['protected']['stoi_mean']):>11}")
    print(f"\n结果写到 {clone / 'purify_quality.json'}")


if __name__ == "__main__":
    main()
