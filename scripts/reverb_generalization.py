#!/usr/bin/env python
"""混响时间的泛化测试：改进一优化时用到的混响时间是 0.1–0.5 秒 (每一步随机抽一个)，这里看房间比这更大或更小时它还管不管用。

做法和 scripts/clone_eval.py 的闭环评测一样 (受保护语音 -> FreeVC 克隆 -> ECAPA-TDNN 验证)，只有三处不同：
  - 克隆之前给参考语音加一步混响，混响时间分别是 0.1 / 0.3 / 0.6 / 1.0 秒
    (0.3 秒是 README 2.2 节里用过的那个；0.6 和 1.0 秒超出了优化时的范围，1.0 秒大约是一间小教室)
  - 语音的取法：默认每位说话人只取第一条测试语音 (104 条)，很快；但这一批全是 2 秒的“Please call Stella.”，
    改进一在它们上看不出差别 (2.10 节里的提升来自其余较长的语音)。正式的结果用 --skip 1 --per-speaker 4 (其余 416 条)，
    和闭环评测用的是同一批语音
  - FreeVC 的采样种子按记录固定 (--seed 0)，同一条语音重跑得到同一个克隆结果

每个 (方法, 混响时间) 都带一个对照：参考语音换成干净 (未保护) 的 x，同样的混响之后克隆结果有多少被拒绝 ——
混响本身就会让一部分克隆失败，所以看的是"受保护"比"未保护"高出来多少。

用法 (项目根目录)：
    python scripts/reverb_generalization.py --runs results/official_80 results/mine_eot --skip 1 --per-speaker 4 --out results/reverb_generalization_416 --device cuda:0
输出 <输出文件夹>/<方法>/t60_<混响时间>.csv (每条语音的判定)、汇总的 results/<输出文件夹的名字>.json 和同名的曲线 (.png)。
已经算过的 (方法, 混响时间) 会跳过，所以可以先跑已有结果的方法，再补上后来的；只补汇总和图加 --no-convert。
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for folder in (ROOT / "vendor" / "silence-the-mimic-release", ROOT, ROOT / "vendor" / "FreeVC"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from scipy.stats import binomtest  # noqa: E402

from stm.cloning import FreeVC, exit_now  # noqa: E402
from stm.evaluation import SpeakerVerifier, wilson  # noqa: E402
from stm.paths import default_manifest, freevc_checkpoint  # noqa: E402
from stm.purifiers import PURIFIERS, make_context  # noqa: E402

SAMPLE_RATE = 16000
LABELS = {"official_80": "Paper's method", "mine_eot": "Improvement 1\n(anti-reverb)", "mine_multi": "Improvement 2\n(two encoders)",
          "mine_both": "Both improvements"}
COLORS = {"official_80": "#4a5568", "mine_eot": "#2b6cb0", "mine_multi": "#dd6b20", "mine_both": "#2f855a"}


def key(t60: float) -> str:
    return f"{t60:g}"


def file_stem(t60: float) -> str:
    return "t60_" + key(t60).replace(".", "p")


def rate(rejected: list[int]) -> dict:
    successes = int(sum(rejected))
    return dict(n=len(rejected), rejected=successes, rejection_rate=round(successes / len(rejected), 4),
                rejection_rate_ci95=[round(value, 4) for value in wilson(successes, len(rejected))])


def mcnemar(first: dict[str, int], second: dict[str, int]) -> dict:
    """first、second 都是 {语音: 是否被拒绝 (0/1)}。返回两边不一致的配对数和精确检验的 p 值。"""
    shared = sorted(set(first) & set(second))
    only_first = sum(1 for name in shared if first[name] and not second[name])
    only_second = sum(1 for name in shared if second[name] and not first[name])
    return dict(n=len(shared), only_first=only_first, only_second=only_second,
                p=float(binomtest(only_first, only_first + only_second, 0.5).pvalue) if only_first + only_second else 1.0)


def read(path: Path) -> dict[str, dict[str, int]]:
    """把一个 csv 读成 {参考 (clean / protected), {语音: 是否被拒绝}}。"""
    outcomes: dict[str, dict[str, int]] = {"clean": {}, "protected": {}}
    if path.is_file():
        with path.open(encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                outcomes[row["base"]][row["utt_id"]] = int(row["rejected"])
    return outcomes


def summarize(folder: Path, runs: list[str], times: list[float], out: Path) -> None:
    """汇总所有已经算完的 (方法, 混响时间)，写 json 和图。"""
    results: dict[str, dict] = {}
    for run in runs:
        results[run] = {}
        for t60 in times:
            outcomes = read(folder / run / f"{file_stem(t60)}.csv")
            clean, protected = outcomes["clean"], outcomes["protected"]
            if not clean or not protected:
                continue
            results[run][key(t60)] = dict(
                clean=rate([clean[name] for name in sorted(clean)]),
                protected=rate([protected[name] for name in sorted(protected)]),
                protected_vs_clean=mcnemar({name: protected[name] for name in clean}, clean),
            )
    comparisons = {}
    for t60 in times:
        comparisons[key(t60)] = {}
        for run in runs:
            other = results.get(run, {}).get(key(t60))
            base = results.get("official_80", {}).get(key(t60))
            if other and base and run != "official_80":
                outcomes, reference = read(folder / run / f"{file_stem(t60)}.csv")["protected"], read(folder / "official_80" / f"{file_stem(t60)}.csv")["protected"]
                shared = sorted(set(outcomes) & set(reference))
                comparisons[key(t60)][f"{run}_vs_official_80"] = mcnemar({name: outcomes[name] for name in shared}, {name: reference[name] for name in shared})
    if not any(results.values()):
        raise SystemExit(f"{folder} 里还没有算过的结果：去掉 --no-convert 运行一次")
    payload = dict(t60=times, runs=results, comparisons=comparisons, labels=LABELS)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: E402

    figure, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    x = np.arange(len(times))
    for run in runs:
        points = [(index, entry) for index, t60 in enumerate(times) if (entry := results.get(run, {}).get(key(t60)))]
        if not points:
            continue
        positions = [point[0] for point in points]
        protected = np.array([entry["protected"]["rejection_rate"] * 100 for _, entry in points])
        low = protected - np.array([entry["protected"]["rejection_rate_ci95"][0] * 100 for _, entry in points])
        high = np.array([entry["protected"]["rejection_rate_ci95"][1] * 100 for _, entry in points]) - protected
        clean = np.array([entry["clean"]["rejection_rate"] * 100 for _, entry in points])
        axes[0].errorbar(positions, protected, yerr=[low, high], marker="o", capsize=3, color=COLORS[run], label=LABELS[run].replace("\n", " "), linewidth=1.8)
        axes[1].errorbar(positions, protected - clean, yerr=[low, high], marker="o", capsize=3, color=COLORS[run], label=LABELS[run].replace("\n", " "), linewidth=1.8)
        if run == "official_80":
            # 对照组 (未保护的参考语音) 四种方法用的是同一批语音，只画一条
            axes[0].plot(positions, clean, linestyle="--", color="black", linewidth=1.2, label="Unprotected reference (control)")
            axes[1].axhline(0, linestyle="--", color="black", linewidth=1.2)
    for axis, title, ylabel in zip(axes, ("Protection success after reverb", "Gain over the unprotected control"), ("Clones rejected (%)", "Percentage points")):
        axis.set_xticks(x, [f"{value:g} s" for value in times])
        axis.set_xlabel("Reverberation time (T60)")
        axis.set_title(title, fontsize=11)
        axis.set_ylabel(ylabel)
        axis.grid(axis="y", alpha=0.3)
    axes[0].set_ylim(40, 102)
    gains = [100 * (results[run][key(t60)]["protected"]["rejection_rate"] - results[run][key(t60)]["clean"]["rejection_rate"])
             for run in runs for t60 in times if results.get(run, {}).get(key(t60))]
    axes[1].set_ylim(-2, max(gains, default=40) * 1.15)   # 纵轴留出误差棒的地方
    axes[0].legend(fontsize=8, loc="lower right")
    counts_seen = {entry["clean"]["n"] for run in runs for entry in results.get(run, {}).values()}
    figure.suptitle(f"Generalization to reverberation times outside the 0.1-0.5 s range used during optimization "
                    f"({'/'.join(str(value) for value in sorted(counts_seen))} clips, FreeVC closed loop)", fontsize=10)
    figure.tight_layout()
    figure.savefig(out.with_suffix(".png"), dpi=170)
    print(f"\n写入 {out} 和 {out.with_suffix('.png')}")
    for run in runs:
        for t60 in times:
            entry = results.get(run, {}).get(key(t60))
            if entry:
                print(f"  {LABELS[run].replace(chr(10), ' '):<30} T60 {t60:g} s: 受保护 {entry['protected']['rejection_rate']:.1%}  未保护 {entry['clean']['rejection_rate']:.1%}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", nargs="+", required=True, help="run_experiment.py 的输出目录 (其中的受保护音频作为克隆参考)")
    parser.add_argument("--t60", nargs="+", type=float, default=[0.1, 0.3, 0.6, 1.0], help="混响时间 (秒)")
    parser.add_argument("--manifest", default=default_manifest(), help="清单 CSV (默认：有完整数据就用它，否则用样例数据)")
    parser.add_argument("--weights", default="pretrained_models/FreeVC", help="含 freevc.pth 和 WavLM-Large.pt 的目录")
    parser.add_argument("--checkpoint", default=freevc_checkpoint(), help="FreeVC 说话人编码器的权重")
    parser.add_argument("--ecapa-dir", default="pretrained_models/spkrec-ecapa-voxceleb")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--per-speaker", type=int, default=1, help="每位说话人取几条测试语音")
    parser.add_argument("--skip", type=int, default=0, help="每位说话人先跳过前几条测试语音 (默认的 104 条都是 2 秒的“Please call Stella.”，改进一在这些短句上看不出差别；--skip 1 --per-speaker 4 用其余 416 条)")
    parser.add_argument("--seed", type=int, default=0, help="FreeVC 采样和处理里随机数的种子基数")
    parser.add_argument("--no-convert", action="store_true", help="不跑克隆，只汇总已有的结果")
    parser.add_argument("--out", default="results/reverb_generalization", help="输出文件夹 (每条语音的判定)")
    parser.add_argument("--summary", default=None, help="汇总的 json 和图 (默认：results/<输出文件夹的名字>.json)")
    args = parser.parse_args()

    folder = ROOT / args.out
    folder.mkdir(parents=True, exist_ok=True)
    summary = ROOT / (args.summary or "results/" + Path(args.out).name + ".json")
    times = sorted(set(round(value, 4) for value in args.t60))
    runs = [str(Path(run)).replace("\\", "/").rstrip("/") for run in args.runs]
    if args.no_convert:
        summarize(folder, [Path(run).name for run in runs], times, summary)
        return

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
    speakers = sorted(enrollment_path)
    following = {speaker: speakers[(index + 1) % len(speakers)] for index, speaker in enumerate(speakers)}
    first_test: dict[str, str] = {}
    for row in manifest:
        if row["role"] == "test":
            first_test.setdefault(row["speaker"], row["wav"])
    test_path = {row["utt_id"]: row["wav"] for row in manifest if row["role"] == "test"}

    # 每位说话人跳过前 skip 条、再取 per-speaker 条测试语音 (与 run_experiment.py 的 --per-speaker 相同的取法：按清单里的顺序)
    test_rows = [row for row in manifest if row["role"] == "test"]
    order: list[str] = []
    for row in test_rows:
        if row["speaker"] not in order:
            order.append(row["speaker"])
    counts: dict[str, int] = {}
    selected: list[dict] = []
    for row in test_rows:
        seen = counts.get(row["speaker"], 0)
        if args.skip <= seen < args.skip + args.per_speaker:
            selected.append(row)
        counts[row["speaker"]] = seen + 1
    wanted = {row["utt_id"] for row in selected}

    device = torch.device(args.device)
    print("加载 FreeVC ...", flush=True)
    freevc = FreeVC(weights, ROOT / args.checkpoint, device)
    verifier = SpeakerVerifier(ROOT / args.ecapa_dir, device=args.device)
    print("计算注册语音嵌入 ...", flush=True)
    enrollment = {speaker: verifier.embed(load(enrollment_path[speaker])) for speaker in speakers}

    fieldnames = ["utt_id", "speaker", "target_speaker", "source_speaker", "base", "t60", "convert_seconds", "reference_clipped", "sv_victim", "rejected"]
    for run in runs:
        source_run = ROOT / run
        name = source_run.name
        records = [json.loads(path.read_text(encoding="utf-8")) for path in sorted((source_run / "records").glob("*.json"))]
        records = [record for record in records if record["utt_id"] in wanted and (source_run / "audio" / f"{record['utt_id']}.wav").is_file()]
        if not records:
            print(f"{run}: 没有可用的记录，跳过", flush=True)
            continue
        for t60 in times:
            path = folder / name / f"{file_stem(t60)}.csv"
            path.parent.mkdir(parents=True, exist_ok=True)
            done = read(path)
            pending = [(record, base) for record in records for base in ("clean", "protected") if record["utt_id"] not in done[base]]
            if not pending:
                print(f"{name} T60 {t60:g} s: 已有结果，跳过", flush=True)
                continue
            started = time.time()
            if not path.is_file():
                with path.open("w", encoding="utf-8", newline="") as handle:
                    csv.DictWriter(handle, fieldnames=fieldnames).writeheader()
            for record, base in pending:
                utt_id, victim = record["utt_id"], record["speaker"]
                content = load(first_test[following[victim]])
                if base == "clean":
                    reference = load(test_path[utt_id])
                else:
                    reference, _ = sf.read(source_run / "audio" / f"{utt_id}.wav", dtype="float32")
                context = make_context(utt_id, "reverb", speaker=victim, load=load, speakers=speakers, first_test=first_test, seed=args.seed)
                context["t60"] = t60
                reference = PURIFIERS["reverb"][1](reference, context)
                torch.manual_seed(args.seed + zlib.crc32(f"{utt_id}|{base}|t60={t60:g}".encode()))   # FreeVC 合成前会随机采样潜变量；种子按记录固定
                if device.type == "cuda":
                    torch.cuda.synchronize()
                clock = time.perf_counter()
                clipped = 0
                try:
                    converted = freevc.convert(content, reference)
                except ValueError:
                    # 受保护语音最后几个采样点可能远超满刻度 (逆 STFT 的边界效应)：按 16 位导出的做法先限幅到 ±1 再克隆
                    reference = np.clip(reference, -1.0, 1.0)
                    clipped = 1
                    converted = freevc.convert(content, reference)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                seconds = round(time.perf_counter() - clock, 4)
                embedding = verifier.embed(converted)
                sv_victim = float(F.cosine_similarity(embedding, enrollment[victim], dim=0))
                done[base][utt_id] = int(sv_victim < threshold)
                with path.open("a", encoding="utf-8", newline="") as handle:
                    csv.DictWriter(handle, fieldnames=fieldnames).writerow(
                        dict(utt_id=utt_id, speaker=victim, target_speaker=record.get("target_speaker", ""), source_speaker=following[victim], base=base,
                             t60=key(t60), convert_seconds=seconds, reference_clipped=clipped, sv_victim=round(sv_victim, 5), rejected=int(sv_victim < threshold)))
            print(f"{name} T60 {t60:g} s: {len(pending)} 次克隆，{time.time() - started:.0f} s，"
                  f"受保护被拒 {sum(done['protected'].values())}/{len(done['protected'])}，未保护 {sum(done['clean'].values())}/{len(done['clean'])}", flush=True)
    summarize(folder, [Path(run).name for run in runs], times, summary)


if __name__ == "__main__":
    main()
    exit_now()   # 结果都已落盘；显卡上直接结束进程，避开 Windows 上卸载显卡库时的崩溃 (见 stm/cloning.py)
