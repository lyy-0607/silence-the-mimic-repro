#!/usr/bin/env python
"""第二个克隆模型 (Seed-VC) 的闭环评测：受保护语音 -> Seed-VC 转换 -> 说话人验证。

STM 只针对 FreeVC 的说话人编码器做过优化，没有见过 Seed-VC，所以这是黑盒迁移实验
(对应论文里"迁移到别的克隆系统"的那部分，论文用的是商业系统 ElevenLabs)。

用法 (项目根目录；Seed-VC 装在独立的虚拟环境里，建法见 README 第 4.5 节)：
    python scripts/second_cloning_eval.py --run results/official_80                         # 不做处理
    python scripts/second_cloning_eval.py --run results/official_80 --purify mp3-32k,specgate   # 叠加克隆前处理
    python scripts/second_cloning_eval.py --run results/official_80 --no-convert             # 只重新打分

规则与 scripts/clone_eval.py 相同：对每条测试语音 x (说话人 v)，内容来源 = 下一位说话人的第一条测试语音，
参考语音分别是干净的 x 和受保护的 x，可选先做一步处理 (与 FreeVC 评测里同一种子、同一个随机数，所以叠的是同一份噪声)。
转换在 <run>/seedvc/jobs.csv 上由 scripts/seedvc_convert.py 完成，可以中断续跑；
打分用四个说话人验证模型 (ecapa / xvect / wavlm / campp，见 stm/sv_models.py)。
输出 <run>/seedvc/ 下的 jobs.csv、jobs.timing.csv、convert.log、audio/、sv_models.csv、sv_models_summary.json、summary.json。
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for folder in (ROOT, ROOT / "vendor" / "silence-the-mimic-release"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import soundfile as sf  # noqa: E402

from stm.paths import default_manifest  # noqa: E402
from stm.purifiers import PURIFIERS, make_context  # noqa: E402
from stm.sv_models import MODEL_INFO, format_table, rescore  # noqa: E402

SAMPLE_RATE = 16000


def build_jobs(run: Path, purifiers: list[str], manifest: str, limit: int) -> list[dict]:
    """列出全部转换任务；需要先做处理的参考语音在这里算好，写成 32 位浮点 wav。"""
    with Path(manifest).open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    base = Path(manifest).resolve().parent
    bank = {row["speaker"]: base / row["wav"] for row in rows if row["role"] == "bank"}
    test = {row["utt_id"]: base / row["wav"] for row in rows if row["role"] == "test"}
    speakers = sorted(bank)
    following = {speaker: speakers[(index + 1) % len(speakers)] for index, speaker in enumerate(speakers)}
    first_test: dict[str, Path] = {}
    for row in rows:
        if row["role"] == "test":
            first_test.setdefault(row["speaker"], base / row["wav"])

    records = [json.loads(path.read_text(encoding="utf-8")) for path in sorted((run / "records").glob("*.json"))]
    if limit:
        records = records[:limit]
    load = lambda path: sf.read(path, dtype="float32")[0]  # noqa: E731

    jobs: list[dict] = []
    for record in records:
        utt_id, victim = record["utt_id"], record["speaker"]
        source = first_test[following[victim]]
        for kind in ("clean", "protected"):
            original = test[utt_id] if kind == "clean" else run / "audio" / f"{utt_id}.wav"
            for name in purifiers:
                output = run / "seedvc" / "audio" / f"{kind}+{name}" / f"{utt_id}.wav"
                if name != "none" and not output.is_file():
                    context = make_context(utt_id, name, speaker=victim, load=load, speakers=speakers,
                                           first_test={speaker: path for speaker, path in first_test.items()})
                    processed = run / "seedvc" / "refs" / f"{kind}+{name}" / f"{utt_id}.wav"
                    processed.parent.mkdir(parents=True, exist_ok=True)
                    sf.write(processed, PURIFIERS[name][1](load(original), context), SAMPLE_RATE, subtype="FLOAT")
                    original = processed
                jobs.append(dict(utt_id=utt_id, speaker=victim, base=kind, purify=name, source=str(source),
                                 reference=str(original), output=str(output)))
    return jobs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, help="run_experiment.py 的输出目录")
    parser.add_argument("--purify", default="none", help="克隆前对参考语音做的处理，逗号分隔 (名字见 stm/purifiers.py)")
    parser.add_argument("--models", nargs="+", default=list(MODEL_INFO), choices=sorted(MODEL_INFO), help="打分用的说话人验证模型")
    parser.add_argument("--manifest", default=default_manifest(), help="清单 CSV (默认：有完整数据就用它，否则用样例数据)")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--limit", type=int, default=0, help="最多处理多少条语音 (0 = 全部)")
    parser.add_argument("--steps", type=int, default=25, help="Seed-VC 的扩散步数")
    parser.add_argument("--cfg", type=float, default=0.7, help="Seed-VC 的 classifier-free guidance 强度")
    parser.add_argument("--seed", type=int, default=0, help="Seed-VC 采样起点的随机种子基数")
    parser.add_argument("--no-convert", action="store_true", help="不跑转换，只给已有的转换结果打分")
    parser.add_argument("--seedvc-python", default=str(ROOT / ".venv_seedvc" / "Scripts" / "python.exe"), help="Seed-VC 所在环境的 python")
    args = parser.parse_args()
    purifiers = list(dict.fromkeys(["none"] + [name for name in args.purify.split(",") if name]))
    unknown = [name for name in purifiers if name not in PURIFIERS and name != "none"]
    if unknown:
        raise SystemExit(f"不认识的处理：{unknown}，可选 {list(PURIFIERS)}")

    run = (ROOT / args.run).resolve()
    out = run / "seedvc"
    out.mkdir(parents=True, exist_ok=True)
    jobs = build_jobs(run, purifiers, args.manifest, args.limit)
    with (out / "jobs.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(jobs[0]))
        writer.writeheader()
        writer.writerows(jobs)
    pending = sum(not Path(job["output"]).is_file() for job in jobs)
    print(f"{run.name}：{len(jobs)} 条转换任务，其中 {pending} 条还没做", flush=True)

    if pending and not args.no_convert:
        python = Path(args.seedvc_python)
        if not python.is_file():
            raise SystemExit(f"找不到 {python}：Seed-VC 要装在独立的虚拟环境里，建法见 README 第 4.5 节")
        with (out / "convert.log").open("a", encoding="utf-8") as log:
            subprocess.run([str(python), str(ROOT / "scripts" / "seedvc_convert.py"), "--jobs", str(out / "jobs.csv"), "--device", args.device,
                            "--steps", str(args.steps), "--cfg", str(args.cfg), "--seed", str(args.seed)], check=True, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)
        print("\n".join((out / "convert.log").read_text(encoding="utf-8", errors="replace").splitlines()[-2:]))

    summary = rescore(run, "seedvc", args.models, args.manifest, args.device)
    print("\n== Seed-VC 克隆后的被拒率 (参考=干净 → 参考=受保护) ==")
    print(format_table(summary, args.models))

    timing = {}
    if (out / "jobs.timing.csv").is_file():
        with (out / "jobs.timing.csv").open(encoding="utf-8") as handle:
            for row in csv.reader(handle):
                if len(row) == 2 and row[0].endswith(".wav"):   # 旧版本的日志没有表头，按扩展名判断
                    timing.setdefault(Path(row[0]).parent.name, []).append(float(row[1]))

    def timing_stats(values: list[float]) -> dict:
        # 机器内存紧张时个别转换会被卡住几十分钟，平均数会被这样的值带偏，所以中位数和最大值一起给
        return dict(n=len(values), mean=round(statistics.fmean(values), 3), median=round(statistics.median(values), 3), max=round(max(values), 1))

    every = sum(timing.values(), [])
    result = dict(cloning_model="Seed-VC seed-uvit-whisper-small-wavenet (PyPI seed-vc 0.4.3)", diffusion_steps=args.steps, cfg_rate=args.cfg, seed=args.seed,
                  source_rule="next speaker's first test utterance",
                  convert_seconds={name: timing_stats(values) for name, values in sorted(timing.items()) if values},
                  convert_seconds_all=timing_stats(every) if every else None,
                  sv_models=summary)
    (out / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n每条转换的中位数 {result['convert_seconds_all']['median'] if every else '—'} s；结果写在 {out}")


if __name__ == "__main__":
    main()
