"""多个说话人验证模型的统一入口：主实验的结论是不是只对 ECAPA-TDNN 这一个模型成立。

模型：
  ecapa : SpeechBrain 的 ECAPA-TDNN，主实验用的那个 (stm/evaluation.py)
  xvect : SpeechBrain 的 x-vector (TDNN + 统计池化)，权重在 pretrained_models/spkrec-xvect-voxceleb
  wavlm : microsoft/wavlm-base-plus-sv，自监督预训练的 WavLM 在 VoxCeleb 上微调的声纹模型
  campp : CAMPPlus，Seed-VC 用它提取音色 (所以它是第二个克隆模型"自己"的说话人编码器)

ecapa、xvect 在主环境里直接算。wavlm 需要 Transformers、campp 需要 seed-vc 包，主环境都没有，
所以这两个的嵌入由 scripts/embed_speakers.py 在 Seed-VC 的独立环境里算，这里通过子进程调用。

嵌入缓存在 artifacts/embeddings/<模型>.npz，键是 wav 相对项目根目录的路径。
判定阈值和主实验一样取 VCTK 上的 EER：每条干净的测试语音对自己说话人的注册语音是正例，
对其他说话人的注册语音是负例。
"""

from __future__ import annotations

import csv
import json
import statistics
import subprocess
from pathlib import Path

import numpy as np

from stm.evaluation import SpeakerVerifier, eer_threshold, wilson
from stm.paths import ROOT

MODEL_INFO = {
    "ecapa": ("SpeechBrain ECAPA-TDNN", "pretrained_models/spkrec-ecapa-voxceleb"),
    "xvect": ("SpeechBrain x-vector", "pretrained_models/spkrec-xvect-voxceleb"),
    "wavlm": ("WavLM-base-plus-sv", "pretrained_models/wavlm-base-plus-sv"),
    "campp": ("CAMPPlus (Seed-VC 的音色编码器)", None),
}
EXTERNAL = ("wavlm", "campp")
CACHE_DIR = ROOT / "artifacts" / "embeddings"
THRESHOLDS = ROOT / "artifacts" / "sv_models_thresholds.json"


def key_of(path: Path) -> str:
    """嵌入缓存里的键：项目内的相对路径 (项目外用绝对路径)。"""
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def load_table(path: Path) -> dict[str, np.ndarray]:
    if not path.is_file():
        return {}
    with np.load(path, allow_pickle=False) as data:
        keys = data["keys"].tolist()   # npz 不会缓存数组：data["vectors"] 每访问一次都要把整个数组从磁盘读一遍，所以只取一次
        vectors = data["vectors"]
    return dict(zip(keys, vectors))


def save_table(path: Path, table: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted(table)
    np.savez(path, keys=np.array(keys, dtype=np.str_), vectors=np.stack([table[key] for key in keys]).astype(np.float32))


def load_wave(path: Path) -> np.ndarray:
    """读成 16 kHz 单声道；其他采样率用 soxr_hq 重采样 (和 Seed-VC 环境里的做法一致)。"""
    import librosa
    import soundfile as sf

    audio, sample_rate = sf.read(path, dtype="float32")
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if sample_rate != 16000:
        audio = librosa.resample(audio, orig_sr=sample_rate, target_sr=16000, res_type="soxr_hq")
    return np.ascontiguousarray(audio, dtype=np.float32)


class MultiVerifier:
    def __init__(self, models, device: str = "cuda:0", seedvc_python: str | None = None):
        unknown = [model for model in models if model not in MODEL_INFO]
        if unknown:
            raise SystemExit(f"不认识的验证模型：{unknown}，可选 {sorted(MODEL_INFO)}")
        self.models = list(models)
        self.device = device
        self.seedvc_python = seedvc_python or str(ROOT / ".venv_seedvc" / "Scripts" / "python.exe")
        self.local: dict[str, SpeakerVerifier] = {}
        for model in ("ecapa", "xvect"):
            if model in self.models:
                directory = ROOT / MODEL_INFO[model][1]
                if not (directory / "hyperparams.yaml").is_file():
                    raise SystemExit(f"缺少 {directory}，先运行 scripts/download_models.py" + ("" if model == "ecapa" else " --only sv-models"))
                self.local[model] = SpeakerVerifier(directory, device=device)

    def embeddings(self, paths) -> dict[str, dict[str, np.ndarray]]:
        """给一批 wav 算全部所选模型的嵌入：{模型: {键: L2 归一化的向量}}。已有的直接用缓存。"""
        paths = sorted({Path(path) for path in paths})
        tables = {model: load_table(CACHE_DIR / f"{model}.npz") for model in self.models}
        for model in self.models:
            missing = [path for path in paths if key_of(path) not in tables[model]]
            if not missing:
                continue
            if model in self.local:
                verifier = self.local[model]
                for index, path in enumerate(missing, 1):
                    tables[model][key_of(path)] = verifier.embed(load_wave(path)).cpu().numpy()
                    if index % 2000 == 0 or index == len(missing):
                        print(f"  {model}: {index}/{len(missing)}", flush=True)
                save_table(CACHE_DIR / f"{model}.npz", tables[model])
            else:
                CACHE_DIR.mkdir(parents=True, exist_ok=True)
                listing = CACHE_DIR / f"{model}.pending.tsv"
                with listing.open("w", encoding="utf-8") as handle:
                    for path in missing:
                        handle.write(f"{key_of(path)}\t{path.resolve()}\n")
                python = Path(self.seedvc_python)
                if not python.is_file():
                    raise SystemExit(f"找不到 {python}：{model} 的嵌入要在 Seed-VC 的独立环境里算，先按 README 建 .venv_seedvc")
                subprocess.run(
                    [str(python), str(ROOT / "scripts" / "embed_speakers.py"), "--model", model, "--files", str(listing),
                     "--out", str(CACHE_DIR / f"{model}.npz"), "--device", self.device],
                    check=True,
                )
                tables[model] = load_table(CACHE_DIR / f"{model}.npz")
        return {model: {key_of(path): tables[model][key_of(path)] for path in paths} for model in self.models}

    def calibrate(self, manifest: str | Path) -> dict[str, dict]:
        """按主实验的口径定阈值：干净的测试语音对全部说话人的注册语音，取 EER 处。结果存到 artifacts/sv_models_thresholds.json。"""
        with Path(manifest).open(encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        base = Path(manifest).resolve().parent
        bank = {row["speaker"]: base / row["wav"] for row in rows if row["role"] == "bank"}
        tests = [(row["speaker"], base / row["wav"]) for row in rows if row["role"] == "test"]
        speakers = sorted(bank)
        index_of = {speaker: index for index, speaker in enumerate(speakers)}
        tables = self.embeddings([bank[speaker] for speaker in speakers] + [path for _, path in tests])
        result = {}
        for model in self.models:
            enrolled = np.stack([tables[model][key_of(bank[speaker])] for speaker in speakers])       # [S, D]
            clean = np.stack([tables[model][key_of(path)] for _, path in tests])                      # [N, D]
            similarity = clean @ enrolled.T                                                           # [N, S]
            own = np.array([index_of[speaker] for speaker, _ in tests])
            positive = similarity[np.arange(len(tests)), own]
            negative = similarity.copy()
            negative[np.arange(len(tests)), own] = np.nan
            negative = negative[~np.isnan(negative)]
            threshold, eer = eer_threshold(positive, negative)
            result[model] = dict(threshold=threshold, eer=eer, n_positive=int(positive.size), n_negative=int(negative.size),
                                 n_speakers=len(speakers), name=MODEL_INFO[model][0], calibrated_on=str(manifest))
            print(f"  {model:6s} {MODEL_INFO[model][0]:<30s} 阈值 {threshold:.4f} | EER {eer:.4f} ({eer:.2%}) | 正例 {positive.size}，负例 {negative.size}", flush=True)
        saved = json.loads(THRESHOLDS.read_text(encoding="utf-8")) if THRESHOLDS.is_file() else {}
        saved.update(result)   # 只更新这次标定的模型，别的模型的阈值留着
        THRESHOLDS.write_text(json.dumps(saved, ensure_ascii=False, indent=2), encoding="utf-8")
        return saved

    def thresholds(self, manifest: str | Path) -> dict[str, dict]:
        """全部模型的阈值；有所选模型还没标定过时先标定。"""
        saved = json.loads(THRESHOLDS.read_text(encoding="utf-8")) if THRESHOLDS.is_file() else {}
        return saved if all(model in saved for model in self.models) else self.calibrate(manifest)


def purify_order(names) -> list[str]:
    """表格里处理的顺序：不做处理排第一，其余按登记表里的顺序。"""
    from stm.purifiers import PURIFIERS

    return sorted(set(names), key=lambda name: (name != "none", list(PURIFIERS).index(name) if name in PURIFIERS else len(PURIFIERS), name))


def score_directory(directory: Path, speaker_of: dict[str, str], models, vectors, enrollment: dict[str, dict[str, np.ndarray]],
                    thresholds: dict[str, dict]) -> list[dict]:
    """给一个目录下全部 audio/<base>+<purify>/<utt_id>.wav 打分：转换结果像不像被克隆的那位说话人。

    vectors[model][键] 是每条 wav 的嵌入，enrollment[model][说话人] 是注册语音的嵌入。
    返回逐条分数：model、utt_id、speaker、base、purify、similarity、rejected。
    """
    rows: list[dict] = []
    for folder in sorted(path for path in (directory / "audio").iterdir() if path.is_dir()):
        base, _, purify = folder.name.partition("+")
        # 转换还在进行的时候，列目录和算嵌入之间可能又多出文件；只给算过嵌入的那些打分
        files = [path for path in sorted(folder.glob("*.wav")) if all(key_of(path) in vectors[model] for model in models)]
        if not files:
            continue
        for model in models:
            embedding = np.stack([vectors[model][key_of(path)] for path in files])
            victim = np.stack([enrollment[model][speaker_of[path.stem]] for path in files])
            similarity = (embedding * victim).sum(axis=1)
            rejected = similarity < thresholds[model]["threshold"]
            rows += [dict(model=model, utt_id=path.stem, speaker=speaker_of[path.stem], base=base, purify=purify,
                          similarity=round(float(score), 5), rejected=int(reject))
                     for path, score, reject in zip(files, similarity, rejected)]
    return rows


def summarize(rows: list[dict], thresholds: dict[str, dict]) -> dict:
    """把逐条分数汇总成 {模型: {名称、阈值、EER、标定信息、处理: {处理: {clean / protected: {n、被拒率、置信区间、平均相似度}}}}}。"""
    from stm.purifiers import PURIFIERS

    summary: dict = {}
    for model in dict.fromkeys(row["model"] for row in rows):
        mine = [row for row in rows if row["model"] == model]
        entry = dict(name=MODEL_INFO[model][0], threshold=thresholds[model]["threshold"], eer=thresholds[model]["eer"],
                     calibration={key: thresholds[model][key] for key in ("n_positive", "n_negative", "n_speakers", "calibrated_on") if key in thresholds[model]},
                     purify={})
        for purify in purify_order(row["purify"] for row in mine):
            record = {"label": "无" if purify == "none" else PURIFIERS[purify][0]}
            for base in ("clean", "protected"):
                subset = [row for row in mine if row["purify"] == purify and row["base"] == base]
                if subset:
                    rejected = sum(row["rejected"] for row in subset)
                    record[base] = dict(n=len(subset), rejection_rate=round(rejected / len(subset), 4), rejection_rate_ci95=wilson(rejected, len(subset)),
                                        similarity_mean=round(statistics.fmean(row["similarity"] for row in subset), 4))
            entry["purify"][purify] = record
        summary[model] = entry
    return summary


def rescore(run: Path, folder: str, models: list[str], manifest: str | Path, device: str = "cuda:0") -> dict:
    """给 <run>/<folder>/audio 下的全部条件用所选模型打分，写入 sv_models.csv 和 sv_models_summary.json，返回汇总。

    每次只算 --models 给的模型 (可以分几次跑，免得同时占用太多内存)；之前用别的模型算过的逐条分数留在 csv 里，一起汇总。
    """
    directory = run / folder
    if not (directory / "audio").is_dir():
        raise SystemExit(f"找不到 {directory / 'audio'}")
    manifest = Path(manifest).resolve()
    with manifest.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    bank = {row["speaker"]: manifest.parent / row["wav"] for row in rows if row["role"] == "bank"}
    speaker_of = {row["utt_id"]: row["speaker"] for row in rows if row["role"] == "test"}
    speakers = sorted(bank)

    verifier = MultiVerifier(models, device=device)
    print("判定阈值 (与主实验相同的口径：干净语音上的 EER) ...", flush=True)
    thresholds = json.loads(THRESHOLDS.read_text(encoding="utf-8")) if THRESHOLDS.is_file() else {}
    thresholds.update(verifier.thresholds(manifest))
    for model in models:
        print(f"  {model:6s} 阈值 {thresholds[model]['threshold']:.4f}，EER {thresholds[model]['eer']:.2%}")
    files = sorted((directory / "audio").glob("*/*.wav"))
    print(f"计算嵌入：{len(files)} 条转换结果 + {len(speakers)} 条注册语音 ...", flush=True)
    tables = verifier.embeddings([bank[speaker] for speaker in speakers] + files)
    enrollment = {model: {speaker: tables[model][key_of(bank[speaker])] for speaker in speakers} for model in models}
    records = score_directory(directory, speaker_of, models, tables, enrollment, thresholds)

    table = directory / "sv_models.csv"
    if table.is_file():   # 别的模型以前算过的分数：文件还在的才保留
        present = {f"{path.parent.name}/{path.stem}" for path in files}
        with table.open(encoding="utf-8") as handle:
            records = [dict(row, similarity=float(row["similarity"]), rejected=int(row["rejected"])) for row in csv.DictReader(handle)
                       if row["model"] not in models and f"{row['base']}+{row['purify']}/{row['utt_id']}" in present] + records
    with table.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    summary = summarize(records, thresholds)
    (directory / "sv_models_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def format_table(summary: dict, models: list[str]) -> str:
    """汇总表：每行一种克隆前处理，每个模型一列，格式是"参考=干净的被拒率 → 参考=受保护的被拒率"。"""
    order = purify_order(purify for model in models for purify in summary[model]["purify"])
    lines = ["  " + f"{'克隆前处理':<34}" + "".join(f"{model:>18}" for model in models)]
    for purify in order:
        cells = []
        for model in models:
            clean = summary[model]["purify"].get(purify, {}).get("clean")
            protected = summary[model]["purify"].get(purify, {}).get("protected")
            cells.append(f"{clean['rejection_rate']:>6.1%} → {protected['rejection_rate']:<7.1%}" if clean and protected else f"{'—':>14}")
        label = next(summary[model]["purify"][purify]["label"] for model in models if purify in summary[model]["purify"])
        lines.append("  " + f"{label:<34}" + "".join(f"{cell:>18}" for cell in cells))
    lines.append("  " + f"{'阈值 / EER':<34}" + "".join(f"{'%0.3f / %.2f%%' % (summary[model]['threshold'], 100 * summary[model]['eer']):>18}" for model in models))
    return "\n".join(lines)
