#!/usr/bin/env python
"""把 VCTK (WebDataset 分片) 整理成实验用的 16 kHz 单声道 WAV + 清单 CSV。

用法 (在项目根目录)：
    python scripts/prepare_vctk.py --out data/vctk_16k \
        --shards data/vctk_shards train-00.tar
    --shards 可以给分片文件，也可以给目录 (取其中全部 *.tar)。

做的事：
  1. 按顺序读每个分片，把同一 key 的 .flac/.speaker_id/.txt/... 归成一条样本
  2. 去掉双麦克风副本 —— 这份转存把 VCTK 每句话的 mic1/mic2 两路交错存放 (文本、元数据、
     样本数完全相同，只是不同麦克风)。同一说话人与紧邻上一条样本数相同的，视为另一路，跳过。
     这样参考库用的录音和测试用的录音一定是不同的句子。
  3. 解码 48 kHz FLAC -> 混成单声道 -> 重采样到 16 kHz -> 存成 PCM_16 WAV
  4. 每个说话人最多保留 --per-speaker 条，时长限定在 [--min-sec, --max-sec]
  5. 写 manifest.csv，并按论文 IV-A 的做法标角色：每个说话人前 5 条 test (做保护实验)，
     其余语音里最长的一条 bank (建参考库用)，再剩下的 spare
"""

from __future__ import annotations

import argparse
import csv
import io
import tarfile
import time
from pathlib import Path

import soundfile as sf

SAMPLE_RATE = 16000
META = ("speaker_id", "txt", "gender", "accent", "region", "age")


def iter_samples(shard: Path):
    """逐条产出 (key, {后缀: 字节})。"""
    current, files = None, {}
    with tarfile.open(shard, "r:") as archive:
        for member in archive:
            base = member.name.rsplit("/", 1)[-1]
            if "__" in base or not member.isfile():
                continue
            key, _, ext = base.partition(".")
            if key != current:
                if current is not None:
                    yield current, files
                current, files = key, {}
            if ext == "flac" or ext in META:
                files[ext] = archive.extractfile(member).read()
        if current is not None:
            yield current, files


def to_16k_mono(flac_bytes) -> "object":
    import numpy as np

    audio, sample_rate = sf.read(io.BytesIO(flac_bytes), dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if sample_rate != SAMPLE_RATE:
        try:
            import soxr

            audio = soxr.resample(audio, sample_rate, SAMPLE_RATE, quality="HQ")
        except ImportError:
            import librosa

            audio = librosa.resample(
                audio, orig_sr=sample_rate, target_sr=SAMPLE_RATE, res_type="soxr_hq"
            )
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak > 1.0:
        audio = audio / peak
    return audio.astype("float32")


def text_of(files: dict, ext: str) -> str:
    return files.get(ext, b"").decode("utf-8", errors="replace").strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--shards", nargs="+", required=True, help="分片文件或含分片的目录")
    parser.add_argument("--out", default="data/vctk_16k", help="输出目录")
    parser.add_argument("--per-speaker", type=int, default=10, help="每个说话人最多保留多少条")
    parser.add_argument("--test-per-speaker", type=int, default=5)
    parser.add_argument("--min-sec", type=float, default=2.0)
    parser.add_argument("--max-sec", type=float, default=10.0)
    parser.add_argument("--limit-speakers", type=int, default=0, help="只要前 N 个说话人 (0 = 全部)")
    args = parser.parse_args()

    shards: list[Path] = []
    for item in args.shards:
        path = Path(item)
        shards += sorted(path.glob("*.tar")) if path.is_dir() else [path]
    missing = [str(s) for s in shards if not s.is_file()]
    if missing:
        raise SystemExit(f"找不到分片: {missing}")

    out = Path(args.out)
    (out / "wavs").mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    kept: dict[str, int] = {}
    started = time.time()

    for shard in shards:
        if args.limit_speakers and len(kept) >= args.limit_speakers:
            break
        tag = shard.stem
        n_dup = n_kept = 0
        previous: tuple[str, int] | None = None   # (说话人, 48 kHz 样本数) 上一条样本
        for key, files in iter_samples(shard):
            if "flac" not in files or "speaker_id" not in files:
                continue
            speaker = text_of(files, "speaker_id")
            if not speaker:
                continue
            n_samples = sf.info(io.BytesIO(files["flac"])).frames
            if previous is not None and previous == (speaker, n_samples):
                n_dup += 1          # 同一句话的另一路麦克风
                continue
            previous = (speaker, n_samples)
            if args.limit_speakers and speaker not in kept and len(kept) >= args.limit_speakers:
                break
            if kept.get(speaker, 0) >= args.per_speaker:
                continue
            audio = to_16k_mono(files["flac"])
            seconds = audio.size / SAMPLE_RATE
            if not args.min_sec <= seconds <= args.max_sec:
                continue
            index = kept.get(speaker, 0) + 1
            kept[speaker] = index
            utt_id = f"{speaker}_{tag}_{key}"
            relative = Path("wavs") / speaker / f"{utt_id}.wav"
            (out / relative).parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(out / relative), audio, SAMPLE_RATE, subtype="PCM_16")
            rows.append(
                dict(
                    speaker=speaker,
                    utt_id=utt_id,
                    wav=relative.as_posix(),
                    seconds=f"{seconds:.2f}",
                    shard=tag,
                    key=key,
                    role="pending",   # 角色在最后统一分配 (见 assign_roles)
                    gender=text_of(files, "gender"),
                    accent=text_of(files, "accent"),
                    region=text_of(files, "region"),
                    age=text_of(files, "age"),
                    text=text_of(files, "txt"),
                )
            )
            n_kept += 1
        print(
            f"{tag}: 保留 {n_kept} 条 (另一路麦克风跳过 {n_dup}) | 累计 {sum(kept.values())} 条 / "
            f"{len(kept)} 个说话人 | {time.time() - started:.0f}s",
            flush=True,
        )

    assign_roles(rows, args.test_per_speaker)

    manifest = out / "manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    by_role: dict[str, int] = {}
    for row in rows:
        by_role[row["role"]] = by_role.get(row["role"], 0) + 1
    print(f"清单: {manifest} | {len(rows)} 条 / {len(kept)} 个说话人 | 按角色 {by_role}")


def assign_roles(rows: list[dict], test_per_speaker: int) -> None:
    """按论文 (IV-A) 的做法分配角色：每个说话人前 test_per_speaker 条做测试；
    其余语音里最长的一条建参考库 (bank)；再剩下的标 spare。"""
    by_speaker: dict[str, list[dict]] = {}
    for row in rows:
        by_speaker.setdefault(row["speaker"], []).append(row)
    for speaker, speaker_rows in by_speaker.items():
        rest = speaker_rows[test_per_speaker:]
        if not rest:
            raise SystemExit(f"说话人 {speaker} 只有 {len(speaker_rows)} 条，建参考库需要比测试条数更多 (--per-speaker 要大于测试条数)")
        bank_row = max(rest, key=lambda row: float(row["seconds"]))
        for row in speaker_rows:
            row["role"] = "test" if row in speaker_rows[:test_per_speaker] else ("bank" if row is bank_row else "spare")


if __name__ == "__main__":
    main()
