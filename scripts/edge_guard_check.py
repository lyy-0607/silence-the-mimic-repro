#!/usr/bin/env python
"""首尾边缘保护 (stm/robust.py 的 guard_edges) 的验证：加上它之后尖峰没有了、音质指标正常了，保护效果有没有变。

逆 STFT 的边界效应让少数受保护语音的最后几个采样点远超满刻度 (scripts/edge_guard_locate.py)。guard_edges 把首尾 16 毫秒
换回原始波形。这里对每种方法的所有语音做两件事：
  1. 量之前之后的峰值、SNR，以及 FreeVC 编码器和 ECAPA-TDNN 里嵌入的变化 (保护效果就是靠嵌入的偏移体现的)
  2. 对峰值超过 1 的那些语音，用同一个随机种子分别以"之前"和"之后"的受保护语音做参考去克隆 (不做处理、混响、MP3 三种条件)，
     看说话人验证的判定有没有变化 —— 这是论文口径的保护成功率

用法 (项目根目录)：
    python scripts/edge_guard_check.py --runs results/official_80 results/mine_eot results/mine_multi results/mine_both --device cuda:0
输出 results/edge_guard_check.json。
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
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

from silence_the_mimic.encoders import create_attack_encoder  # noqa: E402  (官方仓库的适配器)
from stm.cloning import FreeVC, exit_now  # noqa: E402
from stm.evaluation import SpeakerVerifier  # noqa: E402
from stm.paths import default_manifest, freevc_checkpoint  # noqa: E402
from stm.purifiers import PURIFIERS, make_context  # noqa: E402
from stm.robust import guard_edges  # noqa: E402

SAMPLE_RATE = 16000
CONDITIONS = ("none", "reverb", "mp3-64k")   # 参考语音原样、混响之后 (尖峰被拖尾摊开)、MP3 之后 (编码时被限幅)
NAMES = {"official_80": "原方法", "mine_eot": "改进一", "mine_multi": "改进二", "mine_both": "组合"}


def snr_db(clean: np.ndarray, protected: np.ndarray) -> float:
    return float(10 * np.log10((clean**2).sum() / max(((protected - clean) ** 2).sum(), 1e-20)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", nargs="+", default=["results/official_80", "results/mine_eot", "results/mine_multi", "results/mine_both"])
    parser.add_argument("--manifest", default=default_manifest())
    parser.add_argument("--weights", default="pretrained_models/FreeVC")
    parser.add_argument("--checkpoint", default=freevc_checkpoint())
    parser.add_argument("--freevc-root", default="vendor/FreeVC")
    parser.add_argument("--ecapa-dir", default="pretrained_models/spkrec-ecapa-voxceleb")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--skip-cloning", action="store_true", help="只量嵌入和音质指标，不做克隆 (没有完整 FreeVC 权重时用)")
    parser.add_argument("--out", default="results/edge_guard_check.json")
    args = parser.parse_args()

    manifest_path = ROOT / args.manifest
    with manifest_path.open(encoding="utf-8") as handle:
        manifest = list(csv.DictReader(handle))

    def load(relative: str) -> np.ndarray:
        audio, sample_rate = sf.read(manifest_path.parent / relative, dtype="float32")
        assert sample_rate == SAMPLE_RATE, sample_rate
        return audio

    enrollment_path = {row["speaker"]: row["wav"] for row in manifest if row["role"] == "bank"}
    first_test: dict[str, str] = {}
    for row in manifest:
        if row["role"] == "test":
            first_test.setdefault(row["speaker"], row["wav"])
    speakers = sorted(enrollment_path)
    following = {speaker: speakers[(index + 1) % len(speakers)] for index, speaker in enumerate(speakers)}

    device = torch.device(args.device)
    encoder = create_attack_encoder("freevc", model_root=str(ROOT / args.freevc_root), checkpoint=str(ROOT / args.checkpoint), device=device)
    verifier = SpeakerVerifier(ROOT / args.ecapa_dir, device=args.device)
    threshold = json.loads((ROOT / "artifacts" / "sv_threshold.json").read_text(encoding="utf-8"))["threshold"]
    enrollment = {speaker: verifier.embed(load(enrollment_path[speaker])) for speaker in speakers}
    freevc = None
    if not args.skip_cloning:
        for name in ("freevc.pth", "WavLM-Large.pt"):
            if not (ROOT / args.weights / name).is_file():
                raise SystemExit(f"缺少 {ROOT / args.weights / name}；只量嵌入和音质指标可以加 --skip-cloning")
        print("加载 FreeVC ...", flush=True)
        freevc = FreeVC(ROOT / args.weights, ROOT / args.checkpoint, device)

    def embed(waveform: np.ndarray) -> torch.Tensor:
        with torch.no_grad():
            return F.normalize(encoder(torch.from_numpy(np.ascontiguousarray(waveform)).to(device)).detach().float().cpu().reshape(-1), dim=0)

    report = dict(threshold=threshold, cloning=freevc is not None, runs={})
    for run in args.runs:
        folder = ROOT / run
        if not (folder / "audio").is_dir():
            raise SystemExit(f"找不到 {folder / 'audio'}：先运行 scripts/run_experiment.py --out {run}")
        name = folder.name
        started = time.time()
        peaks, snrs, freevc_change, ecapa_change, spiking = [], [], [], [], []
        for record_path in sorted((folder / "records").glob("*.json")):
            record = json.loads(record_path.read_text(encoding="utf-8"))
            utt_id = record["utt_id"]
            audio_path = folder / "audio" / f"{utt_id}.wav"
            row = next((item for item in manifest if item["utt_id"] == utt_id and item["role"] == "test"), None)
            if not audio_path.is_file() or row is None:
                continue
            clean = load(row["wav"])
            protected, _ = sf.read(audio_path, dtype="float32")
            length = min(clean.size, protected.size)
            clean, protected = clean[:length], protected[:length]
            guarded = guard_edges(torch.from_numpy(clean), torch.from_numpy(protected)).numpy()
            peaks.append((float(np.abs(protected).max()), float(np.abs(guarded).max())))
            snrs.append((snr_db(clean, protected), snr_db(clean, guarded)))
            before, after = embed(protected), embed(guarded)
            freevc_change.append(abs(float(F.cosine_similarity(embed(clean), before, dim=0)) - float(F.cosine_similarity(embed(clean), after, dim=0))))
            own = enrollment[row["speaker"]]
            ecapa_change.append(abs(float(F.cosine_similarity(verifier.embed(protected), own, dim=0)) - float(F.cosine_similarity(verifier.embed(guarded), own, dim=0))))
            if peaks[-1][0] > 1.0:
                spiking.append((utt_id, row["speaker"], clean, protected, guarded))

        entry = dict(
            n_clips=len(peaks),
            peak_over_one_before=sum(1 for before, _ in peaks if before > 1.0), peak_over_one_after=sum(1 for _, after in peaks if after > 1.0),
            peak_max_before=round(max(before for before, _ in peaks), 3), peak_max_after=round(max(after for _, after in peaks), 3),
            snr_db_mean_before=round(statistics.fmean(before for before, _ in snrs), 3), snr_db_mean_after=round(statistics.fmean(after for _, after in snrs), 3),
            freevc_similarity_change_max=round(max(freevc_change), 6), freevc_similarity_change_mean=round(statistics.fmean(freevc_change), 7),
            ecapa_similarity_change_max=round(max(ecapa_change), 6), ecapa_similarity_change_mean=round(statistics.fmean(ecapa_change), 7),
        )
        print(f"== {NAMES.get(name, name)}：{entry['n_clips']} 条，{time.time() - started:.0f} 秒 ==", flush=True)
        print(f"  峰值超过 1 的语音：{entry['peak_over_one_before']} 条 -> {entry['peak_over_one_after']} 条 (最大峰值 {entry['peak_max_before']} -> {entry['peak_max_after']})")
        print(f"  SNR 均值：{entry['snr_db_mean_before']} dB -> {entry['snr_db_mean_after']} dB")
        print(f"  嵌入相似度的变化：FreeVC 平均 {entry['freevc_similarity_change_mean']}、最大 {entry['freevc_similarity_change_max']}；"
              f"ECAPA-TDNN 平均 {entry['ecapa_similarity_change_mean']}、最大 {entry['ecapa_similarity_change_max']}")

        if freevc is not None and spiking:
            decisions = {}
            rows = []
            for utt_id, speaker, clean, protected, guarded in spiking:
                source = load(first_test[following[speaker]])
                for condition in CONDITIONS:
                    references = []
                    for candidate in (protected, guarded):
                        reference = candidate
                        if condition != "none":
                            context = make_context(utt_id, condition, speaker=speaker, load=load, speakers=speakers, first_test=first_test, seed=0)
                            reference = np.asarray(PURIFIERS[condition][1](candidate, context), dtype="float32").reshape(-1)
                        references.append(reference)
                    outcomes = []
                    for reference in references:   # 同一个随机种子：两次克隆从先验里采样到的潜变量相同，差别只来自参考语音
                        torch.manual_seed(zlib.crc32(f"{utt_id}|{condition}".encode()))
                        try:
                            converted = freevc.convert(source, reference)
                        except ValueError:
                            converted = freevc.convert(source, np.clip(reference, -1.0, 1.0))
                        similarity = float(F.cosine_similarity(verifier.embed(converted), enrollment[speaker], dim=0))
                        outcomes.append((similarity, int(similarity < threshold)))
                    rows.append(dict(utt_id=utt_id, purify=condition, sv_victim_before=round(outcomes[0][0], 5), sv_victim_after=round(outcomes[1][0], 5),
                                     rejected_before=outcomes[0][1], rejected_after=outcomes[1][1]))
                    if condition not in decisions:
                        decisions[condition] = dict(n=0, same=0, rejected_before=0, rejected_after=0)
                    decisions[condition]["n"] += 1
                    decisions[condition]["same"] += int(outcomes[0][1] == outcomes[1][1])
                    decisions[condition]["rejected_before"] += outcomes[0][1]
                    decisions[condition]["rejected_after"] += outcomes[1][1]
            entry["cloning"] = dict(n_clips=len(spiking), conditions=decisions,
                                    sv_victim_abs_change_mean=round(statistics.fmean(abs(r["sv_victim_after"] - r["sv_victim_before"]) for r in rows), 5),
                                    sv_victim_abs_change_max=round(max(abs(r["sv_victim_after"] - r["sv_victim_before"]) for r in rows), 5))
            (ROOT / "results" / f"edge_guard_cloning_{name}.csv").write_text(
                "utt_id,purify,sv_victim_before,sv_victim_after,rejected_before,rejected_after\n"
                + "\n".join(f"{r['utt_id']},{r['purify']},{r['sv_victim_before']},{r['sv_victim_after']},{r['rejected_before']},{r['rejected_after']}" for r in rows) + "\n",
                encoding="utf-8")
            cloning = entry["cloning"]
            print(f"  峰值超过 1 的 {cloning['n_clips']} 条语音重新克隆 (同一个随机种子)：与本人相似度的变化平均 {cloning['sv_victim_abs_change_mean']}、最大 {cloning['sv_victim_abs_change_max']}")
            for condition, item in decisions.items():
                print(f"    {PURIFIERS[condition][0] if condition != 'none' else '不做处理'}: {item['n']} 对里判定相同 {item['same']} 对；被拒绝 {item['rejected_before']} -> {item['rejected_after']}")
        report["runs"][name] = entry
    (ROOT / args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"写入 {ROOT / args.out}")


if __name__ == "__main__":
    main()
    exit_now()   # 加载过完整 FreeVC 并在显卡上跑过之后，普通的退出方式会崩溃 (见 stm/cloning.py)
