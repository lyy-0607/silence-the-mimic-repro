#!/usr/bin/env python
"""给一批语音计算说话人嵌入，模型是主环境里没有的那两个。结果存成 npz，由 scripts/sv_models_eval.py 读取。

在 Seed-VC 的独立环境里运行 (那里装着 Transformers 和 seed-vc 包)：
    .venv_seedvc\\Scripts\\python.exe scripts\\embed_speakers.py --model wavlm --files 清单.tsv --out artifacts/embeddings/wavlm.npz

模型：
  wavlm : microsoft/wavlm-base-plus-sv —— Transformers 的 WavLMForXVector，在 VoxCeleb 上训练的声纹模型，512 维
          (权重用 scripts/download_models.py --only sv-models 下载到 pretrained_models/wavlm-base-plus-sv/)
  campp : CAMPPlus —— Seed-VC 用它提取音色，是第二个克隆模型"自己"的说话人编码器，192 维 (权重随 seed-vc 包自带)

清单 tsv 每行"标识<TAB>wav 路径"；已经在 npz 里的标识会被跳过。输入不限采样率，这里统一重采样到 16 kHz
(与主环境一样用 soxr_hq)。输出向量都做了 L2 归一化。
"""

from __future__ import annotations

import argparse
import importlib.resources
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_model(name: str, device: str):
    import torch

    if name == "wavlm":
        from transformers import Wav2Vec2FeatureExtractor, WavLMForXVector

        directory = str(ROOT / "pretrained_models" / "wavlm-base-plus-sv")
        extractor = Wav2Vec2FeatureExtractor.from_pretrained(directory)
        model = WavLMForXVector.from_pretrained(directory).to(device).eval()

        def embed(waves: list) -> "np.ndarray":
            # 一条一条算：补零到同一长度再批量算，嵌入会有可见的变化 (与单条结果的余弦相似度最低只有 0.95)
            outputs = []
            for wave in waves:
                inputs = extractor([wave], sampling_rate=16000, return_tensors="pt")
                with torch.no_grad():
                    outputs.append(model(**{key: value.to(device) for key, value in inputs.items()}).embeddings)
            return torch.nn.functional.normalize(torch.cat(outputs), dim=-1).cpu().numpy()

        return embed

    if name == "campp":
        import torchaudio
        from seed_vc.modules.campplus.DTDNN import CAMPPlus

        weights = importlib.resources.files("seed_vc").joinpath("campplus_cn_common.bin")
        net = CAMPPlus(feat_dim=80, embedding_size=192)
        net.load_state_dict(torch.load(str(weights), map_location="cpu"))
        net.eval().to(device)

        def embed(waves: list) -> "np.ndarray":
            outputs = []
            for wave in waves:   # 与 Seed-VC 推理时的用法一致：80 维 fbank，减去时间均值
                features = torchaudio.compliance.kaldi.fbank(torch.from_numpy(wave).unsqueeze(0), num_mel_bins=80, dither=0, sample_frequency=16000)
                features = features - features.mean(dim=0, keepdim=True)
                with torch.no_grad():
                    outputs.append(torch.nn.functional.normalize(net(features.unsqueeze(0).to(device)), dim=-1).reshape(-1).cpu())
            return torch.nn.functional.normalize(torch.stack(outputs), dim=-1).numpy()

        return embed

    raise SystemExit(f"不认识的模型：{name}")


def load_wave(path: Path) -> "np.ndarray":
    import librosa
    import soundfile as sf

    audio, sample_rate = sf.read(path, dtype="float32")
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if sample_rate != 16000:
        audio = librosa.resample(audio, orig_sr=sample_rate, target_sr=16000, res_type="soxr_hq")
    return audio


def read_table(path: Path) -> dict[str, "np.ndarray"]:
    import numpy as np

    if not path.is_file():
        return {}
    with np.load(path, allow_pickle=False) as data:
        keys = data["keys"].tolist()   # npz 不会缓存数组：data["vectors"] 每访问一次都要把整个数组从磁盘读一遍，所以只取一次
        vectors = data["vectors"]
    return dict(zip(keys, vectors))


def write_table(path: Path, table: dict[str, "np.ndarray"]) -> None:
    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted(table)
    np.savez(path, keys=np.array(keys, dtype=np.str_), vectors=np.stack([table[key] for key in keys]).astype(np.float32))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=("wavlm", "campp"), required=True)
    parser.add_argument("--files", required=True, help="清单 tsv：标识<TAB>wav 路径")
    parser.add_argument("--out", required=True, help="输出的 npz")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()

    import numpy as np

    out = Path(args.out).resolve()
    table = read_table(out)
    with open(args.files, encoding="utf-8") as handle:
        wanted = [(line.split("\t", 1)[0], line.rstrip("\n").split("\t", 1)[1]) for line in handle if line.strip()]
    pending = [(key, path) for key, path in wanted if key not in table]
    print(f"{args.model}: 清单 {len(wanted)} 条，已有 {len(wanted) - len(pending)} 条，待计算 {len(pending)} 条", flush=True)
    if not pending:
        return

    embed = load_model(args.model, args.device)
    started = time.time()
    for start in range(0, len(pending), args.batch):
        batch = pending[start : start + args.batch]
        vectors = embed([load_wave(Path(path)) for _, path in batch])
        for (key, _), vector in zip(batch, vectors):
            table[key] = np.asarray(vector, dtype=np.float32)
        done = start + len(batch)
        if done % (args.batch * 20) == 0 or done == len(pending):
            print(f"  {done}/{len(pending)} | {done / (time.time() - started):.0f} 条/秒", flush=True)
            write_table(out, table)
    write_table(out, table)


if __name__ == "__main__":
    sys.exit(main())
