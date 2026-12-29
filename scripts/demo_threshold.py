#!/usr/bin/env python
"""标定网页演示里"用户上传自己的录音"时用的判定阈值。

闭环评测 (scripts/clone_eval.py) 里，克隆结果是和本人的注册语音比的，阈值取 VCTK 上的 EER (artifacts/sv_threshold.json)。
网页上用户上传的录音没有注册语音，只能拿这段录音自身当参照，口径变了，阈值也要按同样的办法重新标定：
  正例：用干净语音 x 做参考克隆出的语音  vs. x 本人     (克隆结果说的确实是 x 这个人)
  负例：同一段克隆结果  vs. 另一位说话人的干净语音      (不同的人)
两组相似度的 EER 就是这个口径下的阈值。

用法 (项目根目录；需要 <run>/clone/audio/clean+none/ 里存着不加处理时的克隆结果)：
    python scripts/demo_threshold.py --run results/official_80
结果合并进 artifacts/sv_threshold.json 的 threshold_self_reference 一项 (原来的 threshold 不动)，app.py 会自动用上。
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402

from stm.evaluation import SpeakerVerifier, eer_threshold  # noqa: E402
from stm.paths import default_manifest  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, help="闭环评测所在的 run 目录")
    parser.add_argument("--manifest", default=default_manifest())
    parser.add_argument("--ecapa-dir", default="pretrained_models/spkrec-ecapa-voxceleb")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    manifest_path = ROOT / args.manifest
    with manifest_path.open(encoding="utf-8") as handle:
        test = {row["utt_id"]: manifest_path.parent / row["wav"] for row in csv.DictReader(handle) if row["role"] == "test"}
    clones = ROOT / args.run / "clone" / "audio" / "clean+none"
    pairs = [(utt_id, clones / f"{utt_id}.wav") for utt_id in sorted(test) if (clones / f"{utt_id}.wav").is_file()]
    if len(pairs) < 20:
        raise SystemExit(f"{clones} 里的克隆结果太少 ({len(pairs)} 条)，先运行 scripts/clone_eval.py --keep-audio")

    verifier = SpeakerVerifier(ROOT / args.ecapa_dir, device=args.device)
    reference = torch.stack([verifier.embed(sf.read(test[utt_id], dtype="float32")[0]) for utt_id, _ in pairs])
    clone = torch.stack([verifier.embed(sf.read(path, dtype="float32")[0]) for _, path in pairs])
    similarity = (clone @ reference.T).double().cpu().numpy()   # [克隆, 参照语音]
    index = np.arange(len(pairs))
    positive = similarity[index, index]                    # 自己的克隆 vs. 自己
    negative = similarity[~np.eye(len(pairs), dtype=bool)]  # 自己的克隆 vs. 别人
    threshold, eer = eer_threshold(positive, negative)
    accepted = float((positive >= threshold).mean())

    print(f"{len(pairs)} 条语音：不加保护时，克隆结果与原始语音自身的相似度中位数 {np.median(positive):.3f}")
    print(f"阈值 {threshold:.4f}，EER {eer:.2%}：按这个阈值，不加保护的克隆有 {accepted:.1%} 被认成本人")

    path = ROOT / "artifacts" / "sv_threshold.json"
    data = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    data["threshold_self_reference"] = round(threshold, 5)
    data["self_reference_eer"] = round(eer, 5)
    data["self_reference_clean_accept_rate"] = round(accepted, 4)
    data["self_reference_note"] = (
        "网页演示里用户上传自己的录音时用：克隆结果与这段录音自身比。正例 = 干净语音的克隆结果 vs. 该语音，"
        f"负例 = 同一克隆结果 vs. 其他说话人；{len(pairs)} 条语音，由 scripts/demo_threshold.py 标定"
    )
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"已写入 {path}")


if __name__ == "__main__":
    main()
