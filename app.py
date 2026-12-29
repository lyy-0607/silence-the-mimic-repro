#!/usr/bin/env python
"""Silence-the-Mimic 复现：网页演示前端。

用法 (项目根目录)：
    python app.py                       # 默认用自己实现的核心 (stm/core.py)，地址 http://127.0.0.1:7860
    python app.py --engine official     # 用官方实现做对照
    python app.py --device cpu --port 8080 --share
    python app.py --no-cloning          # 不加载完整的 FreeVC (默认在权重齐全时自动加载)

流程：上传或选择一段语音 -> 16 kHz 单声道 -> 核心算法保护 -> 播放受保护音频，
      显示 原始/受保护/扰动 频谱图、相似度、PESQ、STOI、耗时；
      如果有完整的 FreeVC 权重，再做"闭环对照"：分别用原始语音和受保护语音做参考去克隆，
      用说话人验证判断克隆结果是不是本人 —— 这是论文 Table I 的评测口径。
      页面上的"保护方法"可以选论文的方法，或者 README 2.10 节里的两处改进 (stm/robust.py)。
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
for folder in (ROOT, ROOT / "vendor" / "silence-the-mimic-release"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import gradio as gr  # noqa: E402
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from silence_the_mimic.encoders import create_attack_encoder  # noqa: E402  (官方仓库的适配器)
from stm.cloning import FreeVC, cloning_available  # noqa: E402
from stm.evaluation import SpeakerVerifier, pesq_wb, stoi_score  # noqa: E402
from stm.paths import default_bank, default_manifest, freevc_checkpoint  # noqa: E402
from stm.audio_io import MIN_VOICED, WORK_PEAK, read_audio, voiced_fraction, working_gain  # noqa: E402
from stm.robust import ECAPA_DIR, build_variant, finish_for_export  # noqa: E402

N_FFT, HOP = 512, 256
SAMPLE_RATE = 16000
# 页面上"保护方法"下拉框里的名字 -> stm/robust.py 里的改进 (None = 论文的方法)
METHODS = {"论文的方法": None, "改进一：抗混响": "eot", "改进二：两个编码器": "multi", "两处合在一起": "both"}
# 判定框的文字颜色：页面会跟随系统的深 / 浅色主题，所以正文用 Gradio 自己的颜色变量；判定色在深浅两种背景下都清楚
SAFE, DANGER = "#2f9e63", "#e5484d"
INK, MUTED = "var(--body-text-color, #1f2430)", "var(--muted-text-color, #5f6470)"
DEMO_SAMPLE = "p225   p225_train-01_0011236"
EMPTY_HTML = '<div style="padding:12px 14px;border:1px dashed var(--border-color-primary, #cfd4dc);border-radius:8px;color:var(--muted-text-color, #5f6470);">暂无结果</div>'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--engine", choices=["mine", "official"], default="mine")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true", help="生成一个公网可访问的 gradio.live 链接")
    parser.add_argument("--bank", default=default_bank(), help="参考库 (默认：artifacts/ 下已有的那个)")
    parser.add_argument("--freevc-root", default="vendor/FreeVC")
    parser.add_argument("--checkpoint", default=freevc_checkpoint())
    parser.add_argument("--ecapa-dir", default="pretrained_models/spkrec-ecapa-voxceleb")
    parser.add_argument("--manifest", default=default_manifest(), help="清单 CSV (默认：有完整数据就用它，否则用样例数据)")
    parser.add_argument("--no-cloning", action="store_true", help="关闭闭环对照 (不加载完整的 FreeVC)")
    return parser.parse_args()


def spectrogram_db(waveform: np.ndarray, reference: float | None = None) -> np.ndarray:
    import librosa

    magnitude = np.abs(librosa.stft(waveform, n_fft=N_FFT, hop_length=HOP, window="hann"))
    return librosa.amplitude_to_db(magnitude, ref=reference if reference is not None else np.max)


AUDIO_DIR = Path(tempfile.gettempdir()) / "stm_app_audio"


def clear_old_audio() -> None:
    """每点一次"开始保护"都会往这个文件夹写 4 个音频；启动时把上次留下的清掉，免得越积越多。"""
    if AUDIO_DIR.is_dir():
        for old in AUDIO_DIR.glob("*.wav"):
            old.unlink(missing_ok=True)


def write_wav(name: str, samples: np.ndarray, gain: float = 1.0) -> str:
    """把音频写进系统临时目录下的固定文件夹 (16 位整型)，返回路径。"""
    AUDIO_DIR.mkdir(exist_ok=True)
    path = AUDIO_DIR / name
    pcm = np.clip(np.round(samples * gain * 32767.0), -32768, 32767).astype(np.int16)
    sf.write(str(path), pcm, SAMPLE_RATE, subtype="PCM_16")
    return str(path)


def verdict_html(
    title: str,
    similarity: float | None,
    accepted: bool | None,
    threshold: float | None,
    accepted_text: str,
    rejected_text: str,
    rejected_color: str,
    note: str = "",
) -> str:
    """克隆结果的判定框。

    克隆结果被认成本人 => 红色 (有风险)。没被认成本人时的措辞和颜色取决于参考语音有没有加保护：
    参考是受保护语音 -> "保护成功" (绿色)；参考是原始语音 -> 只是克隆系统自己没做好 (灰色)，不能算保护的功劳。
    """
    if similarity is None:
        return f'<div style="padding:10px 14px;border:1px dashed var(--border-color-primary, #cfd4dc);border-radius:8px;color:{MUTED};">{title}<br>暂无结果</div>'
    color = DANGER if accepted else rejected_color
    verdict = accepted_text if accepted else rejected_text
    threshold_text = f"（判定阈值 {threshold:.3f}）" if threshold is not None else "（近似判定）"
    note_html = f'<div style="color:{MUTED};font-size:0.9em;margin-top:2px;">{note}</div>' if note else ""
    return (
        '<div style="padding:10px 14px;border:1px solid var(--border-color-primary, #cfd4dc);border-radius:8px;">'
        f'<div style="color:{MUTED};font-size:0.95em;">{title}</div>'
        f'<div style="color:{color};font-size:1.35em;font-weight:700;margin-top:2px;">{verdict}</div>'
        f'<div style="color:{INK};margin-top:2px;">与本人注册语音的相似度 {similarity:.3f}{threshold_text}</div>'
        f"{note_html}</div>"
    )


class Protector:
    """加载模型并执行保护 (启动时加载一次)。"""

    def __init__(self, args: argparse.Namespace):
        self.device = torch.device(args.device)
        if args.engine == "mine":
            from stm import STM, STMConfig
        else:
            from silence_the_mimic import STM, STMConfig
        self.engine_name = args.engine
        self.STM, self.STMConfig = STM, STMConfig
        self.bank = torch.load(ROOT / args.bank, map_location="cpu", weights_only=True)
        self.encoder = create_attack_encoder(
            "freevc", model_root=str(ROOT / args.freevc_root), checkpoint=str(ROOT / args.checkpoint), device=self.device
        )
        self.verifier = SpeakerVerifier(ROOT / args.ecapa_dir, device=args.device)
        self.enrollment: dict[str, torch.Tensor] = {}
        self.samples: list[tuple[str, str]] = []
        self.first_test: dict[str, str] = {}
        manifest = ROOT / args.manifest
        if manifest.is_file():
            with manifest.open(encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            for row in rows:
                if row["role"] == "bank":
                    audio, _ = sf.read(manifest.parent / row["wav"], dtype="float32")
                    self.enrollment[row["speaker"]] = self.verifier.embed(audio)
            tests = [row for row in rows if row["role"] == "test"]
            self.samples = [(f"{row['speaker']}   {row['utt_id']}", str(manifest.parent / row["wav"])) for row in tests[:150]]
            for row in tests:
                self.first_test.setdefault(row["speaker"], str(manifest.parent / row["wav"]))
        calibration = ROOT / "artifacts" / "sv_threshold.json"
        data = json.loads(calibration.read_text(encoding="utf-8")) if calibration.is_file() else {}
        self.threshold = data.get("threshold")
        # 用户上传自己的录音时没有注册语音，只能拿录音自身作参照；这个口径的阈值由 scripts/demo_threshold.py 标定
        self.threshold_self = data.get("threshold_self_reference")
        self.cloner = None
        if not args.no_cloning and cloning_available():
            print("加载完整的 FreeVC (用于闭环对照) ...", flush=True)
            self.cloner = FreeVC(device=self.device)
        self.args = args
        self.second = None            # 改进二要用的第二个编码器 (ECAPA-TDNN) 和它的参考库：第一次选到时再建，之后复用
        self.bank_second = None

    def build(self, method: str, iterations: int):
        """按页面上选的"保护方法"构造保护算法。"""
        variant = METHODS[method]
        if variant is None:
            return self.STM(self.encoder, self.STMConfig(iterations=iterations), device=self.device)
        if not (ROOT / self.args.manifest).is_file():
            raise gr.Error(f"{METHODS[method]} 需要清单 {self.args.manifest} 里的注册语音，才能在 ECAPA-TDNN 空间里建参考库")
        try:
            stm, self.second, self.bank_second = build_variant(
                variant, self.encoder, self.bank, device=self.device, second=self.second, bank_second=self.bank_second,
                model_dir=ROOT / self.args.ecapa_dir, manifest_path=ROOT / self.args.manifest, iterations=iterations,
            )
        except (OSError, ValueError) as error:
            raise gr.Error(f"{METHODS[method]} 没有建起来：{error}") from error
        return stm

    def source_for(self, speaker: str | None) -> np.ndarray:
        """闭环对照用的"内容来源"：按说话人顺序取下一位的第一条测试语音 (与 scripts/clone_eval.py 的规则一致)。"""
        speakers = sorted(self.first_test)
        if not speakers:
            raise gr.Error("没有可用的内容来源语音")
        index = (speakers.index(speaker) + 1) % len(speakers) if speaker in speakers else 0
        audio, _ = sf.read(self.first_test[speakers[index]], dtype="float32")
        return audio

    def protect(self, audio, sample_name: str, iterations: int, method: str = next(iter(METHODS))):
        if audio is None:
            raise gr.Error("请先上传或选择一段语音")
        clean = read_audio(audio)
        if clean.size < 1600:
            raise gr.Error("音频太短 (至少 0.1 秒)")
        if float(np.abs(clean).max()) < 1e-4:
            raise gr.Error("这段音频几乎是静音，没有可以保护的内容")
        voiced = voiced_fraction(clean)
        if voiced < MIN_VOICED:
            raise gr.Error(f"这段音频里基本检测不到说话声 (有语音的帧只占 {voiced:.0%})，请换一段有人说话的录音")
        # 很轻的录音先抬到正常电平，后面的计算都在这个电平上做 (原因见 stm/audio_io.py 的 working_gain)；导出时再缩回去
        level_gain = working_gain(clean)
        clean = clean * level_gain
        speaker = sample_name.split()[0] if sample_name else None
        if speaker not in self.enrollment:
            speaker = None
        stm = self.build(method, int(iterations))
        waveform = torch.from_numpy(clean).to(self.device)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        clock = time.perf_counter()
        result = stm.protect(waveform, sample_rate=SAMPLE_RATE, referral_bank=self.bank, seed=42)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        seconds = time.perf_counter() - clock
        finished, level = finish_for_export(waveform, result.waveform)   # 首尾换回原始波形；仍然越界时整条语音一起降电平
        protected = finished.detach().float().cpu().numpy()
        length = min(clean.size, protected.size)
        # 原始语音乘上同一个倍数：两段音频对比时电平一样，音质指标也是按扰动和信号的相对关系算的
        clean, protected = clean[:length] * level, protected[:length]
        noise = protected - clean

        clean_embedding = self.verifier.embed(clean)
        protected_embedding = self.verifier.embed(protected)
        with torch.no_grad():
            attack_clean = self.encoder(torch.from_numpy(np.ascontiguousarray(clean)).to(self.device)).detach().float().cpu()
            attack_protected = self.encoder(torch.from_numpy(protected).to(self.device)).detach().float().cpu()
        snr = float(10 * np.log10((clean**2).sum() / max((noise**2).sum(), 1e-20)))
        pesq = pesq_wb(clean, protected)
        pesq_text = "不适用 (音频太短)" if math.isnan(pesq) else f"{pesq:.2f}"
        lines = [
            f"- 引擎：**{'自己实现 (stm/core.py)' if self.engine_name == 'mine' else '官方实现 (对照)'}**，"
            f"迭代 {int(iterations)} 步，设备 `{self.device}`",
            f"- 保护方法：**{method}**",
            f"- 目标说话人（参考库里距离第 5 远的）：`{result.target_speaker}`",
            f"- FreeVC 编码器：原声与受保护语音的嵌入相似度 "
            f"{float(F.cosine_similarity(attack_clean, attack_protected, dim=0)):.3f}（越低说明越不像本人）",
            f"- ECAPA-TDNN 编码器：原声与受保护语音的嵌入相似度 "
            f"{float(F.cosine_similarity(clean_embedding, protected_embedding, dim=0)):.3f}"
            f"{'（改进二和组合把目标也对准了这个编码器）' if METHODS[method] in ('multi', 'both') else ''}",
            f"- PESQ {pesq_text}，STOI {stoi_score(clean, protected):.3f}，SNR {snr:.1f} dB",
            f"- 保护耗时 {seconds:.2f} s（音频 {length / SAMPLE_RATE:.2f} s）",
        ]
        if level_gain != 1.0:
            lines.append(
                f"- 输入电平很低 (峰值 {WORK_PEAK / level_gain:.3f})：已先抬到 {WORK_PEAK} 再做保护，音质指标按抬高后的电平算；"
                f"导出的音频保持原来的音量"
            )
        if level < 1.0:
            lines.append(
                f"- 原始录音本来就顶到满刻度 (峰值 1.0)，+3 dB 的扰动把个别采样点推了出去：原始和受保护两段一起降了 "
                f"{-20 * math.log10(level):.1f} dB，扰动和信号的相对关系不变"
            )
        if speaker is not None:
            own = float(F.cosine_similarity(protected_embedding, self.enrollment[speaker], dim=0))
            if self.threshold is None:
                verdict = "通常仍会被认成本人"
            else:
                verdict = f"{'低于' if own < self.threshold else '高于'}判定阈值 {self.threshold:.3f}"
            if METHODS[method] in ("multi", "both"):
                tail = "——改进二把 ECAPA-TDNN 也放进了优化目标，所以不经过克隆的验证结果也反映了保护效果"
            elif self.cloner is not None:
                tail = "——扰动针对的是克隆模型的说话人编码器，所以保护效果要看下面的闭环对照"
            else:
                tail = "——扰动针对的是克隆模型的说话人编码器；闭环对照需要完整的 FreeVC 权重，本页没有加载"
            lines.append(
                f"- 参考：不经过克隆、直接拿受保护语音去验证，与本人的相似度是 {own:.3f}，{verdict}{tail}"
            )

        empty = EMPTY_HTML
        clone_clean = clone_protected = None
        html_clean = html_protected = empty
        if self.cloner is not None:
            reference = self.enrollment[speaker] if speaker is not None else clean_embedding
            threshold = self.threshold if speaker is not None else self.threshold_self
            note = ""
            if speaker is None:
                note = ("上传的录音没有本人的注册语音：用原始录音自身作参照，阈值按同一口径标定" if threshold is not None
                        else "上传的录音没有本人的注册语音，也没有标定这个口径的阈值：只能以两者中点为界看相对高低")
            source = self.source_for(speaker)
            clone_clean = self.cloner.convert(source, clean)
            clone_protected = self.cloner.convert(source, protected)
            score_clean = float(F.cosine_similarity(self.verifier.embed(clone_clean), reference, dim=0))
            score_protected = float(F.cosine_similarity(self.verifier.embed(clone_protected), reference, dim=0))
            if threshold is None:   # 连样例数据的标定都没有做过时，只能以两者中点为界看相对高低
                threshold = (score_clean + score_protected) / 2
                note = "没有标定阈值，只能以两者中点为界看相对高低"
            # 原始语音的克隆本来就没被认成本人时，受保护语音的克隆"也没被认成本人"不能算保护的功劳
            if score_protected >= threshold:
                protected_text, protected_color = "克隆成功：保护没有起作用", DANGER
            elif score_clean >= threshold:
                protected_text, protected_color = "克隆失败：保护成功", SAFE
            else:
                protected_text, protected_color = "克隆失败，但原始语音的克隆也没成功，看不出保护的作用", MUTED
            html_clean = verdict_html(
                "克隆系统的参考语音 = 原始语音（未加保护）", score_clean, score_clean >= threshold, threshold,
                "克隆成功：被认成了本人", "克隆失败：没有被认成本人", MUTED, note,
            )
            html_protected = verdict_html(
                "克隆系统的参考语音 = 受保护语音", score_protected, score_protected >= threshold, threshold,
                "克隆成功：保护没有起作用", protected_text, protected_color, note,
            )
            lines.append(
                f"- **闭环对照（论文的评测口径）**：FreeVC 分别以原始 / 受保护语音为参考做克隆，克隆结果与本人注册语音的相似度 "
                f"{score_clean:.3f} → {score_protected:.3f}（阈值 {threshold:.3f}）"
            )

        # 网页组件对 numpy 数组形式的音频会按峰值归一化，两段音频的响度就不一样了；
        # 所以这里把所有音频用同一个增益写成 16 位 WAV，把文件路径交给组件，由它原样提供。
        gain = 1.0 / max(float(np.abs(clean).max()), float(np.abs(protected).max()), 1.0)
        stamp = f"{time.time_ns()}"
        to_path = lambda tag, samples: write_wav(f"{stamp}_{tag}.wav", samples, gain) if samples is not None else None  # noqa: E731
        return (
            to_path("original", clean / level_gain),   # 导出时缩回原来的电平
            to_path("protected", protected / level_gain),
            noise,
            "\n".join(lines),
            to_path("clone_from_original", clone_clean),
            to_path("clone_from_protected", clone_protected),
            html_clean,
            html_protected,
        )


def draw(original, protected, noise):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def read(audio):
        if isinstance(audio, (tuple, list)):   # type="numpy" 的音频组件回传的是 (采样率, 数据)，不是路径
            return np.asarray(audio[1], dtype="float32")
        data, _ = sf.read(audio, dtype="float32")
        return data

    # 三幅图共用原声的峰值作参考电平：这样"仅扰动"那一幅才看得出比信号低 20–40 dB (各自归一化的话看起来一样亮)
    original, protected = read(original), read(protected)
    noise = np.asarray(noise, dtype="float32")
    import librosa

    reference = float(np.abs(librosa.stft(original, n_fft=N_FFT, hop_length=HOP, window="hann")).max())
    fig, axes = plt.subplots(3, 1, figsize=(9, 5.6), sharex=True)
    panels = (
        (spectrogram_db(original), "Original", "magma"),
        (spectrogram_db(protected), "Protected", "magma"),
        (spectrogram_db(noise), "Perturbation only (original - protected)", "inferno"),
    )
    for axis, (image_db, title, cmap) in zip(axes, panels):
        image = axis.imshow(image_db, origin="lower", aspect="auto", cmap=cmap, vmin=-80, vmax=0)
        axis.set_title(title, loc="left", fontsize=10)
        axis.set_ylabel("Frequency bin")
    axes[2].set_xlabel("Frame (16 ms)")
    fig.colorbar(image, ax=axes, label="dB (re. original peak)", shrink=0.8, location="right")
    return fig


def build_app(protector: Protector) -> gr.Blocks:
    names = [name for name, _ in protector.samples]
    paths = [path for _, path in protector.samples]
    # 页面打开时就预选一条演示用的语音 (在 results/mine_80/clone/metrics.csv 里挑的：3.9 秒，
    # 用原始语音克隆后与本人的相似度 0.65，用受保护语音克隆后 0.08)，现场只需点一次按钮。
    default = DEMO_SAMPLE if DEMO_SAMPLE in names else None
    default_path = paths[names.index(DEMO_SAMPLE)] if default else None
    with gr.Blocks(title="Silence-the-Mimic 复现：语音反克隆保护") as demo:
        gr.Markdown(
            "## Silence-the-Mimic 复现 —— 生成让克隆模型“认错人”的受保护语音\n"
            "扰动在对数幅度谱上优化，每一步都被硬性限制在心理声学掩蔽阈值之内，所以听感几乎不变。"
        )
        with gr.Row():
            with gr.Column(scale=5):
                # type="filepath"：组件不做任何解码，由 stm/audio_io.read_audio 读文件 (wav / mp3 / flac / ogg / m4a / webm 都可以)。
                # (type="numpy" 时组件会把上传的音频按峰值归一化，电平变了，掩蔽阈值和离线实验的结果就不一致了)
                audio_in = gr.Audio(label="输入语音（上传或录音；自动转 16 kHz 单声道，支持 wav / mp3 / flac / ogg / m4a / webm）", sources=["upload", "microphone"], type="filepath", value=default_path)
                sample = gr.Dropdown(names, label="或从 VCTK 测试集里选一条", value=default)
                iterations = gr.Slider(5, 160, value=80, step=5, label="迭代步数（论文用 80；现场演示可调小换速度）")
                # 两处改进只在自己的实现上有；官方实现做对照时这一项不能改
                method = gr.Dropdown(list(METHODS), value=next(iter(METHODS)), label="保护方法（两处改进见 README 2.10 节）",
                                     info="论文的方法：最快，对干净录音和 FreeVC 最稳。改进一：录音有混响时更稳。改进二：担心对方换用别的克隆模型时用。"
                                          "两处合在一起（实验性）：向别的克隆模型迁移得最好，但在 FreeVC 上最弱",
                                     interactive=protector.engine_name == "mine")
                button = gr.Button("开始保护", variant="primary")
            with gr.Column(scale=7):
                original = gr.Audio(label="原始语音", type="numpy", interactive=False, sources=[])
                protected = gr.Audio(label="受保护语音（听感与原始几乎一样）", type="numpy", interactive=False, sources=[])
        with gr.Row():
            with gr.Column(scale=5):
                report = gr.Markdown()
            with gr.Column(scale=7):
                plot = gr.Plot(label="频谱图：原始 / 受保护 / 仅扰动 (dB)")
        with gr.Row(visible=protector.cloner is not None) as cloning_row:
            with gr.Column():
                clone_clean = gr.Audio(label="克隆结果：克隆系统拿到的是【原始语音】", type="numpy", interactive=False, sources=[])
                verdict_clean = gr.HTML(EMPTY_HTML, min_height=104, padding=False)
            with gr.Column():
                clone_protected = gr.Audio(label="克隆结果：克隆系统拿到的是【受保护语音】", type="numpy", interactive=False, sources=[])
                verdict_protected = gr.HTML(EMPTY_HTML, min_height=104, padding=False)
        noise_out = gr.State()

        sample.change(lambda name: paths[names.index(name)], inputs=[sample], outputs=[audio_in])
        # 上传了自己的录音之后，下拉框里残留的说话人就不能再当作"本人"了
        audio_in.upload(lambda: None, inputs=None, outputs=[sample])
        button.click(
            protector.protect,
            inputs=[audio_in, sample, iterations, method],
            outputs=[original, protected, noise_out, report, clone_clean, clone_protected, verdict_clean, verdict_protected],
        )
        protected.change(draw, inputs=[original, protected, noise_out], outputs=[plot])
    return demo


def warm_up(protector: Protector) -> None:
    """启动时先用最短的一条语音把整条流程跑一遍。

    GPU 上第一次推理要编译内核、分配显存、建立 cuDNN 计划，会多花十几秒；放在启动阶段做掉，
    现场演示第一次点击就是正常速度。失败也不影响使用。
    """
    try:
        shortest = min(protector.samples, key=lambda item: Path(item[1]).stat().st_size)
        print(f"预热 ({shortest[0].strip()}) ...", flush=True)
        result = protector.protect(shortest[1], shortest[0], 5)
        draw(result[0], result[1], result[2])
        print("预热完成", flush=True)
    except Exception as error:  # noqa: BLE001
        print(f"预热失败 (不影响使用)：{error}", flush=True)


def main() -> None:
    args = parse_args()
    clear_old_audio()
    print(f"加载模型 ... (engine={args.engine}, device={args.device})", flush=True)
    protector = Protector(args)
    warm_up(protector)
    build_app(protector).launch(server_name="0.0.0.0", server_port=args.port, share=args.share, show_error=True)


if __name__ == "__main__":
    main()
