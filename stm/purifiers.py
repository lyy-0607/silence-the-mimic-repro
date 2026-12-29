"""克隆之前对参考语音做的处理 (净化 / 转码)，以及它们的登记表。

这些是攻击者在克隆前可能做的操作：有意把保护扰动"洗掉"，或者只是语音在上传、编辑、传输过程中顺带经历的处理。
输入输出都是 16 kHz、float32、单声道的波形。

每个函数的签名是 f(audio, ctx) -> audio。带随机性的操作 (加噪、混响) 从 ctx["rng"] 取随机数，
评测时按"语音 + 处理的名字"固定种子，所以重跑得到同样的结果，对照组和实验组叠加的也是同一份噪声。
ctx 里还有 utt_id、speaker、load (读一条语音)、speakers (全部说话人) 和 first_test (每位说话人的第一条测试语音)，
多人说话噪声会用到。
"""

from __future__ import annotations

import io
import os
import tempfile
import zlib
from typing import Callable

import librosa
import numpy as np
import soundfile as sf
from scipy import signal as dsp

SAMPLE_RATE = 16000
Purifier = Callable[..., np.ndarray]


# ---------------------------------------------------------------- 基础工具
def _resample(audio: np.ndarray, src: int, dst: int) -> np.ndarray:
    return librosa.resample(audio, orig_sr=src, target_sr=dst, res_type="soxr_hq").astype(np.float32)


def _fit(audio: np.ndarray, size: int) -> np.ndarray:
    """在末尾补零或裁剪到指定长度。"""
    if audio.size >= size:
        return audio[:size]
    return np.pad(audio, (0, size - audio.size))


def _transcode(audio: np.ndarray, suffix: str, **options) -> np.ndarray:
    """编码成一个临时文件再解码回来。options 传给 sf.write。"""
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "clip" + suffix)
        sf.write(path, audio, SAMPLE_RATE, **options)
        decoded, _ = sf.read(path, dtype="float32")
    return decoded


def _mix_noise(audio: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    """把噪声按指定的信噪比 (dB) 叠到语音上。"""
    signal_power = float(np.mean(audio**2)) + 1e-12
    noise = noise * np.sqrt(signal_power / (float(np.mean(noise**2)) + 1e-12) / 10 ** (snr_db / 10))
    return np.clip(audio + noise, -1.0, 1.0).astype(np.float32)


def _chain(*steps: Purifier) -> Purifier:
    """把几个处理依次串起来，得到一个复合处理。"""

    def run(audio: np.ndarray, ctx: dict) -> np.ndarray:
        for step in steps:
            audio = step(audio, ctx)
        return audio

    return run


# ---------------------------------------------------------------- 论文 Table III 的四种净化操作
def purify_quant8(audio: np.ndarray, ctx: dict | None = None) -> np.ndarray:
    """8-bit 量化再反量化。"""
    return (np.round(audio * 128.0) / 128.0).astype(np.float32)


def purify_resample8k(audio: np.ndarray, ctx: dict | None = None) -> np.ndarray:
    """降到 8 kHz 再升回 16 kHz (电话频带)。"""
    return _fit(_resample(_resample(audio, SAMPLE_RATE, 8000), 8000, SAMPLE_RATE), audio.size)


def purify_freq_filter(audio: np.ndarray, ctx: dict | None = None) -> np.ndarray:
    """搁架式滤波：把低于 0.1C 和高于 1.5C 的频率衰减 30 dB，C 是这条语音频谱质心的中位数。"""
    centroid = float(np.median(librosa.feature.spectral_centroid(y=audio, sr=SAMPLE_RATE)))
    low, high = 0.1 * centroid, 1.5 * centroid
    width_low, width_high = 0.2 * low, 0.2 * high
    freqs = np.fft.rfftfreq(audio.size, 1.0 / SAMPLE_RATE)
    gain_db = np.zeros_like(freqs)
    gain_db[freqs <= low] = -30.0
    gain_db[freqs >= high] = -30.0
    ramp_low = (freqs > low) & (freqs < low + width_low)
    gain_db[ramp_low] = -15.0 * (1.0 + np.cos(np.pi * (freqs[ramp_low] - low) / width_low))
    ramp_high = (freqs > high - width_high) & (freqs < high)
    gain_db[ramp_high] = -15.0 * (1.0 + np.cos(np.pi * (high - freqs[ramp_high]) / width_high))
    rebuilt = np.fft.irfft(np.fft.rfft(audio) * 10.0 ** (gain_db / 20.0), n=audio.size)
    return rebuilt.astype(np.float32)


def purify_griffin_lim(audio: np.ndarray, ctx: dict | None = None) -> np.ndarray:
    """只保留梅尔谱，再用 Griffin-Lim 重建波形 (相位信息丢失)。

    Griffin-Lim 的初始相位是随机的，所以用 ctx 里的随机数发生器固定下来，重跑才能得到同一个结果。
    """
    mel = librosa.feature.melspectrogram(y=audio, sr=SAMPLE_RATE, n_fft=1024, hop_length=256, n_mels=128)
    magnitude = librosa.feature.inverse.mel_to_stft(mel, sr=SAMPLE_RATE, n_fft=1024)
    phase = int(ctx["rng"].integers(0, 2**31 - 1)) if ctx else 0
    rebuilt = librosa.griffinlim(magnitude, hop_length=256, n_fft=1024, dtype=np.float32, random_state=phase)
    return _fit(rebuilt, audio.size).astype(np.float32)


# ---------------------------------------------------------------- 转码
# 有损编码按心理声学模型丢掉人耳听不见的成分，而本方法的扰动恰恰放在掩蔽阈值以内，所以低码率是最对口的转码攻击。
# 码率是 libsndfile 在 16 kHz 单声道下按 compression_level 实际选的 (它不接受直接指定码率)：
# MP3 64 / 36 / 21 kbps，Opus 26 / 9 kbps，Vorbis 35 kbps (在测试语音上折算，见 scripts/purify_quality.py)。
CODECS: dict[str, tuple[str, dict]] = {
    "mp3-64k": (".mp3", dict(format="MP3", subtype="MPEG_LAYER_III", compression_level=0.0)),
    "mp3-32k": (".mp3", dict(format="MP3", subtype="MPEG_LAYER_III", compression_level=0.5)),
    "mp3-21k": (".mp3", dict(format="MP3", subtype="MPEG_LAYER_III", compression_level=0.9)),
    "opus-26k": (".opus", dict(format="OGG", subtype="OPUS")),
    "opus-9k": (".opus", dict(format="OGG", subtype="OPUS", compression_level=1.0)),
    "ogg-35k": (".ogg", dict(format="OGG", subtype="VORBIS", compression_level=1.0)),
    "flac": (".flac", dict(format="FLAC", subtype="PCM_16")),
    "ulaw8k": (".wav", dict(format="WAV", subtype="ULAW", samplerate=8000)),   # G.711：先降到 8 kHz 再压扩
}


def _transcode(audio: np.ndarray, suffix: str, **options) -> np.ndarray:
    """编码成一个临时文件再解码回来。options 传给 sf.write。"""
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "clip" + suffix)
        sf.write(path, audio, options.pop("samplerate", SAMPLE_RATE), **options)
        decoded, _ = sf.read(path, dtype="float32")
    return decoded


def encoded_bytes(audio: np.ndarray, name: str) -> int | None:
    """用名为 name 的转码把 audio 编码后有多少字节；不是转码的处理返回 None。用来折算实际的码率。"""
    if name not in CODECS:
        return None
    buffer = io.BytesIO()
    suffix, options = CODECS[name]
    options = dict(options)
    samplerate = options.pop("samplerate", SAMPLE_RATE)
    if samplerate != SAMPLE_RATE:
        audio = _resample(audio, SAMPLE_RATE, samplerate)
    sf.write(buffer, audio, samplerate, **options)
    return buffer.getbuffer().nbytes


def _codec(name: str) -> Purifier:
    suffix, options = CODECS[name]
    if options.get("samplerate", SAMPLE_RATE) == SAMPLE_RATE:
        return lambda audio, ctx=None: _fit(_transcode(audio, suffix, **options), audio.size)

    def run(audio: np.ndarray, ctx: dict | None = None) -> np.ndarray:
        samplerate = options["samplerate"]
        decoded = _transcode(_resample(audio, SAMPLE_RATE, samplerate), suffix, **options)
        return _fit(_resample(decoded, samplerate, SAMPLE_RATE), audio.size)

    return run


purify_mp3_64k = _codec("mp3-64k")      # MP3 约 64 kbps (接近语音消息、社交平台的常见码率)
purify_mp3_32k = _codec("mp3-32k")      # MP3 约 36 kbps
purify_ulaw8k = _codec("ulaw8k")        # G.711 mu-law 8 kHz 电话编码
purify_flac = _codec("flac")            # FLAC 无损编码：只有 16 位量化，用来对照"只是存成文件"不会影响保护
purify_opus_26k = _codec("opus-26k")    # Opus 约 26 kbps (libsndfile 的默认设置)
purify_ogg_35k = _codec("ogg-35k")      # Ogg Vorbis 约 35 kbps
purify_mp3_21k = _codec("mp3-21k")      # MP3 约 21 kbps
purify_opus_9k = _codec("opus-9k")      # Opus 约 9 kbps，接近电话铃音的音质但还能听懂


# ---------------------------------------------------------------- 信号处理
def purify_bandpass(audio: np.ndarray, ctx: dict | None = None) -> np.ndarray:
    """电话频带：4 阶 Butterworth 带通 300–3400 Hz，零相位。"""
    sos = dsp.butter(4, [300.0, 3400.0], btype="bandpass", fs=SAMPLE_RATE, output="sos")
    return dsp.sosfiltfilt(sos, audio).astype(np.float32)


def purify_smooth(audio: np.ndarray, ctx: dict | None = None) -> np.ndarray:
    """5 点滑动平均。"""
    return np.convolve(audio, np.ones(5, dtype=np.float32) / 5, mode="same").astype(np.float32)


def purify_pitch_shift(audio: np.ndarray, ctx: dict | None = None) -> np.ndarray:
    """升高 2 个半音：内容不变，音高和音色跟着变 (相位重新估计)。"""
    return _fit(librosa.effects.pitch_shift(audio, sr=SAMPLE_RATE, n_steps=2), audio.size).astype(np.float32)


def _pink(rng: np.random.Generator, size: int) -> np.ndarray:
    """功率谱随频率按 1/f 衰减的噪声：把白噪声在频域乘 1/sqrt(f)。"""
    white = rng.standard_normal(size + 2048)
    spectrum = np.fft.rfft(white)
    spectrum[1:] /= np.sqrt(np.fft.rfftfreq(white.size, 1.0))[1:]
    spectrum[0] = 0.0
    return np.fft.irfft(spectrum, n=white.size)[1024 : 1024 + size]


def purify_pink_noise(audio: np.ndarray, ctx: dict) -> np.ndarray:
    """叠加粉红噪声，信噪比 20 dB。"""
    return _mix_noise(audio, _pink(ctx["rng"], audio.size), 20.0)


def purify_babble(audio: np.ndarray, ctx: dict) -> np.ndarray:
    """多人说话噪声：说话人顺序里往后第 10、20、30、40 位的说话人各取一条语音，等功率叠加，信噪比 10 dB。"""
    speakers, index = ctx["speakers"], ctx["speakers"].index(ctx["speaker"])
    voices = []
    for offset in (10, 20, 30, 40):
        other = np.resize(ctx["load"](ctx["first_test"][speakers[(index + offset) % len(speakers)]]), audio.size)
        voices.append(other / np.sqrt(float(np.mean(other**2)) + 1e-12))
    return _mix_noise(audio, np.mean(voices, axis=0), 10.0)


def purify_reverb(audio: np.ndarray, ctx: dict) -> np.ndarray:
    """房间混响：和一段指数衰减的噪声脉冲响应卷积，混响时间 0.3 s (ctx["t60"] 可以改成别的值，见 scripts/reverb_generalization.py)，混响能量与直达声相等。"""
    length = int(ctx.get("t60", 0.3) * SAMPLE_RATE)
    tail = ctx["rng"].standard_normal(length) * np.exp(-6.9 * np.arange(length) / length)
    impulse = tail * np.sqrt(1.0 / float(np.sum(tail**2)))
    impulse[0] += 1.0  # 直达声
    wet = dsp.fftconvolve(audio, impulse)[: audio.size]
    peak = float(np.max(np.abs(wet)))
    return (wet / peak if peak > 0.99 else wet).astype(np.float32)


def purify_spectral_gate(audio: np.ndarray, ctx: dict | None = None) -> np.ndarray:
    """谱门控降噪：每个频点以它在整条语音里的幅度中位数为噪声底，噪声底以下的分量置零，以上 6 dB 内线性过渡。"""
    stft = librosa.stft(audio, n_fft=1024, hop_length=256)
    magnitude = np.abs(stft)
    floor = np.percentile(magnitude, 50, axis=1, keepdims=True)
    ramp = floor * (10 ** (6 / 20) - 1) + 1e-12
    rebuilt = librosa.istft(stft * np.clip((magnitude - floor) / ramp, 0.0, 1.0), hop_length=256, length=audio.size)
    return rebuilt.astype(np.float32)


def purify_vad_trim(audio: np.ndarray, ctx: dict | None = None) -> np.ndarray:
    """去掉全部静音段：只保留比峰值低 30 dB 以内的部分，首尾相接 (比 0.5 秒还短就原样返回)。"""
    intervals = librosa.effects.split(audio, top_db=30)
    speech = np.concatenate([audio[start:stop] for start, stop in intervals]) if len(intervals) else audio
    return speech.astype(np.float32) if speech.size >= SAMPLE_RATE // 2 else audio


def _white_noise(audio: np.ndarray, ctx: dict, snr_db: float) -> np.ndarray:
    return _mix_noise(audio, ctx["rng"].standard_normal(audio.size), snr_db)


# ---------------------------------------------------------------- 登记表：名字 -> (标签, 函数)
PURIFIERS: dict[str, tuple[str, Purifier]] = {
    # 论文 Table III 的四种净化操作
    "quant8": ("8-bit 量化", purify_quant8),
    "resample8k": ("8 kHz 降/升采样", purify_resample8k),
    "freqfilter": ("搁架滤波 -30 dB", purify_freq_filter),
    "griffinlim": ("梅尔谱 Griffin-Lim 重建", purify_griffin_lim),
    # 真实场景里的转码
    "mp3-64k": ("MP3 ~64 kbps", purify_mp3_64k),
    "mp3-32k": ("MP3 ~36 kbps", purify_mp3_32k),
    "ulaw8k": ("G.711 mu-law 8 kHz 电话编码", purify_ulaw8k),
    # 更低码率的转码，以及一个无损编码作对照
    "flac": ("FLAC 无损 (对照)", purify_flac),
    "opus-26k": ("Opus ~26 kbps", purify_opus_26k),
    "ogg-35k": ("Ogg Vorbis ~35 kbps", purify_ogg_35k),
    "mp3-21k": ("MP3 ~21 kbps", purify_mp3_21k),
    "opus-9k": ("Opus ~9 kbps", purify_opus_9k),
    # 经典的信号处理 (对抗样本防御里常用的一类输入变换)
    "bp300-3400": ("电话带通 300–3400 Hz", purify_bandpass),
    "smooth": ("5 点滑动平均", purify_smooth),
    "ps+2": ("升高 2 个半音", purify_pitch_shift),
    "pn20db": ("粉红噪声，信噪比 20 dB", purify_pink_noise),
    "babble10db": ("4 人说话噪声，信噪比 10 dB", purify_babble),
    "reverb": ("混响 0.3 s", purify_reverb),
    "specgate": ("谱门控降噪", purify_spectral_gate),
    "vad-trim": ("去掉全部静音段", purify_vad_trim),
    # 复合处理：模拟一条完整的链路
    "chain-voice": ("语音消息：白噪声 25 dB → MP3 → 电话带通",
                    _chain(lambda a, c: _white_noise(a, c, 25.0), purify_mp3_64k, purify_bandpass)),
    "chain-denoise": ("先降噪再压缩：谱门控 → MP3", _chain(purify_spectral_gate, purify_mp3_64k)),
    "chain-edit": ("变调后压缩：升高 2 个半音 → MP3", _chain(purify_pitch_shift, purify_mp3_64k)),
    "chain-reverb": ("远场录音：混响 → 白噪声 20 dB → MP3",
                     _chain(purify_reverb, lambda a, c: _white_noise(a, c, 20.0), purify_mp3_64k)),
    "chain-strong": ("多重处理：谱门控 → Griffin-Lim 重建 → 低码率 MP3",
                     _chain(purify_spectral_gate, purify_griffin_lim, purify_mp3_21k)),
}

TRANSCODE = ("flac", "opus-26k", "ogg-35k", "mp3-21k", "opus-9k")
PROCESSING = ("bp300-3400", "smooth", "ps+2", "pn20db", "babble10db", "reverb", "specgate", "vad-trim")
CHAIN = ("chain-voice", "chain-denoise", "chain-edit", "chain-reverb", "chain-strong")
PURIFY_SETS: dict[str, tuple[str, ...]] = {
    "none": (),
    "paper": ("quant8", "resample8k", "freqfilter", "griffinlim"),
    "real": ("mp3-64k", "mp3-32k", "ulaw8k"),
    "transcode": TRANSCODE,
    "processing": PROCESSING,
    "chain": CHAIN,
    "extended": TRANSCODE + PROCESSING + CHAIN,
    "all": tuple(PURIFIERS),
}


def make_context(utt_id: str, name: str, *, speaker: str = "", load=None, speakers=(), first_test=None, seed: int = 0) -> dict:
    """构造传给处理函数的 ctx；随机种子由"语音 + 处理的名字 + 可选的 seed"决定。"""
    return dict(
        utt_id=utt_id,
        speaker=speaker,
        rng=np.random.default_rng(zlib.crc32(f"{utt_id}|{name}".encode()) + seed),
        load=load,
        speakers=list(speakers),
        first_test=first_test or {},
    )
