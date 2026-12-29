"""读取用户提供的语音 (网页演示上传的、命令行给的)：解码成 16 kHz 单声道，并检查电平和里面有没有说话声。

实验脚本处理的是整理好的标准数据 (16 kHz 单声道、电平正常、全是语音)；用户上传的录音什么情况都有：
手机录音是 m4a / aac，浏览器录音是 webm，电平可能很低，也可能根本没有人说话。这里把这几件事集中处理。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

SAMPLE_RATE = 16000
QUIET_PEAK = 0.1     # 峰值低于它 (约 -20 dBFS) 就算"很轻的录音"
WORK_PEAK = 0.9      # 做保护时把很轻的录音抬到这个峰值
MIN_VOICED = 0.05    # 有说话声的帧至少要占这么多，否则认为这段录音里没有语音
PYAV_HINT = 'm4a / aac / amr / webm 这类格式要靠 PyAV 解码：python -m pip install "av>=10"'


def resample_mono(data: np.ndarray, sample_rate: int) -> np.ndarray:
    """任意采样率、任意声道数 -> 16 kHz 单声道 float32，峰值不超过 1。"""
    import librosa

    data = np.asarray(data, dtype=np.float32)
    if data.ndim == 2:
        data = data.mean(axis=1)
    if sample_rate != SAMPLE_RATE:
        data = librosa.resample(np.ascontiguousarray(data), orig_sr=sample_rate, target_sr=SAMPLE_RATE, res_type="soxr_hq")
    data = np.ascontiguousarray(data, dtype=np.float32)
    peak = float(np.max(np.abs(data))) if data.size else 0.0
    return data / peak if peak > 1.0 else data


def read_audio(path) -> np.ndarray:
    """把一个音频文件读成 16 kHz 单声道。

    wav / flac / ogg / mp3 交给 libsndfile；它不认识的格式 (m4a、aac、webm 等) 交给 PyAV (自带 FFmpeg)。
    不做峰值归一化：电平变了，掩蔽阈值和离线实验的结果就对不上了 (重采样带来的个别超过 1 的采样点除外)。
    """
    path = Path(path)
    try:
        data, sample_rate = sf.read(str(path), dtype="float32", always_2d=True)
    except Exception as soundfile_error:  # noqa: BLE001  libsndfile 对不认识的格式抛 LibsndfileError
        try:
            return _decode_with_pyav(path)
        except ImportError:
            raise ValueError(f"打不开 {path.name} ({soundfile_error})。{PYAV_HINT}") from soundfile_error
    return resample_mono(data, sample_rate)


def _decode_with_pyav(path: Path) -> np.ndarray:
    import av  # 可选依赖：只有上传了 libsndfile 不认识的格式才用得到

    with av.open(str(path)) as container:
        streams = [stream for stream in container.streams if stream.type == "audio"]
        if not streams:
            raise ValueError(f"{path.name} 里没有音轨")
        resampler = av.AudioResampler(format="flt", layout="mono", rate=SAMPLE_RATE)
        chunks = [frame.to_ndarray().reshape(-1) for frame in container.decode(streams[0]) for frame in resampler.resample(frame)]
        try:
            tail = resampler.resample(None)   # 把重采样器里攒着的最后几个样本取出来
        except TypeError:                     # PyAV 9 以前的写法
            tail = resampler.resample()
        chunks.extend(frame.to_ndarray().reshape(-1) for frame in tail)
    if not chunks:
        raise ValueError(f"{path.name} 里没有声音")
    return resample_mono(np.concatenate(chunks), SAMPLE_RATE)


def working_gain(audio: np.ndarray) -> float:
    """做保护之前要不要把电平整体抬高：很轻的录音返回一个增益，其余返回 1.0。

    心理声学模型里的绝对听阈是按绝对电平算的。录音很轻时大片语音被划成"不可听"，允许的扰动反而更多：
    实测电平 -30 dB 时，扰动的能量达到语音的 3.6 倍 (SNR -5.6 dB，PESQ 从 2.9 掉到 1.7)，而保护效果并没有变好。
    先把电平抬到正常范围再做保护，做完再按同样的比例缩回去，听到的音量和原来一样。
    """
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    return WORK_PEAK / peak if 0.0 < peak < QUIET_PEAK else 1.0


def voiced_fraction(audio: np.ndarray) -> float:
    """有说话声的帧占多少 (webrtcvad，30 ms 一帧，16 kHz)。"""
    import webrtcvad

    frame = SAMPLE_RATE * 30 // 1000
    pcm = np.clip(np.round(audio * 32767.0), -32768, 32767).astype(np.int16)
    frames = len(pcm) // frame
    if frames == 0:
        return 0.0
    vad = webrtcvad.Vad(2)
    return sum(vad.is_speech(pcm[index * frame:(index + 1) * frame].tobytes(), SAMPLE_RATE) for index in range(frames)) / frames
