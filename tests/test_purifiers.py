"""净化 / 转码处理 (stm/purifiers.py) 的机制自检：不需要数据和模型，半分钟左右跑完。

    python -m unittest tests.test_purifiers -v
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stm import purifiers  # noqa: E402

SR = purifiers.SAMPLE_RATE


def speech_like(seconds: float = 1.2, seed: int = 0) -> np.ndarray:
    """一段像语音的测试信号：带包络的谐波 + 一点噪声，峰值 0.5。"""
    time = np.arange(int(seconds * SR)) / SR
    rng = np.random.default_rng(seed)
    envelope = np.sin(np.pi * np.clip(time / seconds, 0, 1)) ** 0.7
    signal = sum(np.sin(2 * np.pi * 110 * (harmonic + 1) * time + rng.uniform(0, 6)) / (harmonic + 1) for harmonic in range(12))
    signal = signal * envelope + 0.01 * rng.standard_normal(time.size)
    return (0.5 * signal / np.max(np.abs(signal))).astype(np.float32)


def context(utt_id: str = "p000_1", name: str = "x", speaker: str = "p000") -> dict:
    """45 位假说话人；每人第一条"测试语音"是一段固定种子的合成信号。"""
    clips = {str(index): speech_like(1.0, seed=index) for index in range(45)}
    speakers = [f"p{index:03d}" for index in range(45)]
    return purifiers.make_context(utt_id, name, speaker=speaker, load=lambda key: clips[key], speakers=speakers,
                                  first_test={name_: str(index) for index, name_ in enumerate(speakers)})


def band_power(audio: np.ndarray, low: float, high: float) -> float:
    windowed = audio * np.hanning(audio.size)   # 加窗：矩形窗的泄漏会把阻带里的能量估计抬高 20 dB 左右
    spectrum = np.abs(np.fft.rfft(windowed)) ** 2
    freqs = np.fft.rfftfreq(audio.size, 1.0 / SR)
    return float(spectrum[(freqs >= low) & (freqs <= high)].sum())


def rms_ratio(output: np.ndarray, reference: np.ndarray) -> float:
    return float(np.sqrt(np.mean(output**2)) / np.sqrt(np.mean(reference**2)))


class PurifierChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.audio = speech_like()

    def test_every_purifier_keeps_the_format(self):
        """登记表里的每种处理都返回有限的 float32 波形；除了"去掉静音段"，长度都不变。"""
        for name, (_, purifier) in purifiers.PURIFIERS.items():
            with self.subTest(purify=name):
                output = np.asarray(purifier(self.audio, context("p000_1", name)))
                self.assertEqual(output.dtype, np.float32)
                self.assertTrue(np.all(np.isfinite(output)), "输出里有 nan 或 inf")
                if name == "vad-trim":
                    self.assertLessEqual(output.size, self.audio.size)
                    self.assertGreater(output.size, SR // 2)
                else:
                    self.assertEqual(output.size, self.audio.size)

    def test_transcoding_approximates_the_input(self):
        """转码之后能量没有数量级的变化 (没有整段丢失或静音)。"""
        for name in purifiers.CODECS:
            with self.subTest(purify=name):
                ratio = rms_ratio(purifiers.PURIFIERS[name][1](self.audio), self.audio)
                self.assertGreater(ratio, 0.5, "能量丢得太多")   # 最低的是 Opus 约 9 kbps：这段合成信号只剩 0.59
                self.assertLess(ratio, 1.4, "能量不对")

    def test_flac_is_lossless_at_16_bit(self):
        """FLAC 只引入 16 位量化误差。"""
        output = purifiers.PURIFIERS["flac"][1](self.audio)
        self.assertLessEqual(float(np.max(np.abs(output - self.audio))), 1.0 / 32767 + 1e-6)

    def test_bitrate_order_follows_the_codecs(self):
        """码率：Opus 9 kbps < MP3 21 < Vorbis 35 < MP3 64，Opus 26 < MP3 64；非转码没有码率。"""
        sizes = {name: purifiers.encoded_bytes(self.audio, name) for name in purifiers.CODECS}
        self.assertLess(sizes["opus-9k"], sizes["mp3-21k"])
        self.assertLess(sizes["mp3-21k"], sizes["ogg-35k"])
        self.assertLess(sizes["ogg-35k"], sizes["mp3-64k"])
        self.assertLess(sizes["opus-26k"], sizes["mp3-64k"])
        self.assertIsNone(purifiers.encoded_bytes(self.audio, "quant8"))
        self.assertIsNone(purifiers.encoded_bytes(self.audio, "reverb"))

    def test_randomised_purifiers_are_reproducible_and_depend_on_the_utterance(self):
        """带随机性的处理：同一条语音、同一个处理名得到同一份噪声；换一条语音噪声就不同。"""
        for name in ("pn20db", "reverb", "griffinlim", "chain-voice", "chain-reverb"):
            with self.subTest(purify=name):
                purifier = purifiers.PURIFIERS[name][1]
                first = purifier(self.audio, context("p000_1", name))
                again = purifier(self.audio, context("p000_1", name))
                other = purifier(self.audio, context("p000_2", name))
                self.assertTrue(np.array_equal(first, again), "重跑结果不同")
                self.assertFalse(np.array_equal(first, other), "换一条语音结果应不同")

    def test_noise_is_added_at_the_stated_snr(self):
        """粉红噪声：输出减输入就是噪声，信噪比应是 20 dB，且能量比白噪声更集中在低频。"""
        output = purifiers.PURIFIERS["pn20db"][1](self.audio, context("p000_1", "pn20db"))
        noise = output - self.audio
        self.assertAlmostEqual(float(10 * np.log10(np.mean(self.audio**2) / np.mean(noise**2))), 20.0, delta=0.3)
        white = np.random.default_rng(1).standard_normal(noise.size)
        self.assertGreater(band_power(noise, 0, 500) / band_power(noise, 500, 8000),
                           band_power(white, 0, 500) / band_power(white, 500, 8000) * 10)

    def test_babble_noise_is_fixed_per_speaker(self):
        """多人说话噪声由说话人在名单里的位置决定：同一个人的各条语音用同一组干扰说话人，换人就换。"""
        purifier = purifiers.PURIFIERS["babble10db"][1]
        first = purifier(self.audio, context("p000_1", "babble10db"))
        self.assertTrue(np.array_equal(first, purifier(self.audio, context("p000_2", "babble10db"))))
        self.assertFalse(np.array_equal(first, purifier(self.audio, context("p000_1", "babble10db", speaker="p001"))))
        self.assertAlmostEqual(float(10 * np.log10(np.mean(self.audio**2) / np.mean((first - self.audio) ** 2))), 10.0, delta=0.3)

    def test_bandpass_removes_the_out_of_band_energy(self):
        """电话带通：远离通带的地方衰减 30 dB 以上，靠近截止频率的地方也有十几 dB。"""
        white = np.random.default_rng(3).standard_normal(SR).astype(np.float32)
        output = purifiers.PURIFIERS["bp300-3400"][1](white)
        for low, high, floor in ((20, 150, 30.0), (4200, 7900, 14.0)):
            attenuation = 10 * np.log10(band_power(white, low, high) / band_power(output, low, high))
            self.assertGreater(attenuation, floor, msg=f"{low}–{high} Hz 衰减不够")

    def test_vad_trim_removes_leading_and_trailing_silence(self):
        signal = np.concatenate([np.zeros(int(0.4 * SR), np.float32), speech_like(1.0), np.zeros(int(0.4 * SR), np.float32)])
        output = purifiers.PURIFIERS["vad-trim"][1](signal)
        self.assertLess(abs(output.size / SR - 1.0), 0.15)
        silence = np.zeros(int(1.0 * SR), np.float32)
        self.assertEqual(purifiers.PURIFIERS["vad-trim"][1](silence).size, silence.size, "全是静音时原样返回")

    def test_pitch_shift_keeps_length_and_raises_the_pitch(self):
        output = purifiers.PURIFIERS["ps+2"][1](self.audio)
        self.assertEqual(output.size, self.audio.size)
        freqs = np.fft.rfftfreq(self.audio.size, 1.0 / SR)
        window = (freqs > 60) & (freqs < 220)

        def fundamental(audio):
            return float(freqs[window][np.argmax(np.abs(np.fft.rfft(audio))[window])])
        # 测试信号里最强的成分是 110 Hz 的基音，应升高到 110 × 2^(2/12) ≈ 123.5 Hz
        self.assertGreater(fundamental(output) / fundamental(self.audio), 2 ** (2 / 12) - 0.04)

    def test_chains_equal_their_steps_in_order(self):
        """复合处理 = 依次做每一步。"""
        ctx = context("p000_1", "chain-denoise")
        expected = purifiers.PURIFIERS["mp3-64k"][1](purifiers.PURIFIERS["specgate"][1](self.audio, ctx), ctx)
        self.assertTrue(np.allclose(purifiers.PURIFIERS["chain-denoise"][1](self.audio, ctx), expected, atol=1e-6))

    def test_registry_is_consistent(self):
        """登记表：名字互不相同、标签互不相同；每个集合里的名字都在登记表里；extended 恰好是三组新处理。"""
        names = list(purifiers.PURIFIERS)
        self.assertEqual(len(names), len(set(names)))
        labels = [label for label, _ in purifiers.PURIFIERS.values()]
        self.assertEqual(len(labels), len(set(labels)))
        for group, members in purifiers.PURIFY_SETS.items():
            self.assertFalse(set(members) - set(names), f"{group} 里有没登记的处理")
            self.assertEqual(len(members), len(set(members)), f"{group} 里有重复")
        old = set(purifiers.PURIFY_SETS["paper"]) | set(purifiers.PURIFY_SETS["real"])
        self.assertFalse(old & set(purifiers.PURIFY_SETS["extended"]))
        self.assertEqual(purifiers.PURIFY_SETS["all"], tuple(names))
        self.assertEqual(purifiers.PURIFY_SETS["extended"], purifiers.TRANSCODE + purifiers.PROCESSING + purifiers.CHAIN)

    def test_original_purifiers_match_their_definitions(self):
        """论文里的四种处理：量化和重采样按定义逐点核对。"""
        self.assertTrue(np.array_equal(purifiers.PURIFIERS["quant8"][1](self.audio), (np.round(self.audio * 128.0) / 128.0).astype(np.float32)))
        white = np.random.default_rng(5).standard_normal(2 * SR).astype(np.float32)
        output = purifiers.PURIFIERS["resample8k"][1](white)
        self.assertEqual(output.size, white.size)
        self.assertGreater(10 * np.log10(band_power(white, 4500, 7900) / band_power(output, 4500, 7900)), 40.0, "8 kHz 重采样应去掉 4 kHz 以上的全部内容")


if __name__ == "__main__":
    unittest.main()
