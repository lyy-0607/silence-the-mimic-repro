"""stm/audio_io.py 的机制自检：任意格式的输入能读成 16 kHz 单声道，很轻的录音会被识别出来，没有人说话的录音能被检出。"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from stm import audio_io
from stm.audio_io import QUIET_PEAK, SAMPLE_RATE, WORK_PEAK, read_audio, voiced_fraction, working_gain

ROOT = Path(__file__).resolve().parents[1]
SPEECH = ROOT / "sample_data" / "wavs" / "p294" / "p294_train-00_0000002.wav"


class AudioIoTest(unittest.TestCase):
    def setUp(self):
        self.audio, self.rate = sf.read(SPEECH, dtype="float32")
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)

    def write(self, name, data, rate, **options):
        path = Path(self.folder.name) / name
        sf.write(str(path), data, rate, **options)
        return path

    def test_stereo_and_sample_rate_are_reduced_to_16k_mono(self):
        import librosa

        at48k = librosa.resample(self.audio, orig_sr=self.rate, target_sr=48000, res_type="soxr_hq")
        expected = librosa.resample(at48k, orig_sr=48000, target_sr=SAMPLE_RATE, res_type="soxr_hq")
        path = self.write("stereo48.wav", np.stack([at48k, at48k], axis=1), 48000, subtype="FLOAT")
        loaded = read_audio(path)
        self.assertEqual(loaded.ndim, 1)
        self.assertEqual(loaded.dtype, np.float32)
        self.assertAlmostEqual(len(loaded), len(expected), delta=32)
        count = min(len(loaded), len(expected))
        self.assertGreater(float(np.corrcoef(loaded[:count], expected[:count])[0, 1]), 0.999)

    def test_level_is_kept_except_for_clipping_protection(self):
        quiet = self.write("quiet.wav", self.audio * 0.02, self.rate, subtype="FLOAT")
        self.assertAlmostEqual(float(np.abs(read_audio(quiet)).max()), float(np.abs(self.audio).max()) * 0.02, places=6)
        loud = self.write("loud.wav", self.audio * 4.0, self.rate, subtype="FLOAT")
        self.assertLessEqual(float(np.abs(read_audio(loud)).max()), 1.0)

    def test_working_gain_only_for_quiet_recordings(self):
        self.assertEqual(working_gain(self.audio), 1.0)
        self.assertEqual(working_gain(self.audio * 0.5), 1.0)
        gain = working_gain(self.audio * 0.02)
        self.assertGreater(gain, 1.0)
        self.assertAlmostEqual(float(np.abs(self.audio * 0.02 * gain).max()), WORK_PEAK, places=6)
        self.assertEqual(working_gain(np.zeros(16, np.float32)), 1.0)
        self.assertGreater(QUIET_PEAK, 0.0)

    def test_voiced_fraction_separates_speech_from_silence_and_noise(self):
        # webrtcvad 对白噪声会误判成语音，这里用更接近真实底噪的粉红噪声
        self.assertGreater(voiced_fraction(self.audio), 0.3)
        self.assertEqual(voiced_fraction(np.zeros(SAMPLE_RATE * 3, np.float32)), 0.0)
        size = SAMPLE_RATE * 3
        spectrum = np.fft.rfft(np.random.default_rng(0).standard_normal(size))
        spectrum[1:] /= np.sqrt(np.maximum(np.fft.rfftfreq(size, 1 / SAMPLE_RATE)[1:], 20.0))
        pink = np.fft.irfft(spectrum, size).astype(np.float32)
        pink *= 0.05 / float(np.abs(pink).max())
        self.assertLess(voiced_fraction(pink), 0.3)

    def test_phone_and_browser_formats_are_decoded(self):
        try:
            import av
        except ImportError:  # pragma: no cover - 没装解码器时这项检查没有意义
            self.skipTest("没有安装 PyAV (pip install av)")
        import librosa

        resampled = np.clip(librosa.resample(self.audio, orig_sr=self.rate, target_sr=48000, res_type="soxr_hq") * 0.8, -1, 1)
        for name, codec in (("phone.m4a", "aac"), ("browser.webm", "libopus")):
            with self.subTest(name=name):
                path = Path(self.folder.name) / name
                container = av.open(str(path), "w")
                stream = container.add_stream(codec, rate=48000)
                stream.layout = "mono"
                for index, start in enumerate(range(0, len(resampled), 1024)):
                    frame = av.AudioFrame.from_ndarray(
                        np.ascontiguousarray(resampled[start : start + 1024][None], dtype=np.float32), format="fltp", layout="mono"
                    )
                    frame.sample_rate = 48000
                    frame.pts = index * 1024
                    for packet in stream.encode(frame):
                        container.mux(packet)
                for packet in stream.encode(None):
                    container.mux(packet)
                container.close()
                loaded = read_audio(path)
                expected = librosa.resample(resampled, orig_sr=48000, target_sr=SAMPLE_RATE, res_type="soxr_hq")
                count = min(len(loaded), len(expected)) - 200
                self.assertGreater(float(np.corrcoef(loaded[:count], expected[:count])[0, 1]), 0.95)

    def test_undecodable_file_gives_an_explaining_error(self):
        path = Path(self.folder.name) / "broken.m4a"
        path.write_bytes(b"not an audio file at all")
        with self.assertRaises(ValueError) as caught:
            audio_io.read_audio(path)
        self.assertIn("broken.m4a", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
