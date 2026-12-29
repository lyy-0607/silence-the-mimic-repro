"""核心实现的自检 (改写自官方仓库 tests/test_core.py，用玩具编码器代替真实模型)。

运行：python -m unittest tests.test_core_selfcheck -v

全部通过只说明"机制对了"：梯度能传回 delta、每步都守住了可行域、结果可复现。
效果好不好要用真实编码器和真实数据来看 (scripts/)。
"""

import unittest

import torch
import torch.nn.functional as F

from stm import STM, STMConfig


def encode(waveform):
    """玩具"说话人编码器"：4 个统计量拼成向量后 L2 归一化，只用来测机制。"""
    return F.normalize(
        torch.stack(
            [
                waveform.mean(),
                waveform.square().mean(),
                (waveform[1:] - waveform[:-1]).square().mean(),
                waveform.abs().mean(),
            ]
        ),
        dim=0,
    )


class CoreSelfCheck(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        time = torch.arange(4096) / 16000
        cls.waveform = 0.2 * torch.sin(2 * torch.pi * 220 * time)
        cls.bank = {
            f"p{index}": F.normalize(torch.tensor([1.0, index + 1.0, 0.1, 0.5]), dim=0)
            for index in range(8)
        }

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.original_threads)

    def stm(self, **config):
        return STM(encode, STMConfig(**config))

    # ---- TODO 1 / TODO 2 ----
    def test_prepare_shapes_and_bounds(self):
        stm = self.stm()
        log_mag, phase, lower, upper = stm._prepare(self.waveform, 16000)
        frames = self.waveform.numel() // 256 + 1
        for tensor in (log_mag, phase, lower, upper):
            self.assertEqual(tuple(tensor.shape), (257, frames))
        self.assertTrue(torch.isfinite(log_mag).all())
        self.assertTrue((lower <= upper).all())
        # 可听频点：下界 -0.15、上界恒为 +0.15
        # 不可听频点：下界 -4，上界是到掩蔽阈值的距离 (>= 0，静音处可以很大，贴着阈值下方则可以很小)
        audible = lower > -2.0
        inaudible = ~audible
        self.assertTrue(audible.any() and inaudible.any())
        self.assertGreaterEqual(upper.min().item(), 0.0)
        self.assertTrue(torch.allclose(upper[audible], torch.full_like(upper[audible], 0.15), atol=1e-6))
        self.assertTrue(torch.all(lower[inaudible] <= -4.0 + 1e-6))
        self.assertTrue(torch.allclose(lower[audible], torch.full_like(lower[audible], -0.15), atol=1e-6))

    def test_zero_delta_roundtrip(self):
        stm = self.stm()
        log_mag, phase, _, _ = stm._prepare(self.waveform, 16000)
        rebuilt = stm._reconstruct(log_mag, phase, torch.zeros_like(log_mag), self.waveform.numel())
        self.assertEqual(tuple(rebuilt.shape), tuple(self.waveform.shape))
        # 注意：对数幅度是 log10(|X| + 1e-5)，那个 1e-5 的底会让重建结果带上约 -80 dB 的白噪底
        # (峰值误差约 2e-4)，所以容差取 1e-3，而不是要求逐点相等
        self.assertTrue(torch.allclose(rebuilt.cpu(), self.waveform, atol=1e-3))
        self.assertLess((rebuilt.cpu() - self.waveform).pow(2).mean().sqrt().item(), 1e-4)

    def test_reconstruct_keeps_gradient_to_delta(self):
        stm = self.stm()
        log_mag, phase, _, _ = stm._prepare(self.waveform, 16000)
        delta = torch.zeros_like(log_mag, requires_grad=True)
        rebuilt = stm._reconstruct(log_mag, phase, delta, self.waveform.numel())
        rebuilt.square().sum().backward()
        self.assertIsNotNone(delta.grad)
        self.assertTrue(torch.isfinite(delta.grad).all())

    # ---- TODO 3 ----
    def test_target_is_fifth_farthest(self):
        stm = self.stm(iterations=4)
        original = encode(self.waveform)
        expected = sorted(
            self.bank, key=lambda k: F.mse_loss(self.bank[k], original).item(), reverse=True
        )[5]
        from_bank = stm.protect(self.waveform, sample_rate=16000, referral_bank=self.bank)
        explicit = stm.protect(
            self.waveform, sample_rate=16000, target_embedding=self.bank[expected]
        )
        self.assertEqual(from_bank.target_speaker, expected)
        self.assertIsNone(explicit.target_speaker)
        self.assertTrue(torch.equal(from_bank.waveform, explicit.waveform))

    # ---- TODO 4 / TODO 5 ----
    def test_default_updates_are_finite_and_feasible(self):
        result = self.stm().protect(self.waveform, sample_rate=16000, referral_bank=self.bank)
        self.assertEqual(result.waveform.shape, self.waveform.shape)
        self.assertTrue(torch.isfinite(result.waveform).all())
        self.assertTrue((result.perturbation >= result.lower_bound).all())
        self.assertTrue((result.perturbation <= result.upper_bound).all())
        self.assertFalse(result.waveform.requires_grad)

    def test_repeatable_without_touching_input_bank_or_global_rng(self):
        before_rng = torch.get_rng_state().clone()
        before_wave = self.waveform.clone()
        before_bank = {k: v.clone() for k, v in self.bank.items()}
        stm = self.stm(iterations=4)
        first = stm.protect(self.waveform, sample_rate=16000, referral_bank=self.bank)
        second = stm.protect(self.waveform, sample_rate=16000, referral_bank=self.bank)
        self.assertTrue(torch.equal(first.waveform, second.waveform))
        self.assertTrue(torch.equal(before_rng, torch.get_rng_state()))
        self.assertTrue(torch.equal(before_wave, self.waveform))
        self.assertTrue(all(torch.equal(v, self.bank[k]) for k, v in before_bank.items()))

    def test_detached_encoder_is_rejected(self):
        stm = STM(lambda wav: encode(wav).detach(), STMConfig(iterations=1))
        with self.assertRaisesRegex(ValueError, "detached"):
            stm.protect(self.waveform, sample_rate=16000, referral_bank=self.bank)

    def test_encoder_parameters_and_mode_are_preserved(self):
        model = torch.nn.Linear(4, 4, bias=False)
        model.train()
        stm = STM(lambda wav: model(encode(wav)), STMConfig(iterations=4))
        before = model.weight.detach().clone()
        stm.protect(
            self.waveform, sample_rate=16000, target_embedding=torch.ones(4)
        )
        self.assertIsNone(model.weight.grad)
        self.assertTrue(model.training)
        self.assertTrue(torch.equal(before, model.weight))

    def test_tv_disabled_accepts_short_input_and_ignores_lags(self):
        waveform = self.waveform[:512]
        results = []
        for lags in ((1, 2, 3, 4), (1000,)):
            result = self.stm(iterations=4, tv_weight=0, tv_lags=lags).protect(
                waveform, sample_rate=16000, referral_bank=self.bank
            )
            self.assertEqual(result.waveform.shape, waveform.shape)
            self.assertTrue((result.perturbation >= result.lower_bound).all())
            self.assertTrue((result.perturbation <= result.upper_bound).all())
            results.append(result)
        self.assertTrue(torch.equal(results[0].waveform, results[1].waveform))

    # ---- 脚手架自带的校验 ----
    def test_invalid_inputs_fail_explicitly(self):
        stm = self.stm(iterations=1)
        for invalid in (
            self.waveform.unsqueeze(0),
            self.waveform.double(),
            self.waveform[:100],
            torch.full((4096,), float("nan")),
            torch.full((4096,), 1.1),
        ):
            with self.subTest(shape=invalid.shape, dtype=invalid.dtype):
                with self.assertRaises(ValueError):
                    stm.protect(invalid, sample_rate=16000, referral_bank=self.bank)
        with self.assertRaisesRegex(ValueError, "exactly one"):
            stm.protect(self.waveform, sample_rate=16000)
        with self.assertRaisesRegex(ValueError, "requires"):
            stm.protect(self.waveform, sample_rate=16000, referral_bank={"p0": torch.ones(4)})


if __name__ == "__main__":
    unittest.main()
