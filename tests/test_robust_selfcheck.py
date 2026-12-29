"""两处改进 (stm/robust.py) 的机制自检，用玩具编码器代替真实模型，与 tests/test_core_selfcheck.py 的做法相同。

运行：python -m unittest tests.test_robust_selfcheck -v

全部通过只说明"机制对了"：每一步确实把干净波形和混响波形都送进了编码器、混响这一步梯度能传回扰动、
输出仍然在可行域里、多编码器时每个编码器每一步都被用到、第二个编码器的权重为 0 时确实不起作用、
两处合在一起时每个编码器每一步都看到两种波形。效果要用真实编码器来看 (README 2.10 节)。
"""

import unittest

import torch
import torch.nn.functional as F

from stm.robust import CombinedConfig, CombinedSTM, MultiConfig, MultiSTM, RobustConfig, RobustSTM, common_speakers, guard_edges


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


def encode_other(waveform):
    """第二个玩具编码器：统计量不同，嵌入空间也就不同。"""
    spectrum = torch.fft.rfft(waveform).abs()
    return F.normalize(torch.stack([waveform.max(), -waveform.min(), spectrum[:16].mean(), spectrum[16:].mean()]), dim=0)


def recording(encoder, seen: list):
    def wrapper(waveform):
        seen.append(waveform.detach().clone())
        return encoder(waveform)

    return wrapper


class RobustSelfCheck(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        generator = torch.Generator().manual_seed(7)
        time = torch.arange(8192) / 16000
        cls.waveform = 0.2 * torch.sin(2 * torch.pi * 220 * time) + 0.05 * torch.randn(8192, generator=generator)
        cls.bank = {f"p{index}": F.normalize(torch.tensor([1.0, index + 1.0, 0.1, 0.5]), dim=0) for index in range(8)}
        cls.bank_other = {f"p{index}": F.normalize(torch.tensor([0.3, 1.0, index + 2.0, 0.7]), dim=0) for index in range(8)}

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.original_threads)

    def test_output_stays_in_the_feasible_domain(self):
        stm = RobustSTM(encode, RobustConfig(iterations=6))
        result = stm.protect(self.waveform, sample_rate=16000, referral_bank=self.bank)
        delta = result.perturbation
        self.assertTrue(torch.isfinite(delta).all())
        self.assertLessEqual(float((delta - result.upper_bound).max()), 1e-5)
        self.assertGreaterEqual(float((delta - result.lower_bound).min()), -1e-5)
        self.assertEqual(result.waveform.numel(), self.waveform.numel())

    def paper_target(self, embedding, bank) -> str:
        """论文的选目标规则，写法与 tests/test_core_selfcheck.py 相同：参考库里按 MSE 距离从大到小排的第 6 个。"""
        return sorted(bank, key=lambda name: F.mse_loss(bank[name], embedding).item(), reverse=True)[5]

    def test_target_follows_the_paper_rule(self):
        self.assertEqual(RobustSTM(encode, RobustConfig(iterations=1)).protect(self.waveform, sample_rate=16000, referral_bank=self.bank).target_speaker,
                         self.paper_target(encode(self.waveform), self.bank))

    def test_every_step_sees_the_clean_and_a_reverberated_waveform(self):
        seen: list = []
        steps = 4
        stm = RobustSTM(recording(encode, seen), RobustConfig(iterations=steps))
        stm.protect(self.waveform, sample_rate=16000, referral_bank=self.bank)
        self.assertEqual(len(seen), 1 + 2 * steps)                 # 选目标时原始波形过了一次，之后每步两个波形
        for step in range(steps):
            clean, reverberated = seen[1 + 2 * step], seen[2 + 2 * step]
            self.assertEqual(clean.shape, reverberated.shape)
            self.assertFalse(torch.allclose(clean, reverberated))  # 第二个是加了混响的，不是同一个波形

    def test_augmentation_keeps_energy_and_passes_gradient(self):
        stm = RobustSTM(encode, RobustConfig())
        source = torch.randn(8192, generator=torch.Generator().manual_seed(3)).requires_grad_(True)   # 白噪声：能量分布在所有频率上
        outputs = [stm._augment(source, torch.Generator().manual_seed(seed)) for seed in (1, 2, 3, 4, 5)]
        ratios = []
        for output in outputs:
            self.assertEqual(output.shape, source.shape)
            ratios.append(float(output.detach().square().mean() / source.detach().square().mean()))
            output.square().sum().backward()
        self.assertTrue(all(0.6 < ratio < 1.5 for ratio in ratios), ratios)   # 卷积之后总能量不变 (脉冲响应的能量是 2，再除以 sqrt(2))
        self.assertTrue(0.8 < sum(ratios) / len(ratios) < 1.25, ratios)
        self.assertIsNotNone(source.grad)
        self.assertGreater(float(source.grad.abs().sum()), 0.0)    # 混响是可微的：梯度能传回扰动
        self.assertFalse(torch.allclose(outputs[0], outputs[1]))   # 每一步的混响都不一样

    def test_reverberation_time_follows_the_configured_range(self):
        impulse = torch.zeros(8000)
        impulse[0] = 1.0                                            # 输入一个单位脉冲，输出就是这段混响的脉冲响应

        def taps(stm, seed) -> int:
            return int((stm._augment(impulse, torch.Generator().manual_seed(seed)).abs() > 1e-6).sum())   # 数值上的 ~1e-9 不算

        fixed = RobustSTM(encode, RobustConfig(t60_range=(0.2, 0.2)))
        self.assertLessEqual(abs(taps(fixed, 0) - (1 + int(0.2 * 16000))), 30)   # 直达声 1 个采样点 + 0.2 秒的尾巴 (尾巴末端小于阈值的不算)
        varied = RobustSTM(encode, RobustConfig(t60_range=(0.1, 0.5)))
        lengths = [taps(varied, seed) for seed in range(6)]
        self.assertTrue(all(1 + 1600 - 30 <= length <= 1 + 8000 for length in lengths), lengths)
        self.assertGreater(len(set(lengths)), 1)                   # 每一步的混响时间在范围里随机取

    def test_multi_encoder_uses_every_encoder_and_stays_feasible(self):
        seen_first: list = []
        seen_second: list = []
        steps = 4
        stm = MultiSTM([recording(encode, seen_first), recording(encode_other, seen_second)], [self.bank, self.bank_other], MultiConfig(iterations=steps))
        result = stm.protect(self.waveform, sample_rate=16000, referral_bank=self.bank)
        self.assertEqual(len(seen_first), 1 + steps)               # 第一个编码器：选目标一次 + 每步一次
        self.assertEqual(len(seen_second), steps)                  # 第二个编码器：每步一次
        self.assertEqual(result.target_speaker, self.paper_target(encode(self.waveform), self.bank))   # 目标在第一个编码器的空间里选
        self.assertTrue(torch.isfinite(result.perturbation).all())
        self.assertLessEqual(float((result.perturbation - result.upper_bound).max()), 1e-5)
        self.assertGreaterEqual(float((result.perturbation - result.lower_bound).min()), -1e-5)

    def test_multi_encoder_rejects_mismatched_inputs(self):
        with self.assertRaises(ValueError):                        # 至少要两个编码器，每个编码器一份参考库
            MultiSTM([encode], [self.bank])
        with self.assertRaises(ValueError):
            MultiSTM([encode, encode_other], [self.bank])
        with self.assertRaises(ValueError):                       # 两个参考库覆盖的说话人不一样
            MultiSTM([encode, encode_other], [self.bank, {**self.bank_other, "p999": self.bank_other["p0"]}])

    def test_banks_keep_only_the_common_speakers(self):
        wider = {**self.bank, "p900": self.bank["p0"], "p901": self.bank["p1"]}   # 例如部署包：FreeVC 的参考库是完整数据的，清单只是样例数据
        first, second = common_speakers(wider, self.bank_other)
        self.assertEqual((set(first), set(second)), (set(self.bank), set(self.bank_other)))
        self.assertTrue(torch.equal(first["p1"], wider["p1"]))        # 留下的向量原样不动
        self.assertIs(common_speakers(self.bank, self.bank_other)[0], self.bank)   # 本来就一致时原样返回
        with self.assertRaises(ValueError):                          # 没有共同的说话人
            common_speakers(self.bank, {"p999": self.bank_other["p0"]})

    def test_combined_sends_both_waveforms_to_every_encoder(self):
        seen_first: list = []
        seen_second: list = []
        steps = 3
        stm = CombinedSTM([recording(encode, seen_first), recording(encode_other, seen_second)], [self.bank, self.bank_other],
                          CombinedConfig(iterations=steps))
        result = stm.protect(self.waveform, sample_rate=16000, referral_bank=self.bank)
        self.assertEqual(len(seen_first), 1 + 2 * steps)             # 第一个编码器：选目标一次 + 每步两个波形
        self.assertEqual(len(seen_second), 2 * steps)                # 第二个编码器：每步两个波形
        for step in range(steps):
            self.assertTrue(torch.allclose(seen_first[1 + 2 * step], seen_second[2 * step]))       # 两个编码器看到的是同一段干净波形
            self.assertTrue(torch.allclose(seen_first[2 + 2 * step], seen_second[1 + 2 * step]))   # 也是同一段混响波形
            self.assertFalse(torch.allclose(seen_first[1 + 2 * step], seen_first[2 + 2 * step]))
        self.assertEqual(result.target_speaker, self.paper_target(encode(self.waveform), self.bank))   # 目标仍在第一个编码器的空间里选
        self.assertLessEqual(float((result.perturbation - result.upper_bound).max()), 1e-5)
        self.assertGreaterEqual(float((result.perturbation - result.lower_bound).min()), -1e-5)

    def test_second_weight_zero_means_the_second_encoder_is_ignored(self):
        def perturbation(config, bank_other):
            stm = MultiSTM([encode, encode_other], [self.bank, bank_other], config)
            return stm.protect(self.waveform, sample_rate=16000, referral_bank=self.bank).perturbation

        turned = {name: F.normalize(vector + 0.5, dim=0) for name, vector in self.bank_other.items()}   # 第二个空间里的目标换了一个方向
        self.assertTrue(torch.allclose(perturbation(MultiConfig(iterations=4, second_weight=0.0), self.bank_other),
                                       perturbation(MultiConfig(iterations=4, second_weight=0.0), turned)))
        self.assertFalse(torch.allclose(perturbation(MultiConfig(iterations=4), self.bank_other),
                                        perturbation(MultiConfig(iterations=4), turned)))   # 权重是 1 时，第二个编码器的目标会影响结果

    def test_edge_guard_only_touches_the_first_and_last_samples(self):
        waveform = torch.linspace(-0.3, 0.4, 4000)
        protected = waveform + 0.05 * torch.randn(4000, generator=torch.Generator().manual_seed(1))
        protected[-5:] += 10.0                                             # 逆 STFT 的边界效应：最后几个采样点远超满刻度
        protected[:3] -= 8.0
        guarded = guard_edges(waveform, protected)
        self.assertLess(float(guarded.abs().max()), 1.0)
        self.assertTrue(torch.equal(guarded[:256], waveform[:256]))        # 首尾 16 毫秒就是原始波形
        self.assertTrue(torch.equal(guarded[-256:], waveform[-256:]))
        self.assertTrue(torch.equal(guarded[256:-256], protected[256:-256]))   # 中间部分一个采样点都不动
        self.assertTrue(torch.equal(guard_edges(waveform, protected, 0), protected))   # 关掉就是原样返回


if __name__ == "__main__":
    unittest.main()
