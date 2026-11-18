"""The stand-in quantizer on the real torchcfm UNet architecture (random weights, CPU). Skipped without torchcfm."""
from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import corrections as C
from corrections.standins import fake_quant, torchcfm_cifar as tc

try:
    from torchcfm.models.unet.unet import UNetModelWrapper
    READY = True
except ImportError:
    READY = False


@unittest.skipUnless(READY, 'torchcfm is required')
class StandInTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        cls.fp = UNetModelWrapper(dim=tc.SHAPE, num_res_blocks=2, num_channels=128, channel_mult=[1, 2, 2, 2],
                                  num_heads=4, num_head_channels=64, attention_resolutions='16',
                                  dropout=0.1).eval().requires_grad_(False)
        for module in cls.fp.modules():          # the architecture zero-initializes residual and output layers
            if isinstance(module, (torch.nn.Conv2d, torch.nn.Conv1d)) and not bool(module.weight.any()):
                torch.nn.init.normal_(module.weight, std=0.05)
        cls.before = {k: v.clone() for k, v in cls.fp.state_dict().items()}
        cls.q = fake_quant.quantize(cls.fp, 4, 8)
        cls.noise = C.noise_bank(2, tc.SHAPE, 0)
        cls.report = fake_quant.calibrate(cls.q, tc.velocity(cls.q), cls.noise, 2, 2, 'cpu')

    def test_full_precision_model_is_left_unchanged(self):
        after = self.fp.state_dict()
        self.assertTrue(all(torch.equal(after[k], v) for k, v in self.before.items()))

    def test_layer_scope_and_weight_levels(self):
        layers = fake_quant.quantized_layers(self.q)
        convs = [m for m in self.fp.modules() if isinstance(m, torch.nn.Conv2d)]
        self.assertEqual(len(layers), len(convs) - 2)                   # stem and output convolution excluded
        for layer in layers[:5]:
            w = layer.conv.weight
            levels = max(len(torch.unique(w[c])) for c in range(w.shape[0]))
            self.assertLessEqual(levels, 15)                            # symmetric 4-bit: -7..7
        self.assertEqual(self.report['quantized_parameters'], sum(l.conv.weight.numel() for l in layers))
        self.assertLess(self.report['theoretical_packed_bytes'], self.report['full_precision_bytes'] / 3)

    def test_quantized_model_differs_and_passes_gradients(self):
        x = self.noise.clone().requires_grad_(True)
        v_q = tc.velocity(self.q)(x, 0.5)
        v_fp = tc.velocity(self.fp)(x, 0.5)
        self.assertFalse(torch.allclose(v_q, v_fp, atol=1e-4))
        v_q.sum().backward()
        self.assertGreater(float(x.grad.abs().sum()), 0)                 # straight-through activation rounding

    def test_uncalibrated_activations_are_refused(self):
        fresh = fake_quant.quantize(self.fp, 4, 8)
        with self.assertRaises(RuntimeError):
            tc.velocity(fresh)(self.noise, 0.5)

    def test_uint8_conversion_is_the_common_post_processing(self):
        x = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0]).view(1, 1, 1, 5).expand(1, 3, 1, 5)
        self.assertEqual(tc.to_uint8(x)[0, 0, :, 0].tolist(), [0, 0, 128, 255, 255])


if __name__ == '__main__':
    unittest.main()
