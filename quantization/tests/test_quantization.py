"""The grouped quantizer on the real torchcfm UNet architecture (random weights, CPU). Skipped without torchcfm."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from quantization import core, packing
from quantization.config import QuantConfig, selected
from quantization.model import build, fp_velocity, load, noise_bank

try:
    from torchcfm.models.unet.unet import UNetModelWrapper
    READY = True
except ImportError:
    READY = False


def unet():
    torch.manual_seed(0)
    net = UNetModelWrapper(dim=(3, 32, 32), num_res_blocks=2, num_channels=128, channel_mult=[1, 2, 2, 2],
                           num_heads=4, num_head_channels=64, attention_resolutions='16',
                           dropout=0.1).eval().requires_grad_(False)
    for module in net.modules():          # the architecture zero-initializes residual and output layers
        if isinstance(module, (torch.nn.Conv2d, torch.nn.Conv1d)) and not bool(module.weight.any()):
            torch.nn.init.normal_(module.weight, std=0.05)
    return net


SMALL = dict(calib_samples=2, calib_steps=2, reservoir=256)


class BitPackingTests(unittest.TestCase):
    def test_round_trip_every_width(self):
        rng = np.random.default_rng(0)
        for bits in range(2, 9):
            codes = rng.integers(0, 2 ** bits, size=1001, dtype=np.uint8)
            buf = packing.pack_bits(codes, bits)
            self.assertEqual(len(buf), packing.packed_bytes(1001, bits))
            self.assertTrue(np.array_equal(packing.unpack_bits(buf, bits, 1001), codes))

    def test_code_that_does_not_fit_is_refused(self):
        with self.assertRaises(ValueError):
            packing.pack_bits(np.array([16], dtype=np.uint8), 4)


class CoreTests(unittest.TestCase):
    def test_symmetric_and_asymmetric_levels(self):
        w = torch.randn(8, 256)
        for sym, levels in ((True, 15), (False, 16)):
            cfg = QuantConfig(weight_bits=4, group_size=128, weight_symmetric=sym, weight_method='rtn')
            res = core.rtn(w, cfg)
            self.assertLessEqual(int(res['codes'].max()), levels - 1)
            for row in res['weight'].reshape(-1, 128):
                self.assertLessEqual(len(torch.unique(row)), levels)
            self.assertEqual(tuple(res['scale'].shape), (8, 2))

    def test_mse_clip_is_not_worse_than_max(self):
        w = torch.distributions.StudentT(3).sample((64, 512))
        e = {c: float(((core.rtn(w, QuantConfig(weight_method='rtn', weight_clip=c))['weight'] - w) ** 2).mean())
             for c in ('max', 'mse')}
        self.assertLessEqual(e['mse'], e['max'])

    def test_gptq_lowers_output_error_against_rtn(self):
        torch.manual_seed(1)
        x = torch.randn(2000, 256) @ torch.randn(256, 256) * 0.1          # correlated inputs
        H = x.T @ x / len(x)
        w = torch.randn(32, 256)
        out = lambda q: float((((q - w) @ H) * (q - w)).sum())
        for g in (None, 128):
            cfg = QuantConfig(weight_bits=3, group_size=g)
            self.assertLess(out(core.gptq(w, H, cfg)['weight']), out(core.rtn(w, cfg)['weight']))
        cfg = QuantConfig(weight_bits=3, group_size=128, gptq_act_order=True)
        self.assertLess(out(core.gptq(w, H, cfg)['weight']), out(core.rtn(w, cfg)['weight']))

    def test_gptq_weights_decode_from_their_codes(self):
        x = torch.randn(500, 256)
        w = torch.randn(16, 256)
        for sym in (True, False):
            res = core.gptq(w, x.T @ x / 500, QuantConfig(weight_bits=4, group_size=128, weight_symmetric=sym))
            z = res['zero'].float().repeat_interleave(128, 1)
            s = res['scale'].float().repeat_interleave(128, 1)
            self.assertTrue(torch.equal(core.decode(res['codes'].float(), s, z), res['weight']))

    def test_activation_quantizer_uses_the_time_bin(self):
        timer = core.Bin(2)
        act = core.ActQuant(8, False, 2, timer, reservoir=10_000)
        act.mode = 'observe'
        for j, scale in ((0, 1.0), (1, 10.0)):
            timer.index = j
            act(torch.randn(10_000) * scale)
        act.finish('minmax')
        self.assertGreater(float(act.scale[1]), 5 * float(act.scale[0]))

    def test_config_round_trip(self):
        cfg = QuantConfig(weight_bits=5, keep=['x'], act_time_bins=4, scope='all')
        self.assertEqual(QuantConfig.from_json(cfg.to_json()), cfg)
        with self.assertRaises(ValueError):
            QuantConfig.from_json({'weight_bitz': 4})

    def test_time_bin_boundaries_50_steps(self):
        for nbins in (1, 4, 10, 50):
            timer = core.Bin(nbins)
            act = core.ActQuant(8, False, nbins, timer, reservoir=64)
            act.mode = 'observe'
            for k in range(50):
                timer.set(k * (1.0 / 50))
                act(torch.randn(256))
            stats = act.finish('minmax')
            self.assertEqual(len(stats), nbins)
            self.assertTrue(bool((act.scale > 0).all()))


@unittest.skipUnless(READY, 'torchcfm is required')
class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fp = unet()
        cls.before = {k: v.clone() for k, v in cls.fp.state_dict().items()}
        cls.cfg = QuantConfig(weight_bits=4, group_size=128, act_bits=8, act_time_bins=2, **SMALL)
        cls.q = build(cls.fp, cls.cfg, 'cpu', batch=2, hessian_batch=2, log=lambda *_: None)
        cls.noise = noise_bank(2, 0)

    def test_full_precision_model_is_left_unchanged(self):
        after = self.fp.state_dict()
        self.assertTrue(all(torch.equal(after[k], v) for k, v in self.before.items()))

    def test_scope_presets(self):
        convs = [n for n, m in self.fp.named_modules() if isinstance(m, torch.nn.Conv2d)]
        self.assertEqual(len(selected(self.fp, QuantConfig(scope='convs'))), len(convs) - 2)
        self.assertEqual(len(selected(self.fp, QuantConfig(scope='convs+attn'))), len(convs) - 2 + 12)
        self.assertEqual(len(selected(self.fp, QuantConfig(scope='all'))), len(convs) - 2 + 12 + 24)
        keep = selected(self.fp, QuantConfig())[:3]
        self.assertEqual(len(selected(self.fp, QuantConfig(keep=keep))), len(convs) - 5)
        with self.assertRaises(ValueError):
            selected(self.fp, QuantConfig(keep=['no.such.layer']))

    def test_codes_in_range_and_weights_decoded(self):
        layers = self.q.layers()
        self.assertEqual(set(layers), set(self.q.packed))
        for name in list(layers)[:6]:
            p = self.q.packed[name]
            self.assertLessEqual(int(p['codes'].max()), 14)
            w = layers[name].inner.weight.reshape(p['codes'].shape[0], -1)
            self.assertLessEqual(max(len(torch.unique(r)) for r in w.reshape(-1, 128)), 15)

    def test_quantized_model_differs_and_passes_gradients(self):
        x = self.noise.clone().requires_grad_(True)
        v_q = self.q.velocity(x, 0.7)
        self.assertFalse(torch.allclose(v_q, fp_velocity(self.fp)(x, 0.7), atol=1e-4))
        v_q.sum().backward()
        self.assertGreater(float(x.grad.abs().sum()), 0)
        self.assertTrue(all(p.grad is None for p in self.q.parameters()))

    def test_packed_file_round_trip_is_exact(self):
        with tempfile.TemporaryDirectory() as d:
            info = self.q.save(Path(d) / 'q.qfm')
            r = load(self.fp, Path(d) / 'q.qfm', 'cpu')
            a, b = self.q.net.state_dict(), r.net.state_dict()
            self.assertEqual(set(a), set(b))
            self.assertTrue(all(torch.equal(a[k], b[k]) for k in a))
            for t in (0.1, 0.9):
                self.assertTrue(torch.equal(self.q.velocity(self.noise, t), r.velocity(self.noise, t)))
            man = self.q.manifest()
            self.assertGreaterEqual(info['measured_bytes'], man['totals']['theoretical_bytes'])
            self.assertLess(info['measured_bytes'] - man['totals']['theoretical_bytes'], info['header_bytes'] + 1000)

    def test_manifest_totals_add_up(self):
        man = self.q.manifest()
        t = man['totals']
        self.assertEqual(t['weight_params'], sum(r['weights'] for r in man['layers']))
        self.assertEqual(t['bits'], sum(r['stored_bits'] for r in man['layers']) + 32 * t['norm_params_fp32'])
        self.assertEqual(t['parameters'], sum(p.numel() for p in self.fp.parameters()))
        self.assertEqual(t['quantized_weight_params'], sum(p['codes'].numel() for p in self.q.packed.values()))
        q = [r for r in man['layers'] if 'reason' not in r]
        self.assertAlmostEqual(q[0]['bits_per_weight'], 4 + 16 / 128)

    def test_build_is_deterministic_and_ignores_the_caller_batch(self):
        cfg = QuantConfig(weight_bits=4, weight_method='rtn', act_bits=8, calib_samples=4, calib_steps=2,
                          calib_batch=2, reservoir=64)
        a = build(self.fp, cfg, 'cpu', batch=1, log=lambda *_: None)
        b = build(self.fp, cfg, 'cpu', batch=4, log=lambda *_: None)
        sa, sb = a.net.state_dict(), b.net.state_dict()
        self.assertTrue(all(torch.equal(sa[k], sb[k]) for k in sa))

    def test_layer_overrides_validation(self):
        with self.assertRaises(ValueError):
            QuantConfig(layer_overrides={'a': {'act_bitz': 8}})
        for bits in (1, 17):
            with self.assertRaises(ValueError):
                QuantConfig(layer_overrides={'a': {'act_bits': bits}})
        with self.assertRaises(ValueError):
            QuantConfig(layer_overrides={'a': {'act_time_bins': 0}})
        with self.assertRaises(ValueError):
            selected(self.fp, QuantConfig(layer_overrides={'no.such.layer': {'act_time_bins': 4}}))
        name = selected(self.fp, QuantConfig())[0]
        cfg = QuantConfig(layer_overrides={name: {'act_time_bins': 4, 'act_bits': 12}})
        self.assertEqual(QuantConfig.from_json(cfg.to_json()), cfg)
        legacy = QuantConfig().to_json()
        del legacy['layer_overrides']
        self.assertEqual(QuantConfig.from_json(legacy).layer_overrides, {})

    def test_layer_overrides_build_pack_and_accounting(self):
        names = selected(self.fp, QuantConfig())[:3]
        overrides = {names[0]: {'act_time_bins': 4}, names[1]: {'act_bits': None},
                     names[2]: {'act_bits': 12, 'act_range': 'percentile'}}
        cfg = QuantConfig(act_bits=8, act_time_bins=1, layer_overrides=overrides, calib_samples=2, calib_steps=4,
                          reservoir=256)
        q = build(self.fp, cfg, 'cpu', batch=2, hessian_batch=2, log=lambda *_: None)
        with tempfile.TemporaryDirectory() as d:
            q.save(Path(d) / 'q.qfm')
            r = load(self.fp, Path(d) / 'q.qfm', 'cpu')
            a, b = q.net.state_dict(), r.net.state_dict()
            self.assertEqual(set(a), set(b))
            self.assertTrue(all(torch.equal(a[k], b[k]) for k in a))
            for t in (0.1, 0.5, 0.9):
                self.assertTrue(torch.equal(q.velocity(self.noise, t), r.velocity(self.noise, t)))
        man = q.manifest()
        rows = {row['layer']: row for row in man['layers']}
        self.assertEqual((rows[names[0]]['act_time_bins'], rows[names[0]]['act_bits'], rows[names[0]]['act_param_bits']),
                         (4, 8, 160))
        self.assertEqual(rows[names[1]]['act_bits'], 32)
        self.assertNotIn('act_param_bits', rows[names[1]])
        self.assertEqual((rows[names[2]]['act_bits'], rows[names[2]]['act_time_bins'], rows[names[2]]['act_param_bits']),
                         (12, 1, 48))
        t = man['totals']
        self.assertEqual(t['bits'], sum(row['stored_bits'] for row in man['layers']) + 32 * t['norm_params_fp32'])

    def test_high_bits_are_close_to_identity(self):
        cfg = QuantConfig(weight_bits=8, weight_method='rtn', group_size=None, weight_clip='max', act_bits=None, **SMALL)
        q = build(self.fp, cfg, 'cpu', batch=2, log=lambda *_: None)
        fp_modules = dict(self.fp.named_modules())
        for name, layer in q.layers().items():                  # every weight within half a step of the original
            w = fp_modules[name].weight.reshape(layer.inner.weight.shape[0], -1)
            step = q.packed[name]['scale'].float()
            self.assertTrue(bool(((layer.inner.weight.reshape_as(w) - w).abs() <= step / 2 + 1e-7).all()))
        v_fp, v_q = fp_velocity(self.fp)(self.noise, 0.5), q.velocity(self.noise, 0.5)
        w4 = build(self.fp, QuantConfig(weight_bits=4, weight_method='rtn', group_size=None, weight_clip='max',
                                        act_bits=None, **SMALL), 'cpu', batch=2).velocity(self.noise, 0.5)
        rel = lambda v: float((v - v_fp).norm() / v_fp.norm())
        self.assertLess(rel(v_q), 0.05)
        self.assertLess(rel(v_q), rel(w4) / 8)                 # 4 extra bits: error shrinks by about 16x
        nothing = build(self.fp, QuantConfig(weight_bits=None, act_bits=None, **SMALL), 'cpu', batch=2)
        self.assertTrue(torch.equal(nothing.velocity(self.noise, 0.5), v_fp))


if __name__ == '__main__':
    unittest.main()
