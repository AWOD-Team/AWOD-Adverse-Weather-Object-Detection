"""GDIP regressions; no dataset or detector download required."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from core.dehaze import GDIPDehazer, GatedDIP
from core.dehaze.gdip import GATE_NAMES, _per_image_minmax


class GDIPTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    @torch.no_grad()
    def test_presets_and_identity_bias(self):
        for preset in ("light", "paper"):
            model = GatedDIP(preset).eval()
            for h, w in ((128, 128), (448, 448), (480, 640)):
                with self.subTest(preset=preset, size=(h, w)):
                    x = torch.rand(1, 3, h, w)
                    y, gates, params = model.forward_with_details(x)
                    self.assertEqual(x.shape, y.shape)
                    self.assertTrue(((0 <= y) & (y <= 1)).all())
                    self.assertLess((x - y).abs().mean(), 0.05)
                    self.assertEqual(sum(v.size(1) for v in params.values()), 15)
                    target = torch.full((1, 7), 0.05)
                    target[0, GATE_NAMES.index("identity")] = 0.9
                    torch.testing.assert_close(gates, target)

    @torch.no_grad()
    def test_batch_independence_and_determinism(self):
        model = GatedDIP(encoder_input_size=64, identity_init=False).eval()
        x = torch.rand(4, 3, 37, 51)
        x[0] = x[0] * 0.2 + 0.6
        y, gates = model(x)
        single, gate = model(x[:1])
        torch.testing.assert_close(single, y[:1], atol=2e-6, rtol=1e-5)
        torch.testing.assert_close(gate, gates[:1])
        self.assertTrue(torch.equal(y, model(x)[0]))

    def test_constants_and_tiny_inputs(self):
        x = torch.tensor([0., 0.5, 1.]).view(3, 1, 1, 1).expand(3, 3, 2, 4)
        self.assertTrue(torch.equal(x, _per_image_minmax(x)))
        model = GatedDIP(encoder_input_size=32, dark_channel_win=15, neutral_airlight=True)
        y, _ = model(x)
        self.assertTrue(torch.equal(x, y))
        y.sum().backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_nonfinite_inputs_are_sanitized(self):
        # Ultralytics warmup feeds torch.empty(); its NaN/garbage values must not fault.
        x = torch.tensor([float("nan"), float("inf"), float("-inf")]).view(3, 1, 1, 1).expand(3, 3, 2, 4)
        model = GatedDIP(encoder_input_size=32).eval()
        y, _ = model(x)
        self.assertTrue(torch.isfinite(y).all())

    def check_gradients(self, device):
        model = GatedDIP(encoder_input_size=64).to(device)
        x = torch.rand(2, 3, 48, 64, device=device)
        with torch.autocast(device_type=device):
            y, _ = model(x)
            self.assertEqual(y.dtype, torch.float32)
            loss = (y * torch.rand_like(y)).mean()
        loss.backward()
        for block in (model.encoder, model.gate, *model.heads.values()):
            grads = [p.grad for p in block.parameters()]
            self.assertTrue(all(g is not None and torch.isfinite(g).all() for g in grads))
            self.assertTrue(any(g.abs().sum().item() > 0 for g in grads))

    def test_cpu_gradients(self):
        self.check_gradients("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_amp_gradients(self):
        self.check_gradients("cuda")

    @torch.no_grad()
    def test_ablations(self):
        x = torch.rand(2, 3, 32, 32)
        for options in (dict(use_gates=False), dict(normalize_branches=False), dict(hard_gate=True)):
            model = GatedDIP(encoder_input_size=32, **options)
            y, gates = model(x)
            self.assertTrue(torch.isfinite(y).all())
            if not model.use_gates:
                self.assertTrue((gates == 1).all())
            if model.hard_gate:
                self.assertTrue((gates.sum(1) == 1).all())
                torch.testing.assert_close(y, _per_image_minmax(x))

    def test_adapter_and_checkpoint(self):
        rgb = np.random.default_rng(0).integers(256, size=(29, 47, 3), dtype=np.uint8)
        adapter = GDIPDehazer(encoder_input_size=32)
        out = adapter.dehaze(rgb)
        self.assertEqual(out.shape, rgb.shape)
        self.assertEqual(out.dtype, np.uint8)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "gdip.pt"
            torch.save(adapter.model.state_dict(), path)
            other = GDIPDehazer(path, encoder_input_size=32, color_order="BGR")
            np.testing.assert_array_equal(other.dehaze(rgb[..., ::-1]), out[..., ::-1])
        with self.assertRaises(ValueError):
            adapter.dehaze(rgb.astype(np.float32))
