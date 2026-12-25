"""AWOD implementation of GDIP (Kalwar et al., ICRA 2023).

Reference: https://github.com/Gatedip/GDIP-Yolo/tree/main/model
Train on RGB tensors in [0, 1]: enhanced, gates = gdip(batch["img"]).
Pass enhanced to the detector without detaching it. Keep GDIP weights in
float32 under AMP. Save gdip.state_dict() separately for GDIPDehazer.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as F


GATE_NAMES = ("wb", "gamma", "identity", "sharpening", "defog", "contrast", "tone")


def _tanh01(x: Tensor) -> Tensor:
    return 0.5 * (x.tanh() + 1)


def _tanh_range(x: Tensor, left: float, right: float) -> Tensor:
    return left + (right - left) * _tanh01(x)


def _per_image_minmax(x: Tensor, eps: float = 1e-6) -> Tensor:
    lo = x.amin((1, 2, 3), keepdim=True)
    span = x.amax((1, 2, 3), keepdim=True) - lo
    return torch.where(span < eps, x, (x - lo) / span.clamp_min(eps))


def _make_gaussian_kernel(kernel_size: int = 13, sigma: float = 2.0) -> Tensor:
    if kernel_size < 1 or kernel_size % 2 != 1 or not math.isfinite(sigma) or sigma <= 0:
        raise ValueError("Expected positive odd kernel_size and positive finite sigma")
    axis = torch.arange(kernel_size, dtype=torch.float32) - kernel_size // 2
    taps = torch.exp(-0.5 * (axis / sigma).square())
    taps = taps / taps.sum()
    return torch.outer(taps, taps).repeat(3, 1, 1, 1)


class GDIPVisionEncoder(nn.Module):
    """Image-level context, with the paper channel widths or a smaller AWOD preset."""

    def __init__(self, encoder_preset: str = "light", encoder_input_size: int = 256):
        super().__init__()
        presets = {"light": (16, 32, 64, 128, 128), "paper": (64, 128, 256, 512, 1024)}
        if encoder_preset not in presets or encoder_input_size < 31:
            raise ValueError("Expected light or paper and encoder_input_size >= 31")
        self.input_size = encoder_input_size
        channels = presets[encoder_preset]
        layers = []
        in_ch = 3
        for i, out_ch in enumerate(channels):
            layers.extend([nn.Conv2d(in_ch, out_ch, 3, padding=1), nn.ReLU(inplace=True)])
            if i < len(channels) - 1:
                layers.append(nn.AvgPool2d(3, stride=2))
            in_ch = out_ch
        self.features = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                      nn.Linear(in_ch, 256), nn.ReLU(inplace=True))

    def forward(self, x: Tensor) -> Tensor:
        resized = F.interpolate(x, size=(self.input_size, self.input_size),
                                mode="bilinear", align_corners=False)
        return self.features(resized)


class GatedDIP(nn.Module):
    """Seven RGB filters. Returns FP32 enhanced images and effective B x 7 gates.

    Identity initialization biases the mixture, but final contrast stretching
    still changes low-dynamic-range images. Hard selection is for evaluation.
    """

    GATE_NAMES = GATE_NAMES

    def __init__(self, encoder_preset: str = "light", encoder_input_size: int = 256,
                 *, dark_channel_win: int = 1, t0: float = 0.01,
                 neutral_airlight: bool = False, kernel_size: int = 13, sigma: float = 2.0,
                 use_gates: bool = True, normalize_branches: bool = True,
                 hard_gate: bool = False, identity_init: bool = True):
        super().__init__()
        if dark_channel_win < 1 or dark_channel_win % 2 != 1 or not 0 < t0 <= 1:
            raise ValueError("Expected a positive odd dark_channel_win and 0 < t0 <= 1")
        if hard_gate and not use_gates:
            raise ValueError("hard_gate requires use_gates")
        self.dark_channel_win = dark_channel_win
        self.t0 = t0
        self.neutral_airlight = neutral_airlight
        self.use_gates = use_gates
        self.normalize_branches = normalize_branches
        self.hard_gate = hard_gate
        self.encoder = GDIPVisionEncoder(encoder_preset, encoder_input_size)
        self.gate = nn.Linear(256, len(GATE_NAMES))
        self.heads = nn.ModuleDict({
            name: nn.Linear(256, count) for name, count in
            (("wb", 3), ("gamma", 1), ("sharpening", 1), ("defog", 1), ("contrast", 1), ("tone", 8))
        })
        self.register_buffer("gaussian", _make_gaussian_kernel(kernel_size, sigma))
        self.register_buffer("luma", torch.tensor([0.27, 0.67, 0.06]).view(1, 3, 1, 1))
        if identity_init:
            with torch.no_grad():
                target = torch.full_like(self.gate.bias, 0.05)
                target[GATE_NAMES.index("identity")] = 0.90
                self.gate.weight.zero_()
                self.gate.bias.copy_(torch.atanh(2 * (target - 0.01) / 0.99 - 1))

    def _apply(self, fn, recurse=True):
        """Keep master values even when a parent recursively casts the detector."""
        def keep_fp32(tensor):
            target = fn(tensor)
            if tensor.is_floating_point() and target.dtype != torch.float32:
                # Copy from the original, never from the rounded half tensor.
                return torch.empty_like(target, dtype=torch.float32).copy_(tensor)
            return target

        return super()._apply(keep_fp32, recurse=recurse)

    def _dark(self, x: Tensor) -> Tensor:
        dark = x.amin(dim=1, keepdim=True)
        k = self.dark_channel_win
        return dark if k == 1 else -F.max_pool2d(-dark, k, stride=1, padding=k // 2)

    def _airlight(self, x: Tensor) -> Tensor:
        dark = self._dark(x).flatten(2)
        k = max(1, dark.size(-1) // 1000)
        indices = dark.topk(k, dim=-1, sorted=False).indices
        pixels = x.flatten(2).gather(2, indices.expand(-1, 3, -1))
        air = pixels.mean(2, keepdim=True).unsqueeze(-1)
        if self.neutral_airlight:
            air = air.mean(1, keepdim=True)
        return air.clamp_min(1e-3)

    def _sharpen(self, x: Tensor, strength: Tensor) -> Tensor:
        pad = self.gaussian.size(-1) // 2
        mode = "reflect" if min(x.shape[-2:]) > pad else "replicate"
        blurred = F.conv2d(F.pad(x, (pad,) * 4, mode=mode), self.gaussian, groups=3)
        return x + strength * (x - blurred)

    @staticmethod
    def _tone(x: Tensor, slopes: Tensor) -> Tensor:
        # Interpolate the cumulative curve at each pixel without a Bx3xHxWx8 temporary.
        knots = F.pad(slopes.cumsum(1), (1, 0))
        knots = knots / knots[:, -1:]
        pos = x.flatten(1) * slopes.size(1)
        idx = pos.long().clamp_max(slopes.size(1) - 1)
        return torch.lerp(knots.gather(1, idx), knots.gather(1, idx + 1),
                          pos - idx).view_as(x)

    def _predict(self, latent: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        gates = _tanh_range(self.gate(latent), 0.01, 1.0)
        if not self.use_gates:
            gates = torch.ones_like(gates)
        elif self.hard_gate:
            gates = F.one_hot(gates.argmax(1), len(GATE_NAMES)).to(gates.dtype)
        raw = {key: head(latent) for key, head in self.heads.items()}
        wb = _tanh_range(raw["wb"], -0.5, 0.5).exp()
        log_max = math.log(2.5)
        return gates, {
            "wb": wb / (wb * self.luma.flatten()).sum(1, keepdim=True),
            "gamma": _tanh_range(raw["gamma"], -log_max, log_max).exp(),
            "sharpening": _tanh_range(raw["sharpening"], 0.1, 1.0),
            "defog": _tanh_range(raw["defog"], 0.1, 1.0),
            "contrast": raw["contrast"].tanh(),
            "tone": _tanh_range(raw["tone"], 0.5, 2.0),
        }

    def forward_with_details(self, x: Tensor) -> tuple[Tensor, Tensor, dict[str, Tensor]]:
        """Return image, effective gates and six physical parameter tensors (B, n)."""
        if x.ndim != 4 or x.size(1) != 3 or not x.is_floating_point() or x.numel() == 0:
            raise ValueError("Expected nonempty floating RGB BCHW input")
        with torch.autocast(device_type=x.device.type, enabled=False):
            # Ultralytics warms up with torch.empty(); sanitize non-finite garbage
            # before the tone curve's gather so the dummy forward cannot fault.
            x = torch.nan_to_num(x.float(), nan=0.0, posinf=1.0, neginf=0.0).clamp(0, 1)
            gates, params = self._predict(self.encoder(x))
            p = {name: value[:, :, None, None] for name, value in params.items()}

            def weighted(name: str, branch: Tensor) -> Tensor:
                if self.normalize_branches and name != "identity":
                    branch = _per_image_minmax(branch)
                return branch * gates[:, GATE_NAMES.index(name), None, None, None]

            out = weighted("identity", x)
            out = out + weighted("wb", x * p["wb"])
            out = out + weighted("gamma", x.clamp_min(1e-4).pow(p["gamma"]))
            out = out + weighted("sharpening", self._sharpen(x, p["sharpening"]))
            air = self._airlight(x)
            t = (1 - p["defog"] * self._dark(x / air)).clamp(self.t0, 1)
            out = out + weighted("defog", (x - air) / t + air)
            lum = (x * self.luma).sum(1, keepdim=True).clamp(0, 1)
            curve = 0.5 - 0.5 * torch.cos(math.pi * lum)
            contrast = torch.lerp(x, x * (curve / (lum + 1e-6)), p["contrast"])
            out = out + weighted("contrast", contrast)
            out = out + weighted("tone", self._tone(x, params["tone"]))
            out = _per_image_minmax(out).clamp(0, 1)
            # A flat frame has no spatial contrast. Avoid stretching WB rounding
            # errors or tiny channel differences into a saturated color cast.
            flat = (x.amax((2, 3), True) - x.amin((2, 3), True)).amax(1, True) < 1e-6
            return torch.where(flat, x, out), gates, params

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        enhanced, gates, _ = self.forward_with_details(x)
        return enhanced, gates


class GDIPDehazer:
    """AWODPipeline adapter. Use color_order='BGR' for OpenCV/Ultralytics arrays.

    Bundled checkpoints include their construction options. For a legacy
    state_dict pass the training options explicitly. No weights means untrained.
    """

    def __init__(self, weights: str | Path | None = None, *, device: str | torch.device = "cpu",
                 color_order: str = "RGB", **options):
        if color_order not in ("RGB", "BGR"):
            raise ValueError("color_order must be RGB or BGR")
        self.color_order = color_order
        state = None
        if weights is not None:
            state = torch.load(weights, map_location="cpu", weights_only=True)
            saved = state.get("gdip_kwargs", {})
            if any(saved[k] != v for k, v in options.items() if k in saved):
                raise ValueError("GDIP options conflict with the saved configuration")
            options = {**saved, **options}
        self.model = GatedDIP(**options)
        if state is not None:
            self.model.load_state_dict(state.get("state_dict", state))
        self.model.to(device).eval()

    @torch.inference_mode()
    def dehaze(self, img: np.ndarray) -> np.ndarray:
        if img.dtype != np.uint8 or img.ndim != 3 or img.shape[-1] != 3 or not img.size:
            raise ValueError("Expected nonempty HxWx3 uint8 image")
        rgb = img[..., ::-1] if self.color_order == "BGR" else img
        x = torch.from_numpy(np.ascontiguousarray(rgb)).to(self.model.gaussian.device)
        enhanced, _ = self.model(x.permute(2, 0, 1).unsqueeze(0).float() / 255)
        out = enhanced[0].permute(1, 2, 0).mul(255).round().byte().cpu().numpy()
        return np.ascontiguousarray(out[..., ::-1] if self.color_order == "BGR" else out)
