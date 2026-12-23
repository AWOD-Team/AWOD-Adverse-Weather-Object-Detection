"""YOLO11 detector with a trainable AWOD frontend. Keep this import path stable for .pt files."""
from __future__ import annotations

import inspect
from pathlib import Path

import torch
import ultralytics
from ultralytics.nn.tasks import DetectionModel

from .gdip import GatedDIP


def gdip_options(options=None):
    """Persist resolved defaults as well as explicit overrides."""
    bound = inspect.signature(GatedDIP).bind(**(options or {}))
    bound.apply_defaults()
    return dict(bound.arguments)


class GDIPDetectionModel(DetectionModel):
    def __init__(self, cfg="yolo11n.yaml", ch=3, nc=None, verbose=True, *, gdip_kwargs=None):
        if ch != 3:
            raise ValueError("GDIP requires three RGB channels")
        self.gdip_kwargs = gdip_options(gdip_kwargs)
        self.last_gates = None
        super().__init__(cfg=cfg, ch=ch, nc=nc, verbose=verbose)
        self.gdip = GatedDIP(**self.gdip_kwargs)

    def _predict_once(self, x, *args, **kwargs):
        # DetectionModel probes strides via self.forward during its constructor.
        if hasattr(self, "gdip"):
            enhanced, gates = self.gdip(x)
            self.last_gates = gates.detach()
            x = enhanced.to(dtype=x.dtype)
        return super()._predict_once(x, *args, **kwargs)

    def __getstate__(self):
        # Runtime samples must not be serialized or copied into the EMA.
        return {**super().__getstate__(), "last_gates": None}

    def load(self, weights, verbose=True):
        source = weights["model"] if isinstance(weights, dict) else weights
        if hasattr(source, "gdip") and self.gdip_kwargs != source.gdip_kwargs:
            raise ValueError("Joint weights require the original GDIP configuration")
        return super().load(weights, verbose=verbose)

    def export_gdip_checkpoint(self, path: str | Path, epoch: int | None = None):
        """Write a weights_only-compatible companion to a trusted joint snapshot."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "state_dict": {k: v.detach().cpu() for k, v in self.gdip.state_dict().items()},
            "gdip_kwargs": self.gdip_kwargs,
            "epoch": epoch,
            "format_version": 1,
            "torch_version": str(torch.__version__),
            "ultralytics_version": ultralytics.__version__,
        }
        tmp = path.with_suffix(".pt.tmp")
        torch.save(payload, tmp)
        tmp.replace(path)
