"""Ultralytics integration for single-device GDIP experiments."""
from __future__ import annotations

import csv
import hashlib
from copy import copy
from pathlib import Path
from tempfile import gettempdir

from filelock import FileLock
import torch
from torch import nn
from ultralytics.models.yolo.detect import DetectionTrainer, DetectionValidator
from ultralytics.nn.tasks import torch_safe_load
from ultralytics.utils.torch_utils import unwrap_model

from .gdip import GATE_NAMES
from .gdip_yolo import GDIPDetectionModel, gdip_options


class _FoldCacheLock:
    """Night splits share labels.cache. Serialize cache construction, not training."""

    def build_dataset(self, *args, **kwargs):
        root = Path(self.args.data).resolve().parent.parent
        key = hashlib.sha256(str(root).encode()).hexdigest()[:24]
        with FileLock(Path(gettempdir()) / f"awod-{key}.lock"):
            return super().build_dataset(*args, **kwargs)


class FoldDetectionTrainer(_FoldCacheLock, DetectionTrainer):
    """The control retains the native detection model and optimizer."""


class FoldDetectionValidator(_FoldCacheLock, DetectionValidator):
    """Protect the shared cache during standalone test evaluation."""


class GateStats:
    """Image-weighted moments. No full batches or computation graphs retained."""

    def __init__(self):
        self.count = 0
        self.total = torch.zeros(len(GATE_NAMES), dtype=torch.float64)
        self.squares = torch.zeros_like(self.total)

    def update(self, gates):
        values = gates.detach().to(device="cpu", dtype=torch.float64)
        if values.ndim != 2 or values.size(1) != len(GATE_NAMES) or not values.isfinite().all():
            raise ValueError("Invalid GDIP gate batch")
        self.count += len(values)
        self.total += values.sum(0)
        self.squares += values.square().sum(0)

    def summary(self):
        if not self.count:
            raise ValueError("No GDIP gates collected")
        mean = self.total / self.count
        std = (self.squares / self.count - mean.square()).clamp_min(0).sqrt()
        return {"count": self.count, "mean": dict(zip(GATE_NAMES, mean.tolist())),
                "std": dict(zip(GATE_NAMES, std.tolist()))}


class GDIPDetectionValidator(FoldDetectionValidator):
    """Observe the *executing* model after backend warmup, including EMA and AutoBackend."""

    def __init__(self, *args, preview=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.preview = preview
        self._handle = None

    def __call__(self, *args, **kwargs):
        try:
            result = super().__call__(*args, **kwargs)
            if self.gate_stats.count != self.seen or not self.seen:
                raise RuntimeError("Validation image and gate counts differ or are empty")
            return result
        finally:
            if self._handle is not None:
                self._handle.remove()
                self._handle = None
            self._batch_gates = None
            self._images = {}

    def init_metrics(self, model):
        super().init_metrics(model)
        native = unwrap_model(model)
        if not hasattr(native, "gdip"):
            native = unwrap_model(native.model)
        if not hasattr(native, "gdip"):
            raise TypeError("Expected a PyTorch GDIP detector")
        self.gate_stats = GateStats()
        self.samples = []
        self._batch_gates = None
        n = len(self.dataloader.dataset)
        self._targets = {0, (n - 1) // 2, n - 1} if self.preview else set()
        self._handle = native.gdip.register_forward_hook(self._capture)

    def _capture(self, module, inputs, output):
        enhanced, gates = output
        if self._batch_gates is not None:
            raise RuntimeError("Expected one GDIP forward per batch. Disable augmented inference.")
        self._batch_gates = gates.detach()
        self._images = {}
        for index in sorted(self._targets):
            i = index - self.seen
            if 0 <= i < len(gates):
                self._images[i] = tuple(t[i].detach().float().cpu() for t in (inputs[0], enhanced, gates))

    def update_metrics(self, preds, batch):
        if self._batch_gates is None or len(self._batch_gates) != len(batch["img"]):
            raise RuntimeError("Missing or mismatched GDIP gates")
        self.gate_stats.update(self._batch_gates)
        for i, (raw, enhanced, gates) in self._images.items():
            pred = preds[i]
            if isinstance(pred, dict):
                boxes = torch.cat((pred["bboxes"], pred["conf"][:, None], pred["cls"][:, None]), 1)
            else:
                boxes = pred[:, :6]
            self.samples.append((Path(batch["im_file"][i]).name, raw, enhanced, gates,
                                 boxes.detach().float().cpu().clone()))
        self._batch_gates = None
        self._images = {}
        super().update_metrics(preds, batch)


def _write_gate_row(path, epoch, stats):
    """Replace repeated epochs after resuming an interrupted run."""
    row = {"epoch": epoch, "images": stats["count"], **stats["mean"],
           **{f"{k}_std": v for k, v in stats["std"].items()}}
    rows = []
    if path.exists():
        with path.open(encoding="utf-8", newline="") as f:
            rows = [r for r in csv.DictReader(f) if int(r["epoch"]) < epoch]
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        writer.writeheader()
        writer.writerows([*rows, row])
    tmp.replace(path)


class GDIPDetectionTrainer(FoldDetectionTrainer):
    """All GDIP-specific arguments stay outside the Ultralytics configuration parser."""

    def __init__(self, *args, gdip_kwargs=None, gdip_lr=1e-4, warmup_gdip_epochs=0, **kwargs):
        if not 0 < gdip_lr < float("inf") or warmup_gdip_epochs < 0:
            raise ValueError("Expected positive GDIP lr and nonnegative warmup")
        self.gdip_kwargs = gdip_kwargs
        self.gdip_lr = gdip_lr
        self.warmup_gdip_epochs = warmup_gdip_epochs
        self._frozen = None
        super().__init__(*args, **kwargs)
        if self.world_size > 1:
            raise ValueError("Use one device per fold for GDIP")

    def get_model(self, cfg=None, weights=None, verbose=True):
        options = getattr(weights, "gdip_kwargs", None)
        if options is not None and self.gdip_kwargs is not None:
            if any(options[k] != v for k, v in self.gdip_kwargs.items()):
                raise ValueError("Checkpoint and requested GDIP options disagree")
        self.gdip_kwargs = gdip_options(options or self.gdip_kwargs)
        model = GDIPDetectionModel(cfg or "yolo11n.yaml", nc=self.data["nc"],
                                   ch=self.data.get("channels", 3), verbose=verbose,
                                   gdip_kwargs=self.gdip_kwargs)
        if hasattr(self, "set_model_names_for_load"):
            model = self.set_model_names_for_load(model)
        if weights is not None:
            model.load(weights, verbose=verbose)
        return model

    def build_optimizer(self, model, *args, **kwargs):
        optimizer = super().build_optimizer(model, *args, **kwargs)
        frontend = {id(p): name for name, p in unwrap_model(model).gdip.named_parameters()}
        extra = []
        for group in optimizer.param_groups:
            params = group["params"]
            selected = [p for p in params if id(p) in frontend]
            if not selected:
                continue
            group["params"] = [p for p in params if id(p) not in frontend]
            for bias in (False, True):
                subset = [p for p in selected if frontend[id(p)].endswith(".bias") == bias]
                if not subset:
                    continue
                # The native warmup starts only 'bias' groups at warmup_bias_lr.
                extra.append({**group, "params": subset, "use_muon": False,
                              "param_group": "gdip_bias" if bias else "gdip_weight",
                              "weight_decay": 0.0 if bias else group["weight_decay"],
                              "lr": self.gdip_lr, "initial_lr": self.gdip_lr})
        for group in extra:
            optimizer.add_param_group(group)
        ids = [id(p) for group in optimizer.param_groups for p in group["params"]]
        if len(ids) != len(set(ids)) or not set(frontend).issubset(ids):
            raise RuntimeError("Optimizer has duplicate or missing GDIP parameters")
        return optimizer

    def _model_train(self):
        super()._model_train()
        detector = unwrap_model(self.model).model
        if self.epoch < self.warmup_gdip_epochs:
            if self._frozen is None:
                self._frozen = [p for p in detector.parameters() if p.requires_grad]
                for p in self._frozen:
                    p.requires_grad_(False)
                    p.grad = None
            # Keep the Detect head in training mode; only BN running stats are frozen.
            for layer in detector.modules():
                if isinstance(layer, nn.modules.batchnorm._BatchNorm):
                    layer.eval()
        elif self._frozen is not None:
            for p in self._frozen:
                p.requires_grad_(True)
            self._frozen = None

    def get_validator(self):
        return GDIPDetectionValidator(self.test_loader, save_dir=self.save_dir,
                                      args=copy(self.args), _callbacks=self.callbacks)

    def validate(self):
        result = super().validate()
        _write_gate_row(self.save_dir / "gdip_gates.csv", self.epoch + 1,
                        self.validator.gate_stats.summary())
        return result

    def save_model(self):
        # Read the actual native snapshots, including any EMA repairs during saving.
        paths = (self.last, self.best)
        before = {p: p.stat().st_mtime_ns if p.exists() else None for p in paths}
        result = super().save_model()
        for path in paths:
            if path.exists() and path.stat().st_mtime_ns != before[path]:
                ckpt, _ = torch_safe_load(str(path))
                snapshot = ckpt.get("ema") or ckpt["model"]
                snapshot.export_gdip_checkpoint(path.with_name(path.stem + "_gdip.pt"), ckpt["epoch"])
        return result
