"""Public image dehazing algorithms."""

from .retinex_bdcp import DarkChannelPrior, HybridDehazer, Retinex, RetinexBDCP

_GDIP_EXPORTS = ("GDIPVisionEncoder", "GatedDIP", "GDIPDehazer")
_TRAIN_EXPORTS = ("GDIPDetectionTrainer", "GDIPDetectionValidator")
__all__ = ["DarkChannelPrior", "HybridDehazer", "Retinex", "RetinexBDCP",
           *_GDIP_EXPORTS, "GDIPDetectionModel", *_TRAIN_EXPORTS]


def __getattr__(name):
    if name in _GDIP_EXPORTS:
        from . import gdip
        return getattr(gdip, name)
    if name == "GDIPDetectionModel":
        from .gdip_yolo import GDIPDetectionModel
        return GDIPDetectionModel
    if name in _TRAIN_EXPORTS:
        from . import gdip_trainer
        return getattr(gdip_trainer, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
