"""Single-device per fold. GDIP and the plain control share the same raw splits and YOLO settings."""
from __future__ import annotations

import argparse
from collections import Counter
import gc
import hashlib
import json
from pathlib import Path
import platform
import sys

from filelock import FileLock
import torch
import ultralytics
from ultralytics.nn.tasks import torch_safe_load
import yaml

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from core.dehaze.gdip_trainer import FoldDetectionTrainer, GDIPDetectionTrainer
from core.dehaze.gdip_yolo import gdip_options
from scripts.gdip_evaluation import CLASSES, evaluate_gdip_fold, write_json, write_summary

DEFAULT_DATA = ROOT / "awod_data/processed/fog_2cls_clean_v1/folds5_grouped_v1"
FOLDS = (1, 2, 3, 4, 5)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path, default=DEFAULT_DATA)
    p.add_argument("--output", type=Path, default=ROOT / "runs/gdip_experiment")
    p.add_argument("--model", type=Path, default=ROOT / "yolo11n.pt")
    p.add_argument("--folds", type=int, nargs="+", choices=FOLDS, default=list(FOLDS))
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--patience", type=int, default=30)
    p.add_argument("--device", default="0")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--optimizer", choices=["auto", "AdamW", "SGD", "MuSGD"], default="auto")
    p.add_argument("--lr0", type=float, default=0.001,
                   help="Base LR; ignored when --optimizer auto (Ultralytics resolves it)")
    p.add_argument("--mosaic", type=float, default=1.0)
    p.add_argument("--close-mosaic", type=int, default=10)
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--gdip-lr", type=float, default=1e-4)
    p.add_argument("--warmup-gdip-epochs", type=int, default=0)
    p.add_argument("--encoder-preset", choices=["light", "paper"], default="light")
    p.add_argument("--encoder-input-size", type=int, default=256)
    p.add_argument("--dark-channel-win", type=int, default=1)
    for name in ("no-gdip", "no-gates", "no-normalize-branches", "no-identity-init", "neutral-airlight"):
        p.add_argument("--" + name, action="store_true")
    recovery = p.add_mutually_exclusive_group()
    recovery.add_argument("--resume", action="store_true")
    recovery.add_argument("--skip-existing", action="store_true")
    args = p.parse_args(argv)
    if "," in args.device or args.batch < 1 or args.epochs < 1:
        p.error("Each fold requires one device and positive batch and epochs")
    if not 0 <= args.warmup_gdip_epochs < args.epochs:
        p.error("GDIP warmup must leave at least one joint epoch")
    if args.no_gdip and args.warmup_gdip_epochs:
        p.error("GDIP warmup cannot be used for the plain control")
    for key in ("data_root", "model", "output"):
        setattr(args, key, (ROOT / getattr(args, key)).resolve())
    return args


def validate_folds(root: Path):
    """Check every manifest, including folds not selected for this process."""
    root = root.resolve()
    if any(marker in part.lower() for part in root.parts
           for marker in ("dehazed", "msrcr", "balanced_dcp")):
        raise ValueError("GDIP requires original images, not an enhanced dataset")
    digest = hashlib.sha256()
    universe = None
    held_out = Counter()
    for fold in FOLDS:
        directory = root / f"fold{fold}"
        data = (directory / "data.yaml").read_bytes()
        digest.update(data)
        cfg = yaml.safe_load(data)
        names = cfg.get("names")
        if names not in (list(CLASSES), dict(enumerate(CLASSES))) or cfg.get("nc", 2) != 2:
            raise ValueError(f"Expected 0=vehicle and 1=person in {directory}")
        if cfg.get("path") or "download" in cfg:
            raise ValueError(f"Expected a local, fold-relative data.yaml in {directory}")
        seen = set()
        for split in ("train", "val", "test"):
            filename = f"{split}.txt"
            if cfg.get(split) != filename:
                raise ValueError(f"Expected {filename} in {directory}/data.yaml")
            lines = (directory / filename).read_bytes()
            digest.update(split.encode() + lines)
            entries = lines.decode("utf-8-sig").strip().splitlines()
            if not entries:
                raise ValueError(f"Empty {filename} in {directory}")
            for line in entries:
                if not line.startswith("./"):
                    raise ValueError(f"Expected ./ relative image path in {filename}: {line}")
                image = (directory / line).resolve()
                if not image.is_relative_to(root.parent) or not image.is_file():
                    raise FileNotFoundError(image)
                if image.name in seen:
                    raise ValueError(f"Duplicate or overlapping image in fold {fold}: {image.name}")
                seen.add(image.name)
                if split == "test":
                    held_out[image.name] += 1
                rel = image.relative_to(root.parent)
                parts = list(rel.parts)
                parts[parts.index("images")] = "labels"
                label = root.parent.joinpath(*parts).with_suffix(".txt")
                if not label.is_file():
                    raise FileNotFoundError(label)
                raw = label.read_bytes()
                digest.update(raw)
                for row in raw.decode("utf-8-sig").splitlines():
                    fields = row.split()
                    if fields and (len(fields) != 5 or fields[0] not in {"0", "1"}):
                        raise ValueError(f"Invalid two-class YOLO label: {label}")
        if universe is None:
            universe = seen
        elif universe != seen:
            raise ValueError(f"Fold {fold} has a different set of images")
    originals = root.parent / "images"
    if originals.is_dir():
        expected = {p.name for p in originals.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}}
        if expected != universe:
            raise ValueError("Manifest coverage does not match the original image directory")
    if set(held_out) != universe or any(count != 1 for count in held_out.values()):
        raise ValueError("Each image must appear exactly once in the five test splits")
    return digest.hexdigest()


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def experiment_config(args):
    if not args.model.is_file() or args.model.suffix != ".pt":
        raise FileNotFoundError(f"Supply the YOLO11n pretrained .pt file: {args.model}")
    checkpoint, _ = torch_safe_load(str(args.model))
    model = checkpoint.get("ema") or checkpoint.get("model")
    cfg = getattr(model, "yaml", {})
    if (hasattr(model, "gdip") or cfg.get("scale") != "n"
            or "yolo11" not in str(cfg.get("yaml_file", "")).lower()
            or cfg.get("nc") != 80):
        raise ValueError("Each fold must start from a COCO YOLO11n detector, not a previous fold")
    gdip = None if args.no_gdip else gdip_options(dict(
        encoder_preset=args.encoder_preset, encoder_input_size=args.encoder_input_size,
        dark_channel_win=args.dark_channel_win, neutral_airlight=args.neutral_airlight,
        use_gates=not args.no_gates, normalize_branches=not args.no_normalize_branches,
        identity_init=not args.no_identity_init))
    return {
        "model": str(args.model), "weights_sha256": _sha256(args.model),
        "data_root": str(args.data_root), "splits_sha256": validate_folds(args.data_root),
        "environment": {"python": platform.python_version(), "torch": str(torch.__version__),
                        "ultralytics": ultralytics.__version__, "cuda": torch.version.cuda},
        "gdip": gdip, "gdip_lr": args.gdip_lr if gdip else None,
        "warmup_gdip_epochs": args.warmup_gdip_epochs,
        "train": {**{k: getattr(args, k) for k in ("epochs", "imgsz", "batch", "patience", "seed",
                                                    "optimizer", "lr0", "mosaic", "close_mosaic")},
                  "amp": not args.no_amp, "val": True, "plots": False, "save": True},
    }


def _record_optimizer(trainer):
    groups = [{"group": group.get("param_group", str(i)), "lr": group["lr"],
               "initial_lr": group.get("initial_lr"), "weight_decay": group["weight_decay"],
               "use_muon": group.get("use_muon", False), "params": len(group["params"])}
              for i, group in enumerate(trainer.optimizer.param_groups)]
    write_json(trainer.save_dir / "optimizer.json", {
        "optimizer": type(trainer.optimizer).__name__, "groups": groups,
        "device": str(trainer.device), "amp": bool(trainer.amp),
        "batch": trainer.batch_size, "workers": trainer.args.workers,
    })

def _train_fold(args, config, fold, directory, resume):
    data = args.data_root / f"fold{fold}/data.yaml"
    overrides = {**config["train"], "task": "detect", "model": str(args.model),
                 "data": str(data), "device": args.device, "workers": args.workers,
                 "project": str(directory.parent), "name": directory.name, "exist_ok": True}
    if resume:
        last = directory / "weights/last.pt"
        if not last.is_file():
            raise FileNotFoundError(f"No interrupted checkpoint: {last}")
        ckpt, _ = torch_safe_load(str(last))
        if ckpt.get("optimizer") is None or ckpt.get("epoch", -1) < 0:
            raise ValueError(f"Stripped weights are not resumable: {last}")
        if Path(ckpt["train_args"]["data"]).resolve() != data:
            raise ValueError("Checkpoint belongs to another fold")
        overrides["resume"] = str(last)
        del ckpt
    if config["gdip"] is None:
        trainer = FoldDetectionTrainer(overrides=overrides)
    else:
        trainer = GDIPDetectionTrainer(overrides=overrides, gdip_kwargs=config["gdip"],
                                       gdip_lr=args.gdip_lr, warmup_gdip_epochs=args.warmup_gdip_epochs)
    if trainer.save_dir.resolve() != directory:
        raise RuntimeError(f"Unexpected Ultralytics output root: {trainer.save_dir}")
    trainer.add_callback("on_pretrain_routine_end", _record_optimizer)
    trainer.train()


def _artifacts(output, fold, gdip, *, evaluated=True):
    train = output / "train" / f"fold{fold}"
    paths = [train / "results.csv", train / "optimizer.json",
             train / "weights/last.pt", train / "weights/best.pt"]
    if gdip:
        paths.extend([train / "gdip_gates.csv", train / "weights/last_gdip.pt",
                      train / "weights/best_gdip.pt"])
        if evaluated:
            paths.extend([output / f"metrics/fold{fold}_gates.json",
                          output / f"test/fold{fold}/gdip_preview.jpg"])
    if evaluated:
        paths.append(output / f"metrics/fold{fold}.json")
    if any(not p.is_file() or not p.stat().st_size for p in paths):
        raise RuntimeError(f"Incomplete artifacts for fold {fold}")
    return {str(p.relative_to(output)): _sha256(p) for p in paths}


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _finish_fold(args, config, fold, directory):
    """A stripped final model can retry evaluation, never optimizer resume."""
    output = args.output
    trained = directory / "trained.json"
    if directory.exists() and not args.resume:
        raise FileExistsError(f"Existing unfinished fold: {directory}")
    if trained.exists():
        if _read_json(trained) != _artifacts(output, fold, not args.no_gdip, evaluated=False):
            raise ValueError(f"Fold {fold} training artifacts changed")
    else:
        _train_fold(args, config, fold, directory, resume=directory.exists())
        write_json(trained, _artifacts(output, fold, not args.no_gdip, evaluated=False))
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    # The metrics row is written atomically after the preview and gate summary.
    if not (output / f"metrics/fold{fold}.json").exists():
        evaluate_gdip_fold(directory / "weights/best.pt", args.data_root / f"fold{fold}/data.yaml",
                           output, fold, imgsz=args.imgsz, batch=args.batch, device=args.device,
                           workers=args.workers, gdip=not args.no_gdip)


def run(args):
    config = experiment_config(args)
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    lock = FileLock(str(output / ".metadata.lock"), timeout=30)
    config_path = output / "experiment_config.json"
    with lock:
        if config_path.exists():
            if _read_json(config_path) != config:
                raise ValueError("Experiment configuration mismatch. Choose a new output directory.")
        else:
            if any(p.name != ".metadata.lock" for p in output.iterdir()):
                raise FileExistsError(f"Refusing to reuse an unrelated directory: {output}")
            write_json(config_path, config)

    for fold in sorted(set(args.folds)):
        directory = output / "train" / f"fold{fold}"
        done = directory / "complete.json"
        with FileLock(str(output / f".fold{fold}.lock"), timeout=0):
            if done.exists():
                if not (args.skip_existing or args.resume):
                    raise FileExistsError(f"Fold {fold} already completed")
                if _read_json(done) != _artifacts(output, fold, not args.no_gdip):
                    raise ValueError(f"Fold {fold} artifacts changed")
            else:
                _finish_fold(args, config, fold, directory)
                with lock:
                    write_json(done, _artifacts(output, fold, not args.no_gdip))
            with lock:
                completed = [_read_json(output / f"metrics/fold{k}.json") for k in FOLDS
                             if (output / "train" / f"fold{k}/complete.json").exists()]
                write_summary(completed, output)


if __name__ == "__main__":
    run(parse_args())
