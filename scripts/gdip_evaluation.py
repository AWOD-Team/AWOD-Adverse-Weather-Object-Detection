"""One held-out pass per fold. Previews come from exactly the inputs and NMS results scored."""
from __future__ import annotations

import csv
import io
import json
import statistics
from pathlib import Path

import cv2
import numpy as np

from core.dehaze.gdip import GATE_NAMES
from core.dehaze.gdip_trainer import FoldDetectionValidator, GDIPDetectionValidator

CLASSES = ("vehicle", "person")
METRICS = ("precision", "recall", "map50", "map50_95",
           "vehicle_map50", "vehicle_map50_95", "person_map50", "person_map50_95")


def write_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def _bgr(tensor):
    rgb = tensor.permute(1, 2, 0).numpy()
    return cv2.cvtColor(np.rint(rgb.clip(0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)


def render_gdip_preview(samples, path: Path):
    """Display letterboxed RGB inputs, their enhancements and predictions >= 0.25."""
    rows = []
    for name, raw, enhanced, gates, preds in samples:
        original, processed = _bgr(raw), _bgr(enhanced)
        annotated = processed.copy()
        for x1, y1, x2, y2, conf, cls in preds.tolist():
            if conf < 0.25:
                continue
            color = (32, 206, 255) if int(cls) == 0 else (100, 240, 75)
            cv2.rectangle(annotated, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
            cv2.putText(annotated, f"{CLASSES[int(cls)]} {conf:.2f}", (int(x1), max(14, int(y1)-3)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
        h, w = original.shape[:2]
        scale = min(512/w, 420/h)
        width, height = round(w*scale), round(h*scale)
        row = np.full((height+80, 1560, 3), 247, dtype=np.uint8)
        for j, (image, title) in enumerate(zip((original, processed, annotated),
                                                (name[:48], "GDIP", "GDIP + YOLO11n (conf >= 0.25)"))):
            left = j * 520 + (520-width)//2
            row[32:32+height, left:left+width] = cv2.resize(image, (width, height))
            cv2.putText(row, title, (j*520+8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (45, 40, 30), 1, cv2.LINE_AA)
        for i, (label, weight) in enumerate(zip(GATE_NAMES, gates.tolist())):
            left = 12 + 221*i
            cv2.putText(row, f"{label} {weight:.3f}", (left, height+55),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.51, (45, 40, 30), 1, cv2.LINE_AA)
            row[height+63:height+70, left:left+195] = (220, 220, 220)
            row[height+63:height+70, left:left+round(weight*195)] = (145, 129, 16)
        rows.append(row)
    if not rows:
        raise ValueError("No test samples for GDIP preview")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(cv2.imencode(".jpg", np.vstack(rows))[1].tobytes())


def evaluate_gdip_fold(best: Path, data_yaml: Path, output: Path, fold: int, *,
                       imgsz, batch, device, workers, gdip=True):
    directory = output / "test" / f"fold{fold}"
    args = dict(model=str(best), task="detect", mode="val", data=str(data_yaml), split="test",
                imgsz=imgsz, batch=batch, device=device, workers=workers, rect=True,
                plots=False, verbose=False, augment=False)
    validator = (GDIPDetectionValidator(save_dir=directory, args=args, preview=True) if gdip
                 else FoldDetectionValidator(save_dir=directory, args=args))
    validator(model=str(best))
    expected = sum(bool(s.strip()) for s in data_yaml.with_name("test.txt").read_text(
        encoding="utf-8-sig").splitlines())
    if validator.seen != expected:
        raise RuntimeError(f"Expected {expected} test images but evaluated {validator.seen}")
    box = validator.metrics.box
    row = dict(fold=fold, images=validator.seen, precision=float(box.mp), recall=float(box.mr),
               map50=float(box.map50), map50_95=float(box.map))
    for key in METRICS[4:]:
        row[key] = None
    for i, cls in enumerate(box.ap_class_index):
        name = CLASSES[int(cls)]
        row[f"{name}_map50"] = float(box.ap50[i])
        row[f"{name}_map50_95"] = float(box.ap[i])
    metrics = output / "metrics"
    if gdip:
        write_json(metrics / f"fold{fold}_gates.json", validator.gate_stats.summary())
        render_gdip_preview(validator.samples, directory / "gdip_preview.jpg")
    write_json(metrics / f"fold{fold}.json", row)
    return row


def write_summary(rows, output: Path):
    """Use unrounded per-fold AP and sample standard deviation (ddof=1)."""
    rows = sorted(rows, key=lambda r: r["fold"])
    summary = {}
    for name in METRICS:
        values = [r[name] for r in rows if r[name] is not None]
        if values:
            summary[name] = dict(mean=statistics.mean(values),
                                 std=statistics.stdev(values) if len(values) > 1 else None,
                                 n=len(values), min=min(values), max=max(values))
    write_json(output / "test_summary.json", {"per_fold": rows, "summary": summary})
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=["fold", "images", *METRICS])
    writer.writeheader()
    writer.writerows(rows)
    for kind in ("mean", "std"):
        writer.writerow({"fold": kind, **{k: v[kind] for k, v in summary.items()}})
    tmp = output / "test_summary.csv.tmp"
    tmp.write_text(buffer.getvalue(), encoding="utf-8-sig", newline="")
    tmp.replace(output / "test_summary.csv")
