"""Temporary CUDA execution of the repository's unchanged float64 ADMM equations."""
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

import awod_prepare_daylight_dataset as batch
import importlib

algo = importlib.import_module("core.dehaze.retinex_bdcp")
original_solver = algo._smooth_illumination
DEVICE = torch.device("cuda")


def sx(x):
    dx = (x.roll(-1, -1) - x.roll(1, -1)) / 2
    return (dx.roll(-1, -2) + 2 * dx + dx.roll(1, -2)) / 4


def sy(x):
    dy = (x.roll(-1, -2) - x.roll(1, -2)) / 2
    return (dy.roll(-1, -1) + 2 * dy + dy.roll(1, -1)) / 4


def smooth_cuda(initial, l2, l1, iterations, tolerance):
    pad = 8
    padded = np.pad(initial.astype(np.float64), ((pad, pad), (pad, pad), (0, 0)), mode="reflect")
    ref = torch.from_numpy(np.ascontiguousarray(padded.transpose(2, 0, 1))).to(DEVICE)
    h, w = padded.shape[:2]
    fy = 2 * np.pi * np.fft.fftfreq(h)[:, None]
    fx = 2 * np.pi * np.fft.rfftfreq(w)[None, :]
    sx2 = (np.sin(fx) * (1 + np.cos(fy)) / 2) ** 2
    sy2 = (np.sin(fy) * (1 + np.cos(fx)) / 2) ** 2
    denominator = torch.from_numpy(1 + 2 * (sx2 + sy2)).to(DEVICE)
    gx, gy = sx(ref), sy(ref)
    wx = 1 / (1 + 10 * gx.abs().amax(0, keepdim=True))
    wy = 1 / (1 + 10 * gy.abs().amax(0, keepdim=True))
    dx, dy = 1 + 2 * l2 * wx ** 2, 1 + 2 * l2 * wy ** 2
    tx, ty = l1 * wx, l1 * wy
    vx, vy, ux, uy = gx, gy, gx, gy
    yx, yy, zx, zy = (torch.zeros_like(ref) for _ in range(4))
    converged = False
    for step in range(1, iterations + 1):
        rhs = ref + (-sx(vx + yx + ux + zx) - sy(vy + yy + uy + zy))
        light = torch.fft.irfft2(torch.fft.rfft2(rhs) / denominator, s=(h, w))
        gx, gy = sx(light), sy(light)
        old_x, old_y = vx + ux, vy + uy
        vx, vy = (gx - yx) / dx, (gy - yy) / dy
        qx, qy = gx - zx, gy - zy
        ux = qx.sign() * (qx.abs() - tx).clamp_min(0)
        uy = qy.sign() * (qy.abs() - ty).clamp_min(0)
        yx, yy = yx + vx - gx, yy + vy - gy
        zx, zy = zx + ux - gx, zy + uy - gy
        residuals = (vx - gx, vy - gy, ux - gx, uy - gy)
        primal = torch.stack([(r * r).mean() for r in residuals]).max().sqrt()
        dual_residual = -sx(vx + ux - old_x) - sy(vy + uy - old_y)
        dual = (dual_residual * dual_residual).mean().sqrt()
        a, b = torch.stack((primal, dual)).tolist()
        if max(a, b) <= tolerance:
            converged = True
            break
    output = light[:, pad:-pad, pad:-pad].clamp(0, 1).float().permute(1, 2, 0).contiguous().cpu().numpy()
    return output, {"iterations": step, "converged": converged, "primal_rms": a, "dual_rms": b}


def validate():
    import csv

    with (batch.SOURCE / batch.FOLDS / "group_manifest.csv").open(encoding="utf-8-sig", newline="") as stream:
        names = [row["name"] for row in csv.DictReader(stream)]
    model = batch.RetinexBDCP(mode="daylight")
    # Some selected inputs are palette/alpha images. Probe normal RGB inputs of varied size.
    checked = 0
    for i in [0, 299, 711, 959, 1476, 1897, 2156, 2419, 2520, 2670]:
        name = names[i]
        try:
            image = batch.read_rgb(batch.SOURCE / "images" / name)
        except ValueError:
            continue
        started = time.perf_counter()
        algo._smooth_illumination = original_solver
        reference, cpu = model.dehaze_with_details(image)
        middle = time.perf_counter()
        algo._smooth_illumination = smooth_cuda
        accelerated, gpu = model.dehaze_with_details(image)
        assert np.array_equal(reference, accelerated), f"Different RGB output: {name}"
        assert np.array_equal(cpu["local_illumination"], gpu["local_illumination"]), f"Different light: {name}"
        assert cpu["solver"]["iterations"] == gpu["solver"]["iterations"], f"Different stopping: {name}"
        checked += 1
        print(f"Identical: {name}, CPU {middle-started:.2f}s; CUDA {time.perf_counter()-middle:.2f}s", flush=True)
    assert checked >= 8


def fill_from_tail():
    import csv
    import json

    recipe = json.loads((batch.STAGE / "recipe.json").read_text(encoding="utf-8"))
    assert recipe["algorithm_file_sha256"] == batch.digest(Path("core/dehaze/retinex_bdcp.py"))
    with (batch.SOURCE / batch.FOLDS / "group_manifest.csv").open(encoding="utf-8-sig", newline="") as stream:
        names = [item["name"] for item in csv.DictReader(stream)]
    model = batch.RetinexBDCP(mode="daylight")
    assert recipe["parameters"] == model.parameters()
    made = 0
    start = time.perf_counter()
    for name in reversed(names):
        target = batch.STAGE / "images" / name
        if target.exists():
            continue
        try:
            im = batch.read_rgb(batch.SOURCE / "images" / name)
        except ValueError:
            import cv2
            bgr = cv2.imdecode(np.fromfile(batch.SOURCE / "images" / name, dtype=np.uint8),
                               cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
            if bgr is None:
                raise
            im = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        result = model.dehaze(im)
        assert result.dtype == np.uint8 and result.shape == im.shape
        # Each invocation has a separate staging filename. A concurrent CPU
        # output can win safely because equality was checked before the run.
        temp = batch.STAGE / f".cuda-{os.getpid()}{target.suffix}"
        if not target.parent.is_dir():
            break
        batch.write_rgb(temp, result)
        if not target.exists():
            os.replace(temp, target)
            made += 1
        else:
            temp.unlink()
        if made and made % 50 == 0:
            print(f"CUDA generated {made} images in {time.perf_counter() - start:.1f}s", flush=True)
    print(f"CUDA supplemental worker wrote {made} images.", flush=True)


if __name__ == "__main__":
    batch.cv2.setNumThreads(1)
    torch.set_num_threads(1)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available in the local environment")
    with torch.inference_mode():
        validate()
        if "--fill" in sys.argv:
            fill_from_tail()
