import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path, PurePosixPath

# Load the existing repository implementation in each Windows worker.
sys.path.insert(0, str(Path.cwd()))
import cv2
import numpy as np
import yaml
from core.dehaze import RetinexBDCP
from tools.dehaze_images import read_rgb, write_rgb

SOURCE = Path("awod_data/processed/fog_2cls_clean_v1").resolve()
DESTINATION = SOURCE.with_name("fog_2cls_dehazed_daylight_v1")
STAGE = DESTINATION.with_name("." + DESTINATION.name + ".building")
FOLDS = "folds5_grouped_v1"
PARTS = ("train", "val", "test")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def initialize():
    global model
    cv2.setNumThreads(1)
    model = RetinexBDCP(mode="daylight")


def process(name):
    source = SOURCE / "images" / name
    target = STAGE / "images" / name
    fallback = False
    try:
        original = read_rgb(source)
    except ValueError:
        # Match normal detector RGB loading for grayscale or alpha-channel inputs.
        bgr = cv2.imdecode(np.fromfile(source, dtype=np.uint8),
                           cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if bgr is None:
            raise ValueError(f"Unreadable source image: {source}")
        original = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        fallback = True
    if target.exists():
        if read_rgb(target).shape != original.shape:
            raise ValueError(f"Invalid existing output: {target}")
        return name, list(original.shape), fallback, None
    enhanced, details = model.dehaze_with_details(original)
    if original.shape != enhanced.shape or enhanced.dtype != np.uint8:
        raise ValueError(f"Unexpected output size or type for {name}")
    temp = target.with_name("." + target.stem + ".part" + target.suffix)
    write_rgb(temp, enhanced)
    os.replace(temp, target)
    if read_rgb(target).shape != original.shape:
        raise ValueError(f"Encoded output dimensions differ: {target}")
    return name, list(original.shape), fallback, details["solver"]["converged"]


def read_names(path):
    return [PurePosixPath(line).name for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def build():
    clock = time.perf_counter()
    if DESTINATION.exists():
        raise FileExistsError(DESTINATION)
    folds = SOURCE / FOLDS
    with (folds / "group_manifest.csv").open(encoding="utf-8-sig", newline="") as stream:
        samples = list(csv.DictReader(stream))
    names = [row["name"] for row in samples]
    name_set = set(names)
    assert len(names) == len(name_set) == 2681 and all(Path(name).name == name for name in names)
    assert name_set == {file.name for file in (SOURCE / "images").iterdir() if file.is_file()}
    memberships = {}
    tests = Counter()
    for i in range(1, 6):
        fold = f"fold{i}"
        counts = Counter()
        for part in PARTS:
            part_names = read_names(folds / fold / f"{part}.txt")
            memberships[(fold, part)] = part_names
            counts.update(part_names)
            if part == "test":
                tests.update(part_names)
        assert counts == Counter({name: 1 for name in names}), fold
    assert tests == Counter({name: 1 for name in names})
    label_names = {Path(name).with_suffix(".txt").name for name in names}
    assert len(label_names) == len(names) and all((SOURCE / "labels" / name).is_file() for name in label_names)

    algorithm = Path("core/dehaze/retinex_bdcp.py")
    recipe = {"source": SOURCE.name, "parameters": RetinexBDCP(mode="daylight").parameters(),
              "algorithm_file_sha256": digest(algorithm),
              "source_split_manifest_sha256": digest(folds / "split_manifest.csv"),
              "git_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
              "opencv": cv2.__version__, "numpy": np.__version__,
              "encoding": "original filename and extension; JPEG quality 95; EXIF rotation disabled"}
    (STAGE / "images").mkdir(parents=True, exist_ok=True)
    config = STAGE / "recipe.json"
    if config.exists():
        assert json.loads(config.read_text(encoding="utf-8")) == recipe, "Staged outputs use a different recipe"
    else:
        assert not any((STAGE / "images").iterdir())
        config.write_text(json.dumps(recipe, indent=2) + "\n", encoding="utf-8")

    workers = min(16, os.cpu_count() or 1)
    print(f"Starting {len(names)} images with {workers} workers. Output: {DESTINATION}", flush=True)
    fallback_count = 0
    solver = Counter()
    with ProcessPoolExecutor(max_workers=workers, initializer=initialize) as executor:
        pending = {executor.submit(process, name): name for name in names}
        for i, future in enumerate(as_completed(pending), 1):
            name, shape, fallback, converged = future.result()
            fallback_count += fallback
            solver["reused" if converged is None else ("converged" if converged else "iteration_limit")] += 1
            if i == 1 or i % 25 == 0 or i == len(pending):
                print(f"Dehazed {i}/{len(pending)} in {time.perf_counter() - clock:.1f}s", flush=True)

    output_names = {file.name for file in (STAGE / "images").iterdir() if file.is_file()}
    assert output_names == name_set, (output_names - name_set, name_set - output_names)
    (STAGE / "labels").mkdir(exist_ok=True)
    for name in sorted(label_names):
        source = SOURCE / "labels" / name
        target = STAGE / "labels" / name
        shutil.copyfile(source, target)
        assert source.read_bytes() == target.read_bytes()

    dst_folds = STAGE / FOLDS
    for (fold, part), part_names in memberships.items():
        directory = dst_folds / fold
        directory.mkdir(parents=True, exist_ok=True)
        manifest = directory / f"{part}.txt"
        manifest.write_text("".join(f"./../../images/{name}\n" for name in part_names),
                            encoding="utf-8", newline="\n")
        actual_lines = manifest.read_text(encoding="utf-8").splitlines()
        assert read_names(manifest) == part_names
        for line in actual_lines:
            image = (directory / line).resolve()
            assert image.parent == STAGE / "images" and image.is_file(), image
            assert (STAGE / "labels" / image.with_suffix(".txt").name).is_file(), image
        if part == "test":
            shutil.copyfile(folds / fold / "data.yaml", directory / "data.yaml")
            data = yaml.safe_load((directory / "data.yaml").read_text(encoding="utf-8"))
            assert "path" not in data and all(data[key] == f"{key}.txt" for key in PARTS)
            assert data["names"] == {0: "vehicle", 1: "person"}
    for name in ("group_manifest.csv", "split_manifest.csv", "fold_summary.json"):
        shutil.copyfile(folds / name, dst_folds / name)
    report = {**recipe, "images": len(names), "labels": len(label_names),
              "fold_entries_verified": sum(map(len, memberships.values())),
              "fold_counts": {f"fold{i}": {part: len(memberships[(f"fold{i}", part)]) for part in PARTS}
                              for i in range(1, 6)},
              "converted_channel_layouts": fallback_count, "illumination_solver": dict(solver),
              "elapsed_seconds": round(time.perf_counter() - clock, 2)}
    (STAGE / "run.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    STAGE.rename(DESTINATION)
    print(json.dumps(report, indent=2), flush=True)
    print(f"Completed: {DESTINATION}", flush=True)


if __name__ == "__main__":
    build()
