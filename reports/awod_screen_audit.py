"""Read-only checks for the AWOD literature shortlist. Requires Pillow and NumPy."""
import random
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

DATA = Path(__file__).resolve().parents[1] / "awod_data"
PROCESSED = DATA / "processed"


def training_boxes(root):
    split = root / "folds5_grouped_v1/fold1/train.txt"
    files = sorted(Path(row).name for row in split.read_text(encoding="utf-8-sig").splitlines())
    assert len(files) == len(set(files))
    sizes = [[], []]
    cars = []
    for name in files:
        with Image.open(root / "images" / name) as im:
            w, h = im.size
        scale = 640 / max(w, h)
        vehicle = []
        label = root / "labels" / (Path(name).stem + ".txt")
        for row in label.read_text().splitlines():
            cls, x, y, bw, bh = map(float, row.split())
            sizes[int(cls)].append((bw*w*scale, bh*h*scale))
            if cls == 0:
                vehicle.append((x, y, bw, bh))
        if vehicle:
            cars.append((name, vehicle))
    print(root.name, len(files), "vehicle images", len(cars))
    for cls, boxes in enumerate(sizes):
        a = np.array(boxes)
        print(cls, len(a), "median width, height", np.median(a, axis=0),
              "width<16", np.mean(a[:, 0] < 16), "area<1024", np.mean(a.prod(axis=1) < 1024))
    return cars


def highlights(root, cars):
    enhanced = PROCESSED / "night_2cls_enhanced_msrcr_v1"
    results = []
    for name, boxes in random.Random(0).sample(cars, 100):
        pair = []
        for folder in (root, enhanced):
            with Image.open(folder / "images" / name) as im:
                w, h = im.size
                gray = np.array(im.convert("L"))
            pixels = np.concatenate([
                gray[max(0, int((y-bh/2)*h)):int((y+bh/2)*h),
                     max(0, int((x-bw/2)*w)):int((x+bw/2)*w)].ravel()
                for x, y, bw, bh in boxes
            ])
            pair.append(np.mean(pixels >= 250))
        results.append(pair)
    a = np.array(results)
    print("gray >= 250, raw / MSRCR", a.mean(axis=0), "increased", sum(a[:, 1] > a[:, 0]))


def thumbnail(path):
    with Image.open(path) as im:
        return im.size, np.asarray(im.convert("L").resize((48, 48))).ravel()


def legacy_pairs():
    root = DATA / "awod-dataset2"
    labels = {p.stem: p for p in root.glob("legacy417/**/*.txt")}
    counts = Counter()
    groups = Counter()
    scores = []
    for path in sorted(root.glob("legacy417/images*/*.jpg")):
        key = path.stem.split("_")[0]
        groups[key] += 1
        rows = labels[path.stem].read_text(encoding="utf-8-sig").splitlines()
        counts.update(row.split()[0] for row in rows if row.strip())
        size, fog = thumbnail(path)
        other, clear = thumbnail(root / "clear/clear_images" / (key + ".jpg"))
        assert size == other, path
        scores.append((np.corrcoef(fog, clear)[0, 1], path.name))
    print("pairs / groups", len(scores), len(groups), groups.most_common(1), counts)
    print("lowest grayscale correlations", sorted(scores)[:3])


if __name__ == "__main__":
    legacy_pairs()
    training_boxes(PROCESSED / "fog_2cls_clean_v1")
    night = PROCESSED / "night_2cls_clean_v2"
    highlights(night, training_boxes(night))
