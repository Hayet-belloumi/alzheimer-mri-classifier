"""Leakage-free train/val/test split for the augmented Alzheimer MRI dataset.

The 40k-image dataset is built by augmenting a much smaller set of original
scans, so a random split puts near-identical copies of the same scan in both
train and test. This script groups near-duplicates (perceptual hash, flip
invariant, leader clustering) and splits by group, so no scan family appears
in more than one split.

Usage:
    python split.py --data Alzheimer_mri_dataset --out artifacts/splits.csv
"""
import argparse
import csv
import os

import numpy as np
from PIL import Image

CLASS_NAMES = ["NonDemented", "VeryMildDemented", "MildDemented", "ModerateDemented"]
HASH_SIZE = 32  # 32x32 average hash -> 1024 bits


def ahash(img):
    a = np.asarray(img.convert("L").resize((HASH_SIZE, HASH_SIZE)), dtype=np.float32)
    return (a > a.mean()).ravel()


def leader_groups(paths, threshold):
    """Assign each image to the first 'leader' within `threshold` bits (no chaining)."""
    leaders, leaders_f, group_ids = [], [], []
    for p in paths:
        img = Image.open(p)
        h = ahash(img)
        hf = ahash(img.transpose(Image.FLIP_LEFT_RIGHT))
        if leaders:
            L = np.array(leaders)
            d = np.minimum((L != h).sum(1), (np.array(leaders_f) != h).sum(1))
            j = int(d.argmin())
            if d[j] <= threshold:
                group_ids.append(j)
                continue
        leaders.append(h)
        leaders_f.append(hf)
        group_ids.append(len(leaders) - 1)
    return group_ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="Alzheimer_mri_dataset")
    ap.add_argument("--out", default="artifacts/splits.csv")
    ap.add_argument("--threshold", type=int, default=120, help="max Hamming distance (of 1024 bits)")
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--test", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    rows = []
    for c in CLASS_NAMES:
        folder = os.path.join(args.data, c)
        paths = sorted(os.path.join(folder, f) for f in os.listdir(folder)
                       if f.lower().endswith((".jpg", ".jpeg", ".png")))
        gids = leader_groups(paths, args.threshold)
        groups = np.unique(gids)
        rng.shuffle(groups)
        n_test = max(1, int(len(groups) * args.test))
        n_val = max(1, int(len(groups) * args.val))
        split_of = {g: "test" for g in groups[:n_test]}
        split_of.update({g: "val" for g in groups[n_test:n_test + n_val]})
        counts = {"train": 0, "val": 0, "test": 0}
        for p, g in zip(paths, gids):
            s = split_of.get(g, "train")
            counts[s] += 1
            rows.append((p, c, f"{c}_{g}", s))
        print(f"{c:<17} images={len(paths):>6} groups={len(groups):>5} {counts}")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["path", "label", "group", "split"])
        w.writerows(rows)
    print(f"Saved {len(rows)} rows -> {args.out}")


if __name__ == "__main__":
    main()
