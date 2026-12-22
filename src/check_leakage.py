"""
Train/test leakage audit for the Kaggle Brain Tumor MRI dataset.

WHY THIS EXISTS
---------------
A test set only measures generalization if the model has never seen those
images. The 7,023-image release (v1) is assembled from three public sources
(Figshare, SARTAJ, Br35H) and was split into Training/Testing folders without
de-duplication. If the same picture (or a near-identical slice of the same
patient) sits in both folders, the model can score well on it by
*remembering* it rather than *recognising* a tumor, which inflates test
accuracy.

WHAT IT DOES
------------
1. Exact duplicates: identical file bytes (MD5 hash) in train AND test.
2. Near duplicates: images that look the same after resizing, found with a
   perceptual "difference hash" (dHash). dHash shrinks the image to a tiny
   grid and records whether each pixel is brighter than its neighbour, so
   re-saving, re-compressing or slight brightness changes barely change the
   hash. Two images whose hashes differ in <= --max-distance bits (out of 256)
   are counted as near duplicates.
3. Label conflicts: near-duplicate pairs whose class labels DISAGREE, i.e.
   likely labelling noise in the dataset.

OUTPUTS (results/leakage/)
--------------------------
- leakage_summary.json   headline counts
- leakage_pairs.csv      every flagged test image and its closest train image
- clean_test_files.txt   test images with NO exact/near duplicate in train;
                         evaluate.py uses this for the "deduplicated" score
- leaky_train_files.txt  every TRAINING image that has a copy in the test set;
                         `train.py --drop-leaked-train` removes them, which
                         makes the full official test set honest to use
- leakage_examples.png   side-by-side examples for the README

Usage (from src/):
    python check_leakage.py                 # default threshold
    python check_leakage.py --max-distance 8
"""
import argparse
import csv
import hashlib
import json
import os

import cv2
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

from config import TRAIN_DIR, TEST_DIR, CLASS_NAMES, PROJECT_ROOT

OUT_DIR = os.path.join(PROJECT_ROOT, "results", "leakage")
HASH_SIZE = 16  # 16x16 = 256-bit hash; finer than the usual 8x8, fewer false matches


def list_images(split_dir):
    items = []
    for label in CLASS_NAMES:
        folder = os.path.join(split_dir, label)
        for name in sorted(os.listdir(folder)):
            items.append((os.path.join(folder, name), label))
    return items


def md5(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def dhash(path):
    gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    small = cv2.resize(gray, (HASH_SIZE + 1, HASH_SIZE), interpolation=cv2.INTER_AREA)
    return (small[:, 1:] > small[:, :-1]).flatten()


def index_split(items, desc):
    md5s, hashes = [], []
    for path, _ in tqdm(items, desc=desc):
        md5s.append(md5(path))
        hashes.append(dhash(path))
    return md5s, np.array(hashes, dtype=bool)


def save_examples(pairs, out_path, n=6):
    # Show exact duplicates and label conflicts first: they're the most telling.
    ordered = sorted(pairs, key=lambda p: (p["type"] != "exact", p["label_conflict"] != "yes"))
    picks = [p for p in ordered if p["label_conflict"] == "yes"][:2]
    picks += [p for p in ordered if p not in picks][: n - len(picks)]
    if not picks:
        return
    fig, axes = plt.subplots(2, len(picks), figsize=(2.6 * len(picks), 5.6))
    axes = np.array(axes).reshape(2, -1)
    for col, p in enumerate(picks):
        for row, (key, lab) in enumerate([("test_file", "test_label"), ("train_file", "train_label")]):
            img = cv2.imread(os.path.join(PROJECT_ROOT, p[key]), cv2.IMREAD_GRAYSCALE)
            ax = axes[row, col]
            ax.imshow(img, cmap="gray")
            ax.set_xticks([]), ax.set_yticks([])
            split = "TEST" if row == 0 else "TRAIN"
            ax.set_title(f"{split}: {p[lab]}", fontsize=9,
                         color="crimson" if p["label_conflict"] == "yes" else "black")
        axes[1, col].set_xlabel(f"{p['type']} (d={p['hamming_distance']})", fontsize=8)
    fig.suptitle("Test images (top) and their matching training images (bottom)", fontsize=11)
    plt.tight_layout()
    plt.savefig(out_path, dpi=130)
    plt.close()


def main(max_distance):
    os.makedirs(OUT_DIR, exist_ok=True)
    train, test = list_images(TRAIN_DIR), list_images(TEST_DIR)
    train_md5, train_hash = index_split(train, "hash train")
    test_md5, test_hash = index_split(test, "hash test")

    md5_to_train = {}
    for i, m in enumerate(train_md5):
        md5_to_train.setdefault(m, i)

    rel = lambda p: os.path.relpath(p, PROJECT_ROOT).replace(os.sep, "/")
    pairs, clean = [], []
    leaky_train = set()
    for j, (path, label) in enumerate(test):
        dist = (train_hash != test_hash[j]).sum(axis=1)
        same_bytes = np.array([m == test_md5[j] for m in train_md5])
        leaky_train.update(np.flatnonzero((dist <= max_distance) | same_bytes).tolist())
        if test_md5[j] in md5_to_train:
            i, kind = md5_to_train[test_md5[j]], "exact"
        else:
            i = int(dist.argmin())
            kind = "near" if dist[i] <= max_distance else None
        if kind is None:
            clean.append(rel(path))
            continue
        pairs.append({
            "test_file": rel(path), "test_label": label,
            "train_file": rel(train[i][0]), "train_label": train[i][1],
            "type": kind, "hamming_distance": int(dist[i]),
            "label_conflict": "yes" if train[i][1] != label else "no",
        })

    with open(os.path.join(OUT_DIR, "leakage_pairs.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(pairs[0].keys()) if pairs else ["test_file"])
        writer.writeheader()
        writer.writerows(pairs)
    with open(os.path.join(OUT_DIR, "clean_test_files.txt"), "w") as f:
        f.write("\n".join(clean) + "\n")

    with open(os.path.join(OUT_DIR, "leaky_train_files.txt"), "w") as f:
        f.write("\n".join(rel(train[i][0]) for i in sorted(leaky_train)) + "\n")

    per_class = {c: {"test_images": 0, "leaked": 0} for c in CLASS_NAMES}
    for _, label in test:
        per_class[label]["test_images"] += 1
    for p in pairs:
        per_class[p["test_label"]]["leaked"] += 1
    for c in per_class:
        per_class[c]["leaked_pct"] = round(100 * per_class[c]["leaked"] / per_class[c]["test_images"], 1)

    summary = {
        "train_images": len(train),
        "test_images": len(test),
        "near_duplicate_threshold_bits": f"{max_distance}/{HASH_SIZE * HASH_SIZE}",
        "exact_duplicates_in_train": sum(p["type"] == "exact" for p in pairs),
        "near_duplicates_in_train": sum(p["type"] == "near" for p in pairs),
        "total_leaked_test_images": len(pairs),
        "leaked_pct": round(100 * len(pairs) / len(test), 1),
        "label_conflicts": sum(p["label_conflict"] == "yes" for p in pairs),
        "clean_test_images": len(clean),
        "leaky_train_images": len(leaky_train),
        "leaky_train_per_class": {c: sum(train[i][1] == c for i in leaky_train) for c in CLASS_NAMES},
        "per_class": per_class,
    }
    with open(os.path.join(OUT_DIR, "leakage_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    save_examples(pairs, os.path.join(OUT_DIR, "leakage_examples.png"))

    print(json.dumps(summary, indent=2))
    print(f"\nSaved outputs to {OUT_DIR}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-distance", type=int, default=10,
                        help="max differing hash bits (of 256) to call two images near duplicates")
    main(parser.parse_args().max_distance)
