"""
Download the dataset release the paper used (7,023 images) into data/raw/.

The images are NOT stored in this git repo (300 MB of JPEGs makes every clone
slow and isn't what git is for). This script fetches them from Kaggle instead.

    python download_data.py            # paper's release (v1, 7,023 images) -> data/raw/
    python download_data.py --v2       # newer de-duplicated release        -> data/raw/v2/

Uses `kagglehub`, which can fetch public datasets without an API key. If
Kaggle asks for authentication, put kaggle.json in ~/.kaggle/ (Kaggle ->
Settings -> API -> Create New Token) and run it again.
"""
import argparse
import os
import shutil

from config import PROJECT_ROOT

DATASET = "masoudnickparvar/brain-tumor-mri-dataset"


def find_split_root(folder):
    """Return the directory that directly contains Training/ and Testing/."""
    for root, dirs, _ in os.walk(folder):
        if "Training" in dirs and "Testing" in dirs:
            return root
    raise FileNotFoundError(f"No Training/ + Testing/ folders found under {folder}")


def main(v2: bool):
    import kagglehub  # imported here so the rest of the project doesn't need it

    handle = DATASET if v2 else f"{DATASET}/versions/1"
    target = os.path.join(PROJECT_ROOT, "data", "raw", "v2") if v2 else os.path.join(PROJECT_ROOT, "data", "raw")
    print(f"Downloading {handle} ...")
    src = find_split_root(kagglehub.dataset_download(handle))

    for split in ("Training", "Testing"):
        dst = os.path.join(target, split)
        if os.path.exists(dst):
            print(f"[skip] {dst} already exists")
            continue
        shutil.copytree(os.path.join(src, split), dst)
        print(f"Copied {split}/ -> {dst}")

    for split in ("Training", "Testing"):
        counts = {c: len(os.listdir(os.path.join(target, split, c)))
                  for c in sorted(os.listdir(os.path.join(target, split)))}
        print(f"{split}: {counts}  (total {sum(counts.values())})")
    print("\nExpected for v1: Training 5,712 / Testing 1,311 images.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--v2", action="store_true", help="download the newer de-duplicated release")
    main(parser.parse_args().v2)
