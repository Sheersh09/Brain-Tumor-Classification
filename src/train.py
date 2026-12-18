"""
Train + evaluate ONE backbone end to end.

Usage (from src/):
    python train.py --backbone xception
    python train.py --backbone xception --debug            # 200 images, 1 epoch: checks the code runs
    python train.py --backbone xception --debug --no-pretrained   # same, fully offline

Every run reports TWO test scores:
  - testing_accuracy        on the full official test set (what the paper reports)
  - clean_testing_accuracy  on test images with no duplicate in the training set
                            (needs check_leakage.py to have been run; see README)
The gap between the two is how much of the headline number comes from memorised
duplicates rather than generalisation.
"""
import argparse
import json
import os

import numpy as np
import tensorflow as tf

from config import (IMAGE_SIZE, BATCH_SIZE, EPOCHS, CLASS_NAMES, BACKBONES,
                    RESULTS_TABLES_DIR, RESULTS_PLOTS_DIR, MODELS_DIR, SEED)
from dataset import load_processed_arrays, make_tf_dataset, load_test_files, clean_test_mask
from models import build_model
from metrics_utils import compute_full_report, save_confusion_matrix, accuracy_on

DEBUG_SAMPLES = 200


def _subsample(x, y, n, files=None):
    rng = np.random.default_rng(SEED)
    idx = np.sort(rng.choice(len(x), size=min(n, len(x)), replace=False))
    return x[idx], y[idx], (files[idx] if files is not None else None)


def train_and_evaluate(backbone_name: str, epochs: int = EPOCHS, verbose: int = 1,
                       debug: bool = False, pretrained: bool = True):
    tf.keras.utils.set_random_seed(SEED)  # python/numpy/TF seeds
    for d in (RESULTS_TABLES_DIR, RESULTS_PLOTS_DIR, MODELS_DIR):
        os.makedirs(d, exist_ok=True)

    (x_train, y_train), (x_test, y_test) = load_processed_arrays()
    test_files = load_test_files()
    if debug:
        x_train, y_train, _ = _subsample(x_train, y_train, DEBUG_SAMPLES)
        x_test, y_test, test_files = _subsample(x_test, y_test, DEBUG_SAMPLES, test_files)
        epochs = 1
        print(f"[debug] {len(x_train)} train / {len(x_test)} test images, 1 epoch")

    train_ds = make_tf_dataset(x_train, y_train, training=True, batch_size=BATCH_SIZE)
    # Deterministic copies for evaluation (no shuffling, no random augmentation).
    train_eval_ds = make_tf_dataset(x_train, y_train, training=False, batch_size=BATCH_SIZE)
    test_ds = make_tf_dataset(x_test, y_test, training=False, batch_size=BATCH_SIZE)

    model = build_model(backbone_name, image_size=IMAGE_SIZE, num_classes=len(CLASS_NAMES),
                        pretrained=pretrained)
    if verbose:
        model.summary()

    model.fit(train_ds, epochs=epochs, verbose=verbose)

    train_loss, train_acc = model.evaluate(train_eval_ds, verbose=0)
    test_loss, test_acc = model.evaluate(test_ds, verbose=0)
    test_probs = model.predict(test_ds, verbose=0)
    y_pred = np.argmax(test_probs, axis=1)

    per_class, summary = compute_full_report(
        y_test, y_pred, CLASS_NAMES, train_acc, test_acc, train_loss, test_loss,
        n_train=len(y_train), n_test=len(y_test),
    )

    mask = clean_test_mask(test_files)
    if mask is not None and mask.any():
        summary["clean_testing_accuracy"] = accuracy_on(y_test, y_pred, mask)
        summary["leaked_testing_accuracy"] = accuracy_on(y_test, y_pred, ~mask)
        summary["n_clean_test"] = int(mask.sum())
        save_confusion_matrix(
            y_test[mask], y_pred[mask], CLASS_NAMES,
            os.path.join(RESULTS_PLOTS_DIR, f"{backbone_name}_confusion_matrix_clean.png"),
            title=f"{backbone_name} (deduplicated test set)",
        )
    else:
        print("[info] No leakage audit found: run check_leakage.py (and re-run "
              "prepare_dataset.py) to also get the deduplicated test score.")

    save_confusion_matrix(
        y_test, y_pred, CLASS_NAMES,
        os.path.join(RESULTS_PLOTS_DIR, f"{backbone_name}_confusion_matrix.png"),
        title=f"{backbone_name} confusion matrix",
    )

    # Saved so evaluate.py can analyse calibration/ROC later without retraining.
    np.savez(os.path.join(RESULTS_TABLES_DIR, f"{backbone_name}_test_predictions.npz"),
             probs=test_probs, y_true=y_test,
             files=test_files if test_files is not None else np.array([]))

    report_path = os.path.join(RESULTS_TABLES_DIR, f"{backbone_name}_report.json")
    with open(report_path, "w") as f:
        json.dump({"per_class": per_class, "summary": summary}, f, indent=2)

    model.save(os.path.join(MODELS_DIR, f"{backbone_name}.keras"))

    print(f"\n== {backbone_name} summary ==")
    print(json.dumps(summary, indent=2))
    print(f"Saved report to {report_path}")
    return summary, per_class


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", default="xception", choices=BACKBONES)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--debug", action="store_true",
                        help=f"use {DEBUG_SAMPLES} images and 1 epoch to check the pipeline quickly")
    parser.add_argument("--no-pretrained", action="store_true",
                        help="random init instead of ImageNet weights (offline smoke tests only)")
    args = parser.parse_args()
    train_and_evaluate(args.backbone, epochs=args.epochs, debug=args.debug,
                       pretrained=not args.no_pretrained)
