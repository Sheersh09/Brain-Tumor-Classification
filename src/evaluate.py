"""
Deeper evaluation of trained models, from the predictions train.py saved.
No GPU and no retraining needed: it only reads
results/tables/<backbone>_test_predictions.npz.

For each model it reports:
  - accuracy and per-class recall on the FULL vs DEDUPLICATED test set
  - macro ROC-AUC (how well the probabilities rank the right class first)
  - expected calibration error (ECE): do the confidences mean what they say?
and saves a reliability diagram per model plus results/tables/evaluation.csv.

Usage (from src/):
    python evaluate.py                    # every model that has predictions
    python evaluate.py --backbone xception
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import recall_score, roc_auc_score

from config import BACKBONES, CLASS_NAMES, RESULTS_TABLES_DIR, RESULTS_PLOTS_DIR
from dataset import clean_test_mask
from metrics_utils import expected_calibration_error, accuracy_on


def reliability_plot(probs, y_true, title, out_path):
    ece, conf, acc, n = expected_calibration_error(probs, y_true)
    edges = np.linspace(0, 1, len(conf) + 1)
    centers = (edges[:-1] + edges[1:]) / 2
    ok = n > 0
    plt.figure(figsize=(4.5, 4.5))
    plt.plot([0, 1], [0, 1], "--", color="gray", label="Perfect calibration")
    plt.bar(centers[ok], acc[ok], width=1 / len(conf), edgecolor="black",
            color="#4C72B0", alpha=0.8, label="Actual accuracy")
    plt.xlabel("Model confidence (max softmax probability)")
    plt.ylabel("Accuracy in that confidence bin")
    plt.title(f"{title}\nECE = {ece:.3f}", fontsize=10)
    plt.legend(loc="upper left", fontsize=8)
    plt.xlim(0, 1), plt.ylim(0, 1)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    return ece


def evaluate_one(name):
    path = os.path.join(RESULTS_TABLES_DIR, f"{name}_test_predictions.npz")
    if not os.path.exists(path):
        return None
    data = np.load(path, allow_pickle=False)
    probs, y_true = data["probs"], data["y_true"]
    files = data["files"] if data["files"].size else None
    y_pred = probs.argmax(axis=1)

    mask = clean_test_mask(files)
    if mask is None:
        mask = np.ones(len(y_true), dtype=bool)
        print(f"[{name}] no leakage audit found; 'clean' columns equal the full test set")

    row = {"model": name,
           "test_acc": accuracy_on(y_true, y_pred, np.ones_like(mask)),
           "clean_test_acc": accuracy_on(y_true, y_pred, mask),
           "n_test": len(y_true), "n_clean": int(mask.sum())}
    for split, m in (("", np.ones_like(mask)), ("clean_", mask)):
        recalls = recall_score(y_true[m], y_pred[m], labels=range(len(CLASS_NAMES)),
                               average=None, zero_division=0)
        for cls, r in zip(CLASS_NAMES, recalls):
            row[f"{split}recall_{cls}"] = float(r)
    try:
        row["macro_roc_auc"] = float(roc_auc_score(y_true, probs, multi_class="ovr", average="macro"))
    except ValueError:  # a class missing from a tiny debug subset
        row["macro_roc_auc"] = float("nan")
    row["ece"] = reliability_plot(probs, y_true, f"{name} reliability (full test set)",
                                  os.path.join(RESULTS_PLOTS_DIR, f"{name}_reliability.png"))
    row["mean_confidence_when_wrong"] = float(probs.max(axis=1)[y_pred != y_true].mean()) \
        if (y_pred != y_true).any() else float("nan")
    return row


def main(backbones, out_name="evaluation.csv"):
    os.makedirs(RESULTS_PLOTS_DIR, exist_ok=True)
    rows = [r for r in (evaluate_one(b) for b in backbones) if r]
    if not rows:
        print("No *_test_predictions.npz found. Train a model first (train.py).")
        return
    df = pd.DataFrame(rows).sort_values("clean_test_acc", ascending=False)
    out = os.path.join(RESULTS_TABLES_DIR, out_name)
    df.to_csv(out, index=False)
    cols = ["model", "test_acc", "clean_test_acc", "macro_roc_auc", "ece", "mean_confidence_when_wrong"]
    print(df[cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nSaved {out} and *_reliability.png plots")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", choices=BACKBONES, help="evaluate a single model")
    parser.add_argument("--tag", default="", help="evaluate a tagged run, e.g. 'improved'")
    args = parser.parse_args()
    names = [args.backbone] if args.backbone else BACKBONES
    main([f"{n}_{args.tag}" for n in names] if args.tag else names,
         f"evaluation_{args.tag}.csv" if args.tag else "evaluation.csv")
