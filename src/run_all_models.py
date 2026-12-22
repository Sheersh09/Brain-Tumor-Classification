"""
Step 5 of the build order: once train.py works for Xception, generalize to
the remaining five backbones, produce the Table 8-style comparison, and plot
the Figure 2-style weighted-accuracy bar chart.

Usage:
    python run_all_models.py            # skips backbones that already have a report
    python run_all_models.py --force    # retrain everything
    python run_all_models.py --force --debug   # quick pipeline check on 200 images
    python run_all_models.py --improved # this project's fixes; files get an "_improved" suffix
                                        # so the paper-setup results are never overwritten
"""
import os
import sys
import json
import pandas as pd
import matplotlib.pyplot as plt

from config import BACKBONES, RESULTS_TABLES_DIR, RESULTS_PLOTS_DIR
from train import train_and_evaluate


# The paper's setup plus the three fixes argued for in docs/CONCEPTS.md.
IMPROVED = {"input_mode": "native", "recalibrate_bn": True, "drop_leaked": True, "tag": "improved"}


def _plot_comparison(df: pd.DataFrame, suffix: str = ""):
    os.makedirs(RESULTS_PLOTS_DIR, exist_ok=True)
    plot_df = df.sort_values("testing_accuracy")
    plt.figure(figsize=(8, 5))
    has_clean = "clean_testing_accuracy" in plot_df and plot_df["clean_testing_accuracy"].notna().all()
    y = range(len(plot_df))
    h = 0.4 if has_clean else 0.7
    bars = plt.barh([i + (h / 2 if has_clean else 0) for i in y], plot_df["testing_accuracy"],
                    height=h, color="#4C72B0", label="Official test set")
    for bar, value in zip(bars, plot_df["testing_accuracy"]):
        plt.text(value, bar.get_y() + bar.get_height() / 2, f" {value:.3f}", va="center", fontsize=8)
    if has_clean:
        bars = plt.barh([i - h / 2 for i in y], plot_df["clean_testing_accuracy"],
                        height=h, color="#DD8452", label="Deduplicated test set")
        for bar, value in zip(bars, plot_df["clean_testing_accuracy"]):
            plt.text(value, bar.get_y() + bar.get_height() / 2, f" {value:.3f}", va="center", fontsize=8)
        plt.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False)
    plt.yticks(list(y), plot_df["model"])
    plt.xlim(0, 1.08)
    plt.xlabel("Test accuracy")
    plt.title("Model comparison" + (" (improved setup)" if suffix else ""))
    plt.tight_layout()
    out_path = os.path.join(RESULTS_PLOTS_DIR, f"model_comparison_bar{suffix}.png")
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved {out_path}")


def main():
    options = IMPROVED if "--improved" in sys.argv else {}
    suffix = "_improved" if options else ""
    rows = []
    for name in BACKBONES:
        print(f"\n{'=' * 25} {name} {'=' * 25}")
        report_path = os.path.join(RESULTS_TABLES_DIR, f"{name}{suffix}_report.json")
        if os.path.exists(report_path) and "--force" not in sys.argv:
            print(f"[skip] {name}: found {report_path} (add --force to retrain)")
            with open(report_path) as f:
                summary = json.load(f)["summary"]
        else:
            summary, _ = train_and_evaluate(name, debug="--debug" in sys.argv,
                                            pretrained="--no-pretrained" not in sys.argv, **options)
        rows.append({"model": name, **summary})

    df = pd.DataFrame(rows).sort_values("testing_accuracy", ascending=False).reset_index(drop=True)
    os.makedirs(RESULTS_TABLES_DIR, exist_ok=True)
    out_path = os.path.join(RESULTS_TABLES_DIR, f"model_comparison{suffix}.csv")
    df.to_csv(out_path, index=False)

    print("\n=== Final comparison (Table 8 equivalent) ===")
    print(df.to_string(index=False))
    print(f"\nSaved to {out_path}")

    _plot_comparison(df, suffix)


if __name__ == "__main__":
    main()
