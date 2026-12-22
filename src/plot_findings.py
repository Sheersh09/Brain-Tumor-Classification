"""Draws the README figures from the saved result files (no training needed)."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from config import PROJECT_ROOT, RESULTS_PLOTS_DIR, RESULTS_TABLES_DIR

INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#b4b4b4"
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "font.family": "DejaVu Sans",
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID})


def _clean(ax):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(length=0)
    ax.set_axisbelow(True)


def findings():
    with open(os.path.join(PROJECT_ROOT, "results", "leakage", "shortcut_test.json")) as f:
        blind = json.load(f)["official"]
    diag = pd.read_csv(os.path.join(RESULTS_TABLES_DIR, "mobilenet_diagnosis.csv"))
    paper = diag[diag.input == "paper"].pivot(index="seed", columns="batchnorm", values="test_acc") * 100

    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw={"wspace": 0.28})
    vals = [blind["tumor_vs_notumor"]["size_512_rule"]["balanced_accuracy"] * 100,
            blind["four_class"]["histogram_accuracy"] * 100]
    guess = [50, blind["four_class"]["majority_accuracy"] * 100]
    names = ["File is 512×512?\n(tumor / no tumor)", "Brightness histogram\n(4 classes)"]
    for i, (v, g) in enumerate(zip(vals, guess)):
        a.bar(i - 0.17, v, 0.3, color=BLUE, label="Blind model" if i == 0 else None)
        a.bar(i + 0.17, g, 0.3, color=GRAY, label="Guessing" if i == 0 else None)
        a.text(i - 0.17, v + 1.5, f"{v:.0f}%", ha="center", weight="bold")
        a.text(i + 0.17, g + 1.5, f"{g:.0f}%", ha="center", color=MUTED)
    a.set_xticks([0, 1], names)
    a.set_title("Models that can't see the brain still score well", loc="left", weight="bold", fontsize=11, pad=24)
    a.set_ylabel("Score, official test set (%)")
    a.legend(frameon=False, ncol=2, loc="lower left", bbox_to_anchor=(-0.02, 0.99), fontsize=9)

    for _, row in paper.iterrows():
        b.plot([0, 1], [row["as trained"], row["recalibrated"]], color=ORANGE, lw=2, marker="o", ms=8,
               markeredgecolor="white", markeredgewidth=1.5)
    y_prev = 200
    for v in sorted(paper["as trained"], reverse=True):  # keep labels of close points apart
        y_prev = min(v, y_prev - 5)
        b.text(-0.06, y_prev, f"{v:.0f}%", ha="right", va="center")
    b.text(1.06, paper["recalibrated"].mean(), f"{paper['recalibrated'].min():.0f}–{paper['recalibrated'].max():.0f}%",
           va="center", weight="bold")
    b.set_xlim(-0.45, 1.45)
    b.set_xticks([0, 1], ["As trained", "BatchNorm averages\nrefreshed"])
    b.set_title("MobileNetV2: same weights, no retraining", loc="left", weight="bold", fontsize=11, pad=24)
    b.text(0, 1.03, "One line per training run", transform=b.transAxes, color=MUTED, fontsize=9)
    b.set_ylabel("Test accuracy (%)")
    for ax in (a, b):
        _clean(ax)
        ax.set_ylim(0, 105)
        ax.grid(axis="y", color=GRID, lw=0.8)
    out = os.path.join(PROJECT_ROOT, "docs", "assets", "findings.png")
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved", out)


def run_variation():
    df = pd.read_csv(os.path.join(RESULTS_TABLES_DIR, "run_history.csv"))
    cols = ["run1_official", "run2_official", "run3_official"]
    fig, ax = plt.subplots(figsize=(8.5, 3.9))
    for i, row in df.iterrows():
        v = [100 * row[c] for c in cols]
        ax.plot([min(v), max(v)], [i, i], color=GRID, lw=4, zorder=1, solid_capstyle="round")
        for x, c, k in zip(v, (BLUE, ORANGE, AQUA), (1, 2, 3)):
            ax.scatter(x, i, s=75, color=c, edgecolor="white", linewidth=1.5, zorder=2, label=f"Run {k}" if i == 0 else None)
        ax.text(max(v) + 0.9, i, f"spread {max(v) - min(v):.1f}", va="center", fontsize=9, color=MUTED)
    ax.set_yticks(range(len(df)), df.model, color=INK)
    ax.invert_yaxis()
    ax.set_xlim(66, 104)
    ax.set_xticks([70, 75, 80, 85, 90, 95, 100])
    ax.set_xlabel("Official test accuracy (%)")
    ax.grid(axis="x", color=GRID, lw=0.8)
    _clean(ax)
    ax.legend(frameon=False, ncol=3, loc="lower left", bbox_to_anchor=(-0.01, 1.0), fontsize=9)
    out = os.path.join(RESULTS_PLOTS_DIR, "run_to_run_variation.png")
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved", out)


def leakage_effect():
    df = pd.read_csv(os.path.join(RESULTS_TABLES_DIR, "leakage_ablation.csv"))
    m = df.groupby("training_set").mean(numeric_only=True) * 100
    groups = [("official", "All test images\n(official score)"),
              ("clean_images", "Images that never\nhad a copy"),
              ("leaked_meningioma", "Meningiomas that\nhad a copy")]
    fig, ax = plt.subplots(figsize=(8.5, 3.9))
    for k, (setup, color, label) in enumerate([("with copies", GRAY, "Trained with the copies"),
                                               ("copies removed", BLUE, "Trained without them")]):
        for i, (col, _) in enumerate(groups):
            x = i + (k - 0.5) * 0.34
            ax.bar(x, m.loc[setup, col], 0.3, color=color, label=label if i == 0 else None)
            pts = df[df.training_set == setup][col] * 100
            ax.scatter([x] * len(pts), pts, s=12, color=INK, zorder=3)
            ax.text(x, max(pts) + 2, f"{m.loc[setup, col]:.1f}%", ha="center", weight="bold" if k else "normal")
    ax.set_xticks(range(3), [g[1] for g in groups])
    ax.set_ylim(0, 110)
    ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel("Accuracy (%)")
    ax.grid(axis="y", color=GRID, lw=0.8)
    _clean(ax)
    ax.legend(frameon=False, ncol=2, loc="lower left", bbox_to_anchor=(-0.01, 1.0), fontsize=9)
    out = os.path.join(RESULTS_PLOTS_DIR, "leakage_effect.png")
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved", out)


def improved_setup():
    cols = ["model", "testing_accuracy", "clean_testing_accuracy"]
    read = lambda f: pd.read_csv(os.path.join(RESULTS_TABLES_DIR, f))[cols].set_index("model") * 100
    old, new = read("model_comparison.csv"), read("model_comparison_improved.csv")
    order = [m for m in old.sort_values("testing_accuracy").index if m != "mobilenetv2"]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.7), sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, col, title in zip(axes, cols[1:], ["Official test set (1,311 images)", "Images that never had a copy (833)"]):
        for i, m in enumerate(order):
            a, b = old.loc[m, col], new.loc[m, col]
            ax.plot([a, b], [i, i], color=GRID, lw=4, zorder=1, solid_capstyle="round")
            ax.scatter(a, i, s=75, color=GRAY, edgecolor="white", linewidth=1.5, zorder=2, label="Paper's setup" if i == 0 else None)
            ax.scatter(b, i, s=75, color=BLUE, edgecolor="white", linewidth=1.5, zorder=3, label="Copies removed + fixes" if i == 0 else None)
            ax.text(max(a, b) + 0.5, i, f"{b - a:+.1f}", va="center", fontsize=9, color=MUTED)
        ax.set_xlim(89, 101)
        ax.set_xlabel("Accuracy (%)")
        ax.set_title(title, loc="left", weight="bold", fontsize=11, pad=8)
        ax.grid(axis="x", color=GRID, lw=0.8)
        _clean(ax)
    axes[0].set_yticks(range(len(order)), order, color=INK)
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, ncol=2, loc="upper left",
               bbox_to_anchor=(0.11, 1.07), fontsize=9)
    out = os.path.join(RESULTS_PLOTS_DIR, "improved_setup.png")
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved", out)


if __name__ == "__main__":
    findings()
    improved_setup()
    leakage_effect()
    run_variation()
