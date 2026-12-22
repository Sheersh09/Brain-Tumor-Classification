"""
How sure are we about the numbers? Uses only the saved predictions (no GPU).

1. Bootstrap 95% confidence interval for each model's test accuracy.
2. McNemar's exact test for each pair of models: they were scored on the SAME
   images, so only the images where exactly one of the two is right matter.
   P-values are Holm-corrected because 15 pairs are tested.
3. Class-mix-adjusted clean accuracy. The deduplicated test set has a very
   different class mix from the official one (41 vs 405 'no tumor' images), so
   comparing the raw scores mixes up "no leaked copies" with "fewer easy
   images". The adjustment takes per-class accuracy on clean images and weights
   it by the OFFICIAL class mix.
    python significance.py
"""
import os
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from config import BACKBONES, CLASS_NAMES, RESULTS_TABLES_DIR, SEED
from dataset import clean_test_mask


def bootstrap_ci(correct, n_boot=5000, seed=SEED):
    rng = np.random.default_rng(seed)
    means = rng.binomial(len(correct), np.mean(correct), n_boot) / len(correct)
    return tuple(np.percentile(means, [2.5, 97.5]))


def mcnemar_p(correct_a, correct_b):
    a_only = int((correct_a & ~correct_b).sum())
    b_only = int((~correct_a & correct_b).sum())
    n = a_only + b_only
    return 1.0 if n == 0 else float(binomtest(a_only, n, 0.5).pvalue)


def holm(pvals):
    """Holm step-down correction; returns adjusted p-values in the input order."""
    order, m, adj, running = np.argsort(pvals), len(pvals), np.empty(len(pvals)), 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * pvals[i])
        adj[i] = min(1.0, running)
    return adj


def class_mix_adjusted(correct, y_true, clean, n_classes=len(CLASS_NAMES)):
    return float(sum((y_true == c).mean() * correct[clean & (y_true == c)].mean() for c in range(n_classes)))


def main():
    correct, rows = {}, []
    for b in BACKBONES:
        d = np.load(os.path.join(RESULTS_TABLES_DIR, f"{b}_test_predictions.npz"))
        y, ok, clean = d["y_true"], d["probs"].argmax(1) == d["y_true"], clean_test_mask(d["files"])
        correct[b] = ok
        lo, hi = bootstrap_ci(ok)
        clo, chi = bootstrap_ci(ok[clean])
        adj = class_mix_adjusted(ok, y, clean)
        men = y == CLASS_NAMES.index("meningioma")
        rows.append({"model": b, "official": ok.mean(), "official_lo": lo, "official_hi": hi,
                     "clean_raw": ok[clean].mean(), "clean_lo": clo, "clean_hi": chi,
                     "clean_mix_adjusted": adj, "raw_gap": ok.mean() - ok[clean].mean(),
                     "adjusted_gap": ok.mean() - adj,
                     "meningioma_leaked": ok[men & ~clean].mean(), "meningioma_clean": ok[men & clean].mean()})
    df = pd.DataFrame(rows).sort_values("official", ascending=False)
    df.to_csv(os.path.join(RESULTS_TABLES_DIR, "significance.csv"), index=False, float_format="%.4f")
    print(df.round(3).to_string(index=False))

    pairs = list(combinations(df["model"], 2))
    raw = [mcnemar_p(correct[a], correct[b]) for a, b in pairs]
    out = pd.DataFrame({"model_a": [a for a, _ in pairs], "model_b": [b for _, b in pairs],
                        "p_raw": raw, "p_holm": holm(raw)})
    out["significant_0.05"] = out["p_holm"] < 0.05
    out.to_csv(os.path.join(RESULTS_TABLES_DIR, "mcnemar_pairs.csv"), index=False, float_format="%.4g")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
