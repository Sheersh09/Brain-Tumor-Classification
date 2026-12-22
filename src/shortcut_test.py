"""
Shortcut test: how far do you get WITHOUT looking at any anatomy?

If a trivial model that never sees shapes or lesions can separate the classes,
the dataset carries giveaway cues about where each image came from, and a CNN
is free to use them too. Three deliberately "blind" baselines:

  size       one rule on the ORIGINAL file: 512x512 pixels -> tumor
  histogram  logistic regression on a 32-bin brightness histogram of the
             preprocessed 128x128 image (all spatial information destroyed)
  majority   always answer the most common training class

Everything is fitted on training images and scored on the test set; the
deduplicated subset is reported too. CPU only, about a minute.
    python shortcut_test.py
"""
import json
import os

import cv2
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import CLASS_NAMES, PROJECT_ROOT, RAW_DIR, SEED
from dataset import clean_test_mask, load_processed_arrays, load_test_files

NOTUMOR = CLASS_NAMES.index("notumor")


def histogram_features(images, bins=32):
    """Brightness histogram per image: keeps 'how bright', discards 'where'."""
    return np.stack([np.bincount(im[..., 0].ravel() // (256 // bins), minlength=bins) / im[..., 0].size
                     for im in images])


def is_512(files):
    return np.array([cv2.imread(os.path.join(RAW_DIR, f)).shape[:2] == (512, 512) for f in files])


def binary_scores(y_tumor, pred_tumor):
    return {"accuracy": float((y_tumor == pred_tumor).mean()),
            "balanced_accuracy": float(balanced_accuracy_score(y_tumor, pred_tumor)),
            "tumor_recall": float(recall_score(y_tumor, pred_tumor)),
            "notumor_recall": float(recall_score(~y_tumor, ~pred_tumor))}


def main():
    (x_tr, y_tr), (x_te, y_te) = load_processed_arrays()
    files = load_test_files()
    clean = clean_test_mask(files)
    f_tr, f_te = histogram_features(x_tr), histogram_features(x_te)
    clf = lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, random_state=SEED))

    size_pred = is_512(files)
    hist2 = clf().fit(f_tr, y_tr != NOTUMOR).predict(f_te)
    hist4 = clf().fit(f_tr, y_tr).predict(f_te)
    majority = np.bincount(y_tr).argmax()

    res = {}
    for name, m in (("official", np.ones(len(y_te), bool)), ("deduplicated", clean)):
        res[name] = {
            "n": int(m.sum()), "n_notumor": int((y_te[m] == NOTUMOR).sum()),
            "tumor_vs_notumor": {"size_512_rule": binary_scores(y_te[m] != NOTUMOR, size_pred[m]),
                                 "histogram": binary_scores(y_te[m] != NOTUMOR, hist2[m])},
            "four_class": {
                "histogram_accuracy": float((hist4[m] == y_te[m]).mean()),
                "histogram_recall": dict(zip(CLASS_NAMES, recall_score(y_te[m], hist4[m], average=None).tolist())),
                "majority_accuracy": float((y_te[m] == majority).mean())}}
    men = y_te == CLASS_NAMES.index("meningioma")
    res["meningioma_leak_by_size"] = {
        "leaked_not_512": int((men & ~clean & ~size_pred).sum()), "leaked_512": int((men & ~clean & size_pred).sum()),
        "clean_not_512": int((men & clean & ~size_pred).sum()), "clean_512": int((men & clean & size_pred).sum())}
    out = os.path.join(PROJECT_ROOT, "results", "leakage", "shortcut_test.json")
    with open(out, "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
