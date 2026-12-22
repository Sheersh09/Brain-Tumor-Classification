"""
Does the leakage actually help the model? The causal test.

Comparing leaked with clean test images can't answer this, because the two
groups differ in class mix and image source. So change ONE thing instead: train
the same model with and without the training images that have a copy in the test
set, then compare accuracy on the very same test images. If memorised copies
matter, accuracy on the leaked test images should fall once they are removed.

Caveat: nearly all leaked meningiomas come from one image source, so removing
the copies also removes most training examples from that source. A drop mixes
"no copy to remember" with "source barely seen in training".

Uses MobileNetV2 with BatchNorm recalibration, the paper's input scaling, and
several seeds. The "with copies" weights come from diagnose_mobilenet.py (run
it first with the same seeds).
    python leakage_ablation.py --seeds 0 1 2
"""
import argparse
import os

import numpy as np
import pandas as pd
import tensorflow as tf

from config import BATCH_SIZE, CLASS_NAMES, EPOCHS, MODELS_DIR, RESULTS_TABLES_DIR
from dataset import (clean_test_mask, drop_leaked_train, load_processed_arrays,
                     load_test_files, make_tf_dataset)
from metrics_utils import accuracy_on
from models import build_model, recalibrate_batchnorm


def main(seeds):
    (x_all, y_all), (x_test, y_test) = load_processed_arrays()
    x_dedup, y_dedup = drop_leaked_train(x_all, y_all)
    clean = clean_test_mask(load_test_files())
    x_te = x_test.astype("float32") / 255.0
    men, nt = y_test == CLASS_NAMES.index("meningioma"), y_test == CLASS_NAMES.index("notumor")
    print(f"training images: {len(x_all)} with copies, {len(x_dedup)} without")
    rows = []
    for seed in seeds:
        for setup, (x, y) in {"with copies": (x_all, y_all), "copies removed": (x_dedup, y_dedup)}.items():
            tf.keras.backend.clear_session()
            tf.keras.utils.set_random_seed(seed)
            model = build_model("mobilenetv2")
            if setup == "with copies":
                model.load_weights(os.path.join(MODELS_DIR, f"diag_paper_{seed}.weights.h5"))
            else:
                model.fit(make_tf_dataset(x, y, True, BATCH_SIZE, seed=seed), epochs=EPOCHS, verbose=2)
            sub = np.random.default_rng(0).permutation(len(x))[:1920]
            recalibrate_batchnorm(model, x[sub].astype("float32") / 255.0)
            pred = np.argmax(model.predict(x_te, batch_size=64, verbose=0), 1)
            wrong_as = np.bincount(pred[~clean & men], minlength=len(CLASS_NAMES)) / (~clean & men).sum()
            rows.append({"training_set": setup, "seed": seed,
                         "official": accuracy_on(y_test, pred, np.ones(len(y_test), bool)),
                         "leaked_images": accuracy_on(y_test, pred, ~clean),
                         "leaked_meningioma": accuracy_on(y_test, pred, ~clean & men),
                         **{f"leaked_men_called_{c}": float(wrong_as[i]) for i, c in enumerate(CLASS_NAMES)
                            if c != "meningioma"},
                         "leaked_notumor": accuracy_on(y_test, pred, ~clean & nt),
                         "clean_images": accuracy_on(y_test, pred, clean)})
            print(rows[-1], flush=True)
            pd.DataFrame(rows).to_csv(os.path.join(RESULTS_TABLES_DIR, "leakage_ablation.csv"),
                                      index=False, float_format="%.4f")
    print(pd.DataFrame(rows).groupby("training_set").agg(["mean", "std"]).round(4).T)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    main(ap.parse_args().seeds)
