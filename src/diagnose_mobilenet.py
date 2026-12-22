"""
Why does MobileNetV2 fail when the other five backbones reach ~95%+?

Two hypotheses, tested one change at a time:
  H1  wrong input range : its ImageNet weights expect [-1, 1], the paper feeds [0, 1]
  H2  stale BatchNorm   : Keras' MobileNetV2 uses BN momentum 0.999, so 5 short
                          epochs aren't enough for the moving averages (used only
                          at inference) to move from ImageNet to MRI statistics

For every (input mode, seed) it trains with the paper's settings, then scores
the SAME trained weights twice: as they are, and after re-estimating the
BatchNorm averages on training images (no learned weight changes).
It also reports accuracy with BatchNorm in training mode on training images: if
that is high while inference-mode accuracy is low, the learned weights are fine
and only the averages are wrong.

Runs on CPU (about 10 minutes per training) or GPU.
    python diagnose_mobilenet.py --seeds 0 1 2
"""
import argparse
import os

import numpy as np
import pandas as pd
import tensorflow as tf

from config import BATCH_SIZE, EPOCHS, MODELS_DIR, RESULTS_TABLES_DIR
from dataset import clean_test_mask, load_processed_arrays, load_test_files, make_tf_dataset
from metrics_utils import accuracy_on
from models import INPUT_MODES, build_model, recalibrate_batchnorm


def batch_mode_accuracy(model, x01, y, batch_size=64):
    """Accuracy using each batch's own BN statistics (dropout is also active)."""
    hits = [(np.argmax(model(x01[i:i + batch_size], training=True), 1) == y[i:i + batch_size])
            for i in range(0, len(x01), batch_size)]
    return float(np.concatenate(hits).mean())


def score(model, x_tr, y_tr, x_te, y_te, clean):
    pred = np.argmax(model.predict(x_te, batch_size=64, verbose=0), 1)
    train_pred = np.argmax(model.predict(x_tr, batch_size=64, verbose=0), 1)
    everything = np.ones(len(y_te), bool)
    return {"train_acc": float((train_pred == y_tr).mean()),
            "test_acc": accuracy_on(y_te, pred, everything),
            "clean_test_acc": accuracy_on(y_te, pred, clean),
            "recall_glioma": accuracy_on(y_te, pred, y_te == 0),
            "recall_pituitary": accuracy_on(y_te, pred, y_te == 3)}


def main(seeds, epochs):
    (x_train, y_train), (x_test, y_test) = load_processed_arrays()
    clean = clean_test_mask(load_test_files())
    x_te = x_test.astype("float32") / 255.0
    sub = np.random.default_rng(0).permutation(len(x_train))[:1920]   # fixed subset for speed
    x_sub, y_sub = x_train[sub].astype("float32") / 255.0, y_train[sub]
    out = os.path.join(RESULTS_TABLES_DIR, "mobilenet_diagnosis.csv")
    rows = []
    for seed in seeds:
        for mode in INPUT_MODES:
            tf.keras.backend.clear_session()
            tf.keras.utils.set_random_seed(seed)
            model = build_model("mobilenetv2", input_mode=mode)
            model.fit(make_tf_dataset(x_train, y_train, True, BATCH_SIZE, seed=seed),
                      epochs=epochs, verbose=2)
            os.makedirs(MODELS_DIR, exist_ok=True)
            model.save_weights(os.path.join(MODELS_DIR, f"diag_{mode}_{seed}.weights.h5"))
            before = score(model, x_sub, y_sub, x_te, y_test, clean)
            saved = [w.numpy() for w in model.weights]
            batch_acc = batch_mode_accuracy(model, x_sub, y_sub)
            for w, v in zip(model.weights, saved):  # the pass above moved BN averages; undo it
                w.assign(v)
            recalibrate_batchnorm(model, x_sub)
            after = score(model, x_sub, y_sub, x_te, y_test, clean)
            for bn, s in (("as trained", before), ("recalibrated", after)):
                rows.append({"input": mode, "batchnorm": bn, "seed": seed,
                             "train_acc_batch_stats": batch_acc, **s})
                print(rows[-1], flush=True)
            pd.DataFrame(rows).to_csv(out, index=False, float_format="%.4f")
    print(pd.DataFrame(rows).groupby(["input", "batchnorm"]).mean(numeric_only=True).round(3))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    a = ap.parse_args()
    main(a.seeds, a.epochs)
