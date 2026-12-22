"""
Grad-CAM: where did the CNN look when it made its prediction?

HOW IT WORKS (short version, details in docs/CONCEPTS.md)
1. Run the image through the network and keep the activations of the LAST
   convolutional layer: a stack of feature maps (e.g. 4x4x2048 for Xception
   at 128px), each one a coarse "detector" laid over the image.
2. Take the gradient of the predicted class LOGIT (the score before softmax)
   with respect to those maps: how much would nudging each map raise it?
   Using the softmax probability instead is a classic bug: when the model is
   ~100% sure, the softmax is flat, its gradient is ~0 and the map goes blank.
3. Average each map's gradient over space -> one importance weight per map.
4. Heatmap = ReLU(weighted sum of maps), upsampled to the image size.
   Bright = regions that pushed the model TOWARDS its prediction.

Why it matters here: a model can be accurate for the wrong reason (skull
shape, image borders, scanner artefacts). If the heatmap sits on the tumor,
that's evidence the model learned something real; if it sits on the skull
or the background, the accuracy number shouldn't be trusted.

Usage (from src/):
    python gradcam.py --backbone xception                 # auto-picks examples
    python gradcam.py --backbone xception --images a.jpg b.jpg
"""
import argparse
import os

import cv2
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from config import (BACKBONES, CLASS_NAMES, IMAGE_SIZE, MODELS_DIR, RESULTS_PLOTS_DIR,
                    RESULTS_TABLES_DIR, TEST_DIR, SEED)
from data_preprocessing import preprocess_image
from dataset import clean_test_mask


def _find_backbone(model):
    for layer in model.layers:
        if isinstance(layer, tf.keras.Model):
            return layer
    raise ValueError("Expected the pretrained backbone as a nested model (see models.py)")


def _last_conv_layer(backbone):
    """Last layer whose output is a 4-D feature map (batch, H, W, channels)."""
    for layer in reversed(backbone.layers):
        if len(layer.output.shape) == 4:
            return layer
    raise ValueError("No convolutional feature map found in backbone")


class GradCAM:
    def __init__(self, model):
        self.backbone = _find_backbone(model)
        conv_layer = _last_conv_layer(self.backbone)
        self.conv_layer_name = conv_layer.name
        # One forward pass that returns both the feature maps and the backbone output.
        self.feature_model = tf.keras.Model(self.backbone.inputs,
                                            [conv_layer.output, self.backbone.output])
        idx = model.layers.index(self.backbone)
        self.pre = [l for l in model.layers[:idx] if not isinstance(l, tf.keras.layers.InputLayer)]
        self.head = model.layers[idx + 1:-1]  # Flatten -> Dropout -> Dense -> Dropout
        self.classifier = model.layers[-1]    # Dense(4, softmax); applied by hand to get logits

    def __call__(self, image01, class_idx=None):
        """image01: (H, W, 3) float in [0, 1]. Returns (heatmap in [0,1], probs)."""
        x = tf.convert_to_tensor(image01[None], dtype=tf.float32)
        for layer in self.pre:  # e.g. native input scaling
            x = layer(x)
        with tf.GradientTape() as tape:
            conv_maps, h = self.feature_model(x, training=False)
            tape.watch(conv_maps)
            # If the last conv layer IS the backbone output, the head must start
            # from conv_maps itself so the gradient path goes through it.
            if conv_maps.shape == h.shape:
                h = conv_maps
            for layer in self.head:
                h = layer(h, training=False)
            logits = tf.matmul(h, self.classifier.kernel) + self.classifier.bias
            if class_idx is None:
                class_idx = int(tf.argmax(logits[0]))
            score = logits[:, class_idx]
        probs = tf.nn.softmax(logits)
        grads = tape.gradient(score, conv_maps)[0]          # (h, w, c)
        self.last_gradient_scale = float(tf.reduce_max(tf.abs(grads)))
        weights = tf.reduce_mean(grads, axis=(0, 1))        # (c,)
        cam = tf.nn.relu(tf.reduce_sum(conv_maps[0] * weights, axis=-1)).numpy()
        cam = cv2.resize(cam, (image01.shape[1], image01.shape[0]), interpolation=cv2.INTER_CUBIC)
        # Cubic upsampling overshoots slightly below 0; clip before normalising,
        # otherwise negative values wrap around when converted to uint8 for the colormap.
        cam = np.clip(cam, 0, None)
        cam = cam / cam.max() if cam.max() > 0 else cam
        return cam, probs[0].numpy()


def overlay(image01, cam, alpha=0.4):
    heat = cv2.applyColorMap(np.uint8(255 * np.clip(cam, 0, 1)), cv2.COLORMAP_JET)[..., ::-1] / 255.0
    return np.clip((1 - alpha) * image01 + alpha * heat, 0, 1)


def pick_examples(backbone, per_class=2, n_errors=4):
    """Correct examples from each class (deduplicated test set if available) + some mistakes."""
    rng = np.random.default_rng(SEED)
    pred_path = os.path.join(RESULTS_TABLES_DIR, f"{backbone}_test_predictions.npz")
    if os.path.exists(pred_path):
        data = np.load(pred_path)
        files = data["files"]
        if files.size:
            y_true, y_pred = data["y_true"], data["probs"].argmax(1)
            mask = clean_test_mask(files)
            mask = np.ones(len(files), bool) if mask is None else mask
            chosen = []
            for c in range(len(CLASS_NAMES)):
                idx = np.where(mask & (y_true == c) & (y_pred == c))[0]
                chosen += list(rng.choice(idx, min(per_class, len(idx)), replace=False))
            wrong = np.where(mask & (y_true != y_pred))[0]
            chosen += list(rng.choice(wrong, min(n_errors, len(wrong)), replace=False))
            base = os.path.dirname(TEST_DIR)
            return [(os.path.join(base, str(files[i])), CLASS_NAMES[y_true[i]]) for i in chosen]
    # Fallback: random test images straight from the folders.
    out = []
    for c in CLASS_NAMES:
        names = sorted(os.listdir(os.path.join(TEST_DIR, c)))
        for n in rng.choice(names, per_class, replace=False):
            out.append((os.path.join(TEST_DIR, c, n), c))
    return out


def main(backbone, image_paths=None):
    model = tf.keras.models.load_model(os.path.join(MODELS_DIR, f"{backbone}.keras"))
    cam = GradCAM(model)
    print(f"Grad-CAM on layer: {cam.conv_layer_name}")

    items = [(p, None) for p in image_paths] if image_paths else pick_examples(backbone)
    cols = min(4, len(items))
    rows = int(np.ceil(len(items) / cols))
    fig, axes = plt.subplots(rows * 2, cols, figsize=(3 * cols, 3.1 * rows * 2))
    axes = np.array(axes).reshape(rows * 2, cols)
    for ax in axes.flat:
        ax.axis("off")
    for k, (path, true_label) in enumerate(items):
        img = preprocess_image(path, IMAGE_SIZE).astype(np.float32) / 255.0  # same as dataset.py
        heat, probs = cam(img)
        pred = int(probs.argmax())
        r, c = (k // cols) * 2, k % cols
        axes[r, c].imshow(img)
        title = f"true: {true_label}" if true_label else os.path.basename(path)
        axes[r, c].set_title(title, fontsize=9)
        axes[r + 1, c].imshow(overlay(img, heat))
        wrong = true_label is not None and CLASS_NAMES[pred] != true_label
        axes[r + 1, c].set_title(f"pred: {CLASS_NAMES[pred]} ({probs[pred]:.0%})", fontsize=9,
                                 color="crimson" if wrong else "black")
    fig.suptitle(f"Grad-CAM — {backbone} (red titles = wrong predictions)", fontsize=12)
    plt.tight_layout(rect=[0, 0, 1, 0.97])  # leave room for the suptitle
    os.makedirs(RESULTS_PLOTS_DIR, exist_ok=True)
    out = os.path.join(RESULTS_PLOTS_DIR, f"{backbone}_gradcam.png")
    plt.savefig(out, dpi=130)
    plt.close()
    print(f"Saved {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", default="xception", choices=BACKBONES)
    parser.add_argument("--images", nargs="*", help="optional image paths; default picks test examples")
    parser.add_argument("--tag", default="", help="use a tagged run, e.g. 'improved'")
    args = parser.parse_args()
    main(f"{args.backbone}_{args.tag}" if args.tag else args.backbone, args.images)
