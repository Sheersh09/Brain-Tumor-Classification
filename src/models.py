"""Model architecture from Table 1 of the paper on top of any of the
six pretrained backbones:

    Input(128,128,3) -> BaseModel -> Flatten -> Dropout(0.3)
    -> Dense(128, relu) -> Dropout(0.2) -> Dense(4, softmax)

Design note / assumption: the paper doesn't explicitly say whether the base model's ImageNet weights are frozen or fine-tuned (unfrozen). Given the
5-epoch training run still reaches ~97-99% *training* accuracy across every backbone (Table 8), the base must be trainable — a frozen feature extractor 
feeding only a small dense head would not fit that fast on a 4-class medical task. 
Default here is `trainable_base=True` (full fine-tuning). Set it to False if you want the frozen-feature-extractor variant instead.
"""
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, applications

from config import IMAGE_SIZE, DROPOUT_1, DROPOUT_2, DENSE_UNITS, LEARNING_RATE

BACKBONE_CONSTRUCTORS = {
    "xception": applications.Xception,
    "mobilenetv2": applications.MobileNetV2,
    "inceptionv3": applications.InceptionV3,
    "resnet50": applications.ResNet50,
    "vgg16": applications.VGG16,
    "densenet121": applications.DenseNet121,
}


# What each backbone's ImageNet weights were trained to receive, written as
# x_native = x * scale + offset for x in [0, 1].
#   tf    : [-1, 1]                       (Xception, InceptionV3, MobileNetV2)
#   torch : ImageNet mean/std             (DenseNet)
#   caffe : 0-255, mean-subtracted, BGR   (VGG16, ResNet50)
# Our three channels are copies of one gray channel, so "RGB -> BGR" only
# changes which mean is subtracted from which channel.
_TF = ([2.0] * 3, [-1.0] * 3)
_TORCH = ([1 / 0.229, 1 / 0.224, 1 / 0.225], [-0.485 / 0.229, -0.456 / 0.224, -0.406 / 0.225])
_CAFFE = ([255.0] * 3, [-103.939, -116.779, -123.68])
NATIVE_SCALING = {"xception": _TF, "inceptionv3": _TF, "mobilenetv2": _TF,
                  "densenet121": _TORCH, "vgg16": _CAFFE, "resnet50": _CAFFE}
INPUT_MODES = ("paper", "native")


def recalibrate_batchnorm(model, images01, batch_size: int = 64):
    """
    Re-estimate every BatchNorm layer's moving mean/variance WITHOUT changing
    any learned weight: run training images through the network in training
    mode (forward passes only, no gradients).

    Why: at inference BatchNorm uses moving averages collected during training.
    Keras' MobileNetV2 updates them with momentum 0.999, so after a short
    5-epoch fine-tune they still partly describe ImageNet, not MRI.
    Uses training images only, so nothing leaks from the test set.

    This is an exact running mean ("PreciseBN"): batch k gets weight 1/k, so
    the first batch replaces the stale values completely. A fixed momentum such
    as 0.9 keeps a few percent of them, which is enough to hurt.
    """
    bns = [l for l in model._flatten_layers() if isinstance(l, layers.BatchNormalization)]
    old = [l.momentum for l in bns]
    order = np.random.default_rng(0).permutation(len(images01))
    for k, i in enumerate(range(0, len(order) - batch_size + 1, batch_size)):
        for l in bns:
            l.momentum = k / (k + 1)  # new_mean = old * k/(k+1) + batch * 1/(k+1)
        model(tf.convert_to_tensor(images01[order[i:i + batch_size]], tf.float32), training=True)
    for l, m in zip(bns, old):
        l.momentum = m
    return model


def build_model(backbone_name: str, image_size: int = IMAGE_SIZE, num_classes: int = 4,
                 trainable_base: bool = True, pretrained: bool = True, input_mode: str = "paper") -> tf.keras.Model:
    """`pretrained=False` starts from random weights: only for offline smoke
    tests. Real runs need ImageNet weights, which is the whole point of
    transfer learning (see docs/CONCEPTS.md).
    `input_mode="paper"` feeds [0, 1] pixels to every backbone, as the paper
    does; "native" rescales to the range that backbone was pretrained on."""
    if input_mode not in INPUT_MODES:
        raise ValueError(f"input_mode must be one of {INPUT_MODES}")
    key = backbone_name.lower()
    if key not in BACKBONE_CONSTRUCTORS:
        raise ValueError(f"Unknown backbone '{backbone_name}'. Choose from {list(BACKBONE_CONSTRUCTORS)}")

    base = BACKBONE_CONSTRUCTORS[key](
        include_top=False, weights="imagenet" if pretrained else None, input_shape=(image_size, image_size, 3)
    )
    base.trainable = trainable_base

    inputs = layers.Input(shape=(image_size, image_size, 3))
    # No explicit `training=` here: Keras propagates the right mode (train vs
    # evaluate/predict) so BatchNorm uses moving averages at inference time.
    x = inputs
    if input_mode == "native":
        scale, offset = NATIVE_SCALING[key]
        x = layers.Rescaling(scale=scale, offset=offset, name="native_scaling")(x)
    x = base(x)
    x = layers.Flatten()(x)
    x = layers.Dropout(DROPOUT_1)(x)
    x = layers.Dense(DENSE_UNITS, activation="relu")(x)
    x = layers.Dropout(DROPOUT_2)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = models.Model(inputs, outputs, name=f"{key}_brain_tumor")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["sparse_categorical_accuracy"],
    )
    return model
