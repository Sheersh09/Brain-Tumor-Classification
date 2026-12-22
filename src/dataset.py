"""
Builds tf.data.Dataset objects from the cached, preprocessed .npy arrays.

Implements Section 2.3 exactly:
  - random brightness factor in [0.8, 1.2]
  - random contrast factor in [0.8, 1.2]
  - normalize by dividing by 255 (done AFTER the brightness/contrast step)

The paper's text says augmentation/preprocessing was applied to both the
training and testing datasets (Section 2.3). Random brightness/contrast on
test images would make reported accuracy vary run to run, so the default
here is: augment TRAIN only; the test set gets only the deterministic
normalization (/255). Pass `augment_test=True` to make_tf_dataset to follow
the paper's wording literally. Flagged again in README.md.
"""
import numpy as np
import tensorflow as tf

from config import PROCESSED_DIR, BRIGHTNESS_RANGE, CONTRAST_RANGE, SEED
import os


def load_processed_arrays():
    x_train = np.load(os.path.join(PROCESSED_DIR, "x_train.npy"))
    y_train = np.load(os.path.join(PROCESSED_DIR, "y_train.npy"))
    x_test = np.load(os.path.join(PROCESSED_DIR, "x_test.npy"))
    y_test = np.load(os.path.join(PROCESSED_DIR, "y_test.npy"))
    return (x_train, y_train), (x_test, y_test)


def _random_brightness_contrast(image: tf.Tensor) -> tf.Tensor:
    image = tf.cast(image, tf.float32)

    b_factor = tf.random.uniform([], BRIGHTNESS_RANGE[0], BRIGHTNESS_RANGE[1])
    image = image * b_factor

    c_factor = tf.random.uniform([], CONTRAST_RANGE[0], CONTRAST_RANGE[1])
    mean = tf.reduce_mean(image, axis=[0, 1], keepdims=True)
    image = (image - mean) * c_factor + mean

    return tf.clip_by_value(image, 0.0, 255.0)


def _augment_and_normalize(image, label):
    image = _random_brightness_contrast(image)
    image = image / 255.0
    return image, label


def _normalize_only(image, label):
    image = tf.cast(image, tf.float32) / 255.0
    return image, label


def make_tf_dataset(images, labels, training: bool, batch_size: int, augment_test: bool = False, seed: int = SEED):
    ds = tf.data.Dataset.from_tensor_slices((images, labels))
    if training:
        ds = ds.shuffle(buffer_size=len(images), seed=seed, reshuffle_each_iteration=True)
        ds = ds.map(_augment_and_normalize, num_parallel_calls=tf.data.AUTOTUNE)
    else:
        map_fn = _augment_and_normalize if augment_test else _normalize_only
        ds = ds.map(map_fn, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds


# ---------------------------------------------------------------------------
# Leakage-aware evaluation helpers (see check_leakage.py)
# ---------------------------------------------------------------------------
from config import PROJECT_ROOT  # noqa: E402

CLEAN_TEST_LIST = os.path.join(PROJECT_ROOT, "results", "leakage", "clean_test_files.txt")


def _split_key(path: str) -> str:
    """'anything/Testing/glioma/x.jpg' -> 'Testing/glioma/x.jpg' (works with any RAW_DIR)."""
    return "/".join(path.replace("\\", "/").split("/")[-3:])


def load_test_files():
    """Test-set file names in the same row order as x_test.npy (None if not cached)."""
    path = os.path.join(PROCESSED_DIR, "test_files.npy")
    return np.load(path) if os.path.exists(path) else None


def clean_test_mask(test_files):
    """
    Boolean mask over the test rows: True = this test image has NO exact or
    near duplicate in the training set. Returns None if the leakage audit
    hasn't been run or the file list isn't available.
    """
    if test_files is None or not os.path.exists(CLEAN_TEST_LIST):
        return None
    with open(CLEAN_TEST_LIST) as f:
        clean = {_split_key(line.strip()) for line in f if line.strip()}
    return np.array([_split_key(str(p)) in clean for p in test_files])


LEAKY_TRAIN_LIST = os.path.join(PROJECT_ROOT, "results", "leakage", "leaky_train_files.txt")


def drop_leaked_train(x_train, y_train):
    """
    Remove every training image that has a copy in the test set, so that ALL
    official test images can be scored honestly. This is better than only
    filtering the test set, which leaves just 41 'no tumor' test images.
    """
    files = np.load(os.path.join(PROCESSED_DIR, "train_files.npy"))
    with open(LEAKY_TRAIN_LIST) as f:
        leaky = {_split_key(line.strip()) for line in f if line.strip()}
    keep = np.array([_split_key(str(p)) not in leaky for p in files])
    return x_train[keep], y_train[keep]
