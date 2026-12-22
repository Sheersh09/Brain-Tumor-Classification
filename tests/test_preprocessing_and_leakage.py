import cv2
import numpy as np

from check_leakage import dhash
from data_preprocessing import preprocess_image


def _fake_scan(seed=0):
    """Dark frame with a bright 'head' off-centre and some texture inside it."""
    rng = np.random.default_rng(seed)
    img = np.zeros((300, 400), np.uint8)
    cv2.ellipse(img, (250, 150), (90, 110), 0, 0, 360, 130, -1)
    for _ in range(12):
        x, y = rng.integers(190, 310), rng.integers(70, 230)
        cv2.circle(img, (int(x), int(y)), int(rng.integers(8, 25)), int(rng.integers(60, 250)), -1)
    return img


def _write(tmp_path, name, img, quality=95):
    path = str(tmp_path / name)
    cv2.imwrite(path, img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return path


def test_crop_removes_background_and_keeps_shape(tmp_path):
    out = preprocess_image(_write(tmp_path, "a.jpg", _fake_scan()), 128)
    assert out.shape == (128, 128, 3) and out.dtype == np.uint8
    assert np.array_equal(out[..., 0], out[..., 2])       # gray copied to 3 channels
    assert (out[..., 0] > 20).mean() > 0.70               # brain now fills the frame


def test_blank_image_does_not_crash(tmp_path):
    out = preprocess_image(_write(tmp_path, "b.png", np.zeros((64, 64), np.uint8)), 128)
    assert out.shape == (128, 128, 3)


def test_dhash_survives_recompression_but_separates_images(tmp_path):
    a = _write(tmp_path, "a.jpg", _fake_scan(0))
    dimmer = _write(tmp_path, "a2.jpg", (_fake_scan(0) * 0.9).astype(np.uint8), quality=60)
    other = _write(tmp_path, "c.jpg", _fake_scan(7))
    same, diff = (dhash(a) != dhash(dimmer)).sum(), (dhash(a) != dhash(other)).sum()
    assert same < diff
    assert diff > 10  # the project's near-duplicate threshold
