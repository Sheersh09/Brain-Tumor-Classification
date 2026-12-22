import numpy as np
import pytest
import tensorflow as tf

from gradcam import GradCAM
from models import build_model, recalibrate_batchnorm


@pytest.fixture(params=["paper", "native"])
def model(request):
    tf.keras.utils.set_random_seed(0)
    return build_model("mobilenetv2", pretrained=False, input_mode=request.param)


@pytest.fixture
def image():
    return np.random.default_rng(0).random((128, 128, 3), dtype=np.float32)


def test_output_is_a_probability_distribution(model, image):
    p = model(image[None]).numpy()
    assert p.shape == (1, 4) and p.sum() == pytest.approx(1, abs=1e-5)


def test_gradcam_follows_the_same_path_as_the_model(model, image):
    heat, probs = GradCAM(model)(image)
    np.testing.assert_allclose(probs, model(image[None]).numpy()[0], atol=1e-5)
    assert heat.shape == (128, 128) and heat.min() >= 0 and heat.max() <= 1


def test_gradcam_does_not_vanish_when_the_model_is_certain(model, image):
    """Regression test: with softmax gradients, a ~100% confident prediction
    gives a zero gradient and a blank heatmap."""
    cam = GradCAM(model)
    kernel, bias = cam.classifier.get_weights()
    cam.classifier.set_weights([kernel, np.array([500.0, 0, 0, 0], np.float32)])
    _, probs = cam(image)
    assert probs[0] == 1.0
    assert cam.last_gradient_scale > 0


def test_bn_recalibration_changes_only_moving_statistics(model):
    trainable = [w.numpy() for w in model.trainable_weights]
    moving = [w.numpy() for w in model.non_trainable_weights]
    x = np.random.default_rng(1).random((64, 128, 128, 3), dtype=np.float32)
    recalibrate_batchnorm(model, x, batch_size=32)
    assert all(np.array_equal(a, b.numpy()) for a, b in zip(trainable, model.trainable_weights))
    assert any(not np.allclose(a, b.numpy()) for a, b in zip(moving, model.non_trainable_weights))
