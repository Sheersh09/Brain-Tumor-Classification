import numpy as np
import pytest

from metrics_utils import accuracy_on, expected_calibration_error
from significance import class_mix_adjusted, holm, mcnemar_p


def test_ece_is_zero_when_confidence_matches_accuracy():
    probs = np.tile([0.75, 0.25], (100, 1))
    y = np.array([0] * 75 + [1] * 25)
    assert expected_calibration_error(probs, y)[0] == pytest.approx(0, abs=1e-9)


def test_ece_measures_overconfidence():
    probs = np.tile([0.99, 0.01], (100, 1))
    y = np.array([0] * 60 + [1] * 40)
    assert expected_calibration_error(probs, y)[0] == pytest.approx(0.39, abs=1e-6)


def test_accuracy_on_subset():
    assert accuracy_on([0, 1, 1], [0, 1, 0], [True, True, False]) == 1.0


def test_mcnemar_and_holm():
    a = np.array([True] * 50)
    assert mcnemar_p(a, a) == 1.0
    assert mcnemar_p(a, np.array([False] * 20 + [True] * 30)) < 0.001
    assert holm(np.array([0.01, 0.04, 0.03])) == pytest.approx([0.03, 0.06, 0.06])


def test_class_mix_adjustment_removes_a_pure_composition_effect():
    """Class 0 is always right, class 1 always wrong, leaks change NOTHING, yet
    the raw clean score drops because leaked images are mostly the easy class."""
    y = np.array([0] * 100 + [1] * 100)
    correct = y == 0
    clean = np.ones(200, bool)
    clean[:90] = False
    assert correct.mean() == 0.5
    assert correct[clean].mean() < 0.1
    assert class_mix_adjusted(correct, y, clean, n_classes=2) == pytest.approx(0.5)
