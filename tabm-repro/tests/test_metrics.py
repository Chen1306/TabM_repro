"""指标实现的单元测试（手算小样例）。"""

import numpy as np
import pytest

from tabm_repro import metrics


def test_accuracy_all_correct() -> None:
    y = np.array([0, 1, 1, 0])
    assert metrics.accuracy(y, y) == pytest.approx(1.0)


def test_accuracy_partial() -> None:
    y_true = np.array([0, 1, 1, 0])
    labels = np.array([0, 1, 0, 0])
    assert metrics.accuracy(y_true, labels) == pytest.approx(0.75)


def test_accuracy_rejects_shape_mismatch() -> None:
    with pytest.raises(ValueError, match="shape mismatch"):
        metrics.accuracy(np.array([0, 1]), np.array([0]))


def test_rmse_hand_computed() -> None:
    y_true = np.array([1.0, 2.0, 3.0])
    y_pred = np.array([1.0, 2.0, 4.0])
    assert metrics.rmse(y_true, y_pred) == pytest.approx(np.sqrt(1 / 3))


def test_score_regression_is_negative_rmse() -> None:
    y_true = np.array([1.0, 2.0])
    pred = np.array([[1.0], [4.0]])
    assert metrics.score_from_predictions("regression", y_true, pred) == pytest.approx(
        -np.sqrt(2.0)
    )


def test_score_classification_uses_argmax() -> None:
    y_true = np.array([0, 1, 1])
    logits = np.array([[2.0, 1.0], [0.0, 3.0], [1.0, 0.0]])
    assert metrics.score_from_predictions("binclass", y_true, logits) == pytest.approx(
        2 / 3
    )
