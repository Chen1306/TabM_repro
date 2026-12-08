"""评价指标：分类准确率与回归 RMSE（与论文一致）。"""

from __future__ import annotations

import numpy as np


def accuracy(y_true: np.ndarray, labels: np.ndarray) -> float:
    """分类准确率。"""
    y_true = np.asarray(y_true)
    labels = np.asarray(labels)
    if y_true.shape != labels.shape:
        raise ValueError(f"shape mismatch: {y_true.shape} vs {labels.shape}")
    return float((y_true == labels).mean())


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """均方根误差。"""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    if y_true.shape != y_pred.shape:
        raise ValueError(f"shape mismatch: {y_true.shape} vs {y_pred.shape}")
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def score_from_predictions(
    task_type: str,
    y_true: np.ndarray,
    predictions: np.ndarray,
) -> float:
    """把模型输出转成论文的比较分数（越大越好）。

    分类：准确率；回归：负 RMSE。
    """
    if task_type == "regression":
        return -rmse(y_true, np.asarray(predictions).reshape(-1))
    labels = np.asarray(predictions).argmax(axis=1)
    return accuracy(y_true, labels)
