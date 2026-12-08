"""数据预处理单元测试。"""

from pathlib import Path

import numpy as np
import pytest

from tabm_repro import data


def test_one_hot_known_categories() -> None:
    codes = np.array([[0], [1]])
    result = data.one_hot(codes, [2])
    assert result.tolist() == [[1.0, 0.0], [0.0, 1.0]]


def test_one_hot_unknown_category_is_all_zeros() -> None:
    codes = np.array([[2], [0]])
    result = data.one_hot(codes, [2])
    assert result.tolist() == [[0.0, 0.0], [1.0, 0.0]]


def test_one_hot_multiple_columns() -> None:
    codes = np.array([[0, 1], [1, 0]])
    result = data.one_hot(codes, [2, 2])
    assert result.tolist() == [[1.0, 0.0, 0.0, 1.0], [0.0, 1.0, 1.0, 0.0]]


def test_load_adult_matches_info() -> None:
    path = Path("data/adult")
    if not path.exists():
        pytest.skip("本地没有数据")
    dataset = data.load_dataset(path)
    assert dataset.task_type == "binclass"
    assert dataset.n_classes == 2
    assert dataset.n_features == dataset.x["train"].shape[1]
    assert len(dataset.x["train"]) == 26048
    assert len(dataset.x["test"]) == 16281
    assert np.isfinite(dataset.x["train"]).all()
