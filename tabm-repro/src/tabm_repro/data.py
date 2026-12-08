"""数据加载与预处理。

复刻论文作者 ``lib/data.py`` 的做法：

* 数值特征：加微小噪声后用分位数变换（noisy-quantile）拟合训练集；
* 类别特征：训练集上做序数编码，验证/测试集的新类别记为基数（未知）；
* 二值特征：拼到类别列中，按类别处理；
* 类别列再展开为 one-hot，未知类别对应全零向量（与作者的
  ``OneHotEncoding0d`` 一致）；回归标签用训练集均值/标准差标准化。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import sklearn.preprocessing

SPLITS = ("train", "val", "test")
DEFAULT_SCORE = {"binclass": "accuracy", "multiclass": "accuracy", "regression": "rmse"}


@dataclass
class Dataset:
    """拼接完成的特征矩阵与原始标签。"""

    x: dict[str, np.ndarray]
    y: dict[str, np.ndarray]
    task_type: str
    n_classes: int | None
    score: str
    regression_stats: tuple[float, float] | None

    @property
    def n_features(self) -> int:
        return int(self.x["train"].shape[1])

    @property
    def is_regression(self) -> bool:
        return self.task_type == "regression"


def _load_part(path: Path, name: str) -> dict[str, np.ndarray] | None:
    files = {split: path / f"X_{name}_{split}.npy" for split in SPLITS}
    if not all(f.exists() for f in files.values()):
        return None
    return {split: np.load(f) for split, f in files.items()}


def transform_num(x_num: dict[str, np.ndarray], seed: int) -> dict[str, np.ndarray]:
    """noisy-quantile 归一化，只拟合训练集。"""
    train = x_num["train"].astype(np.float32)
    noisy_train = train + np.random.RandomState(seed).normal(
        0.0, 1e-5, train.shape
    ).astype(np.float32)
    n_quantiles = max(min(train.shape[0] // 30, 1000), 10)
    normalizer = sklearn.preprocessing.QuantileTransformer(
        n_quantiles=n_quantiles,
        output_distribution="normal",
        subsample=1_000_000_000,
        random_state=seed,
    ).fit(noisy_train)
    transformed = {
        split: np.nan_to_num(normalizer.transform(values.astype(np.float32))).astype(
            np.float32
        )
        for split, values in x_num.items()
    }
    keep = [
        i
        for i in range(transformed["train"].shape[1])
        if len(np.unique(transformed["train"][:, i])) > 1
    ]
    return {split: values[:, keep] for split, values in transformed.items()}


def _encode_categorical(
    x_cat: dict[str, np.ndarray] | None,
    x_bin: dict[str, np.ndarray] | None,
) -> tuple[dict[str, np.ndarray], list[int]]:
    """把字符串类别与二值列编码为整数索引，返回索引矩阵与基数。"""
    cardinalities: list[int] = []
    codes: dict[str, np.ndarray] | None = None

    if x_cat is not None and x_cat["train"].shape[1] > 0:
        encoder = sklearn.preprocessing.OrdinalEncoder(
            handle_unknown="use_encoded_value", unknown_value=-1, dtype=np.int64
        ).fit(x_cat["train"])
        codes = {split: encoder.transform(x_cat[split]) for split in SPLITS}
        cardinalities = [int(c) for c in codes["train"].max(axis=0) + 1]
        for split in ("val", "test"):
            for j, cardinality in enumerate(cardinalities):
                codes[split][codes[split][:, j] == -1, j] = cardinality

    if x_bin is not None and x_bin["train"].shape[1] > 0:
        keep = [
            j
            for j in range(x_bin["train"].shape[1])
            if len(np.unique(x_bin["train"][:, j])) > 1
        ]
        if keep:
            bin_codes = {
                split: x_bin[split][:, keep].astype(np.int64) for split in SPLITS
            }
            if codes is None:
                codes = bin_codes
            else:
                codes = {
                    split: np.column_stack([codes[split], bin_codes[split]])
                    for split in SPLITS
                }
            cardinalities += [int(x_bin["train"][:, j].max()) + 1 for j in keep]

    if codes is None:
        size = len(x_bin["train"]) if x_bin is not None else 0
        codes = {split: np.zeros((size, 0), dtype=np.int64) for split in SPLITS}
    return codes, cardinalities


def one_hot(codes: np.ndarray, cardinalities: list[int]) -> np.ndarray:
    """one-hot 展开；索引等于基数（未知类别）时得到全零行。"""
    if not cardinalities:
        return np.zeros((len(codes), 0), dtype=np.float32)
    columns = []
    for j, cardinality in enumerate(cardinalities):
        table = np.zeros((cardinality + 1, cardinality), dtype=np.float32)
        table[np.arange(cardinality), np.arange(cardinality)] = 1.0
        columns.append(table[codes[:, j]])
    return np.concatenate(columns, axis=1)


def load_dataset(path: str | Path, seed: int = 0) -> Dataset:
    path = Path(path)
    info = json.loads((path / "info.json").read_text(encoding="utf-8"))

    x_num = _load_part(path, "num")
    x_cat = _load_part(path, "cat")
    x_bin = _load_part(path, "bin")

    num_parts = (
        transform_num(x_num, seed)
        if x_num is not None and x_num["train"].shape[1] > 0
        else None
    )
    codes, cardinalities = _encode_categorical(x_cat, x_bin)

    x: dict[str, np.ndarray] = {}
    for split in SPLITS:
        parts = []
        if num_parts is not None:
            parts.append(num_parts[split])
        cat_part = one_hot(codes[split], cardinalities)
        if cat_part.shape[1] > 0:
            parts.append(cat_part)
        if not parts:
            raise ValueError(f"数据集 {path.name} 没有任何特征")
        x[split] = np.concatenate(parts, axis=1).astype(np.float32)

    y = {split: np.load(path / f"Y_{split}.npy") for split in SPLITS}
    task_type = info["task_type"]
    score = info.get("score") or DEFAULT_SCORE[task_type]

    if task_type == "regression":
        y = {split: values.astype(np.float32) for split, values in y.items()}
        stats = (float(y["train"].mean()), float(y["train"].std()))
        return Dataset(x, y, task_type, None, score, stats)

    y = {split: values.astype(np.int64) for split, values in y.items()}
    n_classes = int(y["train"].max()) + 1
    return Dataset(x, y, task_type, n_classes, score, None)
