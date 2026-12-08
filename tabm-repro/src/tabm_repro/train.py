"""训练与评估循环。"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import torch
from torch import nn

from tabm_repro import metrics
from tabm_repro.data import Dataset


@dataclass
class TrainResult:
    best_epoch: int
    best_val_score: float
    test_score: float
    epochs_run: int
    seconds: float
    history: list[dict] = field(default_factory=list)


def _predict(model: nn.Module, x: torch.Tensor, batch_size: int) -> torch.Tensor:
    """返回每个样本 k 个子模型平均后的输出 ``(n, d_out)``。"""
    model.eval()
    outputs = []
    with torch.no_grad():
        for chunk in torch.split(x, batch_size):
            outputs.append(model(chunk).float())
    return torch.cat(outputs).mean(dim=1)


def _score(dataset: Dataset, y_true, prediction: torch.Tensor) -> float:
    if dataset.is_regression:
        mean, std = dataset.regression_stats
        pred = prediction.squeeze(-1).numpy() * std + mean
        return -metrics.rmse(y_true, pred)
    return metrics.score_from_predictions(dataset.task_type, y_true, prediction.numpy())


def train(model: nn.Module, dataset: Dataset, cfg: dict) -> TrainResult:
    """按配置训练，早停监控验证集分数。"""
    seed = int(cfg["seed"])
    torch.manual_seed(seed)
    k = int(cfg["k"])
    batch_size = int(cfg["batch_size"])
    patience = int(cfg["patience"])
    eval_batch_size = int(cfg.get("eval_batch_size", 1024))

    x_train = torch.as_tensor(dataset.x["train"])
    x_val = torch.as_tensor(dataset.x["val"])
    x_test = torch.as_tensor(dataset.x["test"])
    y_train = torch.as_tensor(dataset.y["train"])
    y_val = dataset.y["val"]
    y_test = dataset.y["test"]

    subset = cfg.get("train_subset")
    if subset:
        x_train = x_train[:subset]
        y_train = y_train[:subset]

    if dataset.is_regression:
        mean, std = dataset.regression_stats
        y_train = (y_train.float() - mean) / std

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["lr"]),
        weight_decay=float(cfg.get("weight_decay", 0.0)),
    )
    clip = cfg.get("gradient_clipping_norm")
    n_epochs = int(cfg["n_epochs"])
    max_epochs = math.inf if n_epochs < 0 else n_epochs
    generator = torch.Generator().manual_seed(seed)

    best_val = -math.inf
    best_test = float("nan")
    best_epoch = -1
    stale = 0
    history: list[dict] = []
    started = time.perf_counter()
    epoch = 0

    while epoch < max_epochs:
        model.train()
        n = len(x_train)
        if k == 1:
            perms = torch.randperm(n, generator=generator).unsqueeze(0)
        else:
            perms = torch.stack(
                [torch.randperm(n, generator=generator) for _ in range(k)]
            )

        losses = []
        for start in range(0, n, batch_size):
            stop = min(start + batch_size, n)
            if k == 1:
                idx = perms[0, start:stop]
            else:
                idx = perms[:, start:stop].T
            xb = x_train[idx]
            yb = y_train[idx]

            optimizer.zero_grad()
            out = model(xb)
            if dataset.is_regression:
                loss = nn.functional.mse_loss(
                    out.squeeze(-1).flatten(0, 1), yb.flatten().float()
                )
            else:
                loss = nn.functional.cross_entropy(
                    out.flatten(0, 1), yb.flatten().long()
                )
            loss.backward()
            if clip is not None:
                nn.utils.clip_grad_norm_(model.parameters(), float(clip))
            optimizer.step()
            losses.append(loss.item())

        val_score = _score(dataset, y_val, _predict(model, x_val, eval_batch_size))
        improved = val_score > best_val
        if improved:
            best_val = val_score
            best_epoch = epoch + 1
            best_test = _score(
                dataset, y_test, _predict(model, x_test, eval_batch_size)
            )
            stale = 0
        else:
            stale += 1

        history.append(
            {
                "epoch": epoch + 1,
                "train_loss": sum(losses) / len(losses),
                "val_score": val_score,
                "elapsed": time.perf_counter() - started,
            }
        )
        if stale >= patience:
            break
        epoch += 1

    return TrainResult(
        best_epoch=best_epoch,
        best_val_score=best_val,
        test_score=best_test,
        epochs_run=len(history),
        seconds=time.perf_counter() - started,
        history=history,
    )
